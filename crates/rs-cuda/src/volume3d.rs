//! CUDA volume and range-height display. The engine must bind its context
//! before calling these methods and call destroy before releasing the context.

use std::{ffi::c_void, mem::size_of, time::Instant};

use rs_core::{
    Camera3D, CompactFrame, CompactSweep, CrossSectionLine, CrossSectionParams, Product,
    StormMotion, VOL3D_HEIGHT_KM, VOL3D_RANGE_KM, VOL3D_XY, VOL3D_Z, Volume3DParams,
    haversine_bearing_km, lut_for_product_with_palette,
};

use crate::driver::{CUdeviceptr, CUfunction, CUmodule, CudaDriver, CudaError};
use crate::vram_ring::{SweepKey, VramRing};

const PTX: &str = include_str!("volume3d.ptx");
const MAX_TILTS: usize = 24;
const VOXEL_BYTES: usize = (VOL3D_XY * VOL3D_XY * VOL3D_Z) as usize * size_of::<f32>();
const VOXEL_BLOCK: (u32, u32, u32) = (32, 8, 1);
const VOXEL_GRID: (u32, u32, u32) = (VOL3D_XY / 32, VOL3D_XY / 8, VOL3D_Z);
const IMAGE_BLOCK: (u32, u32, u32) = (16, 8, 1);

#[repr(C)]
struct SweepDesc {
    azimuths: CUdeviceptr,
    gates: CUdeviceptr,
    radials: u32,
    bins: u32,
    first_km: f32,
    bins_per_km: f32,
    elevation: f32,
    sec_elev: f32,
    sin_elev: f32,
    code_scale: f32,
    code_bias: f32,
    mode: u32,
    storm_u: f32,
    storm_v: f32,
}

// PTX indexes the grid and descriptor fields with constant strides.
const _: () = {
    assert!(size_of::<SweepDesc>() == 64);
    assert!(VOL3D_XY == 256 && VOL3D_Z == 96);
    assert!(VOL3D_RANGE_KM == 160.0 && VOL3D_HEIGHT_KM == 20.0);
};

/// Kernel inputs are copied by cuLaunchKernel before it returns.
fn arg<T>(v: &T) -> *mut c_void {
    std::ptr::from_ref(v).cast_mut().cast()
}

fn image_grid(w: u32, h: u32) -> (u32, u32, u32) {
    (w.div_ceil(IMAGE_BLOCK.0), h.div_ceil(IMAGE_BLOCK.1), 1)
}

// A column-integrated product has no independent samples at altitude.
// Display the underlying tilt field in that case.
fn tilt_product(product: Product) -> Product {
    if product.is_multi_tilt_derived() {
        product.source_product()
    } else {
        product
    }
}

fn ray_view(camera: &Camera3D, params: &Volume3DParams) -> Result<[f32; 20], CudaError> {
    let (sin_yaw, cos_yaw) = camera.orbit_deg.to_radians().sin_cos();
    let (sin_pitch, cos_pitch) = camera.tilt_deg.to_radians().sin_cos();
    let z = params.z_exaggeration.clamp(1.0, 12.0);
    let target = [
        camera.target_x_km,
        camera.target_y_km,
        camera.target_z_km * z,
    ];
    let forward = [-sin_yaw * cos_pitch, cos_yaw * cos_pitch, -sin_pitch];
    let right = [cos_yaw, sin_yaw, 0.0];
    let down = [sin_yaw * sin_pitch, -cos_yaw * sin_pitch, -cos_pitch];
    // Perspective with a 48 degree vertical field of view.
    let pitch = 2.0 * 24.0_f32.to_radians().tan() / params.height as f32;
    let mut view = [0.0; 20];
    for i in 0..3 {
        view[i] = target[i] - camera.distance_km * forward[i];
        view[6 + i] = pitch * right[i];
        view[9 + i] = pitch * down[i];
        view[3 + i] = forward[i]
            - 0.5
                * ((params.width - 1) as f32 * view[6 + i]
                    + (params.height - 1) as f32 * view[9 + i]);
    }
    let (scale, offset) = tilt_product(params.product).quantization();
    let cut = ((params.min_threshold - offset) / scale).max(2.0);
    view[12..].copy_from_slice(&[
        VOL3D_RANGE_KM * (2.0 * params.clip_x.clamp(0.0, 1.0) - 1.0),
        VOL3D_RANGE_KM * (2.0 * params.clip_y.clamp(0.0, 1.0) - 1.0),
        VOL3D_HEIGHT_KM * z * params.clip_z.clamp(0.0, 1.0),
        params.ray_step_km.clamp(0.4, 2.0),
        (VOL3D_Z - 1) as f32 / (VOL3D_HEIGHT_KM * z),
        cut,
        (255.0 - cut).max(1.0).recip(),
        -std::f32::consts::LOG2_E * params.density.max(0.0) / 255.0,
    ]);
    if !view.iter().all(|f| f.is_finite()) || view[..3].iter().any(|v| v.abs() > 10_000.0) {
        return Err(CudaError::InvalidArgument("Invalid volume view".into()));
    }
    Ok(view)
}

/// Persistent device allocations for one engine. Only the grid survives
/// changes in sweep residency. Descriptor pointers are refreshed before use.
pub struct Volume3dGpu {
    module: CUmodule,
    build: CUfunction,
    smooth: CUfunction,
    march: CUfunction,
    rhi: CUfunction,
    dealias: Option<(CUmodule, CUfunction)>,
    voxels: [CUdeviceptr; 2],
    table: CUdeviceptr,
    lut: CUdeviceptr,
    output: CUdeviceptr,
    capacity: usize,
    lut_product: Option<(Product, bool)>,
    cached: Option<(u64, Product, u32)>,
}

impl Volume3dGpu {
    pub fn new(driver: &CudaDriver) -> Result<Self, CudaError> {
        let module = driver.module_load_ptx(PTX)?;
        let result = (|| {
            let build = driver.module_get_function(module, "rs_build_volume_3d")?;
            let smooth = driver.module_get_function(module, "rs_smooth_volume_3d")?;
            let march = driver.module_get_function(module, "rs_ray_march_3d")?;
            let rhi = driver.module_get_function(module, "rs_cross_section_rhi")?;
            // One allocation for both grids, the descriptor table and LUT.
            let table_bytes = MAX_TILTS * size_of::<SweepDesc>();
            let base = driver.mem_alloc(2 * VOXEL_BYTES + table_bytes + 1024)?;
            let table = base + (2 * VOXEL_BYTES) as u64;
            Ok(Self {
                module,
                build,
                smooth,
                march,
                rhi,
                dealias: None,
                voxels: [base, base + VOXEL_BYTES as u64],
                table,
                lut: table + table_bytes as u64,
                output: 0,
                capacity: 0,
                lut_product: None,
                cached: None,
            })
        })();
        if result.is_err() {
            let _ = driver.module_unload(module);
        }
        result
    }

    pub fn invalidate(&mut self) {
        self.cached = None;
        self.lut_product = None;
    }

    pub fn destroy(&mut self, driver: &CudaDriver) {
        if self.module.is_null() {
            return;
        }
        self.invalidate();
        let _ = driver.mem_free(self.output);
        let _ = driver.mem_free(self.voxels[0]);
        if let Some((module, _)) = self.dealias.take() {
            let _ = driver.module_unload(module);
        }
        let _ = driver.module_unload(self.module);
        self.module = std::ptr::null_mut();
    }

    fn prepare(
        &mut self,
        driver: &CudaDriver,
        w: u32,
        h: u32,
        product: Product,
        arwen_palette: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), CudaError> {
        if self.module.is_null() || w.checked_mul(h).is_none() || image_grid(w, h).1 > 65535 {
            return Err(CudaError::InvalidArgument(
                "Invalid volume renderer or image size".into(),
            ));
        }
        let bytes = w as usize * h as usize * 4;
        if bytes == 0 {
            out.clear();
            return Ok(());
        }
        if self.capacity < bytes {
            let new = driver.mem_alloc(bytes)?;
            let _ = driver.mem_free(self.output);
            self.output = new;
            self.capacity = bytes;
        }
        out.resize(bytes, 0);
        let product = tilt_product(product);
        let lut_key = (product, arwen_palette);
        if self.lut_product != Some(lut_key) {
            let (scale, offset) = product.quantization();
            self.lut_product = None;
            driver.memcpy_htod(
                self.lut,
                &lut_for_product_with_palette(product, scale, offset, arwen_palette),
            )?;
            self.lut_product = Some(lut_key);
        }
        Ok(())
    }

    // Reuse the engine's two-pass Doppler kernel and its dealiased ring keys.
    // Load this module only on a miss, since the public API has no engine handle.
    fn unfold(
        &mut self,
        driver: &CudaDriver,
        ring: &mut VramRing,
        key: SweepKey,
        s: &CompactSweep,
    ) -> Result<(), CudaError> {
        let func = if let Some((_, func)) = self.dealias {
            func
        } else {
            let module = driver.module_load_ptx(include_str!("kernels.ptx"))?;
            let func = driver
                .module_get_function(module, "rs_dealias_sweep")
                .inspect_err(|_| {
                    let _ = driver.module_unload(module);
                })?;
            self.dealias = Some((module, func));
            func
        };
        let nr = s.num_radials;
        let ng = s.num_gates;
        let (_, offset, bytes, total) = VramRing::packed_layout(nr, ng);
        let base = ring.alloc_with_eviction(driver, total)?;
        let gates = base + offset as u64;
        // Keep scratch out of the ring. The output itself can hold pass 0's input.
        let result = (|| {
            driver.memcpy_htod(base, &s.azimuths_deg[..nr as usize])?;
            driver.memcpy_htod(gates, &s.gates[..bytes])?;
            let tmp = driver.mem_alloc(bytes)?;
            let result = [(gates, tmp, 0u32), (tmp, gates, 1u32)]
                .into_iter()
                .try_for_each(|(src, dst, mode)| unsafe {
                    driver.launch_kernel(
                        func,
                        (nr.div_ceil(128), 1, 1),
                        (128, 1, 1),
                        0,
                        &mut [
                            arg(&src),
                            arg(&dst),
                            arg(&nr),
                            arg(&ng),
                            arg(&s.nyquist_mps),
                            arg(&s.scale),
                            arg(&s.offset),
                            arg(&s.scale.recip()),
                            arg(&mode),
                        ],
                    )
                });
            let _ = driver.mem_free(tmp);
            result
        })();
        if let Err(err) = result {
            let _ = driver.mem_free(base);
            return Err(err);
        }
        ring.insert_allocated(driver, key, base, base, gates, nr, ng, total);
        Ok(())
    }

    fn upload_table(
        &mut self,
        driver: &CudaDriver,
        ring: &mut VramRing,
        frame: &CompactFrame,
        product: Product,
        dealias: bool,
    ) -> Result<(u32, u64), CudaError> {
        let product = tilt_product(product);
        let source = product.source_product();
        let mut indices: Vec<_> = frame
            .sweeps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.product == source
                    && s.num_radials > 0
                    && s.num_gates > 0
                    && s.elevation_deg.is_finite()
                    && s.elevation_deg.abs() < 90.0
            })
            .map(|(i, _)| i)
            .collect();
        let elev = |i: &usize| frame.sweeps[*i].elevation_deg;
        indices.sort_by(|a, b| elev(a).total_cmp(&elev(b)));
        indices.dedup_by(|a, b| (elev(a) - elev(b)).abs() < 0.08);
        // Retain both ends of the beam envelope even on unusually dense scans.
        if indices.len() > MAX_TILTS {
            indices = (0..MAX_TILTS)
                .map(|i| indices[i * (indices.len() - 1) / (MAX_TILTS - 1)])
                .collect();
        }

        let mut launches = 0;
        let mut keys = Vec::with_capacity(indices.len());
        for i in indices {
            let s = &frame.sweeps[i];
            if s.azimuths_deg.len() < s.num_radials as usize
                || s.gates.len() < s.num_radials as usize * s.num_gates as usize
                || !s.gate_spacing_m.is_finite()
                || s.gate_spacing_m <= 0.0
                || !s.first_gate_m.is_finite()
                || !s.scale.is_finite()
                || !s.offset.is_finite()
            {
                return Err(CudaError::InvalidArgument(format!("Invalid sweep {i}")));
            }
            if dealias
                && source == Product::Velocity
                && s.nyquist_mps > 1.0
                && s.scale.abs() > 1e-12
            {
                let key = SweepKey::dealiased(frame.id, i);
                if ring.get(key).is_none() {
                    self.unfold(driver, ring, key, s)?;
                    launches += 2;
                }
                keys.push(key);
            } else {
                let key = SweepKey::raw(frame.id, i);
                ring.get_or_upload(driver, key, s)?;
                keys.push(key);
            }
        }
        // A later upload can evict an earlier view. Resolve pointers only
        // once all allocations are complete, never trusting an old address.
        let (scale, offset) = product.quantization();
        let (u, v) = StormMotion::default().uv_mps();
        let mut descriptors = Vec::with_capacity(keys.len());
        for key in keys {
            let s = &frame.sweeps[key.sweep_index];
            let view = ring.get(key).ok_or_else(|| {
                CudaError::InvalidArgument(
                    "Not enough VRAM ring space for simultaneous volume tilts".into(),
                )
            })?;
            let (sin, cos) = s.elevation_deg.to_radians().sin_cos();
            let mode = match product {
                Product::StormRelativeVelocity => 1,
                Product::AzimuthalShear => 2,
                _ => 0,
            };
            let bias = if mode == 2 { 0.0 } else { s.offset };
            descriptors.push(SweepDesc {
                azimuths: view.d_azimuths,
                gates: view.d_gates,
                radials: view.num_radials,
                bins: view.num_gates,
                first_km: s.first_gate_m * 0.001,
                bins_per_km: 1000.0 / s.gate_spacing_m,
                elevation: s.elevation_deg,
                sec_elev: cos.recip(),
                sin_elev: sin,
                code_scale: s.scale / scale,
                code_bias: (bias - offset) / scale,
                mode,
                storm_u: u / scale,
                storm_v: v / scale,
            });
        }
        driver.memcpy_htod(self.table, &descriptors)?;
        Ok((descriptors.len() as u32, launches))
    }

    fn build_grid(&self, driver: &CudaDriver, count: u32, passes: u32) -> Result<(), CudaError> {
        // The two fixed grids cover every voxel exactly once per launch.
        unsafe {
            driver.launch_kernel(
                self.build,
                VOXEL_GRID,
                VOXEL_BLOCK,
                0,
                &mut [arg(&self.voxels[0]), arg(&self.table), arg(&count)],
            )?;
            for pass in 0..passes as usize {
                driver.launch_kernel(
                    self.smooth,
                    VOXEL_GRID,
                    VOXEL_BLOCK,
                    0,
                    &mut [arg(&self.voxels[pass % 2]), arg(&self.voxels[1 - pass % 2])],
                )?;
            }
        }
        Ok(())
    }

    /// Returns elapsed microseconds (including transfers) and actual kernel launches.
    #[allow(clippy::too_many_arguments)]
    pub fn render_volume_3d(
        &mut self,
        driver: &CudaDriver,
        ring: &mut VramRing,
        frame: &CompactFrame,
        camera: &Camera3D,
        params: &Volume3DParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(f64, u64), CudaError> {
        let start = Instant::now();
        let (w, h) = (params.width, params.height);
        self.prepare(
            driver,
            w,
            h,
            params.product,
            frame.is_arwen_model(),
            out_rgba,
        )?;
        if out_rgba.is_empty() {
            return Ok((0.0, 0));
        }
        let view = ray_view(camera, params)?;
        let passes = params.smooth_passes.min(2);
        let key = (frame.id, params.product, passes);
        let mut launches = 1;
        if self.cached != Some(key) {
            let (count, _) = self.upload_table(driver, ring, frame, params.product, false)?;
            self.cached = None;
            self.build_grid(driver, count, passes)?;
            launches += 1 + u64::from(passes);
        }
        let grid = u32::from(params.show_ground_grid);
        unsafe {
            driver.launch_kernel(
                self.march,
                image_grid(w, h),
                IMAGE_BLOCK,
                0,
                &mut [
                    arg(&self.output),
                    arg(&self.voxels[passes as usize % 2]),
                    arg(&self.lut),
                    arg(&w),
                    arg(&h),
                    arg(&grid),
                    arg(&view),
                ],
            )?;
        }
        // Synchronous DtoH on the default stream also fences the build.
        driver.memcpy_dtoh(out_rgba, self.output)?;
        self.cached = Some(key);
        Ok((start.elapsed().as_secs_f64() * 1e6, launches))
    }

    /// Sample the original polar sweeps along a geographic baseline, independently
    /// of the grid's horizontal extent, vertical exaggeration and smoothing.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cross_section(
        &mut self,
        driver: &CudaDriver,
        ring: &mut VramRing,
        frame: &CompactFrame,
        line: &CrossSectionLine,
        params: &CrossSectionParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(f64, u64), CudaError> {
        let start = Instant::now();
        let (w, h) = (params.width, params.height);
        self.prepare(
            driver,
            w,
            h,
            params.product,
            frame.is_arwen_model(),
            out_rgba,
        )?;
        if out_rgba.is_empty() {
            return Ok((0.0, 0));
        }
        let project = |lat, lon| {
            let (r, az) = haversine_bearing_km(frame.site_lat, frame.site_lon, lat, lon);
            let (sin, cos) = az.to_radians().sin_cos();
            ((r * sin) as f32, (r * cos) as f32)
        };
        let (x0, y0) = project(line.start_lat, line.start_lon);
        let (x1, y1) = project(line.end_lat, line.end_lon);
        let dx = (x1 - x0) / (w - 1).max(1) as f32;
        let dy = (y1 - y0) / (w - 1).max(1) as f32;
        let dz = params.max_height_km / (h - 1).max(1) as f32;
        if dz <= 0.0 || ![x0, y0, dx, dy, dz].iter().all(|v| v.is_finite()) {
            return Err(CudaError::InvalidArgument(
                "Invalid RHI baseline or height".into(),
            ));
        }
        let (count, launches) =
            self.upload_table(driver, ring, frame, params.product, params.dealias)?;
        let smooth = u32::from(params.smooth_bilinear);
        unsafe {
            driver.launch_kernel(
                self.rhi,
                image_grid(w, h),
                IMAGE_BLOCK,
                0,
                &mut [
                    arg(&self.output),
                    arg(&self.table),
                    arg(&count),
                    arg(&self.lut),
                    arg(&w),
                    arg(&h),
                    arg(&smooth),
                    arg(&x0),
                    arg(&y0),
                    arg(&dx),
                    arg(&dy),
                    arg(&dz),
                ],
            )?;
        }
        driver.memcpy_dtoh(out_rgba, self.output)?;
        Ok((start.elapsed().as_secs_f64() * 1e6, 1 + launches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::{beam_height_m_43, destination_lat_lon, frame::next_frame_id};

    #[test]
    #[ignore = "requires a CUDA device with sm_75 or newer"]
    fn volume_cache_clipping_and_beam_interpolation() -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let ctx = driver.ctx_create(driver.device_get(0)?)?;
        let mut gpu = Volume3dGpu::new(&driver)?;
        let mut ring = VramRing::new(64 << 20);
        let product = Product::Reflectivity;
        let (scale, offset) = product.quantization();
        let sweep = |elevation_deg, code: u8| {
            let mut gates = vec![code; 360 * 128];
            // Due north lies halfway between the first and last radials.
            gates[..128].fill(code + 10);
            gates[359 * 128..].fill(code - 10);
            CompactSweep {
                product,
                elevation_deg,
                nyquist_mps: 0.0,
                num_radials: 360,
                num_gates: 128,
                first_gate_m: 0.0,
                gate_spacing_m: 1000.0,
                scale,
                offset,
                azimuths_deg: (0..360).map(|i| i as f32 + 0.5).collect(),
                gates,
            }
        };
        let frame = CompactFrame {
            id: next_frame_id(),
            site_id: "KTLX".into(),
            site_lat: 35.3331,
            site_lon: -97.2778,
            site_elev_m: 370.0,
            timestamp_utc: chrono::Utc::now(),
            source_label: "test".into(),
            vcp: None,
            sweeps: vec![sweep(16.0, 220), sweep(0.5, 120)],
        };
        let mut out = Vec::new();
        let camera = Camera3D {
            orbit_deg: 0.0,
            tilt_deg: 75.0,
            distance_km: 360.0,
            ..Default::default()
        };
        let mut p = Volume3DParams {
            width: 321,
            height: 201,
            show_ground_grid: false,
            ..Default::default()
        };
        let mut render = |p: &Volume3DParams, n| -> Result<usize, CudaError> {
            let (_, launches) =
                gpu.render_volume_3d(&driver, &mut ring, &frame, &camera, p, &mut out)?;
            assert_eq!(launches, n);
            Ok(out.chunks_exact(4).filter(|px| px[3] != 0).count())
        };
        let full = render(&p, 3)?;
        assert!(full > 0);
        p.clip_x = 0.5;
        assert!(render(&p, 1)? < full);
        p.clip_z = 0.0;
        assert_eq!(render(&p, 1)?, 0);
        p.show_ground_grid = true;
        assert!(render(&p, 1)? > 0);

        let (lat, lon) = destination_lat_lon(frame.site_lat, frame.site_lon, 60.0, 0.0);
        let line = CrossSectionLine {
            start_lat: lat,
            start_lon: lon,
            end_lat: frame.site_lat,
            end_lon: frame.site_lon,
        };
        let height = |el: f64| beam_height_m_43(60_000.0 / el.to_radians().cos(), el, 370.0).1;
        // The middle row at the start of the line is midway between beams
        // in height, which differs from midway in elevation angle.
        let rhi = CrossSectionParams {
            width: 17,
            height: 3,
            max_height_km: ((height(0.5) + height(16.0)) / 1000.0) as f32,
            ..Default::default()
        };
        gpu.render_cross_section(&driver, &mut ring, &frame, &line, &rhi, &mut out)?;
        let mid = 4 * rhi.width as usize;
        assert_eq!(
            &out[mid..mid + 4],
            &lut_for_product_with_palette(product, scale, offset, false)[170]
        );
        // The top row is just above the highest beam, in its soft fade.
        assert!((1..255).contains(&out[3]));
        // At the radar site the top row is well outside all beams.
        assert_eq!(&out[mid - 4..mid], &[0; 4]);

        ring.clear(&driver);
        gpu.destroy(&driver);
        driver.ctx_destroy(ctx)
    }
}
