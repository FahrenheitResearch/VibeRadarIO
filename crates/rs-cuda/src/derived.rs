//! Multi-tilt Mercator products. The caller keeps the owning CUDA context current
//! for construction, rendering and destruction, just as for the sweep ring.

use std::ffi::c_void;
use std::mem::{size_of, take};
use std::ptr;
use std::time::Instant;

use rs_core::{
    CompactFrame, MercatorCamera, Product, RenderParams, lut_for_product_with_palette,
    merc_norm_to_lat_lon,
};

use crate::driver::{CUdeviceptr, CUfunction, CUmodule, CudaDriver, CudaError};
use crate::vram_ring::{SweepKey, VramRing};

const PTX: &str = include_str!("derived.ptx");
const MAX_TILTS: usize = 24;

// Device ABI of one row in the sweep table in derived.ptx.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Tilt {
    azimuths: CUdeviceptr,
    gates: CUdeviceptr,
    num_radials: u32,
    num_gates: u32,
    first_gate_m: f32,
    spacing: f32,
    inv_cos: f64,
    scale: f32,
    offset: f32,
    sin_el: f32,
    reserved: u32,
}

const _: () = assert!(size_of::<Tilt>() == 56);

/// A JIT-compiled renderer with reusable scratch storage. Call `destroy` before
/// releasing the context. The ring owns all polar data.
pub struct DerivedGpu {
    module: CUmodule,
    render: CUfunction,
    scratch: CUdeviceptr,
    capacity: usize,
    coordinates: Vec<f64>,
    cached_camera: Option<(MercatorCamera, u32, u32)>,
    cached_product: Option<(Product, bool)>,
}

impl DerivedGpu {
    pub fn new(driver: &CudaDriver) -> Result<Self, CudaError> {
        let module = driver.module_load_ptx(PTX)?;
        let render = driver
            .module_get_function(module, "rs_render_derived_mercator")
            .inspect_err(|_| {
                let _ = driver.module_unload(module);
            })?;
        Ok(Self {
            module,
            render,
            scratch: 0,
            capacity: 0,
            coordinates: Vec::new(),
            cached_camera: None,
            cached_product: None,
        })
    }

    fn upload_camera(
        &mut self,
        driver: &CudaDriver,
        dest: CUdeviceptr,
        camera: MercatorCamera,
        width: u32,
        height: u32,
    ) -> Result<(), CudaError> {
        let key = (camera, width, height);
        if self.cached_camera == Some(key) {
            return Ok(());
        }
        let b = camera.viewport_bounds(width as f64, height as f64);
        // Keep radians in f64 until site subtraction, even at street-level zoom.
        let h = height as usize;
        self.coordinates.resize(2 * h + width as usize, 0.0);
        let (lat, rest) = self.coordinates.split_at_mut(h);
        let (cos_lat, lon) = rest.split_at_mut(h);
        for y in 0..h {
            let my = b.my_min + (y as f64 + 0.5) / b.world_px;
            lat[y] = merc_norm_to_lat_lon(0.5, my).0.to_radians();
            cos_lat[y] = lat[y].cos();
        }
        for (x, angle) in lon.iter_mut().enumerate() {
            let mx = b.mx_min + (x as f64 + 0.5) / b.world_px;
            *angle = merc_norm_to_lat_lon(mx, 0.5).1.to_radians();
        }
        self.cached_camera = None;
        driver.memcpy_htod(dest, &self.coordinates)?;
        self.cached_camera = Some(key);
        Ok(())
    }

    /// Returns (kernel + synchronous RGBA readback in microseconds, launch count).
    /// Samples the nearest radial and gate independently at each elevation.
    pub fn render_derived_mercator(
        &mut self,
        driver: &CudaDriver,
        ring: &mut VramRing,
        frame: &CompactFrame,
        camera: &MercatorCamera,
        params: &RenderParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(f64, u64), CudaError> {
        if self.module.is_null() {
            return Err(CudaError::InvalidArgument(
                "derived renderer destroyed".into(),
            ));
        }
        let mode: u32 = match params.product {
            Product::CompositeReflectivity => 0,
            Product::EchoTops => 1,
            Product::Vil => 2,
            Product::Mesh => 3,
            _ => {
                return Err(CudaError::InvalidArgument(
                    "expected a multi-tilt product".into(),
                ));
            }
        };
        let (width, height) = (params.width, params.height);
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| CudaError::InvalidArgument("derived viewport too large".into()))?;
        let bytes = pixels as usize * 4;
        if pixels == 0 {
            out_rgba.clear();
            return Ok((0.0, 0));
        }

        let mut sweeps: Vec<_> = frame
            .sweeps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.product == Product::Reflectivity
                    && s.num_radials > 0
                    && s.num_gates > 0
                    && s.gate_spacing_m > 0.0
                    && s.elevation_deg.abs() < 90.0
            })
            .collect();
        sweeps.sort_by(|(_, a), (_, b)| a.elevation_deg.total_cmp(&b.elevation_deg));
        sweeps.truncate(MAX_TILTS);
        if sweeps.is_empty() {
            out_rgba.clear();
            out_rgba.resize(bytes, 0);
            return Ok((0.0, 0));
        }

        // Fixed table and LUT offsets keep the cached LUT valid across resizes.
        let table_bytes = size_of::<[Tilt; MAX_TILTS]>();
        let static_bytes = table_bytes + size_of::<[[u8; 4]; 256]>();
        let coord_bytes = (2 * height as usize + width as usize) * size_of::<f64>();
        let needed = static_bytes + coord_bytes + bytes;
        if needed > self.capacity {
            driver.mem_free(self.scratch)?;
            self.scratch = 0;
            self.capacity = 0;
            self.cached_camera = None;
            self.cached_product = None;
            self.scratch = ring.alloc_with_eviction(driver, needed)?;
            self.capacity = needed;
        }
        let d_table = self.scratch;
        let d_lut = d_table + table_bytes as u64;
        let d_lat = d_table + static_bytes as u64;
        let d_cos = d_lat + u64::from(height) * 8;
        let d_lon = d_cos + u64::from(height) * 8;
        let d_out = d_lat + coord_bytes as u64;
        self.upload_camera(driver, d_lat, *camera, width, height)?;
        let (scale, offset) = params.product.quantization();
        let lut_key = (params.product, frame.is_arwen_model());
        if self.cached_product != Some(lut_key) {
            self.cached_product = None;
            driver.memcpy_htod(
                d_lut,
                &lut_for_product_with_palette(params.product, scale, offset, lut_key.1),
            )?;
            self.cached_product = Some(lut_key);
        }

        // Upload first. A later upload may evict an earlier sweep under memory
        // pressure, so only collect device addresses after the final allocation.
        for &(index, sweep) in &sweeps {
            ring.preload_sweep(driver, frame.id, index, sweep)?;
        }
        let mut table = [Tilt::default(); MAX_TILTS];
        for (row, &(index, sweep)) in table.iter_mut().zip(&sweeps) {
            let view = ring.get(SweepKey::raw(frame.id, index)).ok_or_else(|| {
                CudaError::InvalidArgument("VRAM ring cannot retain the derived volume".into())
            })?;
            let (sin_el, cos_el) = f64::from(sweep.elevation_deg).to_radians().sin_cos();
            *row = Tilt {
                azimuths: view.d_azimuths,
                gates: view.d_gates,
                num_radials: view.num_radials,
                num_gates: view.num_gates,
                first_gate_m: sweep.first_gate_m,
                spacing: sweep.gate_spacing_m,
                inv_cos: cos_el.recip(),
                scale: sweep.scale,
                offset: sweep.offset,
                sin_el: sin_el as f32,
                reserved: 0,
            };
        }
        driver.memcpy_htod(d_table, &table[..sweeps.len()])?;

        let count = sweeps.len() as u32;
        let lat = frame.site_lat.to_radians();
        let lon = frame.site_lon.to_radians();
        let (sin_lat, cos_lat) = lat.sin_cos();
        let opacity = (params.opacity.clamp(0.0, 1.0) * 255.0).round() as u32;
        // cuLaunchKernel copies each argument from its host address.
        fn arg<T>(value: &T) -> *mut c_void {
            ptr::from_ref(value).cast_mut().cast()
        }
        let mut args = [
            arg(&d_out),
            arg(&d_lat),
            arg(&d_cos),
            arg(&d_lon),
            arg(&d_table),
            arg(&d_lut),
            arg(&width),
            arg(&height),
            arg(&count),
            arg(&mode),
            arg(&lat),
            arg(&lon),
            arg(&sin_lat),
            arg(&cos_lat),
            arg(&frame.site_elev_m),
            arg(&scale),
            arg(&offset),
            arg(&opacity),
        ];
        let block = (32, 8, 1);
        let grid = (width.div_ceil(block.0), height.div_ceil(block.1), 1);
        out_rgba.resize(bytes, 0);
        let start = Instant::now();
        // SAFETY: arguments match the PTX entry and all referenced allocations
        // stay resident until the default-stream readback completes.
        unsafe { driver.launch_kernel(self.render, grid, block, 0, &mut args)? };
        driver.memcpy_dtoh(out_rgba, d_out)?;
        Ok((start.elapsed().as_secs_f64() * 1e6, 1))
    }

    pub fn destroy(&mut self, driver: &CudaDriver) {
        let _ = driver.mem_free(take(&mut self.scratch));
        let _ = driver.module_unload(take(&mut self.module));
        self.render = ptr::null_mut();
        self.capacity = 0;
        self.coordinates = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::{CompactSweep, beam_height_m_43, destination_lat_lon, frame::next_frame_id};

    #[test]
    fn derived_storm_column() -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let ctx = driver.ctx_create(driver.device_get(0)?)?;
        let mut gpu = DerivedGpu::new(&driver)?;
        let mut ring = VramRing::new(64 << 20);

        // The center pixel is 60 km north. A radial just west of north must
        // wrap, while a missing sector to the east must stay transparent.
        let mut frame = CompactFrame {
            id: next_frame_id(),
            site_id: "KTLX".into(),
            site_lat: 35.3331,
            site_lon: -97.2778,
            site_elev_m: 370.0,
            timestamp_utc: chrono::Utc::now(),
            source_label: "synthetic".into(),
            vcp: None,
            sweeps: Vec::new(),
        };
        // Out of order, with a folded gate between the two highest echoes.
        for (elevation_deg, code) in [(12., 10), (4., 45), (6., 62), (10., 1), (8., 26)] {
            frame.sweeps.push(CompactSweep {
                product: Product::Reflectivity,
                elevation_deg,
                nyquist_mps: 0.,
                num_radials: 2,
                num_gates: 1,
                first_gate_m: 59000.,
                gate_spacing_m: 3000.,
                scale: 1.,
                offset: 0.,
                azimuths_deg: vec![10., 359.8],
                gates: vec![80, code],
            });
        }
        let camera_at = |az| {
            let (center_lat, center_lon) =
                destination_lat_lon(frame.site_lat, frame.site_lon, 60., az);
            MercatorCamera {
                center_lat,
                center_lon,
                zoom: 10.,
            }
        };
        let z = |el: f64| beam_height_m_43(60000. / el.to_radians().cos(), el, 370.).0;
        let linear = |dbz: f64| 10f64.powf(0.1 * dbz.min(56.));
        let liquid = |a, b| 3.44e-6 * ((linear(a) + linear(b)) / 2.).powf(4. / 7.);
        let vil = liquid(45., 62.) * (z(6.) - z(4.))
            + liquid(62., 26.) * (z(8.) - z(6.))
            + liquid(26., 10.) * (z(12.) - z(8.));
        let e45 = 5e-6 * 10f64.powf(0.084 * 45.) * 0.5 * (z(4.) - 3500.) / 3000.;
        let e62 = 5e-6 * 10f64.powf(0.084 * 62.);
        let shi = 0.05 * ((e45 + e62) * (z(6.) - z(4.)) + e62 * (z(8.) - z(6.)));
        let mut out = Vec::new();
        for (product, expected) in [
            (Product::CompositeReflectivity, 62.),
            (Product::EchoTops, (z(8.) + z(12.)) * 0.5 * 0.00328084),
            (Product::Vil, vil),
            (Product::Mesh, shi.sqrt() * 2.54 / 25.4),
        ] {
            let params = RenderParams {
                width: 1,
                height: 1,
                product,
                opacity: 0.5,
                smooth_bilinear: false,
                dealias: false,
                storm_motion: Default::default(),
            };
            let (scale, offset) = product.quantization();
            let index = ((expected as f32 - offset) / scale).round() as usize;
            let mut color =
                lut_for_product_with_palette(product, scale, offset, false)[index];
            color[3] = ((u32::from(color[3]) * 128 + 127) / 255) as u8;
            for (az, pixel) in [(0., color), (90., [0; 4])] {
                let (_, launches) = gpu.render_derived_mercator(
                    &driver,
                    &mut ring,
                    &frame,
                    &camera_at(az),
                    &params,
                    &mut out,
                )?;
                assert_eq!(launches, 1);
                assert_eq!(out, pixel, "{product:?} at {az} degrees");
            }
        }
        assert_eq!(ring.len(), frame.sweeps.len());
        gpu.destroy(&driver);
        ring.clear(&driver);
        driver.ctx_destroy(ctx)
    }
}
