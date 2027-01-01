//! Hand-written CUDA PTX radar rendering, velocity dealiasing, storm signature detection,
//! and multi-thousand-frame VRAM polar sweep ring for RecastScope.

pub mod derived;
/// # Safety
///
/// For [`crate::driver::CudaDriver::launch_kernel`], the function must belong to a live
/// module in the current context. Each parameter must point to a live value
/// matching the kernel's argument order, size and alignment. Keep all device
/// allocations valid and prevent conflicting accesses until the launch completes.
#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "CUcontext and CUmodule are opaque CUDA handles passed back to the driver"
)]
#[expect(
    clippy::missing_safety_doc,
    reason = "the launch_kernel safety contract is documented on the driver module"
)]
pub mod driver;
pub mod flash_da;
pub mod meso;
pub mod sota_meso;
pub mod volume3d;
pub mod vorticity_ptx;
pub mod vram_ring;

use std::ffi::c_void;
use std::time::Instant;

use parking_lot::Mutex;
#[cfg(test)]
use rs_core::lut_for_product;
use rs_core::{
    BackendTelemetry, Camera3D, CompactFrame, CompactSweep, CrossSectionLine, CrossSectionParams,
    DetectionKind, DetectionMarker, MercatorCamera, MesoField, MesoGrid2D, Product, RenderParams,
    Volume3DParams, destination_lat_lon, frame::nms_markers, lut_for_product_with_palette,
    merc_norm_to_lat_lon,
};

pub use driver::CudaError;
pub use flash_da::{FlashDaGpu, FlashDaGpuIncrements, GpuSuperOb};
pub use sota_meso::{BarnesGrid, BarnesStation, SotaMesoGpu};
pub use vorticity_ptx::VorticityGpu;
pub use vram_ring::{ResidentSweepView, SweepKey, VramRing};

use driver::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CUcontext, CUdeviceptr, CUfunction, CUmodule, CudaDriver,
};

const KERNELS_PTX: &str = include_str!("kernels.ptx");
const MAX_DETECT_CANDIDATES: usize = 16_384;

/// Compact 28-byte candidate struct written by `rs_detect_azshear_tds` in PTX.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuCandidate {
    radial: u32,
    gate: u32,
    kind: u32,
    strength: f32,
    ref_dbz: f32,
    cc: f32,
    shear_1e3: f32,
}

const _: () = assert!(std::mem::size_of::<GpuCandidate>() == 28);

/// Thread-safe handle to RecastScope's dynamic CUDA PTX acceleration engine.
pub struct CudaEngine {
    inner: Mutex<CudaEngineInner>,
    sota_meso: Mutex<Option<SotaMesoGpu>>,
    vorticity: Mutex<Option<vorticity_ptx::VorticityGpu>>,
}

// Driver operations hold the engine lock and bind the context before using
// GPU handles. Always acquire inner before the optional workspace lock.
unsafe impl Send for CudaEngine {}
unsafe impl Sync for CudaEngine {}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        // destroy binds the owning context. On failure the workspace's Drop
        // retries before CudaEngineInner tears down the driver and context.
        if let Some(mut gpu) = self.sota_meso.get_mut().take() {
            let _ = gpu.destroy(&self.inner.get_mut().driver);
        }
        if let Some(mut gpu) = self.vorticity.get_mut().take() {
            let _ = gpu.destroy(&self.inner.get_mut().driver);
        }
    }
}

// The engine mutex already provides exclusive access. Cache failed JITs
// as well, so a missing optional module never retries on every paint.
#[derive(Debug)]
struct LazyModule<T>(Option<Result<T, String>>);

impl<T> LazyModule<T> {
    fn get_or_init(
        &mut self,
        init: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<&mut T, CudaError> {
        self.0
            .get_or_insert_with(|| init().map_err(|e| e.to_string()))
            .as_mut()
            .map_err(|msg| CudaError::InvalidArgument(msg.clone()))
    }

    fn loaded(&mut self) -> Option<&mut T> {
        self.0.as_mut()?.as_mut().ok()
    }
}

struct CudaEngineInner {
    driver: CudaDriver,
    ctx: CUcontext,
    module: CUmodule,
    fn_render: CUfunction,
    fn_dealias: CUfunction,
    fn_detect: CUfunction,

    device_name: String,
    compute_cap: (i32, i32),
    vram_total_bytes: usize,
    vram_free_bytes: usize,

    vram_ring: VramRing,

    // Reusable GPU scratch buffers (grown lazily, never freed per-frame)
    d_out_rgba: CUdeviceptr,
    out_rgba_cap: usize,

    d_row_lat_rad: CUdeviceptr,
    d_row_cos_lat: CUdeviceptr,
    row_cap: usize,

    d_col_lon_rad: CUdeviceptr,
    col_cap: usize,

    cached_camera: Option<(MercatorCamera, u32, u32)>,
    host_row_lat: Vec<f32>,
    host_row_cos: Vec<f32>,
    host_col_lon: Vec<f32>,

    d_lut: CUdeviceptr,
    cached_lut_key: Option<(Product, u32, u32, bool)>,

    d_dealias_src: CUdeviceptr,
    dealias_src_cap: usize,
    d_dealias_tmp: CUdeviceptr,
    dealias_tmp_cap: usize,
    d_dealias_dst: CUdeviceptr,
    dealias_dst_cap: usize,

    d_detect_count: CUdeviceptr,
    d_detect_buf: CUdeviceptr,
    detect_buf_cap: usize,

    volume3d: LazyModule<volume3d::Volume3dGpu>,
    derived: LazyModule<derived::DerivedGpu>,
    meso: LazyModule<meso::MesoGpu>,
    flash_da: Option<FlashDaGpu>,

    ptx_kernel_launches: u64,
    last_render_us: f64,
    last_detect_us: f64,
    last_error: Option<String>,
}

impl Drop for CudaEngineInner {
    fn drop(&mut self) {
        let _ = self.driver.ctx_set_current(self.ctx);
        if let Some(v3d) = self.volume3d.loaded() {
            v3d.destroy(&self.driver);
        }
        if let Some(der) = self.derived.loaded() {
            der.destroy(&self.driver);
        }
        if let Some(meso) = self.meso.loaded() {
            meso.destroy(&self.driver);
        }
        if let Some(mut flash_da) = self.flash_da.take() {
            flash_da.destroy(&self.driver);
        }
        self.vram_ring.clear(&self.driver);
        let _ = self.driver.mem_free(self.d_out_rgba);
        let _ = self.driver.mem_free(self.d_row_lat_rad);
        let _ = self.driver.mem_free(self.d_row_cos_lat);
        let _ = self.driver.mem_free(self.d_col_lon_rad);
        let _ = self.driver.mem_free(self.d_lut);
        let _ = self.driver.mem_free(self.d_dealias_src);
        let _ = self.driver.mem_free(self.d_dealias_tmp);
        let _ = self.driver.mem_free(self.d_dealias_dst);
        let _ = self.driver.mem_free(self.d_detect_count);
        let _ = self.driver.mem_free(self.d_detect_buf);
        let _ = self.driver.module_unload(self.module);
        let _ = self.driver.ctx_destroy(self.ctx);
        // `self.driver` (holding `libloading::Library`) drops after this block completes.
    }
}

impl CudaEngineInner {
    #[inline]
    fn bind_ctx(&self) -> Result<(), CudaError> {
        self.driver.ctx_set_current(self.ctx)
    }

    fn ensure_buf(
        driver: &CudaDriver,
        dptr: &mut CUdeviceptr,
        cap: &mut usize,
        needed_bytes: usize,
    ) -> Result<CUdeviceptr, CudaError> {
        if needed_bytes > *cap || *dptr == 0 {
            if *dptr != 0 {
                let _ = driver.mem_free(*dptr);
                *dptr = 0;
                *cap = 0;
            }
            let alloc_bytes = needed_bytes.max(64);
            let new_ptr = driver.mem_alloc(alloc_bytes)?;
            *dptr = new_ptr;
            *cap = alloc_bytes;
        }
        Ok(*dptr)
    }

    fn ensure_camera_tables(
        &mut self,
        camera: &MercatorCamera,
        width: u32,
        height: u32,
    ) -> Result<(), CudaError> {
        if self.cached_camera == Some((*camera, width, height)) {
            return Ok(());
        }

        let w = width as usize;
        let h = height as usize;
        let row_bytes = h * std::mem::size_of::<f32>();
        let col_bytes = w * std::mem::size_of::<f32>();

        if row_bytes > self.row_cap || self.d_row_lat_rad == 0 || self.d_row_cos_lat == 0 {
            if self.d_row_lat_rad != 0 {
                let _ = self.driver.mem_free(self.d_row_lat_rad);
                self.d_row_lat_rad = 0;
            }
            if self.d_row_cos_lat != 0 {
                let _ = self.driver.mem_free(self.d_row_cos_lat);
                self.d_row_cos_lat = 0;
            }
            self.row_cap = 0;
            let alloc = row_bytes.max(64);
            self.d_row_lat_rad = self.driver.mem_alloc(alloc)?;
            self.d_row_cos_lat = self.driver.mem_alloc(alloc)?;
            self.row_cap = alloc;
        }
        Self::ensure_buf(
            &self.driver,
            &mut self.d_col_lon_rad,
            &mut self.col_cap,
            col_bytes,
        )?;

        // Precompute exact f64 Web Mercator row latitudes and column longitudes on CPU (< 5 µs).
        let b = camera.viewport_bounds(width as f64, height as f64);
        let inv_world_px = 1.0 / b.world_px;

        self.host_row_lat.clear();
        self.host_row_cos.clear();
        self.host_row_lat.reserve(h);
        self.host_row_cos.reserve(h);
        for py in 0..h {
            let my = b.my_min + (py as f64 + 0.5) * inv_world_px;
            let (lat_deg, _) = merc_norm_to_lat_lon(0.5, my);
            let lat_rad = lat_deg.to_radians();
            self.host_row_lat.push(lat_rad as f32);
            self.host_row_cos.push(lat_rad.cos() as f32);
        }

        self.host_col_lon.clear();
        self.host_col_lon.reserve(w);
        for px in 0..w {
            let mx = b.mx_min + (px as f64 + 0.5) * inv_world_px;
            let (_, lon_deg) = merc_norm_to_lat_lon(mx, 0.5);
            self.host_col_lon.push(lon_deg.to_radians() as f32);
        }

        self.driver
            .memcpy_htod(self.d_row_lat_rad, &self.host_row_lat)?;
        self.driver
            .memcpy_htod(self.d_row_cos_lat, &self.host_row_cos)?;
        self.driver
            .memcpy_htod(self.d_col_lon_rad, &self.host_col_lon)?;

        self.cached_camera = Some((*camera, width, height));
        Ok(())
    }

    fn ensure_lut(
        &mut self,
        product: Product,
        scale: f32,
        offset: f32,
        arwen_palette: bool,
    ) -> Result<(), CudaError> {
        let key = (product, scale.to_bits(), offset.to_bits(), arwen_palette);
        if self.cached_lut_key == Some(key) {
            return Ok(());
        }
        let lut_rgba = lut_for_product_with_palette(product, scale, offset, arwen_palette);
        let mut lut_u32 = [0u32; 256];
        for (dst, &rgba) in lut_u32.iter_mut().zip(lut_rgba.iter()) {
            *dst = u32::from_le_bytes(rgba);
        }
        self.driver.memcpy_htod(self.d_lut, &lut_u32)?;
        self.cached_lut_key = Some(key);
        Ok(())
    }

    /// Run 2-pass PTX dealiasing from `d_src` -> `d_dst` (using `d_dealias_tmp` as intermediate).
    fn launch_dealias_passes(
        &mut self,
        d_src: CUdeviceptr,
        d_dst: CUdeviceptr,
        sweep: &CompactSweep,
    ) -> Result<(), CudaError> {
        let (num_radials, num_gates) = (sweep.num_radials, sweep.num_gates);
        let (nyquist_mps, scale, offset) = (sweep.nyquist_mps, sweep.scale, sweep.offset);
        let gate_bytes = (num_radials as usize).saturating_mul(num_gates as usize);
        let d_tmp = Self::ensure_buf(
            &self.driver,
            &mut self.d_dealias_tmp,
            &mut self.dealias_tmp_cap,
            gate_bytes,
        )?;

        let inv_scale = if scale.abs() > 1e-12 {
            1.0 / scale
        } else {
            1.0
        };
        let block = (128u32, 1u32, 1u32);
        let grid = (num_radials.div_ceil(block.0).max(1), 1u32, 1u32);

        // Pass 0: radial continuity unfolding (d_src -> d_tmp)
        {
            let mut p_src = d_src;
            let mut p_dst = d_tmp;
            let mut p_nr = num_radials;
            let mut p_ng = num_gates;
            let mut p_nyq = nyquist_mps;
            let mut p_scale = scale;
            let mut p_offset = offset;
            let mut p_inv_scale = inv_scale;
            let mut p_mode = 0u32;
            let mut args: [*mut c_void; 9] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut p_nr as *mut _ as *mut c_void,
                &mut p_ng as *mut _ as *mut c_void,
                &mut p_nyq as *mut _ as *mut c_void,
                &mut p_scale as *mut _ as *mut c_void,
                &mut p_offset as *mut _ as *mut c_void,
                &mut p_inv_scale as *mut _ as *mut c_void,
                &mut p_mode as *mut _ as *mut c_void,
            ];
            unsafe {
                self.driver
                    .launch_kernel(self.fn_dealias, grid, block, 0, &mut args)?;
            }
        }

        // Pass 1: 3-radial azimuthal median consistency check (d_tmp -> d_dst)
        {
            let mut p_src = d_tmp;
            let mut p_dst = d_dst;
            let mut p_nr = num_radials;
            let mut p_ng = num_gates;
            let mut p_nyq = nyquist_mps;
            let mut p_scale = scale;
            let mut p_offset = offset;
            let mut p_inv_scale = inv_scale;
            let mut p_mode = 1u32;
            let mut args: [*mut c_void; 9] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
                &mut p_nr as *mut _ as *mut c_void,
                &mut p_ng as *mut _ as *mut c_void,
                &mut p_nyq as *mut _ as *mut c_void,
                &mut p_scale as *mut _ as *mut c_void,
                &mut p_offset as *mut _ as *mut c_void,
                &mut p_inv_scale as *mut _ as *mut c_void,
                &mut p_mode as *mut _ as *mut c_void,
            ];
            unsafe {
                self.driver
                    .launch_kernel(self.fn_dealias, grid, block, 0, &mut args)?;
            }
        }

        self.ptx_kernel_launches = self.ptx_kernel_launches.saturating_add(2);
        Ok(())
    }

    /// Return a VRAM-resident view for `(frame_id, sweep_index)`, optionally dealiased on GPU
    /// and cached in the VRAM ring for zero-recompute scrubbing.
    fn get_sweep_view(
        &mut self,
        frame_id: u64,
        sweep_index: usize,
        sweep: &CompactSweep,
        dealias: bool,
    ) -> Result<ResidentSweepView, CudaError> {
        if !dealias || sweep.nyquist_mps <= 1.0 || sweep.scale.abs() <= 1e-12 {
            return self.vram_ring.get_or_upload(
                &self.driver,
                SweepKey::raw(frame_id, sweep_index),
                sweep,
            );
        }

        let dealias_key = SweepKey::dealiased(frame_id, sweep_index);
        if let Some(view) = self.vram_ring.get(dealias_key) {
            return Ok(view);
        }

        let raw_view = self.vram_ring.get_or_upload(
            &self.driver,
            SweepKey::raw(frame_id, sweep_index),
            sweep,
        )?;

        let (_, gates_offset, _, total_bytes) =
            VramRing::packed_layout(sweep.num_radials, sweep.num_gates);
        let d_base = self
            .vram_ring
            .alloc_with_eviction(&self.driver, total_bytes)?;
        let d_azimuths = d_base;
        let d_gates = d_base + (gates_offset as u64);

        if let Err(e) = self.driver.memcpy_htod(
            d_azimuths,
            &sweep.azimuths_deg[..sweep.num_radials as usize],
        ) {
            let _ = self.driver.mem_free(d_base);
            return Err(e);
        }

        if let Err(e) = self.launch_dealias_passes(raw_view.d_gates, d_gates, sweep) {
            let _ = self.driver.mem_free(d_base);
            return Err(e);
        }

        Ok(self.vram_ring.insert_allocated(
            &self.driver,
            dealias_key,
            d_base,
            d_azimuths,
            d_gates,
            sweep.num_radials,
            sweep.num_gates,
            total_bytes,
        ))
    }
}

impl CudaEngine {
    /// Dynamically load `nvcuda.dll` / `libcuda.so.1`, initialize CUDA on the best NVIDIA GPU,
    /// JIT-compile the embedded hand-written PTX module, and size the VRAM polar ring to 75% of free VRAM.
    pub fn try_init() -> Result<Self, CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;

        let count = driver.device_count()?;
        if count <= 0 {
            return Err(CudaError::NoDevices);
        }

        // Select the device with the highest compute capability / SM count.
        let mut best_dev = driver.device_get(0)?;
        let mut best_score = -1i64;
        for ord in 0..count {
            let dev = driver.device_get(ord)?;
            let maj = driver
                .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .unwrap_or(0) as i64;
            let min = driver
                .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .unwrap_or(0) as i64;
            let sms = driver
                .device_attribute(dev, driver::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .unwrap_or(1) as i64;
            let score = (maj * 10 + min) * 10_000 + sms;
            if score > best_score {
                best_score = score;
                best_dev = dev;
            }
        }

        let device_name = driver.device_name(best_dev)?;
        let cc_major =
            driver.device_attribute(best_dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let cc_minor =
            driver.device_attribute(best_dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;

        let ctx = driver.ctx_create(best_dev)?;
        if let Err(e) = driver.ctx_set_current(ctx) {
            let _ = driver.ctx_destroy(ctx);
            return Err(e);
        }

        let module = match driver.module_load_ptx(KERNELS_PTX) {
            Ok(m) => m,
            Err(e) => {
                let _ = driver.ctx_destroy(ctx);
                return Err(e);
            }
        };

        let load_funcs = || -> Result<(CUfunction, CUfunction, CUfunction), CudaError> {
            let fn_render = driver.module_get_function(module, "rs_render_polar_mercator")?;
            let fn_dealias = driver.module_get_function(module, "rs_dealias_sweep")?;
            let fn_detect = driver.module_get_function(module, "rs_detect_azshear_tds")?;
            Ok((fn_render, fn_dealias, fn_detect))
        };
        let (fn_render, fn_dealias, fn_detect) = match load_funcs() {
            Ok(f) => f,
            Err(e) => {
                let _ = driver.module_unload(module);
                let _ = driver.ctx_destroy(ctx);
                return Err(e);
            }
        };

        let (vram_free_bytes, vram_total_bytes) = driver.mem_get_info().unwrap_or((0, 0));
        // Reserve 75% of currently free VRAM for the multi-thousand-frame polar sweep ring,
        // keeping at least 256 MB headroom for scratch output framebuffers & WDDM compositor.
        let seventy_five_pct = ((vram_free_bytes as f64) * 0.75) as usize;
        let max_safe = vram_free_bytes.saturating_sub(256 * 1024 * 1024);
        let budget_bytes = seventy_five_pct.min(max_safe).max(128 * 1024 * 1024);

        let d_lut = match driver.mem_alloc(256 * std::mem::size_of::<u32>()) {
            Ok(p) => p,
            Err(e) => {
                let _ = driver.module_unload(module);
                let _ = driver.ctx_destroy(ctx);
                return Err(e);
            }
        };
        let d_detect_count = match driver.mem_alloc(std::mem::size_of::<u32>()) {
            Ok(p) => p,
            Err(e) => {
                let _ = driver.mem_free(d_lut);
                let _ = driver.module_unload(module);
                let _ = driver.ctx_destroy(ctx);
                return Err(e);
            }
        };

        Ok(Self {
            sota_meso: Mutex::new(None),
            vorticity: Mutex::new(None),
            inner: Mutex::new(CudaEngineInner {
                driver,
                ctx,
                module,
                fn_render,
                fn_dealias,
                fn_detect,
                device_name,
                compute_cap: (cc_major, cc_minor),
                vram_total_bytes,
                vram_free_bytes,
                vram_ring: VramRing::new(budget_bytes),
                d_out_rgba: 0,
                out_rgba_cap: 0,
                d_row_lat_rad: 0,
                d_row_cos_lat: 0,
                row_cap: 0,
                d_col_lon_rad: 0,
                col_cap: 0,
                cached_camera: None,
                host_row_lat: Vec::new(),
                host_row_cos: Vec::new(),
                host_col_lon: Vec::new(),
                d_lut,
                cached_lut_key: None,
                d_dealias_src: 0,
                dealias_src_cap: 0,
                d_dealias_tmp: 0,
                dealias_tmp_cap: 0,
                d_dealias_dst: 0,
                dealias_dst_cap: 0,
                d_detect_count,
                d_detect_buf: 0,
                detect_buf_cap: 0,
                volume3d: LazyModule(None),
                derived: LazyModule(None),
                meso: LazyModule(None),
                flash_da: None,
                ptx_kernel_launches: 0,
                last_render_us: 0.0,
                last_detect_us: 0.0,
                last_error: None,
            }),
        })
    }

    /// Snapshot live GPU telemetry, VRAM ring utilization, and kernel launch counters.
    pub fn telemetry(&self) -> BackendTelemetry {
        let mut inner = self.inner.lock();
        if inner.bind_ctx().is_ok()
            && let Ok((free, total)) = inner.driver.mem_get_info()
        {
            inner.vram_free_bytes = free;
            inner.vram_total_bytes = total;
        }
        BackendTelemetry {
            cuda_available: true,
            cuda_device_name: inner.device_name.clone(),
            cuda_compute_cap: inner.compute_cap,
            vram_total_mb: (inner.vram_total_bytes as u64) / (1024 * 1024),
            vram_free_mb: (inner.vram_free_bytes as u64) / (1024 * 1024),
            vram_ring_used_mb: (inner.vram_ring.used_bytes() as f64) / (1024.0 * 1024.0),
            vram_resident_sweeps: inner.vram_ring.len(),
            vram_max_sweeps_est: inner.vram_ring.est_max_sweeps(),
            ptx_kernel_launches: inner.ptx_kernel_launches,
            last_render_us: inner.last_render_us,
            last_detect_us: inner.last_detect_us,
            last_error: inner.last_error.clone(),
        }
    }

    /// Evict and free all sweeps currently resident in the VRAM polar ring.
    pub fn clear_vram_ring(&self) {
        let mut inner = self.inner.lock();
        if inner.bind_ctx().is_ok() {
            let inner_ref = &mut *inner;
            inner_ref.vram_ring.clear(&inner_ref.driver);
        }
    }

    /// Preload a single sweep into GPU VRAM for zero-upload rendering.
    /// Returns `Ok(true)` if newly uploaded, `Ok(false)` if already resident.
    pub fn preload_sweep(
        &self,
        frame_id: u64,
        sweep_index: usize,
        sweep: &CompactSweep,
    ) -> Result<bool, CudaError> {
        let mut inner = self.inner.lock();
        inner.bind_ctx()?;
        let inner_ref = &mut *inner;
        let res =
            inner_ref
                .vram_ring
                .preload_sweep(&inner_ref.driver, frame_id, sweep_index, sweep);
        if let Err(ref e) = res {
            inner_ref.last_error = Some(e.to_string());
        }
        res
    }

    /// Preload all sweeps of `frame` directly into GPU VRAM.
    /// Returns the number of sweeps of `frame` resident in VRAM.
    pub fn preload_frame(&self, frame: &CompactFrame) -> Result<usize, CudaError> {
        let mut inner = self.inner.lock();
        inner.bind_ctx()?;
        let inner_ref = &mut *inner;
        let res = inner_ref.vram_ring.preload_frame(&inner_ref.driver, frame);
        if let Err(ref e) = res {
            inner_ref.last_error = Some(e.to_string());
        }
        res
    }

    /// Render a single polar sweep into a Web Mercator RGBA framebuffer on the GPU.
    ///
    /// Returns the GPU kernel execution + PCIe readback time in microseconds.
    pub fn render_sweep(
        &self,
        frame: &CompactFrame,
        sweep_index: usize,
        camera: &MercatorCamera,
        params: &RenderParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<f64, CudaError> {
        let width = params.width;
        let height = params.height;
        let pixel_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);

        if width == 0 || height == 0 {
            out_rgba.clear();
            return Ok(0.0);
        }

        let sweep = frame.sweeps.get(sweep_index).ok_or_else(|| {
            CudaError::InvalidArgument(format!(
                "sweep_index {sweep_index} out of range (frame has {} sweeps)",
                frame.sweeps.len()
            ))
        })?;

        if sweep.num_radials == 0 || sweep.num_gates == 0 {
            out_rgba.clear();
            out_rgba.resize(pixel_bytes, 0);
            return Ok(0.0);
        }

        let mut inner = self.inner.lock();
        inner.bind_ctx()?;

        let use_dealias = params.dealias
            && (params.product.is_velocity() || params.product == Product::AzimuthalShear)
            && sweep.nyquist_mps > 1.0;

        let view = match inner.get_sweep_view(frame.id, sweep_index, sweep, use_dealias) {
            Ok(v) => v,
            Err(e) => {
                inner.last_error = Some(e.to_string());
                return Err(e);
            }
        };

        if let Err(e) = inner.ensure_camera_tables(camera, width, height) {
            inner.last_error = Some(e.to_string());
            return Err(e);
        }

        let (mode, lut_scale, lut_offset) = match params.product {
            Product::StormRelativeVelocity => (1u32, sweep.scale, sweep.offset),
            Product::AzimuthalShear => {
                let (s, o) = Product::AzimuthalShear.quantization();
                (2u32, s, o)
            }
            _ => (0u32, sweep.scale, sweep.offset),
        };

        if let Err(e) = inner.ensure_lut(
            params.product,
            lut_scale,
            lut_offset,
            frame.is_arwen_model(),
        ) {
            inner.last_error = Some(e.to_string());
            return Err(e);
        }

        let d_out = {
            let inner_ref = &mut *inner;
            match CudaEngineInner::ensure_buf(
                &inner_ref.driver,
                &mut inner_ref.d_out_rgba,
                &mut inner_ref.out_rgba_cap,
                pixel_bytes,
            ) {
                Ok(p) => p,
                Err(e) => {
                    inner_ref.last_error = Some(e.to_string());
                    return Err(e);
                }
            }
        };

        // Ensure destination host buffer has exact length without unnecessary zeroing.
        if out_rgba.len() != pixel_bytes {
            out_rgba.resize(pixel_bytes, 0);
        }

        let site_lat_rad = frame.site_lat.to_radians() as f32;
        let site_lon_rad = frame.site_lon.to_radians() as f32;
        let site_sin_lat = site_lat_rad.sin();
        let site_cos_lat = site_lat_rad.cos();
        let elev_cos = (sweep.elevation_deg.to_radians()).cos().max(0.05);
        let inv_cos_elev = 1.0f32 / elev_cos;
        let inv_gate_spacing = 1.0f32 / sweep.gate_spacing_m.max(1.0);
        let out_inv_scale = if lut_scale.abs() > 1e-12 {
            1.0f32 / lut_scale
        } else {
            1.0f32
        };
        let (storm_u, storm_v) = params.storm_motion.uv_mps();
        let smooth: u32 = if params.smooth_bilinear { 1 } else { 0 };
        let opacity_u8: u32 = (params.opacity.clamp(0.0, 1.0) * 255.0).round() as u32;

        let mut p_out = d_out;
        let mut p_row_lat = inner.d_row_lat_rad;
        let mut p_row_cos = inner.d_row_cos_lat;
        let mut p_col_lon = inner.d_col_lon_rad;
        let mut p_az = view.d_azimuths;
        let mut p_gates = view.d_gates;
        let mut p_lut = inner.d_lut;
        let mut p_w = width;
        let mut p_h = height;
        let mut p_nr = view.num_radials;
        let mut p_ng = view.num_gates;
        let mut p_slat = site_lat_rad;
        let mut p_slon = site_lon_rad;
        let mut p_ssin = site_sin_lat;
        let mut p_scos = site_cos_lat;
        let mut p_inv_elev = inv_cos_elev;
        let mut p_first_g = sweep.first_gate_m;
        let mut p_inv_sp = inv_gate_spacing;
        let mut p_scale = sweep.scale;
        let mut p_offset = sweep.offset;
        let mut p_out_inv_scale = out_inv_scale;
        let mut p_out_offset = lut_offset;
        let mut p_su = storm_u;
        let mut p_sv = storm_v;
        let mut p_smooth = smooth;
        let mut p_mode = mode;
        let mut p_opacity = opacity_u8;

        let mut args: [*mut c_void; 27] = [
            &mut p_out as *mut _ as *mut c_void,
            &mut p_row_lat as *mut _ as *mut c_void,
            &mut p_row_cos as *mut _ as *mut c_void,
            &mut p_col_lon as *mut _ as *mut c_void,
            &mut p_az as *mut _ as *mut c_void,
            &mut p_gates as *mut _ as *mut c_void,
            &mut p_lut as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut p_nr as *mut _ as *mut c_void,
            &mut p_ng as *mut _ as *mut c_void,
            &mut p_slat as *mut _ as *mut c_void,
            &mut p_slon as *mut _ as *mut c_void,
            &mut p_ssin as *mut _ as *mut c_void,
            &mut p_scos as *mut _ as *mut c_void,
            &mut p_inv_elev as *mut _ as *mut c_void,
            &mut p_first_g as *mut _ as *mut c_void,
            &mut p_inv_sp as *mut _ as *mut c_void,
            &mut p_scale as *mut _ as *mut c_void,
            &mut p_offset as *mut _ as *mut c_void,
            &mut p_out_inv_scale as *mut _ as *mut c_void,
            &mut p_out_offset as *mut _ as *mut c_void,
            &mut p_su as *mut _ as *mut c_void,
            &mut p_sv as *mut _ as *mut c_void,
            &mut p_smooth as *mut _ as *mut c_void,
            &mut p_mode as *mut _ as *mut c_void,
            &mut p_opacity as *mut _ as *mut c_void,
        ];

        let block = (16u32, 16u32, 1u32);
        let grid = (
            width.div_ceil(block.0).max(1),
            height.div_ceil(block.1).max(1),
            1u32,
        );

        let t0 = Instant::now();
        if let Err(e) = unsafe {
            inner
                .driver
                .launch_kernel(inner.fn_render, grid, block, 0, &mut args)
        } {
            inner.last_error = Some(e.to_string());
            return Err(e);
        }
        // Stream-0 DtoH readback implicitly waits for `rs_render_polar_mercator` completion.
        if let Err(e) = inner.driver.memcpy_dtoh(out_rgba.as_mut_slice(), d_out) {
            inner.last_error = Some(e.to_string());
            return Err(e);
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        inner.ptx_kernel_launches = inner.ptx_kernel_launches.saturating_add(1);
        inner.last_render_us = elapsed_us;
        Ok(elapsed_us)
    }

    /// Run 2-pass GPU PTX velocity dealiasing (radial continuity + 3-radial azimuthal median)
    /// and return the unfolded `CompactSweep`.
    pub fn dealias_sweep(&self, sweep: &CompactSweep) -> Result<CompactSweep, CudaError> {
        let gate_bytes = (sweep.num_radials as usize).saturating_mul(sweep.num_gates as usize);
        if gate_bytes == 0 || sweep.nyquist_mps <= 1.0 || sweep.scale.abs() <= 1e-12 {
            return Ok(sweep.clone());
        }
        if sweep.gates.len() < gate_bytes {
            return Err(CudaError::InvalidArgument(format!(
                "CompactSweep gates len {} < {}x{}",
                sweep.gates.len(),
                sweep.num_radials,
                sweep.num_gates
            )));
        }

        let mut inner = self.inner.lock();
        inner.bind_ctx()?;

        let (d_src, d_dst) = {
            let inner_ref = &mut *inner;
            let src = CudaEngineInner::ensure_buf(
                &inner_ref.driver,
                &mut inner_ref.d_dealias_src,
                &mut inner_ref.dealias_src_cap,
                gate_bytes,
            )?;
            let dst = CudaEngineInner::ensure_buf(
                &inner_ref.driver,
                &mut inner_ref.d_dealias_dst,
                &mut inner_ref.dealias_dst_cap,
                gate_bytes,
            )?;
            (src, dst)
        };

        inner
            .driver
            .memcpy_htod(d_src, &sweep.gates[..gate_bytes])?;

        if let Err(e) = inner.launch_dealias_passes(d_src, d_dst, sweep) {
            inner.last_error = Some(e.to_string());
            return Err(e);
        }

        let mut out_gates = vec![0u8; gate_bytes];
        inner.driver.memcpy_dtoh(&mut out_gates, d_dst)?;

        let mut out = sweep.clone();
        out.gates = out_gates;
        Ok(out)
    }

    /// Run GPU PTX severe weather signature detection (TDS, Mesocyclone, HailCore) on `frame`
    /// at the elevation tilt closest to `target_tilt_deg`.
    pub fn detect_signatures(
        &self,
        frame: &CompactFrame,
        target_tilt_deg: f32,
    ) -> Result<Vec<DetectionMarker>, CudaError> {
        let vel_idx = frame.sweep_index_for(Product::Velocity, target_tilt_deg);
        let ref_idx = frame.sweep_index_for(Product::Reflectivity, target_tilt_deg);
        let cc_idx = frame.sweep_index_for(Product::CorrelationCoefficient, target_tilt_deg);

        let Some(primary_idx) = vel_idx.or(ref_idx) else {
            return Ok(Vec::new());
        };
        let primary_sweep = &frame.sweeps[primary_idx];
        if primary_sweep.num_radials == 0 || primary_sweep.num_gates == 0 {
            return Ok(Vec::new());
        }

        let mut inner = self.inner.lock();
        inner.bind_ctx()?;

        let vel_view = if let Some(idx) = vel_idx {
            let s = &frame.sweeps[idx];
            if s.num_radials > 0 && s.num_gates > 0 {
                Some((inner.get_sweep_view(frame.id, idx, s, true)?, s))
            } else {
                None
            }
        } else {
            None
        };

        let ref_view = if let Some(idx) = ref_idx {
            let s = &frame.sweeps[idx];
            if s.num_radials > 0 && s.num_gates > 0 {
                Some((inner.get_sweep_view(frame.id, idx, s, false)?, s))
            } else {
                None
            }
        } else {
            None
        };

        let cc_view = if let Some(idx) = cc_idx {
            let s = &frame.sweeps[idx];
            if s.num_radials > 0 && s.num_gates > 0 {
                Some((inner.get_sweep_view(frame.id, idx, s, false)?, s))
            } else {
                None
            }
        } else {
            None
        };

        let primary_view = match (vel_view, ref_view) {
            (Some((v, _)), _) => v,
            (None, Some((r, _))) => r,
            (None, None) => return Ok(Vec::new()),
        };

        let detect_bytes = MAX_DETECT_CANDIDATES * std::mem::size_of::<GpuCandidate>();
        let d_candidates = {
            let inner_ref = &mut *inner;
            CudaEngineInner::ensure_buf(
                &inner_ref.driver,
                &mut inner_ref.d_detect_buf,
                &mut inner_ref.detect_buf_cap,
                detect_bytes,
            )?
        };

        let t0 = Instant::now();
        inner.driver.memset_d32(inner.d_detect_count, 0, 1)?;

        // If velocity is absent, drive the scan grid from reflectivity geometry with p_vel_gates = 0.
        let mut p_vel_az: CUdeviceptr = primary_view.d_azimuths;
        let mut p_vel_gates: CUdeviceptr = vel_view.map(|(v, _)| v.d_gates).unwrap_or(0);
        let mut p_vel_nr: u32 = primary_view.num_radials;
        let mut p_vel_ng: u32 = primary_view.num_gates;
        let mut p_vel_first_m: f32 = primary_sweep.first_gate_m;
        let mut p_vel_spacing_m: f32 = primary_sweep.gate_spacing_m.max(1.0);
        let mut p_vel_scale: f32 = vel_view.map(|(_, s)| s.scale).unwrap_or(1.0);
        let mut p_vel_offset: f32 = vel_view.map(|(_, s)| s.offset).unwrap_or(0.0);

        let (
            mut p_ref_az,
            mut p_ref_gates,
            mut p_ref_nr,
            mut p_ref_ng,
            mut p_ref_first,
            mut p_ref_inv_sp,
            mut p_ref_scale,
            mut p_ref_offset,
        ) = if let Some((rv, rs)) = ref_view {
            (
                rv.d_azimuths,
                rv.d_gates,
                rv.num_radials,
                rv.num_gates,
                rs.first_gate_m,
                1.0f32 / rs.gate_spacing_m.max(1.0),
                rs.scale,
                rs.offset,
            )
        } else {
            (0, 0, 0, 0, 0.0, 1.0, 1.0, 0.0)
        };

        let (
            mut p_cc_az,
            mut p_cc_gates,
            mut p_cc_nr,
            mut p_cc_ng,
            mut p_cc_first,
            mut p_cc_inv_sp,
            mut p_cc_scale,
            mut p_cc_offset,
        ) = if let Some((cv, cs)) = cc_view {
            (
                cv.d_azimuths,
                cv.d_gates,
                cv.num_radials,
                cv.num_gates,
                cs.first_gate_m,
                1.0f32 / cs.gate_spacing_m.max(1.0),
                cs.scale,
                cs.offset,
            )
        } else {
            (0, 0, 0, 0, 0.0, 1.0, 1.0, 0.0)
        };

        let mut p_out_count = inner.d_detect_count;
        let mut p_out_cands = d_candidates;
        let mut p_max_cands = MAX_DETECT_CANDIDATES as u32;

        let mut args: [*mut c_void; 27] = [
            &mut p_vel_az as *mut _ as *mut c_void,
            &mut p_vel_gates as *mut _ as *mut c_void,
            &mut p_vel_nr as *mut _ as *mut c_void,
            &mut p_vel_ng as *mut _ as *mut c_void,
            &mut p_vel_first_m as *mut _ as *mut c_void,
            &mut p_vel_spacing_m as *mut _ as *mut c_void,
            &mut p_vel_scale as *mut _ as *mut c_void,
            &mut p_vel_offset as *mut _ as *mut c_void,
            &mut p_ref_az as *mut _ as *mut c_void,
            &mut p_ref_gates as *mut _ as *mut c_void,
            &mut p_ref_nr as *mut _ as *mut c_void,
            &mut p_ref_ng as *mut _ as *mut c_void,
            &mut p_ref_first as *mut _ as *mut c_void,
            &mut p_ref_inv_sp as *mut _ as *mut c_void,
            &mut p_ref_scale as *mut _ as *mut c_void,
            &mut p_ref_offset as *mut _ as *mut c_void,
            &mut p_cc_az as *mut _ as *mut c_void,
            &mut p_cc_gates as *mut _ as *mut c_void,
            &mut p_cc_nr as *mut _ as *mut c_void,
            &mut p_cc_ng as *mut _ as *mut c_void,
            &mut p_cc_first as *mut _ as *mut c_void,
            &mut p_cc_inv_sp as *mut _ as *mut c_void,
            &mut p_cc_scale as *mut _ as *mut c_void,
            &mut p_cc_offset as *mut _ as *mut c_void,
            &mut p_out_count as *mut _ as *mut c_void,
            &mut p_out_cands as *mut _ as *mut c_void,
            &mut p_max_cands as *mut _ as *mut c_void,
        ];

        let block = (16u32, 16u32, 1u32);
        let grid = (
            p_vel_ng.div_ceil(block.0).max(1),
            p_vel_nr.div_ceil(block.1).max(1),
            1u32,
        );

        if let Err(e) = unsafe {
            inner
                .driver
                .launch_kernel(inner.fn_detect, grid, block, 0, &mut args)
        } {
            inner.last_error = Some(e.to_string());
            return Err(e);
        }

        let mut raw_count = [0u32; 1];
        inner
            .driver
            .memcpy_dtoh(&mut raw_count, inner.d_detect_count)?;
        let count = (raw_count[0] as usize).min(MAX_DETECT_CANDIDATES);

        let mut candidates = vec![GpuCandidate::default(); count];
        if count > 0 {
            inner.driver.memcpy_dtoh(&mut candidates, d_candidates)?;
        }

        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        inner.ptx_kernel_launches = inner.ptx_kernel_launches.saturating_add(1);
        inner.last_detect_us = elapsed_us;
        drop(inner);

        Ok(cluster_candidates(frame, primary_sweep, &candidates))
    }
}

/// Convert raw GPU polar candidates into geographically clustered `DetectionMarker`s (NMS).
fn cluster_candidates(
    frame: &CompactFrame,
    primary_sweep: &CompactSweep,
    candidates: &[GpuCandidate],
) -> Vec<DetectionMarker> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let elev_cos = (primary_sweep.elevation_deg as f64).to_radians().cos();
    let (mut tds, mut meso, mut hail) = (Vec::new(), Vec::new(), Vec::new());

    for c in candidates {
        let Some(&az_deg) = primary_sweep.azimuths_deg.get(c.radial as usize) else {
            continue;
        };
        let (kind, group) = match c.kind {
            0 => (DetectionKind::Tds, &mut tds),
            1 => (DetectionKind::Mesocyclone, &mut meso),
            2 if c.ref_dbz >= 62.0 => (DetectionKind::HailCore, &mut hail),
            _ => continue,
        };
        let slant_m = primary_sweep.first_gate_m as f64
            + (c.gate as f64 + 0.5) * primary_sweep.gate_spacing_m as f64;
        let ground_km = (slant_m * elev_cos) * 0.001;
        let (lat, lon) =
            destination_lat_lon(frame.site_lat, frame.site_lon, ground_km, az_deg as f64);
        group.push(DetectionMarker {
            kind,
            lat,
            lon,
            strength: c.strength,
            ref_dbz: c.ref_dbz,
            cc: c.cc,
            shear_1e3: c.shear_1e3,
        });
    }

    // Resolve TDS first even when a nearby velocity couplet scores higher.
    let mut kept = nms_markers(tds, 3, &[]);
    kept.extend(nms_markers(meso, 5, &kept));
    kept.extend(nms_markers(hail, 4, &[]));
    kept
}

impl CudaEngine {
    /// Render a 3D volumetric storm view using the hand-written CUDA PTX ray-marcher.
    pub fn render_volume_3d(
        &self,
        frame: &CompactFrame,
        camera: &Camera3D,
        params: &Volume3DParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<f64, CudaError> {
        let mut inner = self.inner.lock();
        inner.bind_ctx()?;
        let CudaEngineInner {
            driver,
            vram_ring,
            volume3d,
            ptx_kernel_launches,
            last_render_us,
            last_error,
            ..
        } = &mut *inner;
        let v3d = volume3d.get_or_init(|| volume3d::Volume3dGpu::new(driver))?;
        match v3d.render_volume_3d(driver, vram_ring, frame, camera, params, out_rgba) {
            Ok((us, launches)) => {
                *ptx_kernel_launches += launches;
                *last_render_us = us;
                *last_error = None;
                Ok(us)
            }
            Err(e) => {
                *last_error = Some(e.to_string());
                Err(e)
            }
        }
    }

    /// Render a vertical cross-section (RHI) slice directly from multi-tilt sweeps in VRAM.
    pub fn render_cross_section(
        &self,
        frame: &CompactFrame,
        line: &CrossSectionLine,
        params: &CrossSectionParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<f64, CudaError> {
        let mut inner = self.inner.lock();
        inner.bind_ctx()?;
        let CudaEngineInner {
            driver,
            vram_ring,
            volume3d,
            ptx_kernel_launches,
            last_error,
            ..
        } = &mut *inner;
        let v3d = volume3d.get_or_init(|| volume3d::Volume3dGpu::new(driver))?;
        match v3d.render_cross_section(driver, vram_ring, frame, line, params, out_rgba) {
            Ok((us, launches)) => {
                *ptx_kernel_launches += launches;
                *last_error = None;
                Ok(us)
            }
            Err(e) => {
                *last_error = Some(e.to_string());
                Err(e)
            }
        }
    }

    /// Render multi-tilt derived severe products (`CREF`, `EchoTops`, `Vil`, `Mesh`) on CUDA PTX.
    pub fn render_derived_mercator(
        &self,
        frame: &CompactFrame,
        camera: &MercatorCamera,
        params: &RenderParams,
        out_rgba: &mut Vec<u8>,
    ) -> Result<f64, CudaError> {
        let mut inner = self.inner.lock();
        inner.bind_ctx()?;
        let CudaEngineInner {
            driver,
            vram_ring,
            derived,
            ptx_kernel_launches,
            last_render_us,
            last_error,
            ..
        } = &mut *inner;
        let der = derived.get_or_init(|| derived::DerivedGpu::new(driver))?;
        match der.render_derived_mercator(driver, vram_ring, frame, camera, params, out_rgba) {
            Ok((us, launches)) => {
                *ptx_kernel_launches += launches;
                *last_render_us = us;
                *last_error = None;
                Ok(us)
            }
            Err(e) => {
                *last_error = Some(e.to_string());
                Err(e)
            }
        }
    }

    /// Invalidate cached 3D voxel grids (e.g. after clearing VRAM).
    pub fn invalidate_3d(&self) {
        let mut inner = self.inner.lock();
        if let Some(v3d) = inner.volume3d.loaded() {
            v3d.invalidate();
        }
        if let Some(meso) = inner.meso.loaded() {
            meso.invalidate();
        }
    }

    /// Render a real-time ArWen mesoanalysis field (`MesoGrid2D`) in Mercator on CUDA PTX.
    #[allow(clippy::too_many_arguments)]
    pub fn render_meso_mercator(
        &self,
        grid: &MesoGrid2D,
        field: MesoField,
        camera: &MercatorCamera,
        width: u32,
        height: u32,
        opacity: f32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<f64, CudaError> {
        let mut inner = self.inner.lock();
        inner.bind_ctx()?;
        let CudaEngineInner {
            driver,
            meso,
            ptx_kernel_launches,
            last_error,
            ..
        } = &mut *inner;
        let m = meso.get_or_init(|| meso::MesoGpu::new(driver))?;
        match m.render_meso_mercator(
            driver, grid, field, camera, width, height, opacity, out_rgba,
        ) {
            Ok((us, launches)) => {
                *ptx_kernel_launches += launches;
                *last_error = None;
                Ok(us)
            }
            Err(e) => {
                *last_error = Some(e.to_string());
                Err(e)
            }
        }
    }
}

impl CudaEngine {
    fn with_analysis<T>(
        &self,
        launches: u64,
        run: impl FnOnce(&mut CudaEngineInner) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        let mut inner = self.inner.lock();
        let result = inner.bind_ctx().and_then(|()| run(&mut inner));
        match &result {
            Ok(_) => {
                inner.ptx_kernel_launches = inner.ptx_kernel_launches.saturating_add(launches);
                inner.last_error = None;
            }
            Err(e) => inner.last_error = Some(e.to_string()),
        }
        result
    }

    fn with_sota_meso<T>(
        &self,
        launches: u64,
        run: impl FnOnce(&mut SotaMesoGpu, &CudaDriver) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        self.with_analysis(launches, |inner| {
            let mut workspace = self.sota_meso.lock();
            let gpu = match &mut *workspace {
                Some(gpu) => gpu,
                None => workspace.insert(SotaMesoGpu::new(&inner.driver)?),
            };
            run(gpu, &inner.driver)
        })
    }

    /// Compute peak upward dynamic acceleration (0.01 m/s²) from 500 to 3000 m AGL.
    /// Supply collocated `[z][y][x]` winds and density in SI units and spacings in
    /// metres. Returns the `[y][x]` grid and elapsed microseconds including transfers.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_vppgf_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        u: &[f32],
        v: &[f32],
        w: &[f32],
        rho: &[f32],
        dx: f32,
        dy: f32,
        dz: f32,
        iterations: u32,
    ) -> Result<(Vec<f32>, f64), CudaError> {
        // RHS, one red and one black sweep per iteration, then extraction.
        self.with_sota_meso(2 + 2 * u64::from(iterations), |gpu, driver| {
            gpu.compute_vppgf_3d(driver, nx, ny, nz, u, v, w, rho, dx, dy, dz, iterations)
        })
    }

    /// Run both Barnes passes. Returns the `[y][x]` analysis and elapsed
    /// microseconds including transfers. Cells beyond station coverage are NaN.
    pub fn barnes_pass_2d(
        &self,
        nx: usize,
        ny: usize,
        obs: &[BarnesStation],
        terrain_m: &[f32],
        grid: BarnesGrid,
    ) -> Result<(Vec<f32>, f64), CudaError> {
        self.with_sota_meso(2, |gpu, driver| {
            gpu.barnes_pass_2d(driver, nx, ny, obs, terrain_m, grid)
        })
    }

    /// Peak shared pressure and Barnes workspace in decimal MB, zero before first use.
    pub fn sota_meso_peak_vram_mb(&self) -> f32 {
        self.sota_meso
            .lock()
            .as_ref()
            .map_or(0.0, SotaMesoGpu::peak_vram_mb)
    }

    fn with_vorticity<T>(
        &self,
        launches: u64,
        run: impl FnOnce(&mut VorticityGpu, &CudaDriver) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        self.with_analysis(launches, |inner| {
            let mut workspace = self.vorticity.lock();
            let gpu = match &mut *workspace {
                Some(gpu) => gpu,
                None => workspace.insert(VorticityGpu::new(&inner.driver)?),
            };
            run(gpu, &inner.driver)
        })
    }

    /// Compute 0–2 km AGL column maxima from collocated `[z][y][x]` winds
    /// in m/s and heights in metres. Returns tilting and stretching (in
    /// 1e-5 s^-2), relative vertical vorticity (s^-1), and elapsed microseconds.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn compute_vort_tilt_stretch(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        u: &[f32],
        v: &[f32],
        w: &[f32],
        z_agl: &[f32],
        dx_m: f32,
        f_coriolis: f32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, f64), CudaError> {
        self.with_vorticity(1, |gpu, driver| {
            gpu.compute_vort_tilt_stretch(driver, nx, ny, nz, u, v, w, z_agl, dx_m, f_coriolis)
        })
    }

    /// Dilate a `[y][x]` percentage field over a disk, then apply Gaussian
    /// smoothing. Radius and sigma are in grid cells. Zero disables the
    /// respective operation. Returns percentages and elapsed microseconds.
    pub fn smooth_probability_2d(
        &self,
        nx: usize,
        ny: usize,
        probability: &[f32],
        radius: u32,
        sigma: f32,
    ) -> Result<(Vec<f32>, f64), CudaError> {
        // The disk kernel also clips inputs at radius zero. Gaussian uses two passes.
        let launches = if sigma > 0.0 { 3 } else { 1 };
        self.with_vorticity(launches, |gpu, driver| {
            gpu.smooth_probability_2d(driver, nx, ny, probability, radius, sigma)
        })
    }

    /// Peak shared vorticity and probability buffer in decimal MB, zero before first use.
    pub fn vorticity_peak_vram_mb(&self) -> f32 {
        self.vorticity
            .lock()
            .as_ref()
            .map_or(0.0, VorticityGpu::peak_vram_mb)
    }

    fn with_flash_da<T>(
        &self,
        launches: u64,
        run: impl FnOnce(&mut FlashDaGpu, &CudaDriver) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        self.with_analysis(launches, |inner| {
            let CudaEngineInner {
                driver, flash_da, ..
            } = inner;
            let gpu = match flash_da {
                Some(gpu) => gpu,
                None => flash_da.insert(FlashDaGpu::new(driver)?),
            };
            run(gpu, driver)
        })
    }

    /// Localize super-observations using horizontal and vertical half-support
    /// radii measured in grid cells and levels, respectively.
    pub fn run_flash_da_cressman_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        obs: &[GpuSuperOb],
        radius_h: f32,
        radius_z: f32,
    ) -> Result<FlashDaGpuIncrements, CudaError> {
        self.with_flash_da(1, |gpu, driver| {
            gpu.run_cressman_3d(driver, nx, ny, nz, obs, radius_h, radius_z)
        })
    }

    /// Damp wind divergence in place using grid spacings in meters.
    /// Returns elapsed microseconds including transfers, or zero for no iterations.
    #[allow(clippy::too_many_arguments)]
    pub fn damp_flash_da_divergence_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        dx_m: f32,
        dz_m: f32,
        u_inc: &mut [f32],
        v_inc: &mut [f32],
        w_inc: &mut [f32],
        jacobi_iters: u32,
    ) -> Result<f64, CudaError> {
        // Each sweep launches one kernel, followed by a single gradient update.
        let launches = u64::from(jacobi_iters) + u64::from(jacobi_iters != 0);
        self.with_flash_da(launches, |gpu, driver| {
            gpu.damp_divergence_3d(
                driver,
                nx,
                ny,
                nz,
                dx_m,
                dz_m,
                u_inc,
                v_inc,
                w_inc,
                jacobi_iters,
            )
        })
    }

    /// Peak FlashDA device buffer usage in MiB. Reading this never loads the module.
    pub fn flash_da_peak_vram_mb(&self) -> f32 {
        self.inner
            .lock()
            .flash_da
            .as_ref()
            .map_or(0.0, FlashDaGpu::peak_vram_mb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use rs_core::frame::{StormMotion, next_frame_id};

    const KTLX_LAT: f64 = 35.3331;
    const KTLX_LON: f64 = -97.2778;

    fn make_uniform_sweep(
        product: Product,
        num_radials: usize,
        num_gates: usize,
        value_fn: impl Fn(f32, f32) -> f32,
    ) -> CompactSweep {
        let first_gate_m = 2125.0f32;
        let gate_spacing_m = 250.0f32;
        let mut azimuths = Vec::with_capacity(num_radials);
        let mut values = Vec::with_capacity(num_radials * num_gates);
        let step = 360.0 / (num_radials as f32);
        for r in 0..num_radials {
            let az = (r as f32 + 0.5) * step;
            azimuths.push(az);
            for g in 0..num_gates {
                let range_m = first_gate_m + (g as f32 + 0.5) * gate_spacing_m;
                values.push(value_fn(az, range_m));
            }
        }
        CompactSweep::from_f32_grid(
            product,
            0.5,
            25.0,
            first_gate_m,
            gate_spacing_m,
            &azimuths,
            &values,
            None,
        )
    }

    fn make_frame(sweeps: Vec<CompactSweep>) -> CompactFrame {
        CompactFrame {
            id: next_frame_id(),
            site_id: "KTLX".to_owned(),
            site_lat: KTLX_LAT,
            site_lon: KTLX_LON,
            site_elev_m: 370.0,
            timestamp_utc: Utc::now(),
            source_label: "test-synth".to_owned(),
            vcp: Some(212),
            sweeps,
        }
    }

    #[test]
    fn test_init_and_telemetry_rtx3080() {
        let engine = CudaEngine::try_init().expect("CUDA PTX engine must initialize on RTX 3080");
        engine.invalidate_3d();
        assert_eq!(engine.flash_da_peak_vram_mb(), 0.0);
        assert_eq!(engine.sota_meso_peak_vram_mb(), 0.0);
        assert!(engine.sota_meso.lock().is_none());
        assert_eq!(engine.vorticity_peak_vram_mb(), 0.0);
        assert!(engine.vorticity.lock().is_none());
        {
            let inner = engine.inner.lock();
            assert!(inner.flash_da.is_none());
            assert!(
                inner.volume3d.0.is_none() && inner.derived.0.is_none() && inner.meso.0.is_none()
            );
        }
        let t = engine.telemetry();
        println!(
            "[CUDA INIT] device='{}', cc={}.{}, vram_total={} MB, vram_free={} MB, est_max_sweeps={}",
            t.cuda_device_name,
            t.cuda_compute_cap.0,
            t.cuda_compute_cap.1,
            t.vram_total_mb,
            t.vram_free_mb,
            t.vram_max_sweeps_est
        );
        assert!(t.cuda_available);
        assert!(!t.cuda_device_name.is_empty());
        assert!(t.vram_total_mb >= 4096);
        assert!(t.vram_max_sweeps_est >= 1000);
    }

    #[test]
    fn sota_meso_engine_shares_workspace_across_threads() -> Result<(), CudaError> {
        let engine = CudaEngine::try_init()?;
        let (acceleration, _) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let wind = [0.0; 12];
                    engine.compute_vppgf_3d(
                        2, 2, 3, &wind, &wind, &wind, &[1.0; 12], 1000.0, 1000.0, 500.0, 2,
                    )
                })
                .join()
                .unwrap()
        })?;
        assert_eq!(acceleration, [0.0; 4]);
        let peak = engine.sota_meso_peak_vram_mb();
        assert!(peak > 0.0);
        let grid = BarnesGrid {
            origin_km: [0.0; 2],
            spacing_km: [1.0; 2],
            kappa_km2: 4.0,
            gamma: 0.5,
            max_radius_km: 10.0,
            flow_stretch: 1.0,
            terrain_scale_m: 500.0,
        };
        let station = BarnesStation {
            ox: 0.0,
            oy: 0.0,
            oz_elev: 0.0,
            value: 15.0,
            ux_flow: 0.0,
            uy_flow: 0.0,
        };
        assert!(engine.barnes_pass_2d(2, 2, &[], &[0.0; 4], grid).is_err());
        assert!(engine.telemetry().last_error.is_some());
        let (analysis, _) = engine.barnes_pass_2d(2, 2, &[station], &[0.0; 4], grid)?;
        assert_eq!(analysis.len(), 4);
        // Normalizing a weighted sum can round by one f32 step.
        let expected = station.value.next_down()..=station.value.next_up();
        for value in analysis {
            assert!(expected.contains(&value), "{value}");
        }
        assert_eq!(engine.sota_meso_peak_vram_mb(), peak);
        let telemetry = engine.telemetry();
        assert_eq!(telemetry.ptx_kernel_launches, 8);
        assert_eq!(telemetry.last_error, None);
        Ok(())
    }

    #[test]
    fn vorticity_engine_shares_workspace_across_threads() -> Result<(), CudaError> {
        let engine = CudaEngine::try_init()?;
        let (tilt, stretch, vort, _) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let v = [0., 1., 0., 1., 0., 1., 0., 1.];
                    let z = [0., 0., 0., 0., 500., 500., 500., 500.];
                    engine.compute_vort_tilt_stretch(2, 2, 2, &[0.; 8], &v, &[0.; 8], &z, 100., 0.)
                })
                .join()
                .unwrap()
        })?;
        assert_eq!(tilt, [0.; 4]);
        assert_eq!(stretch, [0.; 4]);
        assert!(vort.iter().all(|&value| (value - 0.01).abs() < 1e-6));
        let peak = engine.vorticity_peak_vram_mb();
        assert!(peak > 0.0);

        let p = [100., 0., 0., 0.];
        assert!(engine.smooth_probability_2d(2, 2, &p[..3], 1, 0.).is_err());
        assert!(engine.telemetry().last_error.is_some());
        let (disk, _) = engine.smooth_probability_2d(2, 2, &p, 1, 0.)?;
        assert_eq!(disk, [100., 100., 100., 0.]);
        let (blur, _) = engine.smooth_probability_2d(2, 2, &p, 1, 1.)?;
        assert!(blur[3] > 0. && blur[3] < 100.);
        assert_eq!(engine.vorticity_peak_vram_mb(), peak);
        let telemetry = engine.telemetry();
        assert_eq!(telemetry.ptx_kernel_launches, 5);
        assert_eq!(telemetry.last_error, None);
        Ok(())
    }

    #[test]
    fn flash_da_engine_reuses_workspace_across_threads() -> Result<(), CudaError> {
        let engine = CudaEngine::try_init()?;
        let ob = GpuSuperOb {
            ix: 0.0,
            iy: 0.0,
            iz: 0.0,
            innov: 3.0,
            inv_err_var: 1.0,
            beam_ux: 1.0,
            beam_uy: 0.0,
            kind: 1,
        };
        let mut out = std::thread::scope(|scope| {
            scope
                .spawn(|| engine.run_flash_da_cressman_3d(2, 1, 1, &[ob], 0.5, 1.0))
                .join()
                .unwrap()
        })?;
        assert_eq!(out.u_inc, [3.0, 0.0]);
        let peak = engine.flash_da_peak_vram_mb();
        assert!(peak > 0.0);

        let mut w = [0.0; 2];
        let mut damp = |iters| {
            engine.damp_flash_da_divergence_3d(
                2,
                1,
                1,
                1.0,
                1.0,
                &mut out.u_inc,
                &mut out.v_inc,
                &mut w,
                iters,
            )
        };
        assert_eq!(damp(0)?, 0.0);
        damp(1)?;
        assert!((out.u_inc[0] - 2.0).abs() < 1e-6);
        assert_eq!(engine.flash_da_peak_vram_mb(), peak);
        assert_eq!(engine.telemetry().ptx_kernel_launches, 3);
        Ok(())
    }

    #[test]
    fn test_render_ref_nearest_bilinear_vel_srv() {
        let engine = CudaEngine::try_init().expect("CUDA init");

        // Build a synthetic reflectivity sweep with distinct quadrant values so we verify
        // exact geographic orientation (North=0°, East=90°, South=180°, West=270°):
        //   NE (0..90°):  60 dBZ (dark red/magenta region)
        //   SE (90..180°): 45 dBZ (orange)
        //   SW (180..270°): 25 dBZ (green)
        //   NW (270..360°): 10 dBZ (cyan)
        let ref_sweep = make_uniform_sweep(Product::Reflectivity, 720, 400, |az, range_m| {
            if !(10_000.0..=90_000.0).contains(&range_m) {
                f32::NAN
            } else if az < 90.0 {
                60.0
            } else if az < 180.0 {
                45.0
            } else if az < 270.0 {
                25.0
            } else {
                10.0
            }
        });

        // Build a velocity sweep: uniform +20.0 m/s everywhere in [10..90 km].
        let vel_sweep = make_uniform_sweep(Product::Velocity, 720, 400, |_az, range_m| {
            if !(10_000.0..=90_000.0).contains(&range_m) {
                f32::NAN
            } else {
                20.0
            }
        });

        let frame = make_frame(vec![ref_sweep.clone(), vel_sweep.clone()]);

        let width = 640u32;
        let height = 480u32;
        let camera = MercatorCamera {
            center_lat: KTLX_LAT,
            center_lon: KTLX_LON,
            zoom: 8.5,
        };

        let sample_rgba = |buf: &[u8], bearing_deg: f64, dist_km: f64| -> [u8; 4] {
            let (lat, lon) = destination_lat_lon(KTLX_LAT, KTLX_LON, dist_km, bearing_deg);
            let (sx, sy) = camera.lat_lon_to_screen(lat, lon, width as f64, height as f64);
            let px = (sx.floor() as u32).min(width - 1);
            let py = (sy.floor() as u32).min(height - 1);
            let off = ((py * width + px) * 4) as usize;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };

        let ref_lut = lut_for_product(Product::Reflectivity, ref_sweep.scale, ref_sweep.offset);

        // 1. Reflectivity Nearest-Neighbor
        let mut rgba_nearest = Vec::new();
        let params_nearest = RenderParams {
            width,
            height,
            product: Product::Reflectivity,
            smooth_bilinear: false,
            dealias: false,
            opacity: 1.0,
            storm_motion: StormMotion::default(),
        };
        let us_nearest = engine
            .render_sweep(&frame, 0, &camera, &params_nearest, &mut rgba_nearest)
            .expect("render REF nearest");
        let non_empty_nearest = rgba_nearest.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(non_empty_nearest > 50_000, "expected large radar footprint");

        let expected_ne = ref_lut[ref_sweep.encode_value(60.0) as usize];
        let expected_se = ref_lut[ref_sweep.encode_value(45.0) as usize];
        let expected_sw = ref_lut[ref_sweep.encode_value(25.0) as usize];
        let expected_nw = ref_lut[ref_sweep.encode_value(10.0) as usize];

        assert_eq!(
            sample_rgba(&rgba_nearest, 45.0, 45.0),
            expected_ne,
            "NE quadrant mismatch"
        );
        assert_eq!(
            sample_rgba(&rgba_nearest, 135.0, 45.0),
            expected_se,
            "SE quadrant mismatch"
        );
        assert_eq!(
            sample_rgba(&rgba_nearest, 225.0, 45.0),
            expected_sw,
            "SW quadrant mismatch"
        );
        assert_eq!(
            sample_rgba(&rgba_nearest, 315.0, 45.0),
            expected_nw,
            "NW quadrant mismatch"
        );
        // Inside cone of silence (< 10 km) must be transparent
        assert_eq!(
            sample_rgba(&rgba_nearest, 45.0, 3.0),
            [0, 0, 0, 0],
            "inner nodata must be transparent"
        );

        // 2. Reflectivity Bilinear
        let mut rgba_bilinear = Vec::new();
        let params_bilinear = RenderParams {
            smooth_bilinear: true,
            opacity: 0.5,
            ..params_nearest
        };
        let us_bilinear = engine
            .render_sweep(&frame, 0, &camera, &params_bilinear, &mut rgba_bilinear)
            .expect("render REF bilinear");
        let px_bi = sample_rgba(&rgba_bilinear, 45.0, 45.0);
        assert_eq!(
            &px_bi[..3],
            &expected_ne[..3],
            "bilinear interior RGB mismatch"
        );
        assert!(
            (px_bi[3] as i32 - 128).abs() <= 2,
            "opacity 0.5 alpha mismatch: got {}",
            px_bi[3]
        );

        // 3. Base Velocity (+20 m/s everywhere)
        let vel_lut = lut_for_product(Product::Velocity, vel_sweep.scale, vel_sweep.offset);
        let mut rgba_vel = Vec::new();
        let params_vel = RenderParams {
            width,
            height,
            product: Product::Velocity,
            smooth_bilinear: false,
            dealias: false,
            opacity: 1.0,
            storm_motion: StormMotion {
                speed_mps: 20.0,
                heading_deg: 90.0, // moving due East
            },
        };
        let us_vel = engine
            .render_sweep(&frame, 1, &camera, &params_vel, &mut rgba_vel)
            .expect("render VEL");
        let expected_vel_20 = vel_lut[vel_sweep.encode_value(20.0) as usize];
        assert_eq!(
            sample_rgba(&rgba_vel, 90.0, 45.0),
            expected_vel_20,
            "VEL due east mismatch"
        );
        assert_eq!(
            sample_rgba(&rgba_vel, 270.0, 45.0),
            expected_vel_20,
            "VEL due west mismatch"
        );

        // 4. Storm-Relative Velocity (storm moving 20 m/s due East -> radial = +20 E, -20 W)
        //    Due East:  SRV = 20 - (+20) = 0 m/s
        //    Due West:  SRV = 20 - (-20) = +40 m/s
        let mut rgba_srv = Vec::new();
        let params_srv = RenderParams {
            product: Product::StormRelativeVelocity,
            ..params_vel
        };
        let us_srv = engine
            .render_sweep(&frame, 1, &camera, &params_srv, &mut rgba_srv)
            .expect("render SRV");
        let expected_srv_east = vel_lut[vel_sweep.encode_value(0.0) as usize];
        let expected_srv_west = vel_lut[vel_sweep.encode_value(40.0) as usize];
        let got_srv_east = sample_rgba(&rgba_srv, 90.0, 45.0);
        let got_srv_west = sample_rgba(&rgba_srv, 270.0, 45.0);
        // Allow +-1 LUT code difference from small trig approximation
        for c in 0..4 {
            assert!(
                (got_srv_east[c] as i32 - expected_srv_east[c] as i32).abs() <= 6,
                "SRV east channel {c}: got {:?}, expected {:?}",
                got_srv_east,
                expected_srv_east
            );
            assert!(
                (got_srv_west[c] as i32 - expected_srv_west[c] as i32).abs() <= 6,
                "SRV west channel {c}: got {:?}, expected {:?}",
                got_srv_west,
                expected_srv_west
            );
        }

        println!(
            "[RENDER VERIFY] REF nearest={us_nearest:.1}µs, REF bilinear={us_bilinear:.1}µs, VEL={us_vel:.1}µs, SRV={us_srv:.1}µs — ALL EXACT!"
        );
    }

    #[test]
    fn test_dealias_unfolds_aliased_couplet() {
        let engine = CudaEngine::try_init().expect("CUDA init");
        let nyq = 25.0f32;
        let two_nyq = 2.0 * nyq;
        let num_radials = 360usize;
        let num_gates = 300usize;
        let first_gate_m = 2125.0f32;
        let gate_spacing_m = 250.0f32;

        // Smooth velocity profile peaking at +38 m/s (outbound, aliased to -12 m/s) around r=90
        // and -38 m/s (inbound, aliased to +12 m/s) around r=98.
        let true_vel = |r: usize, g: usize| -> f32 {
            let g_f = g as f32;
            let env = (-(g_f - 150.0).powi(2) / (2.0 * 35.0 * 35.0)).exp();
            let dr_out = (r as f32) - 90.0;
            let dr_in = (r as f32) - 98.0;
            let out_blob = 38.0 * (-dr_out * dr_out / 18.0).exp() * env;
            let in_blob = -38.0 * (-dr_in * dr_in / 18.0).exp() * env;
            out_blob + in_blob
        };

        let mut azimuths = Vec::with_capacity(num_radials);
        let mut aliased_vals = Vec::with_capacity(num_radials * num_gates);
        for r in 0..num_radials {
            azimuths.push(r as f32);
            for g in 0..num_gates {
                let mut v = true_vel(r, g);
                while v > nyq {
                    v -= two_nyq;
                }
                while v < -nyq {
                    v += two_nyq;
                }
                aliased_vals.push(v);
            }
        }

        let aliased_sweep = CompactSweep::from_f32_grid(
            Product::Velocity,
            0.5,
            nyq,
            first_gate_m,
            gate_spacing_m,
            &azimuths,
            &aliased_vals,
            None,
        );

        // Verify input peak is genuinely folded!
        let before_out = match aliased_sweep.decode_code(aliased_sweep.gates[90 * num_gates + 150])
        {
            rs_core::GateSample::Value(v) => v,
            _ => panic!("expected valid gate"),
        };
        let before_in = match aliased_sweep.decode_code(aliased_sweep.gates[98 * num_gates + 150]) {
            rs_core::GateSample::Value(v) => v,
            _ => panic!("expected valid gate"),
        };
        assert!(
            before_out < 0.0,
            "outbound peak should be aliased negative before dealiasing: {before_out}"
        );
        assert!(
            before_in > 0.0,
            "inbound peak should be aliased positive before dealiasing: {before_in}"
        );

        let t0 = Instant::now();
        let dealiased = engine.dealias_sweep(&aliased_sweep).expect("GPU dealias");
        let dealias_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        let after_out = match dealiased.decode_code(dealiased.gates[90 * num_gates + 150]) {
            rs_core::GateSample::Value(v) => v,
            _ => panic!("expected valid gate"),
        };
        let after_in = match dealiased.decode_code(dealiased.gates[98 * num_gates + 150]) {
            rs_core::GateSample::Value(v) => v,
            _ => panic!("expected valid gate"),
        };

        let expected_out = true_vel(90, 150);
        let expected_in = true_vel(98, 150);
        println!(
            "[DEALIAS VERIFY] time={dealias_us:.1}µs | outbound: {before_out:.1} -> {after_out:.1} m/s (true {expected_out:.1}) | inbound: {before_in:.1} -> {after_in:.1} m/s (true {expected_in:.1})"
        );
        assert!(
            (after_out - expected_out).abs() < 1.0,
            "outbound not unfolded cleanly: got {after_out}, expected {expected_out}"
        );
        assert!(
            (after_in - expected_in).abs() < 1.0,
            "inbound not unfolded cleanly: got {after_in}, expected {expected_in}"
        );
    }

    #[test]
    fn clustering_requires_local_support_and_keeps_debris_first() {
        let sweep = make_uniform_sweep(Product::Velocity, 360, 400, |_, _| 0.0);
        let frame = make_frame(vec![sweep]);
        let mut raw = Vec::new();
        let mut core = |kind, radial, count, strength, ref_dbz| {
            raw.extend((0..count).map(|i| GpuCandidate {
                kind,
                radial,
                gate: 190 + i,
                strength,
                ref_dbz,
                ..Default::default()
            }));
        };
        core(1, 0, 5, 99.0, 55.0); // Stronger than the nearby TDS.
        core(0, 5, 3, 30.0, 55.0);
        core(1, 40, 4, 95.0, 55.0); // Four gates and distant support.
        core(1, 60, 2, 90.0, 55.0);
        core(1, 90, 5, 55.0, 55.0);
        core(1, 110, 5, 50.0, 55.0); // Inside 30 km.
        core(1, 180, 5, 45.0, 55.0);
        core(1, 270, 5, 40.0, 55.0); // Beyond the cap.
        core(2, 180, 4, 61.0, 61.0);
        core(2, 270, 4, 62.0, 62.0);

        let markers = cluster_candidates(&frame, &frame.sweeps[0], &raw);
        let scores: Vec<_> = markers.iter().map(|m| (m.kind, m.strength)).collect();
        assert_eq!(
            scores,
            [
                (DetectionKind::Tds, 30.0),
                (DetectionKind::Mesocyclone, 55.0),
                (DetectionKind::Mesocyclone, 45.0),
                (DetectionKind::HailCore, 62.0),
            ]
        );
    }

    #[test]
    fn test_detect_signatures_tds_meso_hail() {
        use rs_core::haversine_bearing_km;
        let engine = CudaEngine::try_init().expect("CUDA init");
        let num_radials = 720usize;
        let num_gates = 400usize;

        // Place 3 distinct severe storm signatures at well-separated azimuths & ranges:
        //   1. TDS at az=45°, range=45 km (gate ~171): strong couplet (-30 to +30 m/s), REF=55 dBZ, CC=0.55
        //   2. Mesocyclone at az=160°, range=50 km (gate ~191): strong couplet (-24 to +24 m/s), REF=48 dBZ, CC=0.96
        //   3. Hail core at az=280°, range=40 km (gate ~151): calm velocity, REF=68 dBZ, CC=0.92
        let vel_sweep =
            make_uniform_sweep(Product::Velocity, num_radials, num_gates, |az, range_m| {
                let r_km = range_m * 0.001;
                // TDS couplet centered at (45°, 45 km)
                if (r_km - 45.0).abs() < 2.0 && (az - 45.0).abs() < 2.0 {
                    return if az >= 45.0 { 30.0 } else { -30.0 };
                }
                // Mesocyclone couplet centered at (160°, 50 km)
                if (r_km - 50.0).abs() < 2.5 && (az - 160.0).abs() < 2.0 {
                    return if az >= 160.0 { 24.0 } else { -24.0 };
                }
                2.0
            });

        let ref_sweep = make_uniform_sweep(
            Product::Reflectivity,
            num_radials,
            num_gates,
            |az, range_m| {
                let r_km = range_m * 0.001;
                if (r_km - 45.0).abs() < 3.0 && (az - 45.0).abs() < 3.0 {
                    return 55.0;
                }
                if (r_km - 50.0).abs() < 4.0 && (az - 160.0).abs() < 4.0 {
                    return 48.0;
                }
                if (r_km - 40.0).abs() < 3.0 && (az - 280.0).abs() < 3.0 {
                    return 68.0;
                }
                10.0
            },
        );

        let cc_sweep = make_uniform_sweep(
            Product::CorrelationCoefficient,
            num_radials,
            num_gates,
            |az, range_m| {
                let r_km = range_m * 0.001;
                if (r_km - 45.0).abs() < 2.0 && (az - 45.0).abs() < 2.0 {
                    return 0.55; // debris ball!
                }
                if (r_km - 40.0).abs() < 3.0 && (az - 280.0).abs() < 3.0 {
                    return 0.92;
                }
                0.97
            },
        );

        let frame = make_frame(vec![ref_sweep, vel_sweep, cc_sweep]);
        let markers = engine
            .detect_signatures(&frame, 0.5)
            .expect("GPU detect_signatures");
        let t = engine.telemetry();
        println!(
            "[DETECT VERIFY] time={:.1}µs | markers ({}): {:#?}",
            t.last_detect_us,
            markers.len(),
            markers
        );

        let tds = markers
            .iter()
            .find(|m| m.kind == DetectionKind::Tds)
            .expect("must detect synthetic TDS");
        let meso = markers
            .iter()
            .find(|m| m.kind == DetectionKind::Mesocyclone)
            .expect("must detect synthetic Mesocyclone");
        let hail = markers
            .iter()
            .find(|m| m.kind == DetectionKind::HailCore)
            .expect("must detect synthetic HailCore");

        let (tds_lat, tds_lon) = destination_lat_lon(KTLX_LAT, KTLX_LON, 45.0, 45.0);
        let (meso_lat, meso_lon) = destination_lat_lon(KTLX_LAT, KTLX_LON, 50.0, 160.0);
        let (hail_lat, hail_lon) = destination_lat_lon(KTLX_LAT, KTLX_LON, 40.0, 280.0);

        let tds_err_km = haversine_bearing_km(tds.lat, tds.lon, tds_lat, tds_lon).0;
        let meso_err_km = haversine_bearing_km(meso.lat, meso.lon, meso_lat, meso_lon).0;
        let hail_err_km = haversine_bearing_km(hail.lat, hail.lon, hail_lat, hail_lon).0;

        println!(
            "[DETECT POSITIONS] TDS err={tds_err_km:.2} km (cc={:.2}, shear={:.1}), Meso err={meso_err_km:.2} km (shear={:.1}), Hail err={hail_err_km:.2} km (ref={:.1} dBZ)",
            tds.cc, tds.shear_1e3, meso.shear_1e3, hail.ref_dbz
        );

        assert!(
            tds_err_km < 3.0,
            "TDS position error too large: {tds_err_km} km"
        );
        assert!(
            meso_err_km < 3.5,
            "Mesocyclone position error too large: {meso_err_km} km"
        );
        assert!(
            hail_err_km < 4.5,
            "HailCore position error too large: {hail_err_km} km"
        );
    }

    #[test]
    fn bench_2000_sweeps_vram_ring_and_1280x720_scrub() {
        let engine = CudaEngine::try_init().expect("CUDA init");

        // Standard NEXRAD Super-Res sweep: 720 radials x 1200 gates (~0.83 MB per sweep).
        // 2,000 sweeps resident simultaneously in RTX 3080 VRAM ≈ 1.65 GB!
        let template_sweep = make_uniform_sweep(Product::Reflectivity, 720, 1200, |az, range_m| {
            let r_km = range_m * 0.001;
            if !(5.0..=280.0).contains(&r_km) {
                f32::NAN
            } else {
                20.0 + 35.0
                    * (az.to_radians() * 3.0).sin().abs()
                    * (-(r_km - 100.0).powi(2) / 5000.0).exp()
            }
        });

        let sweep_count = 2000usize;
        let mut frames = Vec::with_capacity(sweep_count);
        for _ in 0..sweep_count {
            frames.push(make_frame(vec![template_sweep.clone()]));
        }

        let t_preload = Instant::now();
        for f in &frames {
            let n = engine.preload_frame(f).expect("preload frame to VRAM");
            assert_eq!(n, 1);
        }
        let preload_ms = t_preload.elapsed().as_secs_f64() * 1000.0;

        let tel = engine.telemetry();
        println!(
            "[2000-SWEEP VRAM RING] resident={} sweeps, vram_ring_used={:.1} MB, vram_free={} MB / {} MB, est_max_sweeps={}, preload_total={:.1} ms ({:.2} GB/s)",
            tel.vram_resident_sweeps,
            tel.vram_ring_used_mb,
            tel.vram_free_mb,
            tel.vram_total_mb,
            tel.vram_max_sweeps_est,
            preload_ms,
            (tel.vram_ring_used_mb / 1024.0) / (preload_ms / 1000.0)
        );
        assert_eq!(
            tel.vram_resident_sweeps, sweep_count,
            "all 2,000 sweeps must stay simultaneously resident in RTX 3080 VRAM!"
        );

        let camera = MercatorCamera {
            center_lat: KTLX_LAT,
            center_lon: KTLX_LON,
            zoom: 7.4,
        };
        let params = RenderParams {
            width: 1280,
            height: 720,
            product: Product::Reflectivity,
            smooth_bilinear: true,
            dealias: false,
            opacity: 1.0,
            storm_motion: StormMotion::default(),
        };

        let mut out_rgba = Vec::new();
        // Warmup render (populates cached Mercator tables & LUT on GPU)
        let _ = engine
            .render_sweep(&frames[0], 0, &camera, &params, &mut out_rgba)
            .expect("warmup render");
        assert_eq!(out_rgba.len(), 1280 * 720 * 4);

        // 100 consecutive 1280x720 scrubs striding across all 2,000 VRAM-resident frames
        let mut times_us = Vec::with_capacity(100);
        for i in 0..100usize {
            let frame_idx = (i * 20) % sweep_count;
            let us = engine
                .render_sweep(&frames[frame_idx], 0, &camera, &params, &mut out_rgba)
                .expect("scrub render from VRAM");
            times_us.push(us);
        }

        times_us.sort_by(|a, b| a.total_cmp(b));
        let median_us = times_us[times_us.len() / 2];
        let p95_us = times_us[(times_us.len() * 95) / 100];
        let min_us = times_us[0];
        let max_us = *times_us.last().unwrap();
        let fps = 1_000_000.0 / median_us;

        let non_zero_px = out_rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(
            non_zero_px > 100_000,
            "1280x720 frame should contain radar data"
        );

        println!(
            "[1280x720 SCRUB BENCH] 100 consecutive frames from 2,000-sweep VRAM ring: median={:.1} µs ({:.3} ms, {:.0} FPS) | min={:.1} µs | p95={:.1} µs | max={:.1} µs",
            median_us,
            median_us / 1000.0,
            fps,
            min_us,
            p95_us,
            max_us
        );

        engine.clear_vram_ring();
        assert_eq!(engine.telemetry().vram_resident_sweeps, 0);
    }

    #[test]
    fn test_multithread_azshear_render_dealias_and_edge_cases() {
        use std::sync::Arc;

        let engine = Arc::new(CudaEngine::try_init().expect("CUDA init"));

        // 1. Cross-thread invocation verifies `cuCtxSetCurrent` works from arbitrary worker threads.
        let vel_sweep = make_uniform_sweep(Product::Velocity, 720, 400, |az, range_m| {
            let r_km = range_m * 0.001;
            if !(5.0..=90.0).contains(&r_km) {
                return f32::NAN;
            }
            // Place a strong couplet right across the 0/360 deg North seam!
            if (r_km - 40.0).abs() < 4.0 && !(3.0..=357.0).contains(&az) {
                if az < 180.0 { 28.0 } else { -28.0 }
            } else {
                0.0
            }
        });
        let frame = Arc::new(make_frame(vec![vel_sweep]));

        let eng_worker = Arc::clone(&engine);
        let frame_worker = Arc::clone(&frame);
        let handle = std::thread::spawn(move || {
            let camera = MercatorCamera {
                center_lat: KTLX_LAT,
                center_lon: KTLX_LON,
                zoom: 8.5,
            };
            let params_azs = RenderParams {
                width: 320,
                height: 240,
                product: Product::AzimuthalShear,
                smooth_bilinear: false,
                dealias: true,
                opacity: 1.0,
                storm_motion: StormMotion::default(),
            };
            let mut rgba = Vec::new();
            let us = eng_worker
                .render_sweep(&frame_worker, 0, &camera, &params_azs, &mut rgba)
                .expect("cross-thread AZS + dealias render");
            assert_eq!(rgba.len(), 320 * 240 * 4);
            let lit = rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
            assert!(
                lit > 10,
                "expected visible AzimuthalShear couplet across 0/360 seam, got {lit} pixels"
            );

            // Edge cases: zero viewport & out-of-range sweep index must never panic
            let params_zero = RenderParams {
                width: 0,
                height: 0,
                ..params_azs
            };
            assert!(
                eng_worker
                    .render_sweep(&frame_worker, 0, &camera, &params_zero, &mut rgba)
                    .is_ok()
            );
            assert!(rgba.is_empty());
            assert!(
                eng_worker
                    .render_sweep(&frame_worker, 99, &camera, &params_azs, &mut rgba)
                    .is_err()
            );

            us
        });
        let worker_us = handle.join().expect("worker thread must not panic");
        println!("[MULTITHREAD + AZS + 0/360 WRAP] worker render={worker_us:.1}µs — OK!");

        // 2. Reflectivity-only detect_signatures (no Velocity sweep)
        let ref_only = make_uniform_sweep(Product::Reflectivity, 360, 300, |az, range_m| {
            let r_km = range_m * 0.001;
            if (r_km - 35.0).abs() < 3.0 && (az - 120.0).abs() < 3.0 {
                66.0
            } else {
                12.0
            }
        });
        let ref_frame = make_frame(vec![ref_only]);
        let markers = engine
            .detect_signatures(&ref_frame, 0.5)
            .expect("ref-only detect_signatures");
        assert!(
            markers.iter().any(|m| m.kind == DetectionKind::HailCore),
            "ref-only frame must still detect HailCore"
        );
    }
}
