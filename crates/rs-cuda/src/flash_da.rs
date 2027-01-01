//! FlashDA localization and wind projection. Bind the engine's context before
//! construction and each call. Release the workspace before destroying it.

use std::{
    ffi::c_void,
    mem::{size_of_val, take},
    ptr,
    sync::{Arc, Mutex, Weak},
    time::Instant,
};

use crate::driver::{CUcontext, CUdeviceptr, CUfunction, CUmodule, CudaDriver, CudaError};

const PTX: &str = include_str!("flash_da.ptx");
type Dims = (u32, u32, u32);
const TILE: Dims = (16, 8, 4);
const STENCIL: Dims = (32, 4, 1);
const MAX_BYTES: usize = 500_000_000;

/// Fractional, zero-based mass-grid coordinates. Kinds match radar ObsKind:
/// 0 reflectivity, 1 radial velocity, 2 clear air.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuSuperOb {
    pub ix: f32,
    pub iy: f32,
    pub iz: f32,
    pub innov: f32,
    pub inv_err_var: f32,
    pub beam_ux: f32,
    pub beam_uy: f32,
    pub kind: u32,
}

const _: () = assert!(size_of::<GpuSuperOb>() == 32);

type Readback = Mutex<Option<[Vec<f32>; 4]>>;

/// Contiguous `[level][row][column]` fields. Clear-air confidence is in `[0, 1]`.
/// Dropping a result recycles one set of host buffers. Use std::mem::take
/// to transfer individual vectors without copying.
#[derive(Debug)]
pub struct FlashDaGpuIncrements {
    pub refl_inc: Vec<f32>,
    pub u_inc: Vec<f32>,
    pub v_inc: Vec<f32>,
    pub clear_mask: Vec<f32>,
    recycle: Weak<Readback>,
}

impl Drop for FlashDaGpuIncrements {
    fn drop(&mut self) {
        if let Some(pool) = self.recycle.upgrade()
            && let Ok(mut slot) = pool.lock()
            && slot.is_none()
        {
            *slot = Some([
                take(&mut self.refl_inc),
                take(&mut self.u_inc),
                take(&mut self.v_inc),
                take(&mut self.clear_mask),
            ]);
        }
    }
}

fn invalid(message: &str) -> CudaError {
    CudaError::InvalidArgument(message.into())
}

fn arg<T>(value: &T) -> *mut c_void {
    ptr::from_ref(value).cast_mut().cast()
}

fn dimensions(nx: usize, ny: usize, nz: usize) -> Result<(Dims, usize), CudaError> {
    let n = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz));
    let n = n
        .filter(|&v| v > 0 && v <= MAX_BYTES / 24)
        .ok_or_else(|| invalid("empty or oversized FlashDA grid"))?;
    if nz > 65535 || ny > 65535 * STENCIL.1 as usize {
        return Err(invalid("FlashDA launch dimensions exceed CUDA limits"));
    }
    Ok(((nx as u32, ny as u32, nz as u32), n))
}

fn inverse(scale: f32) -> Result<f32, CudaError> {
    if !(scale > 0.0 && scale.is_finite() && scale.recip().is_finite()) {
        return Err(invalid(
            "expected finite positive FlashDA radii and spacings",
        ));
    }
    Ok(scale.recip())
}

// Include any tile that could contain a point within two radii. Exact
// ellipsoidal clipping happens in the kernel, also for off-grid observations.
fn tiles(x: f32, radius: f32, width: u32, count: u32) -> std::ops::Range<usize> {
    let lo = (x - 2.0 * radius).ceil().max(0.0) as usize / width as usize;
    let hi = ((x + 2.0 * radius).floor() + 1.0) as usize;
    lo.min(count as usize)..hi.div_ceil(width as usize).min(count as usize)
}

/// Single upload containing tile offsets followed by observation IDs.
fn tile_index(
    (tx, ty, tz): Dims,
    obs: &[GpuSuperOb],
    rh: f32,
    rz: f32,
    max_words: usize,
) -> Result<Vec<u32>, CudaError> {
    let header = (tx * ty * tz) as usize + 1;
    if header > max_words {
        return Err(invalid("FlashDA tile table exceeds memory budget"));
    }
    let mut index = vec![0u32; header];
    let mut boxes = Vec::with_capacity(obs.len());
    let mut words = header;
    for o in obs {
        if o.kind > 2
            || o.inv_err_var < 0.0
            || ![
                o.ix,
                o.iy,
                o.iz,
                o.innov,
                o.inv_err_var,
                o.beam_ux,
                o.beam_uy,
            ]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(invalid("invalid FlashDA super-observation"));
        }
        let x = tiles(o.ix, rh, TILE.0, tx);
        let y = tiles(o.iy, rh, TILE.1, ty);
        let z = tiles(o.iz, rz, TILE.2, tz);
        words += x.len() * y.len() * z.len();
        if words > max_words {
            return Err(invalid("FlashDA observation index exceeds memory budget"));
        }
        boxes.push((x, y, z));
    }
    let visit = |id: usize, f: &mut dyn FnMut(usize)| {
        let (x, y, z) = &boxes[id];
        for k in z.clone() {
            for j in y.clone() {
                let row = (k * ty as usize + j) * tx as usize;
                for i in x.clone() {
                    f(row + i);
                }
            }
        }
    };
    for id in 0..obs.len() {
        visit(id, &mut |tile| index[tile] += 1);
    }
    // Inclusive ends become starts as the reverse fill consumes each range.
    let mut sum = 0;
    for count in &mut index {
        sum += *count;
        *count = sum;
    }
    index.resize(words, 0);
    for id in (0..obs.len()).rev() {
        visit(id, &mut |tile| {
            index[tile] -= 1;
            let pos = header + index[tile] as usize;
            index[pos] = id as u32;
        });
    }
    Ok(index)
}

// The shared driver does not expose cuCtxGetCurrent. Keep a library reference
// so Drop can recover the owning context without retaining a borrowed driver.
struct Context {
    _library: libloading::Library,
    get: unsafe extern "C" fn(*mut CUcontext) -> i32,
    owner: CUcontext,
}

impl Context {
    fn capture(driver: &CudaDriver) -> Result<Self, CudaError> {
        #[cfg(windows)]
        let names = ["nvcuda.dll"];
        #[cfg(not(windows))]
        let names = ["libcuda.so.1", "libcuda.so", "libcuda.dylib"];
        let library = names
            .iter()
            .find_map(|name| {
                // SAFETY: the driver has already loaded the platform CUDA library.
                unsafe { libloading::Library::new(name) }.ok()
            })
            .ok_or_else(|| invalid("could not retain CUDA library"))?;
        // SAFETY: CUDA's CUresult cuCtxGetCurrent(CUcontext*) ABI. The
        // retained library outlives all uses of this function pointer.
        let get =
            *unsafe { library.get(b"cuCtxGetCurrent\0") }.map_err(|e| CudaError::SymbolLoad {
                symbol: "cuCtxGetCurrent".into(),
                message: e.to_string(),
            })?;
        let mut ctx = Self {
            _library: library,
            get,
            owner: ptr::null_mut(),
        };
        ctx.owner = ctx.current(driver)?;
        if ctx.owner.is_null() {
            return Err(invalid("FlashDA requires a current CUDA context"));
        }
        Ok(ctx)
    }

    fn current(&self, driver: &CudaDriver) -> Result<CUcontext, CudaError> {
        let mut ctx = ptr::null_mut();
        // SAFETY: ctx is writable for one CUcontext.
        driver.check("cuCtxGetCurrent", unsafe { (self.get)(&mut ctx) })?;
        Ok(ctx)
    }
}

/// One grow-only allocation reused across both stages. The high-water mark
/// counts device buffers, excluding CUDA context and JIT overhead.
pub struct FlashDaGpu {
    context: Context,
    module: CUmodule,
    cressman: CUfunction,
    jacobi: CUfunction,
    gradient: CUfunction,
    base: CUdeviceptr,
    capacity: usize,
    peak_vram_bytes: usize,
    readback: Arc<Readback>,
}

impl FlashDaGpu {
    pub fn new(driver: &CudaDriver) -> Result<Self, CudaError> {
        let context = Context::capture(driver)?;
        let module = driver.module_load_ptx(PTX)?;
        let mut gpu = Self {
            context,
            module,
            cressman: ptr::null_mut(),
            jacobi: ptr::null_mut(),
            gradient: ptr::null_mut(),
            base: 0,
            capacity: 0,
            peak_vram_bytes: 0,
            readback: Arc::default(),
        };
        gpu.cressman = driver.module_get_function(module, "flash_da_cressman_3d")?;
        gpu.jacobi = driver.module_get_function(module, "flash_da_div_jacobi_3d")?;
        gpu.gradient = driver.module_get_function(module, "flash_da_apply_grad_phi_3d")?;
        Ok(gpu)
    }

    fn check_context(&self, driver: &CudaDriver) -> Result<(), CudaError> {
        if self.module.is_null() || self.context.current(driver)? != self.context.owner {
            return Err(invalid("FlashDA destroyed or wrong CUDA context"));
        }
        Ok(())
    }

    fn reserve(&mut self, driver: &CudaDriver, bytes: usize) -> Result<CUdeviceptr, CudaError> {
        if bytes > MAX_BYTES {
            return Err(invalid("FlashDA workspace exceeds memory budget"));
        }
        if bytes > self.capacity {
            driver.mem_free(self.base)?;
            self.base = 0;
            self.capacity = 0;
            self.base = driver.mem_alloc(bytes)?;
            self.capacity = bytes;
            self.peak_vram_bytes = self.peak_vram_bytes.max(bytes);
        }
        Ok(self.base)
    }

    /// Gaspari-Cohn half-support radii in horizontal cells and vertical levels.
    /// For each moment divide the weighted sum by max(1, sum of precisions
    /// times localization), retaining taper for isolated observations. Clear
    /// air uses the strongest taper among positive-precision clear reports.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cressman_3d(
        &mut self,
        driver: &CudaDriver,
        nx: usize,
        ny: usize,
        nz: usize,
        obs: &[GpuSuperOb],
        radius_h: f32,
        radius_z: f32,
    ) -> Result<FlashDaGpuIncrements, CudaError> {
        self.check_context(driver)?;
        let ((nx, ny, nz), n) = dimensions(nx, ny, nz)?;
        let (ih, iz) = (inverse(radius_h)?, inverse(radius_z)?);
        let grid = (
            nx.div_ceil(TILE.0),
            ny.div_ceil(TILE.1),
            nz.div_ceil(TILE.2),
        );
        let bytes = size_of_val(obs)
            .checked_add(n * 16)
            .filter(|&b| b <= MAX_BYTES)
            .ok_or_else(|| invalid("too many FlashDA observations"))?;
        let index = tile_index(grid, obs, radius_h, radius_z, (MAX_BYTES - bytes) / 4)?;
        let base = self.reserve(driver, bytes + index.len() * 4)?;
        let refl = base + size_of_val(obs) as u64;
        let stride = n as u64 * 4;
        let u = refl + stride;
        let v = u + stride;
        let clear = v + stride;
        let offsets = clear + stride;
        let ids = offsets + u64::from(grid.0 * grid.1 * grid.2 + 1) * 4;
        driver.memcpy_htod(base, obs)?;
        driver.memcpy_htod(offsets, &index)?;
        let mut args = [
            arg(&base),
            arg(&offsets),
            arg(&ids),
            arg(&refl),
            arg(&u),
            arg(&v),
            arg(&clear),
            arg(&nx),
            arg(&ny),
            arg(&nz),
            arg(&ih),
            arg(&iz),
        ];
        // SAFETY: parameter types and order match flash_da_cressman_3d.
        // The aligned observation array, index and four outputs share one
        // non-overlapping layout kept alive through synchronous readback.
        unsafe { driver.launch_kernel(self.cressman, grid, TILE, 0, &mut args)? };
        let mut buffers = self
            .readback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        for field in &mut buffers {
            field.resize(n, 0.0);
        }
        let [refl_inc, u_inc, v_inc, clear_mask] = buffers;
        let mut out = FlashDaGpuIncrements {
            refl_inc,
            u_inc,
            v_inc,
            clear_mask,
            recycle: Arc::downgrade(&self.readback),
        };
        driver.memcpy_dtoh(&mut out.refl_inc, refl)?;
        driver.memcpy_dtoh(&mut out.u_inc, u)?;
        driver.memcpy_dtoh(&mut out.v_inc, v)?;
        driver.memcpy_dtoh(&mut out.clear_mask, clear)?;
        Ok(out)
    }

    /// Project unit-density winds (or supplied mass fluxes) with a homogeneous
    /// Neumann potential. Slot i represents the face between i and i+1, and
    /// similarly for j and k. Exterior flux is zero, unused high-face entries
    /// are preserved. Returns wall microseconds including both transfers.
    #[allow(clippy::too_many_arguments)]
    pub fn damp_divergence_3d(
        &mut self,
        driver: &CudaDriver,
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
        self.check_context(driver)?;
        let ((nx, ny, nz), n) = dimensions(nx, ny, nz)?;
        let (ih, iz) = (inverse(dx_m)?, inverse(dz_m)?);
        if [u_inc.len(), v_inc.len(), w_inc.len()] != [n; 3] {
            return Err(invalid("FlashDA wind length does not match grid"));
        }
        if jacobi_iters == 0 {
            return Ok(0.0);
        }
        let start = Instant::now();
        let u = self.reserve(driver, n * 24)?;
        let stride = n as u64 * 4;
        let v = u + stride;
        let w = v + stride;
        let source = w + stride;
        let mut phi = source + stride;
        let mut next = phi + stride;
        driver.memcpy_htod(u, u_inc)?;
        driver.memcpy_htod(v, v_inc)?;
        driver.memcpy_htod(w, w_inc)?;
        let grid = (nx.div_ceil(STENCIL.0), ny.div_ceil(STENCIL.1), nz);
        let (x, z) = (f64::from(ih), f64::from(iz));
        let d = 4.0 * x * x + 2.0 * z * z;
        for step in 0..jacobi_iters {
            let first = u32::from(step == 0);
            let (wh, wz) = if step == 0 {
                ((x / d) as f32, (z / d) as f32)
            } else {
                ((x * x / d) as f32, (z * z / d) as f32)
            };
            let mut args = [
                arg(&phi),
                arg(&next),
                arg(&source),
                arg(&u),
                arg(&v),
                arg(&w),
                arg(&nx),
                arg(&ny),
                arg(&nz),
                arg(&wh),
                arg(&wz),
                arg(&first),
            ];
            // SAFETY: six disjoint n-float arrays, PTX argument order.
            // Step zero writes both source and next without reading phi.
            // Default-stream ordering serializes subsequent ping-pong reads.
            unsafe { driver.launch_kernel(self.jacobi, grid, STENCIL, 0, &mut args)? };
            std::mem::swap(&mut phi, &mut next);
        }
        let mut args = [
            arg(&phi),
            arg(&u),
            arg(&v),
            arg(&w),
            arg(&nx),
            arg(&ny),
            arg(&nz),
            arg(&ih),
            arg(&iz),
        ];
        // SAFETY: final potential is disjoint from each in-place output.
        // Same stream and shape as the last sweep, followed by blocking copies.
        unsafe { driver.launch_kernel(self.gradient, grid, STENCIL, 0, &mut args)? };
        driver.memcpy_dtoh(u_inc, u)?;
        driver.memcpy_dtoh(v_inc, v)?;
        driver.memcpy_dtoh(w_inc, w)?;
        Ok(start.elapsed().as_secs_f64() * 1e6)
    }

    /// Peak device buffer allocation in MiB, retained after destroy.
    pub fn peak_vram_mb(&self) -> f32 {
        self.peak_vram_bytes as f32 / 1048576.0
    }

    pub fn destroy(&mut self, driver: &CudaDriver) {
        if self.module.is_null() && self.base == 0 {
            return;
        }
        self.readback = Arc::default();
        let Ok(previous) = self.context.current(driver) else {
            return;
        };
        if previous != self.context.owner && driver.ctx_set_current(self.context.owner).is_err() {
            return;
        }
        if driver.mem_free(self.base).is_ok() {
            self.base = 0;
            self.capacity = 0;
        }
        if driver.module_unload(self.module).is_ok() {
            self.module = ptr::null_mut();
            self.cressman = ptr::null_mut();
            self.jacobi = ptr::null_mut();
            self.gradient = ptr::null_mut();
        }
        if previous != self.context.owner {
            let _ = driver.ctx_set_current(previous);
        }
    }
}

impl Drop for FlashDaGpu {
    fn drop(&mut self) {
        if (!self.module.is_null() || self.base != 0)
            && let Ok(driver) = CudaDriver::load()
        {
            self.destroy(&driver);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_gpu(
        test: impl FnOnce(&CudaDriver, &mut FlashDaGpu) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let device = driver.device_get(0)?;
        struct Guard<'a>(&'a CudaDriver, CUcontext);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let _ = self.0.ctx_destroy(self.1);
            }
        }
        let _guard = Guard(&driver, driver.ctx_create(device)?);
        let mut gpu = FlashDaGpu::new(&driver)?;
        test(&driver, &mut gpu)
    }

    const OB: GpuSuperOb = GpuSuperOb {
        ix: 8.0,
        iy: 4.0,
        iz: 2.0,
        innov: 1.0,
        inv_err_var: 1.0,
        beam_ux: 0.6,
        beam_uy: -0.8,
        kind: 0,
    };

    #[test]
    fn jit_load_reuse_and_destroy() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            assert_eq!(gpu.peak_vram_mb(), 0.0);
            assert!(!gpu.cressman.is_null() && !gpu.jacobi.is_null() && !gpu.gradient.is_null());
            let first = gpu.run_cressman_3d(d, 16, 8, 5, &[OB], 4., 2.)?;
            let host = first.refl_inc.as_ptr();
            drop(first);
            let base = gpu.base;
            let empty = gpu.run_cressman_3d(d, 2, 3, 1, &[], 1., 1.)?;
            assert_eq!(base, gpu.base);
            assert_eq!(host, empty.refl_inc.as_ptr());
            let held = gpu.run_cressman_3d(
                d,
                1,
                1,
                1,
                &[GpuSuperOb {
                    ix: 0.,
                    iy: 0.,
                    iz: 0.,
                    kind: 2,
                    inv_err_var: 1. / 9.,
                    ..OB
                }],
                1.,
                1.,
            )?;
            assert_eq!(held.clear_mask, [1.]);
            for field in [
                &empty.refl_inc,
                &empty.u_inc,
                &empty.v_inc,
                &empty.clear_mask,
            ] {
                assert_eq!(field.as_slice(), [0.; 6]);
            }
            let ctx = d.ctx_create(d.device_get(0)?)?;
            assert!(gpu.run_cressman_3d(d, 1, 1, 1, &[], 1., 1.).is_err());
            gpu.destroy(d);
            assert_eq!(gpu.context.current(d)?, ctx);
            d.ctx_destroy(ctx)?;
            d.ctx_set_current(gpu.context.owner)?;
            gpu.destroy(d);
            assert_eq!(gpu.base, 0);
            assert!(gpu.module.is_null());
            assert!(gpu.run_cressman_3d(d, 1, 1, 1, &[], 1., 1.).is_err());
            Ok(())
        })
    }

    #[test]
    fn invalid_inputs_and_budget() {
        for scale in [0., -1., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(inverse(scale).is_err());
        }
        for dims in [
            (0, 1, 1),
            (usize::MAX, 2, 1),
            (1, 1, 65536),
            (512, 512, 128),
        ] {
            assert!(dimensions(dims.0, dims.1, dims.2).is_err());
        }
        for bad in [
            GpuSuperOb { kind: 3, ..OB },
            GpuSuperOb { ix: f32::NAN, ..OB },
            GpuSuperOb {
                inv_err_var: -1.,
                ..OB
            },
        ] {
            assert!(tile_index((2, 2, 2), &[bad], 4., 2., 100).is_err());
        }
        assert!(tile_index((2, 2, 2), &[OB], 4., 2., 9).is_err());
    }

    // Unfactored, double-precision analytical reference.
    fn gc(r: f64) -> f64 {
        if r <= 1.0 {
            1. - 5. * r.powi(2) / 3. + 5. * r.powi(3) / 8. + r.powi(4) / 2. - r.powi(5) / 4.
        } else if r < 2.0 {
            4. - 5. * r + 5. * r.powi(2) / 3. + 5. * r.powi(3) / 8. - r.powi(4) / 2.
                + r.powi(5) / 12.
                - 2. / (3. * r)
        } else {
            0.
        }
    }

    #[test]
    fn analytical_localization_and_fused_moments() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            let (nx, ny, nz) = (19, 11, 7);
            let obs = [
                OB,
                GpuSuperOb {
                    ix: -0.25,
                    iy: 1.75,
                    iz: 0.,
                    inv_err_var: 2.,
                    innov: -4.,
                    ..OB
                },
                GpuSuperOb {
                    kind: 1,
                    innov: -7.,
                    ..OB
                },
                GpuSuperOb {
                    kind: 1,
                    ix: 8.75,
                    beam_ux: 0.,
                    beam_uy: 1.,
                    innov: 3.,
                    ..OB
                },
                GpuSuperOb {
                    kind: 2,
                    iy: 8.5,
                    inv_err_var: 0.75,
                    ..OB
                },
                GpuSuperOb {
                    kind: 2,
                    ix: 16.5,
                    inv_err_var: 2.,
                    ..OB
                },
                GpuSuperOb {
                    kind: 2,
                    inv_err_var: 0.,
                    ..OB
                },
                GpuSuperOb {
                    inv_err_var: 0.,
                    innov: 90.,
                    ..OB
                },
            ];
            let out = gpu.run_cressman_3d(d, nx, ny, nz, &obs, 4., 2.)?;
            for a in 0..nx * ny * nz {
                let (i, j, k) = (a % nx, (a / nx) % ny, a / (nx * ny));
                let (mut r, mut u, mut v, mut mask) = (0., 0., 0., 0.0_f64);
                let (mut rw, mut vw) = (0.0_f64, 0.0_f64);
                for o in obs {
                    let dx = (i as f64 - o.ix as f64) / 4.;
                    let dy = (j as f64 - o.iy as f64) / 4.;
                    let dz = (k as f64 - o.iz as f64) / 2.;
                    let taper = gc((dx * dx + dy * dy + dz * dz).sqrt());
                    let w = taper * o.inv_err_var as f64;
                    let value = w * o.innov as f64;
                    match o.kind {
                        0 => {
                            r += value;
                            rw += w;
                        }
                        1 => {
                            u += value * o.beam_ux as f64;
                            v += value * o.beam_uy as f64;
                            vw += w;
                        }
                        _ if o.inv_err_var > 0. => mask = mask.max(taper),
                        _ => (),
                    }
                }
                for (actual, expected) in [
                    (out.refl_inc[a], r / rw.max(1.)),
                    (out.u_inc[a], u / vw.max(1.)),
                    (out.v_inc[a], v / vw.max(1.)),
                    (out.clear_mask[a], mask.min(1.)),
                ] {
                    assert!(
                        (actual as f64 - expected).abs() < 3e-6,
                        "({i},{j},{k}) got {actual}, expected {expected}"
                    );
                }
            }
            Ok(())
        })
    }

    fn divergence(fields: &[Vec<f32>; 3], dims: [usize; 3], spacing: [f32; 3]) -> Vec<f32> {
        let stride = [1, dims[0], dims[0] * dims[1]];
        (0..fields[0].len())
            .map(|i| {
                (0..3)
                    .map(|axis| {
                        let x = i / stride[axis] % dims[axis];
                        let plus = if x + 1 < dims[axis] {
                            fields[axis][i]
                        } else {
                            0.
                        };
                        let minus = if x > 0 {
                            fields[axis][i - stride[axis]]
                        } else {
                            0.
                        };
                        (plus - minus) / spacing[axis]
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn neumann_sweeps_and_divergence_reduction() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            for (dims, spacing) in [
                ([35, 9, 7], [1200., 1200., 400.]),
                ([7, 5, 4], [1.; 3]),
                ([1, 1, 5], [1.; 3]),
                ([1, 1, 1], [1.; 3]),
            ] {
                let [nx, ny, nz] = dims;
                let n = nx * ny * nz;
                let fields: [Vec<f32>; 3] = std::array::from_fn(|axis| {
                    (0..n)
                        .map(|i| ((i * (axis + 1)) as f32 * 0.71 + axis as f32).sin())
                        .collect()
                });
                let before = divergence(&fields, dims, spacing);
                let norm = |s: &[f32]| s.iter().map(|x| x * x).sum::<f32>().sqrt();
                let diagonal = 4. / spacing[0].powi(2) + 2. / spacing[2].powi(2);
                let strides = [1, nx, nx * ny];
                let mut phi = vec![0.; n];
                for step in 0..=2 {
                    let mut got = fields.clone();
                    let [u, v, w] = &mut got;
                    gpu.damp_divergence_3d(d, nx, ny, nz, spacing[0], spacing[2], u, v, w, step)?;
                    for i in 0..n {
                        for axis in 0..3 {
                            let s = strides[axis];
                            let hi = if i / s % dims[axis] + 1 < dims[axis] {
                                i + s
                            } else {
                                i
                            };
                            let expected = fields[axis][i] + (phi[hi] - phi[i]) / spacing[axis];
                            assert!(
                                (got[axis][i] - expected).abs() < 1e-6,
                                "step {step} cell {i} axis {axis}"
                            );
                        }
                    }
                    phi = (0..n)
                        .map(|i| {
                            let mut sum = before[i];
                            for axis in 0..3 {
                                let s = strides[axis];
                                let x = i / s % dims[axis];
                                let lo = if x == 0 { i } else { i - s };
                                let hi = if x + 1 == dims[axis] { i } else { i + s };
                                sum += (phi[lo] + phi[hi]) / spacing[axis].powi(2);
                            }
                            sum / diagonal
                        })
                        .collect();
                }
                let mut got = fields.clone();
                let [u, v, w] = &mut got;
                let us =
                    gpu.damp_divergence_3d(d, nx, ny, nz, spacing[0], spacing[2], u, v, w, 41)?;
                assert!(us > 0.);
                let after = divergence(&got, dims, spacing);
                assert!(norm(&after) <= 0.15 * norm(&before) + 1e-6);
                assert!(
                    gpu.damp_divergence_3d(d, nx, ny, nz, 1., 1., &mut [], &mut [], &mut [], 1)
                        .is_err()
                );
            }
            Ok(())
        })
    }

    fn observations(side: usize) -> Vec<GpuSuperOb> {
        let mut seed = 42u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32
        };
        (0..10000)
            .map(|id| GpuSuperOb {
                ix: random() * (side - 1) as f32,
                iy: random() * (side - 1) as f32,
                iz: random() * 48.,
                kind: id % 3,
                innov: random() * 20. - 10.,
                ..OB
            })
            .collect()
    }

    #[test]
    fn consumer_vram_budget() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            let mut out = gpu.run_cressman_3d(d, 240, 240, 49, &observations(240), 8., 3.)?;
            let mut w = vec![0.; 240 * 240 * 49];
            gpu.damp_divergence_3d(
                d,
                240,
                240,
                49,
                1000.,
                500.,
                &mut out.u_inc,
                &mut out.v_inc,
                &mut w,
                4,
            )?;
            println!("240x240x49 peak {:.2} MiB", gpu.peak_vram_mb());
            assert!((240 * 240 * 49 * 24..512_000_000).contains(&gpu.peak_vram_bytes));
            Ok(())
        })
    }

    #[test]
    #[ignore = "RTX 3080 release benchmark, run separately with --ignored --nocapture"]
    fn benchmark_rtx_3080() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            let name = d.device_name(d.device_get(0)?)?;
            let obs = observations(256);
            let mut w = vec![0.; 256 * 256 * 49];
            for (rh, rz) in [(4., 2.), (8., 3.)] {
                let mut localization = [0.; 9];
                let mut projection = [0.; 9];
                for i in 0..=9 {
                    w.fill(0.);
                    let start = Instant::now();
                    let mut out = gpu.run_cressman_3d(d, 256, 256, 49, &obs, rh, rz)?;
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    let us = gpu.damp_divergence_3d(
                        d,
                        256,
                        256,
                        49,
                        1000.,
                        500.,
                        &mut out.u_inc,
                        &mut out.v_inc,
                        &mut w,
                        20,
                    )?;
                    if i > 0 {
                        localization[i - 1] = ms;
                        projection[i - 1] = us / 1e3;
                    }
                }
                localization.sort_by(f64::total_cmp);
                projection.sort_by(f64::total_cmp);
                println!(
                    "{name} 256x256x49, 10000 obs, radii ({rh},{rz}), median including transfers: Cressman {:.3} ms, 20 sweeps + gradient {:.3} ms, peak {:.2} MiB",
                    localization[4],
                    projection[4],
                    gpu.peak_vram_mb()
                );
            }
            Ok(())
        })
    }
}
