//! GPU dynamic pressure and single-channel Barnes objective analysis.
//! Bind the owning CUDA context before construction and calls. Destroy this
//! workspace before tearing down that context. Times include uploads, all
//! kernels and synchronous readback, excluding module creation.

use crate::driver::{CUcontext, CUdeviceptr, CUfunction, CUmodule, CudaDriver, CudaError};
use std::{ffi::c_void, ptr, time::Instant};

const PTX: &str = include_str!("sota_meso.ptx");
const BLOCK: u32 = 128;
// PTX indexes individual fields in u32 words. Leave space for the
// odd-width checkerboard padding and bound all host layout arithmetic.
const MAX_CELLS: usize = {
    let index_limit = (u32::MAX / 2) as usize;
    let byte_limit = usize::MAX / (8 * size_of::<f32>());
    if index_limit < byte_limit {
        index_limit
    } else {
        byte_limit
    }
};

fn invalid(message: &str) -> CudaError {
    CudaError::InvalidArgument(message.into())
}

fn arg<T>(value: &T) -> *mut c_void {
    ptr::from_ref(value).cast_mut().cast()
}

fn grid_size(nx: usize, ny: usize, nz: usize) -> Result<usize, CudaError> {
    nx.checked_mul(ny)
        .and_then(|n| n.checked_mul(nz))
        .filter(|&n| n > 0 && n <= MAX_CELLS && ny <= 65535 && nz <= 65535)
        .ok_or_else(|| invalid("invalid or oversized mesoanalysis grid"))
}

fn inverse(x: f32) -> Result<f32, CudaError> {
    let inv = x.recip();
    if x > 0.0 && (inv * inv).is_normal() {
        Ok(inv)
    } else {
        Err(invalid("invalid mesoanalysis scale"))
    }
}

/// Coordinates and spacings in a common east/north tangent plane in km.
/// The caller can use the CPU spacing estimate for kappa. Gamma is the
/// ratio of second to first horizontal squared length scales.
#[derive(Clone, Copy, Debug)]
pub struct BarnesGrid {
    pub origin_km: [f32; 2],
    pub spacing_km: [f32; 2],
    pub kappa_km2: f32,
    pub gamma: f32,
    pub max_radius_km: f32,
    pub flow_stretch: f32,
    pub terrain_scale_m: f32,
}

/// One finite, quality-controlled scalar observation. Flow is in m/s.
#[derive(Clone, Copy, Debug)]
pub struct BarnesStation {
    pub ox: f32,
    pub oy: f32,
    pub oz_elev: f32,
    pub value: f32,
    pub ux_flow: f32,
    pub uy_flow: f32,
}

impl BarnesStation {
    fn pack(self, stretch: f32) -> Result<[f32; 6], CudaError> {
        let Self {
            ox,
            oy,
            oz_elev,
            value,
            ux_flow: u,
            uy_flow: v,
        } = self;
        if ![ox, oy, oz_elev, value, u, v]
            .into_iter()
            .all(f32::is_finite)
        {
            return Err(invalid("non-finite Barnes station"));
        }
        let speed2 = u * u + v * v;
        let scale = if speed2 >= 0.25 {
            ((1.0 - stretch.recip().powi(2)) / speed2).sqrt()
        } else {
            0.0
        };
        Ok([ox, oy, oz_elev, value, u * scale, v * scale])
    }
}

// The shared driver has no current-context getter. Retain the library for
// the full lifetime of the additional CUDA symbol.
struct Context {
    _lib: libloading::Library,
    get: unsafe extern "C" fn(*mut CUcontext) -> i32,
    owner: CUcontext,
}

impl Context {
    fn capture(driver: &CudaDriver) -> Result<Self, CudaError> {
        #[cfg(windows)]
        let names = ["nvcuda.dll"];
        #[cfg(not(windows))]
        let names = ["libcuda.so.1", "libcuda.so", "libcuda.dylib"];
        let lib = names
            .iter()
            .find_map(|name| {
                // SAFETY: reopen the platform library already loaded by CudaDriver.
                unsafe { libloading::Library::new(name) }.ok()
            })
            .ok_or_else(|| invalid("cannot retain the CUDA driver"))?;
        // SAFETY: CUresult cuCtxGetCurrent(CUcontext*), retained by _lib.
        let get = *unsafe { lib.get(b"cuCtxGetCurrent\0") }.map_err(|e| CudaError::SymbolLoad {
            symbol: "cuCtxGetCurrent".into(),
            message: e.to_string(),
        })?;
        let mut context = Self {
            _lib: lib,
            get,
            owner: ptr::null_mut(),
        };
        context.owner = context.current(driver)?;
        if context.owner.is_null() {
            return Err(invalid("mesoanalysis requires a current CUDA context"));
        }
        Ok(context)
    }

    fn current(&self, driver: &CudaDriver) -> Result<CUcontext, CudaError> {
        let mut ctx = ptr::null_mut();
        // SAFETY: ctx is a writable CUcontext handle.
        driver.check("cuCtxGetCurrent", unsafe { (self.get)(&mut ctx) })?;
        Ok(ctx)
    }
}

/// One shared grow-only CUDA allocation. An explicit destroy is idempotent.
/// Drop also handles early returns, including failed function lookup.
pub struct SotaMesoGpu {
    context: Context,
    // Resolve the cleanup API before acquiring any device resources. Drop
    // can then run even if the caller's driver has already gone away.
    cleanup: Option<CudaDriver>,
    module: CUmodule,
    rhs: CUfunction,
    sweep: CUfunction,
    extract: CUfunction,
    barnes: CUfunction,
    base: CUdeviceptr,
    capacity: usize,
    peak_bytes: usize,
}

impl SotaMesoGpu {
    pub fn new(driver: &CudaDriver) -> Result<Self, CudaError> {
        let context = Context::capture(driver)?;
        let mut gpu = Self {
            context,
            cleanup: Some(CudaDriver::load()?),
            module: driver.module_load_ptx(PTX)?,
            rhs: ptr::null_mut(),
            sweep: ptr::null_mut(),
            extract: ptr::null_mut(),
            barnes: ptr::null_mut(),
            base: 0,
            capacity: 0,
            peak_bytes: 0,
        };
        gpu.rhs = driver.module_get_function(gpu.module, "sota_dyn_pressure_rhs_3d")?;
        gpu.sweep = driver.module_get_function(gpu.module, "sota_poisson_rb_3d")?;
        gpu.extract = driver.module_get_function(gpu.module, "sota_extract_vppgf_2d")?;
        gpu.barnes = driver.module_get_function(gpu.module, "sota_barnes_pass_2d")?;
        Ok(gpu)
    }

    fn reserve(&mut self, driver: &CudaDriver, words: usize) -> Result<CUdeviceptr, CudaError> {
        if self.module.is_null() || self.context.current(driver)? != self.context.owner {
            return Err(invalid("destroyed mesoanalysis workspace or wrong context"));
        }
        let bytes = words
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("mesoanalysis workspace size overflow"))?
            .max(16);
        if bytes > self.capacity {
            // Never have both old and new allocations resident during growth.
            driver.mem_free(self.base)?;
            self.base = 0;
            self.capacity = 0;
            self.base = driver.mem_alloc(bytes)?;
            self.capacity = bytes;
            self.peak_bytes = self.peak_bytes.max(bytes);
        }
        Ok(self.base)
    }

    /// Peak device buffer allocation in decimal MB, including padding and
    /// scratch space. Excludes CUDA context, allocator and JIT overhead.
    pub fn peak_vram_mb(&self) -> f32 {
        self.peak_bytes as f32 / 1_000_000.0
    }

    /// Return the maximum signed upward dynamic acceleration in 0.01 m/s^2
    /// at levels 500..=3000 m AGL and elapsed microseconds. Inputs are finite
    /// collocated `[z][y][x]` SI fields, rho > 0, uniform spacings in metres
    /// and z(k) = k * dz. Destagger and vertically remap native WRF first.
    ///
    /// Each iteration is one red and one black sweep (omega 1.65) starting
    /// from zero pressure. Zero normal flux requires subtracting the domain
    /// mean RHS. The pressure datum cancels in the gradient. Iteration count
    /// controls the accuracy/cost tradeoff, without a convergence guarantee.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_vppgf_3d(
        &mut self,
        driver: &CudaDriver,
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
        let start = Instant::now();
        let n = grid_size(nx, ny, nz)?;
        if nx < 2
            || ny < 2
            || nz < 2
            || iterations == 0
            || [u, v, w, rho].iter().any(|f| f.len() != n)
        {
            return Err(invalid(
                "invalid pressure dimensions, fields or sweep count",
            ));
        }
        let (ix, iy, iz) = (inverse(dx)?, inverse(dy)?, inverse(dz)?);
        let first = (500.0 / dz).ceil() as u32;
        let last = ((3000.0 / dz).floor() as u32).min(nz as u32 - 1);
        if first == 0 || first > last {
            return Err(invalid("no levels between 500 and 3000 m AGL"));
        }

        // u,v,w,rho followed by two colour planes each for B and P and
        // one aligned f64 sum. Reuse u for the extracted grid.
        let span = nx.div_ceil(2) * ny * nz;
        let base = self.reserve(driver, 4 * n + 4 * span + 2)?;
        let stride = 4 * n as u64;
        let half = 4 * span as u64;
        let (du, dv, dw, dr) = (base, base + stride, base + 2 * stride, base + 3 * stride);
        let b = base + 4 * stride;
        let p = b + 2 * half;
        let total = p + 2 * half;
        for (dst, src) in [(du, u), (dv, v), (dw, w), (dr, rho)] {
            driver.memcpy_htod(dst, src)?;
        }
        driver.memset_d32(p, 0, 2 * span + 2)?;
        let mut result = vec![0.0f32; nx * ny];
        let (nx, ny, nz) = (nx as u32, ny as u32, nz as u32);
        let block = (BLOCK, 1, 1);
        let grid = (nx.div_ceil(BLOCK), ny, nz);
        let rb = (nx.div_ceil(2 * BLOCK), ny, nz);
        let (ax, ay, az) = (ix * ix, iy * iy, iz * iz);
        let inv_n = (n as f32).recip();
        let scale = 50.0 * iz;

        // SAFETY: arguments match the four/eight-byte PTX parameters. Checked
        // dimensions fit u32 indexing and all six fields stay live through
        // synchronous readback. Default-stream ordering separates colours.
        unsafe {
            driver.launch_kernel(
                self.rhs,
                grid,
                block,
                0,
                &mut [
                    arg(&du),
                    arg(&dv),
                    arg(&dw),
                    arg(&dr),
                    arg(&b),
                    arg(&total),
                    arg(&nx),
                    arg(&ny),
                    arg(&nz),
                    arg(&ix),
                    arg(&iy),
                    arg(&iz),
                ],
            )?;
            for _ in 0..iterations {
                for color in 0..2u32 {
                    let offset = u64::from(color) * half;
                    let (here, other, forcing) = (p + offset, p + half - offset, b + offset);
                    driver.launch_kernel(
                        self.sweep,
                        rb,
                        block,
                        0,
                        &mut [
                            arg(&here),
                            arg(&other),
                            arg(&forcing),
                            arg(&total),
                            arg(&nx),
                            arg(&ny),
                            arg(&nz),
                            arg(&color),
                            arg(&ax),
                            arg(&ay),
                            arg(&az),
                            arg(&inv_n),
                        ],
                    )?;
                }
            }
            driver.launch_kernel(
                self.extract,
                (grid.0, ny, 1),
                block,
                0,
                &mut [
                    arg(&p),
                    arg(&dr),
                    arg(&du),
                    arg(&nx),
                    arg(&ny),
                    arg(&nz),
                    arg(&first),
                    arg(&last),
                    arg(&scale),
                ],
            )?;
        }
        driver.memcpy_dtoh(&mut result, du)?;
        if !result.iter().all(|x| x.is_finite()) {
            return Err(invalid(
                "invalid velocity, density or non-finite pressure solution",
            ));
        }
        Ok((result, start.elapsed().as_secs_f64() * 1e6))
    }

    /// Return a complete two-pass analysis `[y][x]` and elapsed microseconds.
    /// Supply one terrain elevation (m) per pixel. Stations outside the grid
    /// are allowed. Pixels beyond all station cutoffs are NaN. Flow below
    /// 0.5 m/s is isotropic. Terrain weighting is unchanged in pass two.
    pub fn barnes_pass_2d(
        &mut self,
        driver: &CudaDriver,
        nx: usize,
        ny: usize,
        obs: &[BarnesStation],
        terrain_m: &[f32],
        grid: BarnesGrid,
    ) -> Result<(Vec<f32>, f64), CudaError> {
        let start = Instant::now();
        let area = grid_size(nx, ny, 1)?;
        let count = obs.len();
        let [x0, y0] = grid.origin_km;
        let [dx, dy] = grid.spacing_km;
        let ik = inverse(grid.kappa_km2)?;
        let ig = inverse(grid.gamma)?;
        let ih = inverse(grid.terrain_scale_m)?;
        let r2 = grid.max_radius_km.powi(2);
        if count == 0
            || count > MAX_CELLS
            || terrain_m.len() != area
            || grid.gamma > 1.0
            || grid.flow_stretch < 1.0
            || grid.max_radius_km <= 0.0
            || !r2.is_normal()
            || dx <= 0.0
            || dy <= 0.0
            || ![x0, y0, dx, dy, grid.flow_stretch]
                .into_iter()
                .all(f32::is_finite)
        {
            return Err(invalid(
                "invalid Barnes grid, stations or kernel parameters",
            ));
        }
        let base = self.reserve(driver, 7 * count + 2 * area)?;
        let residual = base + 24 * count as u64;
        let dem = residual + 4 * count as u64;
        let out = dem + 4 * area as u64;
        let packed = obs
            .iter()
            .map(|s| s.pack(grid.flow_stretch))
            .collect::<Result<Vec<_>, _>>()?;
        driver.memcpy_htod(base, &packed)?;
        driver.memcpy_htod(dem, terrain_m)?;
        let mut result = vec![0.0f32; area];
        let (nx, ny, count) = (nx as u32, ny as u32, count as u32);
        for (stage, width, height) in [(0u32, count, 1), (1, nx, ny)] {
            // SAFETY: six f32s per aligned record, one residual per station
            // and one elevation/output per cell. Launch 1 finishes writing
            // residuals before launch 2 can read them on the default stream.
            unsafe {
                driver.launch_kernel(
                    self.barnes,
                    (width.div_ceil(BLOCK), height, 1),
                    (BLOCK, 1, 1),
                    0,
                    &mut [
                        arg(&base),
                        arg(&residual),
                        arg(&dem),
                        arg(&out),
                        arg(&nx),
                        arg(&count),
                        arg(&stage),
                        arg(&x0),
                        arg(&y0),
                        arg(&dx),
                        arg(&dy),
                        arg(&ik),
                        arg(&ig),
                        arg(&r2),
                        arg(&ih),
                    ],
                )?;
            }
        }
        driver.memcpy_dtoh(&mut result, out)?;
        Ok((result, start.elapsed().as_secs_f64() * 1e6))
    }

    /// Release buffers and module, restoring the caller's current context.
    /// A failed release retains its handle so cleanup can be retried.
    pub fn destroy(&mut self, driver: &CudaDriver) -> Result<(), CudaError> {
        if self.module.is_null() && self.base == 0 {
            return Ok(());
        }
        let previous = self.context.current(driver)?;
        if previous != self.context.owner {
            driver.ctx_set_current(self.context.owner)?;
        }
        let free = driver.mem_free(self.base);
        if free.is_ok() {
            self.base = 0;
            self.capacity = 0;
        }
        let unload = driver.module_unload(self.module);
        if unload.is_ok() {
            self.module = ptr::null_mut();
        }
        let restore = if previous != self.context.owner {
            driver.ctx_set_current(previous)
        } else {
            Ok(())
        };
        free.and(unload).and(restore)
    }
}

impl Drop for SotaMesoGpu {
    fn drop(&mut self) {
        if (!self.module.is_null() || self.base != 0)
            && let Some(driver) = self.cleanup.take()
        {
            let _ = self.destroy(&driver);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_gpu(
        f: impl FnOnce(&CudaDriver, &mut SotaMesoGpu) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let d = CudaDriver::load()?;
        d.init()?;
        let dev = d.device_get(0)?;
        struct Guard<'a>(&'a CudaDriver, CUcontext);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let _ = self.0.ctx_destroy(self.1);
            }
        }
        let _ctx = Guard(&d, d.ctx_create(dev)?);
        let mut gpu = SotaMesoGpu::new(&d)?;
        f(&d, &mut gpu)
    }

    const GRID: BarnesGrid = BarnesGrid {
        origin_km: [-120., -120.],
        spacing_km: [1., 1.],
        kappa_km2: 400.,
        gamma: 0.25,
        max_radius_km: 250.,
        flow_stretch: 1.35,
        terrain_scale_m: 400.,
    };

    #[test]
    fn rejects_invalid_sizes_and_scales() {
        for dims in [
            (0, 1, 1),
            (usize::MAX, 2, 1),
            (1, 65536, 1),
            (65536, 65535, 2),
        ] {
            assert!(grid_size(dims.0, dims.1, dims.2).is_err());
        }
        for x in [0., -1., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(inverse(x).is_err());
        }
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn rankine_vortex() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            let (nx, ny, nz) = (240, 240, 49);
            let n = nx * ny * nz;
            let mut u = vec![0.; n];
            let mut v = vec![0.; n];
            let w = vec![0.; n];
            let rho = vec![1.1; n];
            for k in 0..nz {
                let speed = 35.0 * (-((k as f32 * 250. - 3500.) / 1100.).powi(2)).exp();
                for j in 0..ny {
                    for i in 0..nx {
                        let x = (i as f32 - 120.) * 1000.;
                        let y = (j as f32 - 120.) * 1000.;
                        let spin = speed * 4000. / (x * x + y * y).max(4000. * 4000.);
                        let idx = (k * ny + j) * nx + i;
                        u[idx] = -spin * y;
                        v[idx] = spin * x;
                    }
                }
            }
            let mut times = Vec::new();
            for _ in 0..11 {
                let (out, us) =
                    gpu.compute_vppgf_3d(d, nx, ny, nz, &u, &v, &w, &rho, 1000., 1000., 250., 24)?;
                let center = out[120 * nx + 120];
                assert!(center > 0.0 && center > out[0]);
                if times.is_empty() {
                    eprintln!(
                        "Rankine centre = {center}, peak = {} MB",
                        gpu.peak_vram_mb()
                    );
                }
                times.push(us);
            }
            assert_eq!(gpu.peak_bytes, 24 * n + 8);
            eprintln!("Rankine 24 sweeps (us): {times:?}");
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn odd_grid_pressure_matches_unpacked_stencil() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            // Mix all nine partial derivatives, unequal spacings, variable
            // density, a nonzero source mean and a lid inside the layer.
            let (nx, ny, nz) = (9, 7, 8);
            let area = nx * ny;
            let n = area * nz;
            let mut u = vec![0.; n];
            let mut v = u.clone();
            let mut w = u.clone();
            let mut rho = u.clone();
            for t in 0..n {
                let (x, y, z) = ((t % nx) as f32, (t / nx % ny) as f32, (t / area) as f32);
                u[t] = x * z + 0.3 * y * y;
                v[t] = -x * y + 0.25 * z * z;
                w[t] = 0.1 * x * x - y * z;
                rho[t] = 1.2 - 0.03 * z + 0.001 * x;
            }
            let (out, _) =
                gpu.compute_vppgf_3d(d, nx, ny, nz, &u, &v, &w, &rho, 700., 900., 400., 12)?;
            let axes = |t: usize| {
                [
                    (t % nx, nx, 1, 700.0_f64),
                    (t / nx % ny, ny, nx, 900.0_f64),
                    (t / area, nz, area, 400.0_f64),
                ]
            };
            let mut rhs = vec![0.; n];
            for t in 0..n {
                let mut gradient = [[0.0; 3]; 3];
                for (row, f) in gradient.iter_mut().zip([&u, &v, &w]) {
                    for (g, (i, len, step, h)) in row.iter_mut().zip(axes(t)) {
                        let a = if i > 0 { t - step } else { t };
                        let b = if i + 1 < len { t + step } else { t };
                        *g = (f[b] as f64 - f[a] as f64) / (h * ((b - a) / step) as f64);
                    }
                }
                for (i, row) in gradient.iter().enumerate() {
                    for (j, &derivative) in row.iter().enumerate() {
                        rhs[t] -= rho[t] as f64 * derivative * gradient[j][i];
                    }
                }
            }
            let mean = rhs.iter().sum::<f64>() / n as f64;
            let mut p = vec![0.; n];
            for _ in 0..12 {
                for color in 0..2 {
                    for t in 0..n {
                        if (t % nx + t / nx % ny + t / area) % 2 != color {
                            continue;
                        }
                        let mut diag = 0.;
                        let mut sum = mean - rhs[t];
                        for (i, len, step, h) in axes(t) {
                            let a = 1. / (h * h);
                            if i > 0 {
                                sum += a * p[t - step];
                                diag += a;
                            }
                            if i + 1 < len {
                                sum += a * p[t + step];
                                diag += a;
                            }
                        }
                        p[t] += 1.65 * (sum / diag - p[t]);
                    }
                }
            }
            let mut worst = 0_f64;
            for i in 0..area {
                let expected = (2..nz)
                    .map(|k| {
                        let dp = p[i + (k - 1) * area] - p[i + (k + 1).min(nz - 1) * area];
                        100. * dp / (800. * rho[i + k * area] as f64)
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                worst = worst.max((expected - out[i] as f64).abs());
            }
            eprintln!("Pressure maximum absolute error = {worst}");
            assert!(worst < 1e-4);
            rho[n - 1] = 0.;
            assert!(
                gpu.compute_vppgf_3d(d, nx, ny, nz, &u, &v, &w, &rho, 700., 900., 400., 1)
                    .is_err()
            );
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn sparse_analysis_reuse_and_teardown() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            let station = BarnesStation {
                ox: 100.,
                oy: -120.,
                oz_elev: 0.,
                value: 15.,
                ux_flow: 0.,
                uy_flow: 0.,
            };
            let sample =
                |gpu: &mut SotaMesoGpu| gpu.barnes_pass_2d(d, 1, 1, &[station], &[0.], GRID);
            // Both unshifted exponentials underflow, but the site is in range.
            assert_eq!(sample(gpu)?.0, [15.]);
            let missing = BarnesGrid {
                max_radius_km: 1.,
                ..GRID
            };
            assert!(
                gpu.barnes_pass_2d(d, 2, 1, &[station], &[0.; 2], missing)?
                    .0[0]
                    .is_nan()
            );
            let base = gpu.base;
            assert_eq!(gpu.peak_bytes, 44);
            sample(gpu)?;
            assert_eq!(gpu.base, base);
            let other = d.ctx_create(d.device_get(0)?)?;
            assert!(sample(gpu).is_err());
            gpu.destroy(d)?;
            assert_eq!(gpu.context.current(d)?, other);
            d.ctx_destroy(other)?;
            d.ctx_set_current(gpu.context.owner)?;
            gpu.destroy(d)?;
            assert!(gpu.module.is_null() && gpu.base == 0);
            assert!(sample(gpu).is_err());
            Ok(())
        })
    }

    // Independent f64 reference, using rotated axes instead of the projected
    // squared-distance expression used in PTX.
    fn weight(s: &BarnesStation, x: f64, y: f64, z: f64, gamma: f64) -> f64 {
        let (dx, dy) = (x - s.ox as f64, y - s.oy as f64);
        if dx * dx + dy * dy > (GRID.max_radius_km as f64).powi(2) {
            return 0.;
        }
        let (u, v) = (s.ux_flow as f64, s.uy_flow as f64);
        let speed = u.hypot(v);
        let h = if speed < 0.5 {
            dx * dx + dy * dy
        } else {
            ((dx * u + dy * v) / (speed * GRID.flow_stretch as f64)).powi(2)
                + ((dy * u - dx * v) / speed).powi(2)
        };
        let t = (z - s.oz_elev as f64) / GRID.terrain_scale_m as f64;
        (-h / (GRID.kappa_km2 as f64 * gamma) - t * t).exp()
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn barnes_dryline() -> Result<(), CudaError> {
        with_gpu(|d, gpu| {
            let terrain = |x: f32, y: f32| 500. - 2. * x + 80. * (y / 20.).sin();
            let sites: Vec<_> = (0..200)
                .map(|i| {
                    let x = (i % 20) as f32 * 12.75 - 121.25;
                    let y = (i / 20) as f32 * 24.5 - 109.75;
                    BarnesStation {
                        ox: x,
                        oy: y,
                        oz_elev: terrain(x, y),
                        value: 52. + 19. * ((x + 0.15 * y) / 4.).tanh(),
                        ux_flow: if i % 17 == 0 { 0. } else { 8. },
                        uy_flow: 0.05 * y,
                    }
                })
                .collect();
            let dem: Vec<_> = (0..240 * 240)
                .map(|i| terrain((i % 240) as f32 - 120., (i / 240) as f32 - 120.))
                .collect();
            let mut times = Vec::new();
            let mut out = Vec::new();
            for _ in 0..11 {
                let (field, us) = gpu.barnes_pass_2d(d, 240, 240, &sites, &dem, GRID)?;
                times.push(us);
                out = field;
            }
            eprintln!("Barnes two passes (us): {times:?}");
            let residual: Vec<_> = sites
                .iter()
                .map(|s| {
                    let mut sum = 0.;
                    let mut ws = 0.;
                    for t in &sites {
                        let w = weight(t, s.ox as f64, s.oy as f64, s.oz_elev as f64, 1.);
                        sum += w * t.value as f64;
                        ws += w;
                    }
                    s.value as f64 - sum / ws
                })
                .collect();
            let mut worst = 0.0_f64;
            for (i, &z) in dem.iter().enumerate() {
                let (x, y) = ((i % 240) as f64 - 120., (i / 240) as f64 - 120.);
                let (mut a, mut b, mut aw, mut bw) = (0., 0., 0., 0.);
                for (s, &r) in sites.iter().zip(&residual) {
                    let w1 = weight(s, x, y, z as f64, 1.);
                    let w2 = weight(s, x, y, z as f64, GRID.gamma as f64);
                    a += w1 * s.value as f64;
                    b += w2 * r;
                    aw += w1;
                    bw += w2;
                }
                assert!(out[i].is_finite());
                worst = worst.max((out[i] as f64 - (a / aw + b / bw)).abs());
            }
            eprintln!("Barnes maximum absolute error = {worst}");
            assert!(worst < 1e-4);
            Ok(())
        })
    }
}
