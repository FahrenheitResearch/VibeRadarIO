//! Low-level vorticity budgets and neighborhood exceedance probabilities.
//! Bind the owning CUDA context before construction and each computation.
//! Destroy or drop the workspace before destroying that context. Timings
//! are wall-clock microseconds including transfers and synchronous readback.

use crate::driver::{CUcontext, CUdeviceptr, CUfunction, CUmodule, CudaDriver, CudaError};
use std::{ffi::c_void, ptr, time::Instant};

const PTX: &str = include_str!("vorticity_ptx.ptx");
const BLOCK: u32 = 128;

fn invalid(message: &str) -> CudaError {
    CudaError::InvalidArgument(message.into())
}

fn arg<T>(value: &T) -> *mut c_void {
    ptr::from_ref(value).cast_mut().cast()
}

fn cells(nx: usize, ny: usize, nz: usize) -> Result<usize, CudaError> {
    // Bound signed reflection periods, PTX indices and host byte counts.
    nx.checked_mul(ny)
        .and_then(|n| n.checked_mul(nz))
        .filter(|&n| n > 0 && n <= i32::MAX as usize / 2 && n <= usize::MAX / 28)
        .ok_or_else(|| invalid("empty or oversized CUDA grid"))
}

fn launch_size(n: usize) -> (u32, u32, u32) {
    ((n as u32).div_ceil(BLOCK), 1, 1)
}

// A whole-volume upload is expensive on PCIe. Discard only a suffix proven
// to lie above the layer, retaining the next plane for the upper stencil
// and at least three (when available) for the one-sided bottom derivative.
// The bitwise reduction vectorizes and makes no monotonicity assumption.
fn upload_levels(z: &[f32], plane: usize) -> usize {
    let levels = z.len() / plane;
    let highest = z.chunks_exact(plane).rposition(|layer| {
        layer
            .iter()
            .fold(0u32, |hit, &h| hit | u32::from(h <= 2000.0))
            != 0
    });
    (highest.unwrap_or(0) + 2).max(3).min(levels)
}

// Height-remapped volumes often repeat one height across each entire
// plane. Only compress exact matches. Stop at the first nonuniform plane.
fn height_profile(z: &[f32], plane: usize) -> Option<Vec<f32>> {
    z.chunks_exact(plane)
        .map(|layer| {
            let height = layer[0];
            let mismatch = layer
                .iter()
                .fold(0u32, |diff, &h| diff | (height.to_bits() ^ h.to_bits()));
            (mismatch == 0).then_some(height)
        })
        .collect()
}

// The shared CUDA table doesn't expose cuCtxGetCurrent. Hold its library
// handle alongside the function pointer for the entire workspace lifetime.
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
                // SAFETY: reopen the platform CUDA library loaded by CudaDriver.
                unsafe { libloading::Library::new(name) }.ok()
            })
            .ok_or_else(|| invalid("cannot retain CUDA library"))?;
        // SAFETY: CUresult cuCtxGetCurrent(CUcontext*), kept live by _lib.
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
            return Err(invalid("vorticity workspace needs a current context"));
        }
        Ok(context)
    }

    fn current(&self, driver: &CudaDriver) -> Result<CUcontext, CudaError> {
        let mut ctx = ptr::null_mut();
        // SAFETY: ctx is writable storage for one CUcontext.
        driver.check("cuCtxGetCurrent", unsafe { (self.get)(&mut ctx) })?;
        Ok(ctx)
    }
}

/// Reusable, context-bound workspace. Both diagnostics share a single
/// allocation. Function lookup failures and early exits are covered by Drop.
pub struct VorticityGpu {
    context: Context,
    cleanup: Option<CudaDriver>,
    module: CUmodule,
    budget: CUfunction,
    dilate: CUfunction,
    gaussian: CUfunction,
    base: CUdeviceptr,
    capacity: usize,
    peak: usize,
}

impl VorticityGpu {
    pub fn new(driver: &CudaDriver) -> Result<Self, CudaError> {
        let mut gpu = Self {
            context: Context::capture(driver)?,
            cleanup: Some(CudaDriver::load()?),
            module: driver.module_load_ptx(PTX)?,
            budget: ptr::null_mut(),
            dilate: ptr::null_mut(),
            gaussian: ptr::null_mut(),
            base: 0,
            capacity: 0,
            peak: 0,
        };
        gpu.budget = driver.module_get_function(gpu.module, "vort_tilt_stretch_0_2km")?;
        gpu.dilate = driver.module_get_function(gpu.module, "prob_nmep_dilate_2d")?;
        gpu.gaussian = driver.module_get_function(gpu.module, "prob_gauss_sep_1d")?;
        Ok(gpu)
    }

    fn reserve(&mut self, driver: &CudaDriver, words: usize) -> Result<CUdeviceptr, CudaError> {
        if self.module.is_null() || self.context.current(driver)? != self.context.owner {
            return Err(invalid("destroyed vorticity workspace or wrong context"));
        }
        let bytes = (words * size_of::<f32>()).max(16);
        if bytes > self.capacity {
            driver.mem_free(self.base)?;
            self.base = 0;
            self.capacity = 0;
            self.base = driver.mem_alloc(bytes)?;
            self.capacity = bytes;
            self.peak = self.peak.max(bytes);
        }
        Ok(self.base)
    }

    /// Peak device buffer size in decimal MB, excluding driver/JIT overhead.
    pub fn peak_vram_mb(&self) -> f32 {
        self.peak as f32 / 1_000_000.0
    }

    /// Algebraic column maxima of tilting and stretching (1e-5 s^-2 units)
    /// and relative vertical vorticity (s^-1), followed by elapsed us.
    ///
    /// Supply finite collocated `[level][y][x]` winds in m/s and heights in
    /// metres AGL, increasing upward. Axes x and y point east and north.
    /// Horizontal derivatives correct for slopes in the supplied AGL field.
    /// For constant MSL height over relief, supply ground elevations via
    /// [Self::compute_vort_tilt_stretch_with_terrain]. Vertical derivatives
    /// use a three-point quadratic on uneven levels (one-sided at the ends)
    /// or a secant for two levels. Skip unordered vertical stencils and
    /// levels outside 0..=2000 m. Empty columns yield zeros. Each dimension
    /// must have at least two cells.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn compute_vort_tilt_stretch(
        &mut self,
        driver: &CudaDriver,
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
        self.compute_vort_tilt_stretch_with_terrain(
            driver, nx, ny, nz, u, v, w, z_agl, None, dx_m, f_coriolis,
        )
    }

    /// As [Self::compute_vort_tilt_stretch], adding optional `[y][x]`
    /// terrain elevations in metres MSL to the horizontal slope correction.
    /// The 2 km cutoff always uses AGL.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn compute_vort_tilt_stretch_with_terrain(
        &mut self,
        driver: &CudaDriver,
        nx: usize,
        ny: usize,
        nz: usize,
        u: &[f32],
        v: &[f32],
        w: &[f32],
        z_agl: &[f32],
        terrain_m: Option<&[f32]>,
        dx_m: f32,
        f_coriolis: f32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, f64), CudaError> {
        let start = Instant::now();
        let n = cells(nx, ny, nz)?;
        let inv_dx = dx_m.recip();
        if nx < 2
            || ny < 2
            || nz < 2
            || [u, v, w, z_agl].iter().any(|a| a.len() != n)
            || terrain_m.is_some_and(|t| t.len() != nx * ny)
            || !(dx_m > 0.0 && inv_dx.is_normal() && f_coriolis.is_finite())
        {
            return Err(invalid(
                "invalid vorticity fields, dimensions, spacing or Coriolis parameter",
            ));
        }
        let plane = nx * ny;
        let levels = upload_levels(z_agl, plane);
        let count = plane * levels;
        let profile = height_profile(&z_agl[..count], plane);
        let uniform_z = u32::from(profile.is_some());
        let heights = profile.as_deref().unwrap_or(&z_agl[..count]);
        let base = self.reserve(
            driver,
            3 * count + heights.len() + 3 * plane + terrain_m.map_or(0, <[f32]>::len),
        )?;
        let volume_bytes = 4 * count as u64;
        let plane_bytes = 4 * plane as u64;
        let [du, dv, dw, dz] = [0, 1, 2, 3].map(|i| base + i * volume_bytes);
        let dt = dz + 4 * heights.len() as u64;
        let ds = dt + plane_bytes;
        let dc = ds + plane_bytes;
        let ground = if let Some(terrain) = terrain_m {
            let dst = dc + plane_bytes;
            driver.memcpy_htod(dst, terrain)?;
            dst
        } else {
            0
        };
        driver.memcpy_htod(dz, heights)?;
        for (dst, field) in [(du, u), (dv, v), (dw, w)] {
            driver.memcpy_htod(dst, &field[..count])?;
        }
        // SAFETY: PTX parameters match these live u64/u32/f32 values.
        // Uploaded volumes include every referenced neighbor. All writes
        // target disjoint planes in the allocation held through readback.
        unsafe {
            driver.launch_kernel(
                self.budget,
                launch_size(plane),
                (BLOCK, 1, 1),
                0,
                &mut [
                    arg(&du),
                    arg(&dv),
                    arg(&dw),
                    arg(&dz),
                    arg(&dt),
                    arg(&ds),
                    arg(&dc),
                    arg(&(nx as u32)),
                    arg(&(ny as u32)),
                    arg(&(levels as u32)),
                    arg(&inv_dx),
                    arg(&f_coriolis),
                    arg(&ground),
                    arg(&uniform_z),
                ],
            )?;
        }
        let mut tilt = vec![0.0f32; plane];
        let mut stretch = vec![0.0f32; plane];
        let mut vort = vec![0.0f32; plane];
        driver.memcpy_dtoh(&mut tilt, dt)?;
        driver.memcpy_dtoh(&mut stretch, ds)?;
        driver.memcpy_dtoh(&mut vort, dc)?;
        Ok((tilt, stretch, vort, start.elapsed().as_secs_f64() * 1e6))
    }

    /// Dilate a `[y][x]` exceedance percentage field over a disk, then
    /// smooth along x and y with a normalized Gaussian truncated at 3 sigma.
    /// Radius and sigma are in grid cells. Zero disables the respective
    /// operation. Inputs are clipped to `[0,100]` with NaNs treated as zero.
    /// Reflected edges conserve the dilated field's sum up to rounding.
    /// Returns percentages and elapsed us.
    pub fn smooth_probability_2d(
        &mut self,
        driver: &CudaDriver,
        nx: usize,
        ny: usize,
        probability: &[f32],
        radius: u32,
        sigma: f32,
    ) -> Result<(Vec<f32>, f64), CudaError> {
        let start = Instant::now();
        let n = cells(nx, ny, 1)?;
        let taps = (3.0 * sigma).ceil();
        if probability.len() != n || radius > 32767 || !(sigma >= 0.0 && taps <= 32767.0) {
            return Err(invalid(
                "invalid probability plane, disk radius or Gaussian sigma",
            ));
        }
        let a = self.reserve(driver, 2 * n)?;
        let b = a + 4 * n as u64;
        driver.memcpy_htod(a, probability)?;
        let (width, height, count) = (nx as u32, ny as u32, n as u32);
        let grid = launch_size(n);
        let block = (BLOCK, 1, 1);
        // SAFETY: each launch reads and writes distinct n-float planes.
        // Default-stream order serializes their reuse and readback. Scalar
        // widths and argument order match the two PTX signatures.
        unsafe {
            driver.launch_kernel(
                self.dilate,
                grid,
                block,
                0,
                &mut [arg(&a), arg(&b), arg(&width), arg(&height), arg(&radius)],
            )?;
            if sigma > 0.0 {
                let r = taps as u32;
                // Finite even for tiny sigma so the centre weight stays one.
                let scale = (-0.5 * std::f32::consts::LOG2_E / (sigma * sigma)).max(f32::MIN);
                for (src, dst, len, stride) in [(b, a, width, 1u32), (a, b, height, width)] {
                    driver.launch_kernel(
                        self.gaussian,
                        grid,
                        block,
                        0,
                        &mut [
                            arg(&src),
                            arg(&dst),
                            arg(&count),
                            arg(&len),
                            arg(&stride),
                            arg(&r),
                            arg(&scale),
                        ],
                    )?;
                }
            }
        }
        let mut out = vec![0.0f32; n];
        driver.memcpy_dtoh(&mut out, b)?;
        Ok((out, start.elapsed().as_secs_f64() * 1e6))
    }

    /// Idempotent release. Restore the caller's context even on a failed
    /// release, retaining failed handles for a retry.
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

impl Drop for VorticityGpu {
    fn drop(&mut self) {
        if let Some(driver) = self.cleanup.take() {
            let _ = self.destroy(&driver);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_gpu(
        test: impl FnOnce(&CudaDriver, &mut VorticityGpu) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let dev = driver.device_get(0)?;
        eprintln!("{}", driver.device_name(dev)?);
        struct Guard<'a>(&'a CudaDriver, CUcontext);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let _ = self.0.ctx_destroy(self.1);
            }
        }
        let _guard = Guard(&driver, driver.ctx_create(dev)?);
        let mut gpu = VorticityGpu::new(&driver)?;
        test(&driver, &mut gpu)
    }

    #[test]
    fn grid_bounds_and_vertical_halo() {
        assert!(cells(usize::MAX, 2, 2).is_err());
        assert!(cells(2, 0, 2).is_err());
        assert!(cells(1 << 30, 1, 1).is_err());
        let z = [
            0., 0., 2100., 2200., 2000., 2350., 2400., 2500., 2600., 2700.,
        ];
        assert_eq!(upload_levels(&z, 2), 4);
        assert_eq!(upload_levels(&z[..6], 2), 3);
        assert_eq!(upload_levels(&z[6..], 2), 2);
    }

    struct Volume {
        nx: usize,
        ny: usize,
        nz: usize,
        u: Vec<f32>,
        v: Vec<f32>,
        w: Vec<f32>,
        z: Vec<f32>,
    }

    const DX: f32 = 250.0;
    const F: f32 = 1e-4;

    impl Volume {
        fn new(
            nx: usize,
            ny: usize,
            nz: usize,
            field: impl Fn(f64, f64, usize) -> [f64; 4],
        ) -> Self {
            let n = nx * ny * nz;
            let mut a = Self {
                nx,
                ny,
                nz,
                u: vec![0.; n],
                v: vec![0.; n],
                w: vec![0.; n],
                z: vec![0.; n],
            };
            for i in 0..n {
                let x = (i % nx) as f64 - (nx / 2) as f64;
                let y = (i / nx % ny) as f64 - (ny / 2) as f64;
                [a.u[i], a.v[i], a.w[i], a.z[i]] =
                    field(x * DX as f64, y * DX as f64, i / (nx * ny)).map(|q| q as f32);
            }
            a
        }

        // Full-depth independent CPU oracle, using the actual rounded inputs.
        fn reference(&self, i: usize) -> [f64; 3] {
            let plane = self.nx * self.ny;
            let (x, y) = (i % self.nx, i / self.nx);
            let mut best = [f64::NEG_INFINITY; 3];
            for k in 0..self.nz {
                let j = i + k * plane;
                if !(0.0..=2000.0).contains(&self.z[j]) {
                    continue;
                }
                let lo = i + k.saturating_sub(1).min(self.nz - 3) * plane;
                let mid = lo + plane;
                let hi = mid + plane;
                let height = |idx: usize| self.z[idx] as f64;
                let dz1 = height(mid) - height(lo);
                let dz2 = height(hi) - height(mid);
                if dz1 <= 0. || dz2 <= 0. {
                    continue;
                }
                let grad = |field: &[f32]| {
                    // Interpolate slopes at the two interval midpoints.
                    let a = (field[mid] as f64 - field[lo] as f64) / dz1;
                    let b = (field[hi] as f64 - field[mid] as f64) / dz2;
                    let vertical =
                        a + (b - a) * (2. * height(j) - height(lo) - height(mid)) / (dz1 + dz2);
                    let horizontal = |pos: usize, len: usize, stride: usize| {
                        let a = if pos == 0 { j } else { j - stride };
                        let b = if pos + 1 == len { j } else { j + stride };
                        let span = ((b - a) / stride) as f64 * DX as f64;
                        let slope = (self.z[b] as f64 - self.z[a] as f64) / span;
                        (field[b] as f64 - field[a] as f64) / span - slope * vertical
                    };
                    (
                        horizontal(x, self.nx, 1),
                        horizontal(y, self.ny, self.nx),
                        vertical,
                    )
                };
                let (ux, uy, uz) = grad(&self.u);
                let (vx, vy, vz) = grad(&self.v);
                let (wx, wy, _) = grad(&self.w);
                let curl = vx - uy;
                let values = [
                    -(wx * vz - wy * uz) * 1e5,
                    -(curl + F as f64) * (ux + vy) * 1e5,
                    curl,
                ];
                for (max, value) in best.iter_mut().zip(values) {
                    *max = max.max(value);
                }
            }
            if best[0].is_finite() { best } else { [0.; 3] }
        }

        fn compare(
            &self,
            d: &CudaDriver,
            g: &mut VorticityGpu,
        ) -> Result<[Vec<f32>; 3], CudaError> {
            let (t, s, c, _) = g.compute_vort_tilt_stretch(
                d, self.nx, self.ny, self.nz, &self.u, &self.v, &self.w, &self.z, DX, F,
            )?;
            let mut errors = [0.0f64; 3];
            for i in 0..t.len() {
                let expected = self.reference(i);
                for (j, v) in [t[i], s[i], c[i]].into_iter().enumerate() {
                    let err = (expected[j] - v as f64).abs();
                    assert!(
                        err < 1e-3,
                        "cell {i} channel {j} got {v}, expected {}",
                        expected[j]
                    );
                    errors[j] = errors[j].max(err);
                }
            }
            eprintln!("max absolute errors {errors:?}");
            Ok([t, s, c])
        }
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn sloping_tilting_dipole() -> Result<(), CudaError> {
        with_gpu(|d, g| {
            // Parabolic updraft and linear shear. The added vertical
            // gradient of w must disappear from both horizontal slopes.
            let a = Volume::new(33, 21, 9, |x, y, k| {
                let z = 160. + 0.02 * x - 0.015 * y + (k * k) as f64 * 60.;
                [
                    0.003 * z,
                    0.01 * z,
                    22. - 1e-6 * (x * x + y * y) + 0.005 * z,
                    z,
                ]
            });
            let [t, s, c] = a.compare(d, g)?;
            let mid = 10 * 33 + 16;
            assert!((t[mid + 8] - 4.).abs() < 1e-3 && (t[mid - 8] + 4.).abs() < 1e-3);
            assert!((t[mid + 4 * 33] + 0.6).abs() < 1e-3);
            assert!(s[mid].abs() < 1e-5 && c[mid].abs() < 1e-6);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn convergent_rankine_and_layer_edges() -> Result<(), CudaError> {
        with_gpu(|d, g| {
            let a = Volume::new(51, 47, 13, |x, y, k| {
                let z = k as f64 * 250.;
                let omega =
                    (0.004 + z * 2e-6) * 2000f64.powi(2) / (x * x + y * y).max(2000f64.powi(2));
                [-omega * y - 0.002 * x, omega * x - 0.002 * y, 0., z]
            });
            let [_, s, c] = a.compare(d, g)?;
            let mid = 23 * 51 + 25;
            // Last included plane is exactly 2000 m. Higher planes spin faster.
            assert!((s[mid] - 6.44).abs() < 1e-3 && (c[mid] - 0.016).abs() < 1e-6);
            let edge = Volume::new(5, 3, 3, |x, y, k| {
                let z = if x > 0. { 2200. } else { 0. } + k as f64 * 320.;
                [
                    0.002 * x,
                    0.003 * x + 0.002 * y + z * z * 1e-6 + z * 0.001,
                    x * 0.01,
                    z,
                ]
            });
            let [t, s, c] = edge.compare(d, g)?;
            assert!(t[0] < 0. && s[0] < 0.);
            assert_eq!([t[4], s[4], c[4]], [0.; 3]);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn ground_relief_and_shallow_stencils() -> Result<(), CudaError> {
        with_gpu(|d, g| {
            let terrain = [1750., 1850., 1950., 1800., 1900., 2000.];
            let z = [vec![50.; 6], vec![650.; 6]].concat();
            let msl = z.iter().enumerate().map(|(i, h)| h + terrain[i % 6]);
            let u = msl.clone().map(|h| 0.003 * h).collect::<Vec<_>>();
            let v = msl.clone().map(|h| 0.01 * h).collect::<Vec<_>>();
            let w = msl
                .enumerate()
                .map(|(i, h)| 0.005 * h - 2. * (i % 3) as f32)
                .collect::<Vec<_>>();
            let (t, s, c, _) = g.compute_vort_tilt_stretch_with_terrain(
                d,
                3,
                2,
                2,
                &u,
                &v,
                &w,
                &z,
                Some(&terrain),
                DX,
                F,
            )?;
            for i in 0..6 {
                assert!((t[i] - 8.).abs() < 1e-3 && s[i].abs() < 1e-5 && c[i].abs() < 1e-6);
            }
            // Only the lowest plane qualifies, but its quadratic derivative
            // requires two additional, unevenly spaced planes above it.
            let a = Volume::new(5, 4, 5, |x, _, k| {
                let z = [1900., 2100., 2530., 3000., 4000.][k];
                [0., 1e-6 * z * z, -0.01 * x, z]
            });
            let [t, _, _] = a.compare(d, g)?;
            assert!((t[0] - 3.8).abs() < 1e-3);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn probability_disk_and_reflected_gaussian() -> Result<(), CudaError> {
        with_gpu(|d, g| {
            let (nx, ny) = (240, 240);
            let mut p = vec![0.; nx * ny];
            let mid = 120 * nx + 120;
            p[mid] = 100.;
            p[0] = 50.;
            let (disk, _) = g.smooth_probability_2d(d, nx, ny, &p, 2, 0.)?;
            assert_eq!(disk[mid + 2], 100.);
            assert_eq!(disk[mid + nx + 2], 0.);
            let sum = |a: &[f32]| a.iter().map(|&v| v as f64).sum::<f64>();
            assert_eq!(sum(&disk), 13. * 100. + 6. * 50.);
            let (blur, _) = g.smooth_probability_2d(d, nx, ny, &p, 2, 1.5)?;
            assert!(blur.iter().all(|x| (0.0..=100.).contains(x)));
            eprintln!("mass before {} after {}", sum(&disk), sum(&blur));
            assert!((sum(&blur) - sum(&disk)).abs() < 1e-3);
            // Compare against a direct f64 outer-product convolution at
            // the centre and corner, including both reflected axes.
            let weight = |j: i32| (-0.5 * (j as f64 / 1.5).powi(2)).exp();
            let norm = (-5..=5).map(weight).sum::<f64>().powi(2);
            let reflect = |x: i32| x.max(-1 - x) as usize;
            for i in [0, mid] {
                for y in 0..=8 {
                    for x in 0..=8 {
                        let mut expected = 0.;
                        for dy in -5..=5 {
                            for dx in -5..=5 {
                                let j = reflect((i / nx) as i32 + y + dy) * nx
                                    + reflect((i % nx) as i32 + x + dx);
                                expected += disk[j] as f64 * weight(dx) * weight(dy) / norm;
                            }
                        }
                        let actual = blur[i + y as usize * nx + x as usize];
                        assert!((expected - actual as f64).abs() < 1e-3);
                    }
                }
            }
            let (tiny, _) = g.smooth_probability_2d(d, 1, 2, &[100., 0.], 0, 3.)?;
            assert!((sum(&tiny) - 100.).abs() < 1e-3);
            let (clipped, _) = g.smooth_probability_2d(d, 3, 1, &[f32::NAN, -5., 101.], 0, 0.)?;
            assert_eq!(clipped, [0., 0., 100.]);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+"]
    fn reuse_validation_and_destroy() -> Result<(), CudaError> {
        with_gpu(|d, g| {
            let p = [0.; 8];
            assert!(g.smooth_probability_2d(d, 2, 2, &p, 1, 1.).is_err());
            assert!(g.smooth_probability_2d(d, 2, 4, &p, 1, f32::NAN).is_err());
            assert!(g.smooth_probability_2d(d, 2, 4, &p, u32::MAX, 1.).is_err());
            assert!(
                g.compute_vort_tilt_stretch(d, 2, 2, 2, &p, &p, &p, &p, 0., F)
                    .is_err()
            );
            assert!(
                g.compute_vort_tilt_stretch(d, 2, 2, 2, &p, &p, &p, &p[..7], DX, F)
                    .is_err()
            );
            assert_eq!(g.peak, 0);
            g.smooth_probability_2d(d, 1, 1, &[50.], 1, 0.)?;
            assert_eq!(g.peak, 16);
            let (t, s, c, _) = g.compute_vort_tilt_stretch(d, 2, 2, 2, &p, &p, &p, &p, DX, F)?;
            assert_eq!([t, s, c], [vec![0.; 4], vec![0.; 4], vec![0.; 4]]);
            let base = g.base;
            g.smooth_probability_2d(d, 2, 4, &p, 1, 1.)?;
            assert_eq!(g.base, base);
            assert_eq!(g.peak, 152);
            d.ctx_set_current(ptr::null_mut())?;
            assert!(g.smooth_probability_2d(d, 2, 4, &p, 1, 1.).is_err());
            g.destroy(d)?;
            assert!(g.context.current(d)?.is_null());
            d.ctx_set_current(g.context.owner)?;
            g.destroy(d)?;
            assert!(g.smooth_probability_2d(d, 2, 4, &p, 1, 1.).is_err());
            assert_eq!(g.peak, 152);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA sm_75+, measure in release mode without instrumentation"]
    fn time_240_grid() -> Result<(), CudaError> {
        with_gpu(|d, g| {
            let (nx, ny, nz) = (240, 240, 49);
            let mut a = Volume::new(nx, ny, nz, |x, y, k| {
                let z = k as f64 * 250.;
                let omega = 0.008 * 2000f64.powi(2) / (x * x + y * y).max(2000f64.powi(2));
                [
                    -omega * y - 0.001 * x,
                    omega * x - 0.001 * y + z * 0.003,
                    20. * (-(x * x + y * y) / 1e8).exp(),
                    z,
                ]
            });
            let time = |name: &str,
                        run: &mut dyn FnMut() -> Result<f64, CudaError>|
             -> Result<(), CudaError> {
                run()?;
                let mut times = (0..21).map(|_| run()).collect::<Result<Vec<_>, _>>()?;
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "{name} us min {:.1} median {:.1} max {:.1}",
                    times[0], times[10], times[20]
                );
                Ok(())
            };
            let mut p = vec![0.; nx * ny];
            p[120 * nx + 120] = 100.;
            for (radius, sigma) in [(4, 2.), (15, 10.)] {
                time(&format!("disk r={radius} sigma={sigma}"), &mut || {
                    Ok(g.smooth_probability_2d(d, nx, ny, &p, radius, sigma)?.1)
                })?;
            }
            for (dz, sloped) in [(250., false), (100., false), (40., false), (40., true)] {
                for (k, layer) in a.z.chunks_exact_mut(nx * ny).enumerate() {
                    layer.fill(k as f32 * dz);
                    if sloped {
                        for (i, h) in layer.iter_mut().enumerate() {
                            *h += (i % nx) as f32 * 0.125 + (i / nx) as f32 * 0.0625;
                        }
                    }
                }
                time(&format!("budget dz={dz} m sloped={sloped}"), &mut || {
                    Ok(
                        g.compute_vort_tilt_stretch(d, nx, ny, nz, &a.u, &a.v, &a.w, &a.z, DX, F)?
                            .3,
                    )
                })?;
                eprintln!("peak {} MB", g.peak_vram_mb());
            }
            assert_eq!(g.peak, (4 * nz + 3) * nx * ny * size_of::<f32>());
            assert!(g.peak_vram_mb() < 60.);
            Ok(())
        })
    }
}
