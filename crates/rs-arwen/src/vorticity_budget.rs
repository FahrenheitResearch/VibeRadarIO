//! Low-level production of vertical vorticity on the WRF mass grid.
//! The total here includes tilting and stretching only. An Eulerian time
//! derivative would also need transport and other sources such as friction.

use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use std::time::Instant;

/// Row-major fields indexed by `y * nx + x`. Signed tendency peaks retain
/// the sign of the largest magnitude, with ties going to the lowest level.
#[derive(Clone, Debug, Default)]
pub struct VorticityBudget2D {
    pub nx: usize,
    pub ny: usize,
    /// Vertical vorticity tilting, 0–2 km AGL (10⁻⁵ s⁻²).
    pub tilting_0_2km: Vec<f32>,
    /// Absolute vorticity stretching, 0–2 km AGL (10⁻⁵ s⁻²).
    pub stretching_0_2km: Vec<f32>,
    /// Peak of the same-level sum, 0–2 km AGL (10⁻⁵ s⁻²).
    pub total_tendency_0_2km: Vec<f32>,
    /// Maximum horizontal buoyancy gradient, 0–1 km AGL (10⁻⁴ s⁻²).
    pub baroclinic_gen_0_1km: Vec<f32>,
    /// Algebraic maximum of relative vertical vorticity, 0–2 km AGL (10⁻³ s⁻¹).
    pub max_vorticity_0_2km: Vec<f32>,
    /// Dimensionless experimental spin-up diagnostic. See [compute_vorticity_budget_2d].
    pub tornadogenesis_index: Vec<f32>,
    pub elapsed_ms: f32,
}

const OMEGA: f32 = 7.292_115e-5;
const G: f32 = 9.806_65;

// Cache theta_v once per mass point, including the vertical stencil halo.
// WRF QVAPOR is a mixing ratio relative to dry air. Invert the temperature
// conversion in wrfout_thermo before applying the virtual correction.
fn virtual_potential_temperature(w: &WrfFullState3D, n: usize) -> (Vec<f32>, Vec<f32>) {
    let levels = w
        .z_agl_m
        .chunks_exact(n)
        .take(w.nz)
        .position(|z| z.iter().all(|&h| h.is_finite() && h > 1000.0))
        .map_or(w.nz, |k| (k + 1).max(3).min(w.nz));
    let mut theta = vec![0.0; levels * n];
    let scale = theta
        .par_chunks_mut(n)
        .enumerate()
        .map(|(k, layer)| {
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for (i, value) in layer.iter_mut().enumerate() {
                let j = k * n + i;
                let (t, p, r) = (w.t_k[j], w.p_pa[j], w.qv_kgkg[j]);
                let tv = t * (100_000.0 / p).powf(0.2854) * (1.0 + r / 0.622) / (1.0 + r);
                if p > 0.0 && r >= 0.0 && tv > 0.0 && tv.is_finite() {
                    *value = tv;
                    sum += f64::from(tv);
                    count += 1;
                } else {
                    *value = f32::NAN;
                }
            }
            // At fixed physical height, grad(b) = g / mean(theta_v) * grad(theta_v).
            // Estimate the horizontal reference with the domain mean at this
            // mass level. Differencing level anomalies would remove real lapse
            // rates from the vertical derivative used for the terrain correction.
            if count == 0 {
                0.0
            } else {
                G / (sum / count as f64) as f32
            }
        })
        .collect();
    (theta, scale)
}

// Derivative of the quadratic interpolant through the center and two
// neighbors. Differencing before weighting preserves a constant field exactly.
struct Vertical {
    a: usize,
    b: usize,
    wa: f32,
    wb: f32,
}

impl Vertical {
    fn new(w: &WrfFullState3D, n: usize, i: usize, k: usize) -> Option<Self> {
        let z = &w.z_agl_m;
        if w.nz == 1 {
            return Some(Self {
                a: i,
                b: i,
                wa: 0.0,
                wb: 0.0,
            });
        }
        let a = if k == 0 { i + n } else { i - n };
        let da = z[a] - z[i];
        if w.nz == 2 {
            let ascending = if k == 0 { da > 0.0 } else { da < 0.0 };
            return (ascending && da.is_finite()).then(|| Self {
                a,
                b: i,
                wa: da.recip(),
                wb: 0.0,
            });
        }
        let b = if k == 0 {
            i + 2 * n
        } else if k + 1 == w.nz {
            i - 2 * n
        } else {
            i + n
        };
        let db = z[b] - z[i];
        let ordered = if k == 0 {
            db > da && da > 0.0
        } else if k + 1 == w.nz {
            db < da && da < 0.0
        } else {
            da < 0.0 && db > 0.0
        };
        if !ordered || !da.is_finite() || !db.is_finite() {
            return None;
        }
        let inv = (db - da).recip();
        Some(Self {
            a,
            b,
            wa: db * inv / da,
            wb: -da * inv / db,
        })
    }

    fn derivative(&self, field: &[f32], i: usize) -> f32 {
        (field[self.a] - field[i]) * self.wa + (field[self.b] - field[i]) * self.wb
    }
}

#[derive(Default)]
struct Peaks {
    tilt: f32,
    stretch: f32,
    total: f32,
    baroclinic: f32,
    vorticity: f32,
    joint: f32,
}

fn signed_peak(peak: &mut f32, value: f32) {
    if value.is_finite() && value.abs() > peak.abs() {
        *peak = value;
    }
}

fn column(w: &WrfFullState3D, c: usize, theta: &[f32], scale: &[f32]) -> Peaks {
    let nx = w.nx;
    let n = nx * w.ny;
    let x = c % nx;
    let west = if x == 0 { c } else { c - 1 };
    let east = if x + 1 == nx { c } else { c + 1 };
    let south = if c < nx { c } else { c - nx };
    let north = if c + nx >= n { c } else { c + nx };
    let inv_x = (w.dx_m * (east - west).max(1) as f32).recip();
    let inv_y = (w.dx_m * ((north - south) / nx).max(1) as f32).recip();
    let terrain_x = w.hgt_m[east] - w.hgt_m[west];
    let terrain_y = w.hgt_m[north] - w.hgt_m[south];
    let f = 2.0 * OMEGA * w.lats[c].to_radians().sin();
    let mut peak = Peaks {
        vorticity: f32::NEG_INFINITY,
        ..Peaks::default()
    };
    let z = &w.z_agl_m;
    for k in 0..w.nz {
        let base = k * n;
        let i = base + c;
        if z[i] > 2000.0 && z[i].is_finite() {
            break;
        }
        if !(0.0..=2000.0).contains(&z[i]) {
            continue;
        }
        let Some(dz) = Vertical::new(w, n, i, k) else {
            continue;
        };
        // AGL determines layer membership. Slopes use the full MSL height
        // change, including both terrain relief and changes in layer depth.
        let delta_x = |field: &[f32]| field[base + east] - field[base + west];
        let delta_y = |field: &[f32]| field[base + north] - field[base + south];
        let zx = terrain_x + delta_x(z);
        let zy = terrain_y + delta_y(z);
        let gradient = |field: &[f32]| {
            let vertical = dz.derivative(field, i);
            let dx = (delta_x(field) - vertical * zx) * inv_x;
            let dy = (delta_y(field) - vertical * zy) * inv_y;
            (dx, dy, vertical)
        };
        let (ux, uy, uz) = gradient(&w.u_mps);
        let (vx, vy, vz) = gradient(&w.v_mps);
        let (wx, wy, _) = gradient(&w.w_mps);
        let zeta = vx - uy;
        let tilt = (wy * uz - wx * vz) * 1e5;
        let stretch = -(zeta + f) * (ux + vy) * 1e5;
        signed_peak(&mut peak.tilt, tilt);
        signed_peak(&mut peak.stretch, stretch);
        signed_peak(&mut peak.total, tilt + stretch);
        let joint = tilt.max(0.0) * stretch.max(0.0);
        if joint.is_finite() {
            peak.joint = peak.joint.max(joint);
        }
        if (zeta * 1e3).is_finite() {
            peak.vorticity = peak.vorticity.max(zeta * 1e3);
        }
        // A malformed, nonmonotone column can re-enter the layer above
        // the cached halo. Require the entire thermal stencil to fit.
        if z[i] <= 1000.0 && k < scale.len() && dz.a.max(dz.b) < theta.len() {
            let (tx, ty, _) = gradient(theta);
            let rate = (tx * tx + ty * ty).sqrt() * scale[k] * 1e4;
            if rate.is_finite() {
                peak.baroclinic = peak.baroclinic.max(rate);
            }
        }
    }
    if !peak.vorticity.is_finite() {
        peak.vorticity = 0.0;
    }
    peak
}

/// Compute low-level production terms on ascending WRF mass levels. Uses
/// nominal square grid spacing, centered horizontal differences and one-sided
/// differences at the domain edges. Invalid stencils contribute no peak.
/// Two levels use a secant and a lone level assumes zero vertical shear.
/// Missing thermal arrays disable the buoyancy gradient and TPI. Incomplete
/// wind or coordinate arrays and invalid dimensions return an empty grid.
///
/// TPI is the geometric mean of positive tilting and stretching at the same
/// level and the column's peak low-level baroclinic generation, all in the
/// displayed units. Thus 2e-5, 2e-5 and 2e-4 s⁻² respectively give TPI 2.
/// The >= 2 spin-up threshold is heuristic and has no probability calibration.
pub fn compute_vorticity_budget_2d(wrf: &WrfFullState3D) -> VorticityBudget2D {
    let start = Instant::now();
    let (nx, ny) = (wrf.nx, wrf.ny);
    let Some(n) = nx.checked_mul(ny) else {
        return VorticityBudget2D::default();
    };
    let Some(size) = n.checked_mul(wrf.nz) else {
        return VorticityBudget2D::default();
    };
    if size == 0
        || !wrf.dx_m.is_finite()
        || wrf.dx_m <= 0.0
        || wrf.lats.len() < n
        || wrf.hgt_m.len() < n
        || [&wrf.z_agl_m, &wrf.u_mps, &wrf.v_mps, &wrf.w_mps]
            .iter()
            .any(|v| v.len() < size)
    {
        return VorticityBudget2D::default();
    }
    let (theta, scale) = if [&wrf.t_k, &wrf.p_pa, &wrf.qv_kgkg]
        .iter()
        .all(|v| v.len() >= size)
    {
        virtual_potential_temperature(wrf, n)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut out = VorticityBudget2D {
        nx,
        ny,
        tilting_0_2km: vec![0.0; n],
        stretching_0_2km: vec![0.0; n],
        total_tendency_0_2km: vec![0.0; n],
        baroclinic_gen_0_1km: vec![0.0; n],
        max_vorticity_0_2km: vec![0.0; n],
        tornadogenesis_index: vec![0.0; n],
        elapsed_ms: 0.0,
    };
    (
        out.tilting_0_2km.par_chunks_mut(nx),
        out.stretching_0_2km.par_chunks_mut(nx),
        out.total_tendency_0_2km.par_chunks_mut(nx),
        out.baroclinic_gen_0_1km.par_chunks_mut(nx),
        out.max_vorticity_0_2km.par_chunks_mut(nx),
        out.tornadogenesis_index.par_chunks_mut(nx),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(y, (tilt, stretch, total, baro, vort, tpi))| {
            for x in 0..nx {
                let p = column(wrf, y * nx + x, &theta, &scale);
                tilt[x] = p.tilt;
                stretch[x] = p.stretch;
                total[x] = p.total;
                baro[x] = p.baroclinic;
                vort[x] = p.vorticity;
                tpi[x] = (f64::from(p.joint) * f64::from(p.baroclinic)).cbrt() as f32;
            }
        });
    out.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(nx: usize, ny: usize, dx_m: f32, heights: &[f32]) -> WrfFullState3D {
        let n = nx * ny;
        let nz = heights.len();
        let size = n * nz;
        WrfFullState3D {
            nx,
            ny,
            nz,
            dx_m,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![0.0; n],
            lons: vec![0.0; n],
            hgt_m: vec![0.0; n],
            t2_k: vec![],
            q2_kgkg: vec![],
            psfc_pa: vec![],
            u10_mps: vec![],
            v10_mps: vec![],
            z_agl_m: heights
                .iter()
                .flat_map(|&h| std::iter::repeat_n(h, n))
                .collect(),
            p_pa: vec![100_000.0; size],
            t_k: vec![300.0; size],
            qv_kgkg: vec![0.0; size],
            qr_kgkg: vec![],
            qg_kgkg: vec![],
            qh_kgkg: vec![],
            u_mps: vec![0.0; size],
            v_mps: vec![0.0; size],
            w_mps: vec![0.0; size],
            refl_dbz: vec![],
            zdr_db: None,
            cc: None,
        }
    }

    fn close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "got {actual}, expected {expected} ± {tolerance}"
        );
    }

    #[test]
    fn gaussian_updraft_tilts_eastward_shear_into_signed_dipole() {
        let mut w = frame(9, 101, 25.0, &[30.0, 95.0, 300.0, 750.0, 2000.0, 2600.0]);
        let n = w.nx * w.ny;
        let shear = 0.0125;
        let sigma = 1000.0;
        for (i, &z) in w.z_agl_m.iter().enumerate() {
            let x = (i % w.nx) as f32 * w.dx_m - 100.0;
            let y = (i % n / w.nx) as f32 * w.dx_m - 1250.0;
            w.u_mps[i] = shear * z;
            w.w_mps[i] = 20.0 * (-(x * x + y * y) / (2.0 * sigma * sigma)).exp();
        }
        let a = compute_vorticity_budget_2d(&w);
        // Looking east, the right flank is south. At |y| = sigma, the
        // centered difference has relative error ~ (dx/sigma)^2 / 3.
        let expected = shear * 20.0 * (-0.5_f32).exp() / sigma * 1e5;
        for (j, sign) in [(10, 1.0), (50, 0.0), (90, -1.0)] {
            let c = j * w.nx + 4;
            close(a.tilting_0_2km[c], sign * expected, 0.0003 * expected);
            assert_eq!(a.stretching_0_2km[c], 0.0);
            assert_eq!(a.total_tendency_0_2km[c], a.tilting_0_2km[c]);
            assert_eq!(a.tornadogenesis_index[c], 0.0);
        }
    }

    #[test]
    fn converging_rankine_core_stretches_local_absolute_vorticity() {
        let mut w = frame(25, 25, 100.0, &[25.0, 110.0, 360.0, 900.0, 2050.0]);
        let n = w.nx * w.ny;
        let omega = 0.015;
        let inflow = 0.002;
        let radius = 750.0_f32;
        for i in 0..w.nz * n {
            let x = (i % w.nx) as f32 * w.dx_m - 1200.0;
            let y = (i % n / w.nx) as f32 * w.dx_m - 1200.0;
            let spin = omega * radius.powi(2) / (x * x + y * y).max(radius.powi(2));
            w.u_mps[i] = -spin * y - inflow * x;
            w.v_mps[i] = spin * x - inflow * y;
        }
        w.lats[n / 2 - 1] = -30.0;
        w.lats[n / 2 + 1] = 30.0;
        let a = compute_vorticity_budget_2d(&w);
        for (c, f) in [(n / 2 - 1, -OMEGA), (n / 2, 0.0), (n / 2 + 1, OMEGA)] {
            let expected = (2.0 * omega + f) * 2.0 * inflow * 1e5;
            close(a.max_vorticity_0_2km[c], 30.0, 1e-5);
            close(a.stretching_0_2km[c], expected, 1e-5);
            close(a.total_tendency_0_2km[c], expected, 1e-5);
            assert_eq!(a.tilting_0_2km[c], 0.0);
        }
    }

    #[test]
    fn cold_pool_forcing_is_localized_and_limited_to_one_km() {
        let mut w = frame(20, 5, 200.0, &[20.0, 230.0, 1000.0, 1001.0, 2300.0]);
        for (i, &z) in w.z_agl_m.iter().enumerate() {
            if i % w.nx < 10 {
                w.t_k[i] -= if z > 1000.0 {
                    20.0
                } else if z == 1000.0 {
                    8.0
                } else {
                    6.0
                };
            }
        }
        let a = compute_vorticity_budget_2d(&w);
        let expected = G * 8.0 / (296.0 * 400.0) * 1e4;
        for (c, &rate) in a.baroclinic_gen_0_1km.iter().enumerate() {
            if matches!(c % w.nx, 9 | 10) {
                close(rate, expected, 1e-5);
            } else {
                assert_eq!(rate, 0.0);
            }
        }
    }

    #[test]
    fn pressure_compensated_temperature_leaves_only_the_moisture_front() {
        let mut w = frame(3, 1, 250.0, &[30.0, 270.0]);
        let r = 0.018_f32;
        for i in 0..w.t_k.len() {
            let p = 100_000.0 - (i % 3) as f32 * 4000.0;
            w.p_pa[i] = p;
            w.t_k[i] = 300.0 * (p / 100_000.0).powf(0.2854);
            if i % 3 == 2 {
                w.qv_kgkg[i] = r;
            }
        }
        let a = compute_vorticity_budget_2d(&w);
        let moist = 300.0 * (1.0 + r / 0.622) / (1.0 + r);
        let mean = (600.0 + moist) / 3.0;
        let expected = G * (moist - 300.0) / (mean * 500.0) * 1e4;
        close(a.baroclinic_gen_0_1km[0], 0.0, 0.0001);
        close(a.baroclinic_gen_0_1km[1], expected, 0.0001);
        close(a.baroclinic_gen_0_1km[2], expected * 2.0, 0.0001);
    }

    #[test]
    fn sloping_mass_levels_recover_fixed_height_gradients_at_every_edge() {
        let mut w = frame(7, 5, 100.0, &[20.0, 90.0, 400.0, 950.0, 1800.0, 2250.0]);
        let n = w.nx * w.ny;
        for i in 0..w.nz * n {
            let c = i % n;
            let x = (c % w.nx) as f32 * w.dx_m;
            let y = (c / w.nx) as f32 * w.dx_m;
            w.hgt_m[c] = 0.3 * x + 0.2 * y;
            w.z_agl_m[i] += 0.01 * (i / n) as f32 * (x - y);
            let z = w.z_agl_m[i] + w.hgt_m[c];
            w.u_mps[i] = 0.01 * z;
            w.v_mps[i] = -0.02 * z;
            w.w_mps[i] = 0.03 * z + 0.005 * x - 0.002 * y;
            w.t_k[i] = 295.0 + z / 128.0;
        }
        let a = compute_vorticity_budget_2d(&w);
        for c in 0..n {
            close(a.tilting_0_2km[c], 8.0, 0.001);
            close(a.max_vorticity_0_2km[c], 0.0, 0.0001);
            close(a.stretching_0_2km[c], 0.0, 0.0001);
            close(a.baroclinic_gen_0_1km[c], 0.0, 0.0001);
        }
    }

    #[test]
    fn stretched_mesh_is_exact_for_quadratics_including_endpoints() {
        let w = frame(2, 2, 100.0, &[20.0, 75.0, 210.0, 650.0, 1300.0]);
        let quadratic: Vec<_> = w.z_agl_m.iter().map(|z| z * z + 3.0 * z + 2.0).collect();
        for (i, &z) in w.z_agl_m.iter().enumerate() {
            let d = Vertical::new(&w, 4, i, i / 4).unwrap();
            close(d.derivative(&quadratic, i), 2.0 * z + 3.0, 0.001);
        }
    }

    #[test]
    fn tendency_and_index_require_vertical_coincidence() {
        let mut w = frame(5, 5, 100.0, &[25.0, 500.0, 2000.0, 2100.0]);
        let n = w.nx * w.ny;
        for (i, &z) in w.z_agl_m.iter().enumerate() {
            let x = ((i % w.nx) as f32 - 2.0) * w.dx_m;
            let y = ((i % n / w.nx) as f32 - 2.0) * w.dx_m;
            w.t_k[i] += 2e-4 * 300.0 / G * x;
            w.u_mps[i] = 0.01 * z;
            w.v_mps[i] = 0.01 * x - if z >= 2000.0 { 0.002 * y } else { 0.0 };
            w.w_mps[i] = y * if z > 2000.0 {
                0.2
            } else if z == 25.0 {
                0.002
            } else {
                0.0
            };
        }
        let c = n / 2;
        let separate = compute_vorticity_budget_2d(&w);
        close(separate.tilting_0_2km[c], 2.0, 1e-5);
        close(separate.stretching_0_2km[c], 2.0, 1e-5);
        close(separate.total_tendency_0_2km[c], 2.0, 1e-5);
        assert_eq!(separate.tornadogenesis_index[c], 0.0);
        w.w_mps.copy_within(0..n, 2 * n);
        let together = compute_vorticity_budget_2d(&w);
        close(together.total_tendency_0_2km[c], 4.0, 1e-5);
        close(together.tornadogenesis_index[c], 2.0, 0.0001);
        for speed in &mut w.w_mps {
            *speed *= 2.0;
        }
        let stronger = compute_vorticity_budget_2d(&w);
        assert!(stronger.tornadogenesis_index[c] > 2.0);
    }

    #[test]
    fn missing_samples_never_become_artificial_fronts_or_nonfinite_peaks() {
        let mut w = frame(5, 4, 100.0, &[50.0, 150.0, 500.0, 700.0]);
        w.t_k[1] = f32::NAN;
        w.qv_kgkg[5] = f32::INFINITY;
        w.p_pa[10] = 0.0;
        w.u_mps[6] = f32::NEG_INFINITY;
        w.w_mps[30] = f32::NAN;
        w.hgt_m[2] = f32::INFINITY;
        w.lats[7] = f32::NAN;
        w.z_agl_m[20] = 50.0;
        w.z_agl_m[21] = f32::NAN;
        let a = compute_vorticity_budget_2d(&w);
        for field in [
            a.tilting_0_2km,
            a.stretching_0_2km,
            a.total_tendency_0_2km,
            a.baroclinic_gen_0_1km,
            a.max_vorticity_0_2km,
            a.tornadogenesis_index,
        ] {
            assert_eq!(field, vec![0.0; 20]);
        }
        w.u_mps.clear();
        assert_eq!(compute_vorticity_budget_2d(&w).nx, 0);
    }

    #[test]
    #[ignore = "release timing on a multicore host"]
    fn benchmark_240x240x49() {
        let heights: Vec<_> = (0..49).map(|k| (25 + 50 * k + 5 * k * k) as f32).collect();
        let mut w = frame(240, 240, 250.0, &heights);
        let n = w.nx * w.ny;
        for i in 0..n {
            let x = (i % w.nx) as f32 - 120.0;
            let y = (i / w.nx) as f32 - 120.0;
            let ridge = (x * 0.04).sin() * (y * 0.05).cos();
            let core = (-(x * x + y * y) / 128.0).exp();
            let front = (x / 4.0).tanh();
            w.hgt_m[i] = 300.0 + 150.0 * ridge;
            w.lats[i] = 35.0 + 0.00225 * y;
            for (k, &h) in heights.iter().enumerate() {
                let j = k * n + i;
                let z = h * (1.0 + 0.02 * ridge);
                w.z_agl_m[j] = z;
                w.p_pa[j] = 97000.0 * (-z / 8500.0).exp();
                w.t_k[j] = 300.0 - 0.006 * z + 3.0 * front;
                w.qv_kgkg[j] = 0.014 * (-z / 2000.0).exp();
                w.u_mps[j] = 0.008 * z - (1.5 * y + 0.4 * x) * core;
                w.v_mps[j] = 0.003 * z + (1.5 * x - 0.4 * y) * core;
                w.w_mps[j] = 18.0 * core;
            }
        }
        let run = || compute_vorticity_budget_2d(std::hint::black_box(&w));
        let warm = run();
        assert!(warm.tornadogenesis_index.iter().all(|v| v.is_finite()));
        assert!(warm.tornadogenesis_index.iter().any(|&v| v > 0.0));
        let mut times = [0.0; 11];
        for ms in &mut times {
            let start = Instant::now();
            let result = std::hint::black_box(run());
            *ms = start.elapsed().as_secs_f32() * 1000.0;
            assert_eq!(result.total_tendency_0_2km.len(), n);
        }
        times.sort_by(f32::total_cmp);
        let median = times[times.len() / 2];
        eprintln!(
            "240x240x49, {} threads, median {median:.2} ms, samples {times:.2?}",
            rayon::current_num_threads()
        );
        assert!(median < 20.0);
    }
}
