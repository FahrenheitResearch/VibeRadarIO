//! Stage 1 FlashDA post-processing on WRF mass levels. The Cressman solver
//! supplies dBZ increments and a clear-air confidence for each grid point.

use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use std::sync::LazyLock;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct CloudAnalysisParams {
    pub diabatic_heating: bool,
    pub clear_air_suppression: bool,
    pub max_t_inc_k: f32,
    pub max_w_inc_mps: f32,
    pub target_core_rh: f32,
    pub clear_air_rh_cap: f32,
    /// Used by the upstream radar interpolation.
    pub cressman_passes: u32,
    pub base_radius_cells: f32,
}

impl Default for CloudAnalysisParams {
    fn default() -> Self {
        Self {
            diabatic_heating: true,
            clear_air_suppression: true,
            max_t_inc_k: 2.5,
            max_w_inc_mps: 8.0,
            target_core_rh: 0.98,
            clear_air_rh_cap: 0.78,
            cressman_passes: 3,
            base_radius_cells: 8.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CloudAnalysisReport {
    pub cells_moistened: usize,
    pub cells_cleared: usize,
    pub max_qr_added_gkg: f32,
    pub max_qg_added_gkg: f32,
    pub max_t_inc_k: f32,
    pub max_w_inc_mps: f32,
    pub elapsed_ms: f32,
}

impl CloudAnalysisReport {
    fn merge(mut self, other: Self) -> Self {
        self.cells_moistened += other.cells_moistened;
        self.cells_cleared += other.cells_cleared;
        self.max_qr_added_gkg = self.max_qr_added_gkg.max(other.max_qr_added_gkg);
        self.max_qg_added_gkg = self.max_qg_added_gkg.max(other.max_qg_added_gkg);
        self.max_t_inc_k = self.max_t_inc_k.max(other.max_t_inc_k);
        self.max_w_inc_mps = self.max_w_inc_mps.max(other.max_w_inc_mps);
        self
    }
}

const EPSILON: f32 = 0.622;
const MAX_Q: f32 = 0.012;
const LV_OVER_CP: f32 = 2.5e6 / 1004.0;

/// Bolton saturation mixing ratio over liquid water, kg per kg of dry air.
pub fn qs_kgkg(t_k: f32, p_pa: f32) -> f32 {
    let t_c = t_k - 273.15;
    let es_pa = 611.2 * (17.67 * t_c / (t_c + 243.5)).exp();
    if p_pa > es_pa {
        EPSILON * es_pa / (p_pa - es_pa)
    } else {
        f32::NAN
    }
}

#[inline]
fn dry_density(t_k: f32, p_pa: f32, qv: f32) -> f32 {
    p_pa / (287.05 * t_k * (1.0 + qv / EPSILON))
}

// Match the WRF reader's Smith sixth moment for exponential particle size
// distributions. Z_s = C_s (rho_d q_s)^(7/4), with Z in mm^6 m^-3.
static SMITH: LazyLock<[f32; 3]> = LazyLock::new(|| {
    let factor = |n0: f32, density: f32, dielectric: f32| {
        720.0e18 * dielectric / ((std::f32::consts::PI * density).powf(1.75) * n0.powf(0.75))
    };
    [
        factor(8.0e6, 1000.0, 1.0),
        factor(4.0e6, 400.0, 0.224 * 0.4_f32.powi(2)),
        factor(4.0e4, 900.0, 0.224 * 0.9_f32.powi(2)),
    ]
});

/// Return rain, graupel and hail in kg/kg. Partition *power* before
/// inversion. The 12 g/kg limit per species can truncate extreme echoes.
pub fn invert_dbz_to_hydrometeors(dbz: f32, t_k: f32, rho: f32) -> (f32, f32, f32) {
    if !dbz.is_finite() || !t_k.is_finite() || !rho.is_finite() || rho <= 0.0 || dbz <= -40.0 {
        return (0.0, 0.0, 0.0);
    }
    let [rain, graupel, hail] = *SMITH;
    let z = 10.0_f32.powf(dbz * 0.1);
    let liquid = ((t_k - 265.15) / 10.0).clamp(0.0, 1.0);
    let ice_z = z * (1.0 - liquid);
    // Attribute the frozen power above 52 dBZ to hail, including any
    // overflow from the graupel mass limit in low-density air.
    let zg = if dbz > 52.0 {
        const Z52: f32 = 158_489.31;
        ((1.0 - liquid) * Z52).min(graupel * (rho * MAX_Q).powf(1.75))
    } else {
        ice_z
    };
    let invert = |power: f32, c: f32| ((power / c).powf(4.0 / 7.0) / rho).clamp(0.0, MAX_Q);
    (
        invert(z * liquid, rain),
        invert(zg, graupel),
        invert((ice_z - zg).max(0.0), hail),
    )
}

/// Forward operator with the same no-echo floor as the WRF reader.
pub fn hydrometeors_to_dbz(qr: f32, qg: f32, qh: f32, rho: f32) -> f32 {
    let [rain, graupel, hail] = *SMITH;
    let moment = |q: f32| (rho * q.max(0.0)).powf(1.75);
    let z = rain * moment(qr) + graupel * moment(qg) + hail * moment(qh);
    10.0 * z.max(1e-4).log10()
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Apply a single analysis in [level][row][column] order. Clear-air
/// observations take precedence if interpolation gives conflicting signals.
pub fn apply_physical_cloud_analysis(
    wrf: &mut WrfFullState3D,
    refl_inc_3d: &[f32],
    clear_mask_3d: &[f32],
    params: &CloudAnalysisParams,
) -> CloudAnalysisReport {
    let start = Instant::now();
    let plane = wrf.nx * wrf.ny;
    let n = plane * wrf.nz;
    for len in [
        refl_inc_3d.len(),
        clear_mask_3d.len(),
        wrf.z_agl_m.len(),
        wrf.p_pa.len(),
        wrf.t_k.len(),
        wrf.qv_kgkg.len(),
        wrf.qr_kgkg.len(),
        wrf.qg_kgkg.len(),
        wrf.qh_kgkg.len(),
        wrf.w_mps.len(),
        wrf.refl_dbz.len(),
    ] {
        assert_eq!(len, n, "cloud analysis volume size mismatch");
    }
    let clear = |i: usize| params.clear_air_suppression && clear_mask_3d[i] > 0.35;
    let target = |bg: f32, i: usize| (bg + refl_inc_3d[i]).clamp(-20.0, 75.0);

    // Diagnose each column before changing any level. Include existing echo
    // aloft even when its innovation is zero. The echo extends to the upper
    // face of the highest occupied layer.
    let tops: Vec<f32> = (0..plane)
        .into_par_iter()
        .map(|col| {
            for k in (0..wrf.nz).rev() {
                let i = k * plane + col;
                let z = wrf.z_agl_m[i];
                if !clear(i) && z.is_finite() && target(wrf.refl_dbz[i], i) >= 22.0 {
                    let dz = if k + 1 < wrf.nz {
                        wrf.z_agl_m[i + plane] - z
                    } else if k > 0 {
                        z - wrf.z_agl_m[i - plane]
                    } else {
                        2.0 * z
                    };
                    return z + 0.5 * dz.max(0.0);
                }
            }
            0.0
        })
        .collect();

    // The remaining work is local. Traverse contiguous horizontal spans
    // with disjoint mutable slices and reduce thread-local diagnostics.
    let mut report = (
        &mut wrf.qr_kgkg,
        &mut wrf.qg_kgkg,
        &mut wrf.qh_kgkg,
        &mut wrf.qv_kgkg,
        &mut wrf.t_k,
        &mut wrf.w_mps,
        &mut wrf.refl_dbz,
    )
        .into_par_iter()
        .enumerate()
        .fold(
            CloudAnalysisReport::default,
            |mut stats, (i, (qr, qg, qh, qv, t, w, dbz))| {
                let an = target(*dbz, i);
                let suppress = clear(i);
                let enhance = refl_inc_3d[i] > 1.0 && an >= 22.0;
                if !suppress && !enhance {
                    return stats;
                }
                let p = wrf.p_pa[i];
                let z = wrf.z_agl_m[i];
                let rho = dry_density(*t, p, *qv);
                if !rho.is_finite() || rho <= 0.0 || !z.is_finite() {
                    return stats;
                }
                if suppress {
                    let confidence = clear_mask_3d[i].min(1.0);
                    let keep = 1.0 - confidence;
                    *qr *= keep;
                    *qg *= keep;
                    *qh *= keep;
                    *qv = qv.min(params.clear_air_rh_cap.clamp(0.0, 1.0) * qs_kgkg(*t, p));
                    *w -= 0.35 * confidence * w.max(0.0);
                    stats.cells_cleared += 1;
                } else {
                    let (rain, graupel, hail) = invert_dbz_to_hydrometeors(an, *t, rho);
                    // Relax more strongly for large innovations while retaining at
                    // least 20% of the model solution for the next physics step.
                    let blend = 0.35 + 0.45 * smoothstep((refl_inc_3d[i] - 1.0) / 20.0);
                    let relax = |q: &mut f32, goal: f32| {
                        let old = *q;
                        *q = (old + blend * (goal - old)).clamp(0.0, MAX_Q);
                        *q - old
                    };
                    let dr = relax(qr, rain);
                    let dg = relax(qg, graupel);
                    let dh = relax(qh, hail);
                    stats.max_qr_added_gkg = stats.max_qr_added_gkg.max(1000.0 * dr);
                    stats.max_qg_added_gkg = stats.max_qg_added_gkg.max(1000.0 * dg);
                    if params.diabatic_heating {
                        let profile =
                            smoothstep((z - 1500.0) / 2500.0) * smoothstep((10000.0 - z) / 4000.0);
                        let dt = (LV_OVER_CP * (dr + dg + dh))
                            .clamp(-0.5, params.max_t_inc_k.max(0.0))
                            * profile;
                        *t += dt;
                        stats.max_t_inc_k = stats.max_t_inc_k.max(dt);
                    }
                    // Use the heated parcel's saturation value to avoid leaving a
                    // dry core. Never remove pre-existing vapor in an echo.
                    if an >= 28.0 {
                        let goal = params.target_core_rh.clamp(0.0, 1.0) * qs_kgkg(*t, p);
                        if goal > *qv {
                            *qv = goal;
                            stats.cells_moistened += 1;
                        }
                    }
                    let top = tops[i % plane];
                    if an >= 35.0 && top > z && z > 0.0 {
                        let s = z / top;
                        let shape = (4.0 * s * (1.0 - s)).powi(2);
                        let strength = ((an - 30.0) / 25.0).clamp(0.0, 1.0);
                        let dw = params.max_w_inc_mps.max(0.0)
                            * strength
                            * shape
                            * smoothstep(top / 10000.0);
                        *w += dw;
                        stats.max_w_inc_mps = stats.max_w_inc_mps.max(dw);
                    }
                }
                *dbz = hydrometeors_to_dbz(*qr, *qg, *qh, dry_density(*t, p, *qv));
                stats
            },
        )
        .reduce(CloudAnalysisReport::default, CloudAnalysisReport::merge);
    report.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    report
}

// Each divergence equation samples two mass points along an axis. Center
// the difference wherever possible. Two-point axes have a single difference
// and singleton axes make no contribution.
#[derive(Clone, Copy)]
struct Axis {
    len: usize,
    stride: usize,
}

impl Axis {
    fn interior(self) -> std::ops::Range<usize> {
        usize::from(self.len > 2)..(self.len - 1).max(1)
    }

    fn offsets(self) -> (usize, usize) {
        match self.len {
            1 => (0, 0),
            2 => (0, self.stride),
            _ => (self.stride, self.stride),
        }
    }

    fn horizontal_scale(self, dx: f32) -> f32 {
        match self.len {
            1 => 0.0,
            2 => dx.recip(),
            _ => 0.5 / dx,
        }
    }

    // Adjacent centered differences share a mass point two indices apart.
    #[inline]
    fn neighbors(self, i: usize, pos: usize, value: impl Fn(usize) -> f32) -> f32 {
        let mut sum = 0.0;
        if pos >= 3 {
            sum += value(i - 2 * self.stride);
        }
        if pos + 3 < self.len {
            sum += value(i + 2 * self.stride);
        }
        sum
    }

    // Negative transpose of the difference. The multiplier belongs to
    // the divergence row at each neighbor, crucial for stretched levels.
    #[inline]
    fn gradient(self, i: usize, pos: usize, value: impl Fn(usize) -> f32) -> f32 {
        let (back, ahead) = self.offsets();
        let mut g = 0.0;
        if pos + 1 < self.len {
            g += value(i + back);
        }
        if pos > 0 {
            g -= value(i - ahead);
        }
        g
    }
}

/// Project wind increments toward anelastic continuity on WRF mass points.
/// With centered divergence D and gradient G = -D^T, solve
/// D D^T phi = D(rho * dv) by weighted Jacobi, then add G phi / rho.
/// Potential is zero outside the interior equations. Boundary winds are
/// free to adjust and no edge wraps around. The background is read-only.
pub fn damp_3d_divergence_cpu(
    wrf: &mut WrfFullState3D,
    u_inc: &mut [f32],
    v_inc: &mut [f32],
    w_inc: &mut [f32],
    iters: usize,
) {
    let (nx, ny, nz) = (wrf.nx, wrf.ny, wrf.nz);
    let plane = nx * ny;
    let n = plane * nz;
    if iters == 0 || n <= 1 {
        return;
    }
    for len in [
        u_inc.len(),
        v_inc.len(),
        w_inc.len(),
        wrf.p_pa.len(),
        wrf.t_k.len(),
        wrf.qv_kgkg.len(),
        wrf.z_agl_m.len(),
    ] {
        assert_eq!(len, n, "wind analysis volume size mismatch");
    }
    assert!(wrf.dx_m.is_finite() && wrf.dx_m > 0.0);
    let x = Axis { len: nx, stride: 1 };
    let y = Axis {
        len: ny,
        stride: nx,
    };
    let z = Axis {
        len: nz,
        stride: plane,
    };
    let ax = x.horizontal_scale(wrf.dx_m);
    let ay = y.horizontal_scale(wrf.dx_m);
    let rho: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let r = dry_density(wrf.t_k[i], wrf.p_pa[i], wrf.qv_kgkg[i]);
            assert!(r.is_finite() && r > 0.0, "invalid dry-air density");
            r
        })
        .collect();
    let mut rhs = vec![0.0; n];
    let mut az = vec![0.0; n];
    rhs.par_chunks_mut(nx)
        .zip(az.par_chunks_mut(nx))
        .enumerate()
        .for_each(|(row, (div, scale))| {
            if !y.interior().contains(&(row % ny)) || !z.interior().contains(&(row / ny)) {
                return;
            }
            for col in x.interior() {
                let i = row * nx + col;
                if nz > 1 {
                    let (back, ahead) = z.offsets();
                    let dz = wrf.z_agl_m[i + ahead] - wrf.z_agl_m[i - back];
                    assert!(dz > 0.0 && dz.is_finite(), "invalid WRF layer spacing");
                    scale[col] = dz.recip();
                }
                let diff = |a: Axis, wind: &[f32]| {
                    let (back, ahead) = a.offsets();
                    rho[i + ahead] * wind[i + ahead] - rho[i - back] * wind[i - back]
                };
                div[col] = ax * diff(x, u_inc) + ay * diff(y, v_inc) + scale[col] * diff(z, w_inc);
            }
        });

    let mut phi = vec![0.0; n];
    let mut next = vec![0.0; n];
    let (xx, yy) = (ax * ax, ay * ay);
    for _ in 0..iters {
        next.par_chunks_mut(nx).enumerate().for_each(|(row, out)| {
            let (j, k) = (row % ny, row / ny);
            if !y.interior().contains(&j) || !z.interior().contains(&k) {
                return;
            }
            for col in x.interior() {
                let i = row * nx + col;
                let diag = 2.0 * (xx + yy + az[i] * az[i]);
                let sum = xx * x.neighbors(i, col, |m| phi[m])
                    + yy * y.neighbors(i, j, |m| phi[m])
                    + az[i] * z.neighbors(i, k, |m| az[m] * phi[m]);
                out[col] = phi[i] + 0.8 * ((rhs[i] + sum) / diag - phi[i]);
            }
        });
        std::mem::swap(&mut next, &mut phi);
    }
    (u_inc, v_inc, w_inc)
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (u, v, w))| {
            let inv_rho = rho[i].recip();
            *u += inv_rho * ax * x.gradient(i, i % nx, |m| phi[m]);
            *v += inv_rho * ay * y.gradient(i, (i / nx) % ny, |m| phi[m]);
            *w += inv_rho * z.gradient(i, i / plane, |m| az[m] * phi[m]);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(nx: usize, ny: usize, nz: usize) -> WrfFullState3D {
        let plane = nx * ny;
        let n = plane * nz;
        WrfFullState3D {
            nx,
            ny,
            nz,
            dx_m: 1000.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![0.0; plane],
            lons: vec![0.0; plane],
            hgt_m: vec![0.0; plane],
            t2_k: vec![295.0; plane],
            q2_kgkg: vec![0.01; plane],
            psfc_pa: vec![100_000.0; plane],
            u10_mps: vec![0.0; plane],
            v10_mps: vec![0.0; plane],
            z_agl_m: (0..n).map(|i| (i / plane) as f32 * 1000.0).collect(),
            p_pa: vec![75_000.0; n],
            t_k: vec![280.0; n],
            qv_kgkg: vec![0.0001; n],
            qr_kgkg: vec![0.0; n],
            qg_kgkg: vec![0.0; n],
            qh_kgkg: vec![0.0; n],
            u_mps: vec![0.0; n],
            v_mps: vec![0.0; n],
            w_mps: vec![0.0; n],
            refl_dbz: vec![-40.0; n],
            zdr_db: None,
            cc: None,
        }
    }

    #[test]
    fn bolton_uses_partial_pressure_and_dry_air_mass() {
        assert!((qs_kgkg(273.15, 100_000.0) - 0.003825).abs() < 1e-6);
        assert!((qs_kgkg(293.15, 100_000.0) - 0.014883).abs() < 1e-6);
        assert!(qs_kgkg(293.15, 80_000.0) > qs_kgkg(293.15, 100_000.0));
    }

    #[test]
    fn smith_round_trip_and_temperature_partition() {
        let rho = 0.9;
        for t in [290.0, 275.15, 270.15, 265.15, 250.0] {
            for dbz in [22.0, 40.0, 52.0, 56.0] {
                let (r, g, h) = invert_dbz_to_hydrometeors(dbz, t, rho);
                assert_eq!(r > 0.0, t > 265.15);
                assert_eq!(g > 0.0, t < 275.15);
                assert_eq!(h > 0.0, t < 275.15 && dbz > 52.0);
                let actual = hydrometeors_to_dbz(r, g, h, rho);
                assert!((actual - dbz).abs() < 0.001, "{t} K, {dbz} -> {actual}");
                if t == 270.15 {
                    let rain_dbz = hydrometeors_to_dbz(r, 0.0, 0.0, rho);
                    assert!((dbz - rain_dbz - 3.0103).abs() < 0.001);
                }
            }
        }
        let (r, g, h) = invert_dbz_to_hydrometeors(75.0, 270.15, 0.4);
        assert_eq!(r, MAX_Q);
        assert_eq!(h, MAX_Q);
        assert!((0.0..=MAX_Q).contains(&g));
        assert_eq!(hydrometeors_to_dbz(0.0, 0.0, 0.0, rho), -40.0);
    }

    fn check_forward(s: &WrfFullState3D, i: usize) {
        let rho = dry_density(s.t_k[i], s.p_pa[i], s.qv_kgkg[i]);
        let dbz = hydrometeors_to_dbz(s.qr_kgkg[i], s.qg_kgkg[i], s.qh_kgkg[i], rho);
        assert!((s.refl_dbz[i] - dbz).abs() < 1e-4);
    }

    #[test]
    fn convective_column_moistens_heats_and_lifts_within_limits() {
        let mut s = state(2, 2, 12);
        let params = CloudAnalysisParams {
            max_t_inc_k: 1.5,
            max_w_inc_mps: 5.0,
            ..Default::default()
        };
        let mut inc = vec![0.0; 48];
        for k in 0..11 {
            let i = 4 * k + 3;
            inc[i] = 96.0;
            if k > 5 {
                s.t_k[i] = 260.0;
                s.p_pa[i] = 45_000.0;
            }
        }
        s.qv_kgkg[3] = 0.02;
        let before = s.clone();
        let report = apply_physical_cloud_analysis(&mut s, &inc, &[0.0; 48], &params);
        assert_eq!(report.cells_moistened, 10);
        assert_eq!(report.cells_cleared, 0);
        assert!(report.max_qr_added_gkg > 0.0 && report.max_qg_added_gkg > 0.0);
        assert_eq!(report.max_t_inc_k, params.max_t_inc_k);
        assert!((0.0..=params.max_w_inc_mps).contains(&report.max_w_inc_mps));
        assert_eq!(s.qv_kgkg[3], 0.02);
        assert_eq!(s.w_mps[3], 0.0);
        assert!(s.w_mps[23] > s.w_mps[7] && s.w_mps[23] > s.w_mps[43]);
        assert!(s.qr_kgkg[23] > 0.0 && s.qg_kgkg[27] > 0.0 && s.qh_kgkg[27] > 0.0);
        for (i, &delta) in inc.iter().enumerate() {
            if delta == 0.0 {
                assert_eq!(s.qv_kgkg[i], before.qv_kgkg[i]);
                assert_eq!(s.refl_dbz[i], before.refl_dbz[i]);
                assert_eq!(s.w_mps[i], 0.0);
                continue;
            }
            let dt = s.t_k[i] - before.t_k[i];
            assert!((0.0..=params.max_t_inc_k).contains(&dt));
            if !(1500.0..10000.0).contains(&s.z_agl_m[i]) {
                assert_eq!(dt, 0.0);
            }
            assert!((0.0..=params.max_w_inc_mps).contains(&s.w_mps[i]));
            let goal = params.target_core_rh * qs_kgkg(s.t_k[i], s.p_pa[i]);
            assert_eq!(s.qv_kgkg[i], goal.max(before.qv_kgkg[i]));
            check_forward(&s, i);
        }
    }

    #[test]
    fn heating_tracks_net_condensate_and_limits_evaporative_cooling() {
        let mut s = state(2, 1, 1);
        s.z_agl_m.fill(5000.0);
        // A rain-rich background can lose mass when the radar target is
        // weaker than the echo implied by its bulk microphysics.
        s.qr_kgkg[1] = 0.004;
        let report = apply_physical_cloud_analysis(
            &mut s,
            &[70.0; 2],
            &[0.0; 2],
            &CloudAnalysisParams::default(),
        );
        let expected = 2.5e6 / 1004.0 * s.qr_kgkg[0];
        assert!(expected > 0.0 && expected < 2.5);
        assert!((s.t_k[0] - 280.0 - expected).abs() < 2e-5);
        assert!((report.max_t_inc_k - expected).abs() < 1e-6);
        assert_eq!(s.t_k[1], 279.5);
        check_forward(&s, 0);
        check_forward(&s, 1);
    }

    #[test]
    fn thresholds_and_optional_updates() {
        let mut s = state(6, 1, 1);
        s.z_agl_m.fill(5000.0);
        s.refl_dbz.fill(20.0);
        s.refl_dbz[0] = 45.0;
        let params = CloudAnalysisParams {
            diabatic_heating: false,
            clear_air_suppression: false,
            ..Default::default()
        };
        let inc = [1.0, 1.99, 2.0, 8.0, 14.99, 15.0];
        let report = apply_physical_cloud_analysis(&mut s, &inc, &[1.0; 6], &params);
        assert_eq!(report.cells_cleared, 0);
        assert_eq!(report.cells_moistened, 3);
        assert_eq!(s.refl_dbz[..2], [45.0, 20.0]);
        assert!(s.qr_kgkg[2] > 0.0);
        assert_eq!(s.qv_kgkg[2], 0.0001);
        assert_eq!(s.w_mps[4], 0.0);
        assert!(s.w_mps[5] > 0.0);
        assert_eq!(s.t_k, [280.0; 6]);
    }

    #[test]
    fn clear_air_removes_spurious_echo_and_only_damps_positive_wind() {
        let mut s = state(3, 1, 1);
        s.qr_kgkg.fill(0.002);
        s.qg_kgkg.fill(0.001);
        s.qh_kgkg.fill(0.0005);
        s.qv_kgkg.fill(0.012);
        s.w_mps = vec![6.0, -2.0, 3.0];
        s.refl_dbz.fill(50.0);
        let params = CloudAnalysisParams::default();
        let report = apply_physical_cloud_analysis(&mut s, &[0.0; 3], &[1.0, 0.5, 0.35], &params);
        assert_eq!(report.cells_cleared, 2);
        assert_eq!(report.cells_moistened, 0);
        assert_eq!(s.qr_kgkg, [0.0, 0.001, 0.002]);
        assert_eq!(s.qg_kgkg, [0.0, 0.0005, 0.001]);
        assert_eq!(s.qh_kgkg, [0.0, 0.00025, 0.0005]);
        assert_eq!(s.refl_dbz[0], -40.0);
        assert_eq!(s.refl_dbz[2], 50.0);
        assert!(s.w_mps[0] > 0.0 && s.w_mps[0] < 6.0);
        assert_eq!(s.w_mps[1], -2.0);
        assert_eq!(
            s.qv_kgkg[0],
            params.clear_air_rh_cap * qs_kgkg(280.0, 75_000.0)
        );
        check_forward(&s, 0);
        check_forward(&s, 1);
    }

    // Evaluate mass fluxes independently of the Poisson stencil.
    fn divergence_norm(s: &WrfFullState3D, u: &[f32], v: &[f32], w: &[f32]) -> f64 {
        let plane = s.nx * s.ny;
        let flux = |a: &[f32], i: usize| {
            let rho = s.p_pa[i] / (287.05 * s.t_k[i] * (1.0 + s.qv_kgkg[i] / 0.622));
            rho * a[i]
        };
        let mut norm = 0.0;
        for k in 1..s.nz - 1 {
            for j in 1..s.ny - 1 {
                for i in 1..s.nx - 1 {
                    let m = k * plane + j * s.nx + i;
                    let dz = s.z_agl_m[m + plane] - s.z_agl_m[m - plane];
                    let d = (flux(u, m + 1) - flux(u, m - 1)) / (2.0 * s.dx_m)
                        + (flux(v, m + s.nx) - flux(v, m - s.nx)) / (2.0 * s.dx_m)
                        + (flux(w, m + plane) - flux(w, m - plane)) / dz;
                    norm += f64::from(d).powi(2);
                }
            }
        }
        norm.sqrt()
    }

    #[test]
    fn projection_reduces_anelastic_divergence_on_stretched_grid() {
        let mut s = state(13, 10, 9);
        let n = s.t_k.len();
        let mut u = vec![0.0; n];
        let mut v = u.clone();
        let mut w = u.clone();
        for m in 0..n {
            let x = (m % s.nx) as f32;
            let y = (m / s.nx % s.ny) as f32;
            let k = (m / (s.nx * s.ny)) as f32;
            s.z_agl_m[m] = (300.0 + 5.0 * x + 60.0 * k) * k;
            s.p_pa[m] = 98_000.0 * (-s.z_agl_m[m] / 8000.0).exp();
            s.qv_kgkg[m] = 0.012 * (-k / 4.0).exp();
            u[m] = 3.0 * (0.4 * x).sin();
            v[m] = 2.0 * (0.7 * y).cos();
            w[m] = 1.5 * (0.5 * k + x * 0.2).sin();
        }
        let original = s.clone();
        let before = divergence_norm(&s, &u, &v, &w);
        assert!(before > 0.0);
        damp_3d_divergence_cpu(&mut s, &mut u, &mut v, &mut w, 0);
        assert_eq!(divergence_norm(&s, &u, &v, &w), before);
        damp_3d_divergence_cpu(&mut s, &mut u, &mut v, &mut w, 32);
        let after = divergence_norm(&s, &u, &v, &w);
        assert!(after < 0.05 * before, "mass divergence {before} -> {after}");
        assert_eq!(s, original);
    }

    #[test]
    fn two_level_column_preserves_nondivergent_components() {
        let mut s = state(1, 1, 2);
        let mut u = [2.0, 4.0];
        let mut v = [1.0; 2];
        let mut w = [0.0, 6.0];
        damp_3d_divergence_cpu(&mut s, &mut u, &mut v, &mut w, 10);
        assert_eq!(u, [2.0, 4.0]);
        assert_eq!(v, [1.0; 2]);
        assert!((w[0] - 3.0).abs() < 1e-5 && (w[1] - 3.0).abs() < 1e-5);
    }
}
