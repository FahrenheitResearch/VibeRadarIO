//! Sequential radar analysis on the WRF mass grid. Only Stage 1 working
//! volumes cross the accelerator boundary. The 4D ensemble stays on the host.

use crate::flash_da_4denvar::{
    FourDEnVarConfig, FourDEnVarObs, FourDEnVarResult, build_compact_ensemble, gaspari_cohn,
    solve_4denvar,
};
use crate::flash_da_cloud::{
    CloudAnalysisParams, apply_physical_cloud_analysis, damp_3d_divergence_cpu,
    hydrometeors_to_dbz, invert_dbz_to_hydrometeors,
};
use crate::flash_da_obs::{ObsKind, RadarSuperOb, build_superobs_for_wrf};
use crate::nowcast_flow::{NowcastFlowConfig, generate_5min_nowcast_frames};
use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use rs_core::{CompactFrame, FlashDaConfig, FlashDaTelemetry, Product, StormMotion};
use std::time::Instant;

const VELOCITY: u32 = ObsKind::RadialVelocityMps as u32;
const CLEAR: u32 = ObsKind::ClearAirZeroDbz as u32;

#[derive(Debug, Default)]
pub struct DaGpuIncrements {
    pub refl_inc: Vec<f32>,
    pub u_inc: Vec<f32>,
    pub v_inc: Vec<f32>,
    pub clear_mask: Vec<f32>,
    pub elapsed_ms: f32,
    pub peak_vram_mb: f32,
}

/// App-side adapters receive grid-relative beams and return contiguous
/// `[level][row][column]` arrays. An error retries the operation on the CPU.
#[allow(clippy::too_many_arguments)]
pub trait FlashDaGpuAccelerator: Send + Sync {
    fn cressman_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        obs: &[RadarSuperOb],
        radius_h: f32,
        radius_z: f32,
    ) -> Result<DaGpuIncrements, String>;

    fn damp_divergence_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        dx_m: f32,
        dz_m: f32,
        u_inc: &mut [f32],
        v_inc: &mut [f32],
        w_inc: &mut [f32],
        iters: u32,
    ) -> Result<f32, String>;
}

/// Row-major, x fastest. Signed extrema retain clearing, cooling and subsidence.
#[derive(Clone, Debug, Default)]
pub struct FlashDaIncrements2D {
    pub nx: usize,
    pub ny: usize,
    pub delta_dbz: Vec<f32>,
    pub delta_w_mps: Vec<f32>,
    pub delta_t_k: Vec<f32>,
    /// Magnitude of the horizontal vector increment at the lowest mass level.
    pub delta_wind_mps: Vec<f32>,
    pub spread_dbz: Vec<f32>,
    /// Signed moisture increment with greatest absolute value, kg/kg.
    pub delta_qv_kgkg: Vec<f32>,
    /// Largest signed Doppler change at sampled columns, zero elsewhere.
    pub delta_vr_mps: Vec<f32>,
}

#[derive(Debug)]
pub struct FlashDaCycleOutput {
    pub analysis_state: WrfFullState3D,
    pub increments_2d: FlashDaIncrements2D,
    pub telemetry: FlashDaTelemetry,
    pub nowcast_frames: Vec<CompactFrame>,
}

fn ms(start: Instant) -> f32 {
    start.elapsed().as_secs_f32() * 1000.0
}

fn lerp(a: f32, b: f32, f: f32) -> f32 {
    a + (b - a) * f
}

// Super-obs have fractional coordinates. Use the same interpolation for
// successive corrections, the nonlinear Stage 2 residual and verification.
fn sample(w: &WrfFullState3D, ob: &RadarSuperOb, field: &[f32]) -> f32 {
    let x = (ob.ix as usize).min(w.nx - 2);
    let y = (ob.iy as usize).min(w.ny - 2);
    let z = (ob.iz as usize).min(w.nz - 2);
    let level = |k| {
        let row = |j| {
            let i: usize = (k * w.ny + j) * w.nx + x;
            lerp(field[i], field[i + 1], ob.ix - x as f32)
        };
        lerp(row(y), row(y + 1), ob.iy - y as f32)
    };
    lerp(level(z), level(z + 1), ob.iz - z as f32)
}

fn simulate(w: &WrfFullState3D, ob: &RadarSuperOb) -> f32 {
    let dbz = sample(w, ob, &w.refl_dbz);
    if ob.kind != VELOCITY {
        return dbz;
    }
    // Same terminal fall speed as the polar observation operator.
    let fall = 5.4 * 10.0_f32.powf((dbz - 43.1) / 140.0);
    ob.beam_ux * sample(w, ob, &w.u_mps)
        + ob.beam_uy * sample(w, ob, &w.v_mps)
        + ob.beam_uz * (sample(w, ob, &w.w_mps) - fall)
}

fn rotate_beams(w: &WrfFullState3D, obs: &mut [RadarSuperOb]) {
    let lon_diff = |i: usize, j: usize| {
        ((w.lons[j] as f64 - w.lons[i] as f64 + 180.0).rem_euclid(360.0) - 180.0) as f32
    };
    let east = w.nx - 1;
    let north = (w.ny - 1) * w.nx;
    let sign = (lon_diff(0, east) * (w.lats[north] - w.lats[0])
        - lon_diff(0, north) * (w.lats[east] - w.lats[0]))
        .signum();
    obs.par_iter_mut()
        .filter(|o| o.kind == VELOCITY)
        .for_each(|o| {
            let x = (o.ix as usize).min(w.nx - 2);
            let y = (o.iy as usize).min(w.ny - 2);
            let i = y * w.nx + x;
            let j = i + w.nx;
            let fy = o.iy - y as f32;
            let lat = |p: usize| lerp(w.lats[p], w.lats[p + 1], o.ix - x as f32);
            let e = lerp(lon_diff(i, i + 1), lon_diff(j, j + 1), fy)
                * lerp(lat(i), lat(j), fy).to_radians().cos();
            let n = lerp(w.lats[i + 1] - w.lats[i], w.lats[j + 1] - w.lats[j], fy);
            let len = (e * e + n * n).sqrt();
            if len > 0.0 {
                let (u, v) = (o.beam_ux, o.beam_uy);
                o.beam_ux = (e * u + n * v) / len;
                o.beam_uy = sign * (e * v - n * u) / len;
            }
        });
}

// Bin once by (level,row). Each Rayon task owns disjoint output rows and
// visits only the intersecting chord of each observation's GC ellipsoid.
// No per-worker volumes, atomics or observation-by-volume search.
fn cressman_cpu(
    nx: usize,
    ny: usize,
    nz: usize,
    obs: &[RadarSuperOb],
    rh: f32,
    rz: f32,
) -> DaGpuIncrements {
    let start = Instant::now();
    let mut bins = vec![Vec::new(); ny * nz];
    for o in obs {
        bins[o.iz as usize * ny + o.iy as usize].push(o);
    }
    let n = nx * ny * nz;
    let mut out = DaGpuIncrements {
        refl_inc: vec![0.0; n],
        u_inc: vec![0.0; n],
        v_inc: vec![0.0; n],
        clear_mask: vec![0.0; n],
        ..Default::default()
    };
    let range = |i: usize, len: usize, radius: f32| {
        let span = (2.0 * radius).ceil() as usize;
        i.saturating_sub(span)..(i + span + 1).min(len)
    };
    (
        out.refl_inc.par_chunks_mut(nx),
        out.u_inc.par_chunks_mut(nx),
        out.v_inc.par_chunks_mut(nx),
        out.clear_mask.par_chunks_mut(nx),
    )
        .into_par_iter()
        .enumerate()
        .for_each_init(
            || vec![[0.0f32; 2]; nx],
            |weights, (row, (r, u, v, clear))| {
                weights.fill([0.0; 2]);
                let (y, z) = (row % ny, row / ny);
                for k in range(z, nz, rz) {
                    for j in range(y, ny, rh) {
                        for &o in &bins[k * ny + j] {
                            let yz =
                                ((y as f32 - o.iy) / rh).powi(2) + ((z as f32 - o.iz) / rz).powi(2);
                            if yz >= 4.0 {
                                continue;
                            }
                            let half = rh * (4.0 - yz).sqrt();
                            let lo = (o.ix - half).ceil() as usize;
                            let hi = ((o.ix + half) as usize + 1).min(nx);
                            let precision = o.obs_err_var.recip();
                            for x in lo..hi {
                                let d2 = yz + ((x as f32 - o.ix) / rh).powi(2);
                                let taper = gaspari_cohn(d2.sqrt(), 1.0);
                                let wt = taper * precision;
                                let d = wt * o.innovation;
                                match o.kind {
                                    VELOCITY => {
                                        u[x] += d * o.beam_ux;
                                        v[x] += d * o.beam_uy;
                                        weights[x][1] += wt;
                                    }
                                    CLEAR => clear[x] = clear[x].max(taper),
                                    _ => {
                                        r[x] += d;
                                        weights[x][0] += wt;
                                    }
                                }
                            }
                        }
                    }
                }
                // Unit precision floor matches the accelerator in sparse areas.
                for (x, &[rw, vw]) in weights.iter().enumerate() {
                    r[x] /= rw.max(1.0);
                    u[x] /= vw.max(1.0);
                    v[x] /= vw.max(1.0);
                }
            },
        );
    out.elapsed_ms = ms(start);
    out
}

fn valid_fields<const N: usize>(fields: [&[f32]; N], n: usize) -> bool {
    fields
        .iter()
        .all(|a| a.len() == n && a.par_iter().all(|v| v.is_finite()))
}

fn analyze_winds(
    bg: &WrfFullState3D,
    an: &mut WrfFullState3D,
    inc: DaGpuIncrements,
    damping: bool,
    gpu: Option<&dyn FlashDaGpuAccelerator>,
    telemetry: &mut FlashDaTelemetry,
) {
    const ITERS: u32 = 12;
    let DaGpuIncrements {
        mut u_inc,
        mut v_inc,
        refl_inc: mut dw,
        clear_mask,
        ..
    } = inc;
    drop(clear_mask);
    // Reuse the spent reflectivity volume for the unbalanced updraft.
    dw.par_iter_mut()
        .enumerate()
        .for_each(|(i, d)| *d = an.w_mps[i] - bg.w_mps[i]);
    if damping {
        let mut balanced = false;
        if let Some(gpu) = gpu {
            // An adapter can fail after partial readback. Keep pristine
            // increments for CPU retry in that case.
            let (mut u, mut v, mut w) = (u_inc.clone(), v_inc.clone(), dw.clone());
            if gpu
                .damp_divergence_3d(
                    bg.nx,
                    bg.ny,
                    bg.nz,
                    bg.dx_m,
                    layer_spacing(bg),
                    &mut u,
                    &mut v,
                    &mut w,
                    ITERS,
                )
                .is_ok()
                && valid_fields([&u, &v, &w], dw.len())
            {
                (u_inc, v_inc, dw) = (u, v, w);
                balanced = true;
                telemetry.used_cuda = true;
            }
        }
        if !balanced {
            damp_3d_divergence_cpu(an, &mut u_inc, &mut v_inc, &mut dw, ITERS as usize);
        }
    }
    (&mut an.u_mps, &mut an.v_mps, &mut an.w_mps)
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (u, v, w))| {
            *u += u_inc[i];
            *v += v_inc[i];
            // The cloud operator already wrote the unbalanced updraft.
            *w = bg.w_mps[i] + dw[i];
        });
}

// The accelerator and solver accept a single vertical length scale.
// Average the actual layer thicknesses over the domain.
fn layer_spacing(w: &WrfFullState3D) -> f32 {
    let plane = w.nx * w.ny;
    let top = (w.nz - 1) * plane;
    let depth: f64 = (0..plane)
        .map(|i| (w.z_agl_m[top + i] - w.z_agl_m[i]) as f64)
        .sum();
    (depth / top as f64) as f32
}

fn sync_echo(dbz: &mut f32, qr: &mut f32, qg: &mut f32, qh: &mut f32, t: f32, p: f32, qv: f32) {
    let rho = p / (287.05 * t * (1.0 + qv / 0.622));
    (*qr, *qg, *qh) = invert_dbz_to_hydrometeors(*dbz, t, rho);
    // The species caps can make the requested echo physically unattainable.
    *dbz = hydrometeors_to_dbz(*qr, *qg, *qh, rho);
}

fn stage_one(
    bg: &WrfFullState3D,
    an: &mut WrfFullState3D,
    obs: &[RadarSuperOb],
    cfg: &FlashDaConfig,
    gpu: Option<&dyn FlashDaGpuAccelerator>,
    telemetry: &mut FlashDaTelemetry,
) {
    let (nx, ny, nz) = (bg.nx, bg.ny, bg.nz);
    let n = nx * ny * nz;
    let mut pass = |observations: &[RadarSuperOb], rh, rz| {
        if let Some(gpu) = gpu
            && let Ok(out) = gpu.cressman_3d(nx, ny, nz, observations, rh, rz)
            && valid_fields([&out.refl_inc, &out.u_inc, &out.v_inc, &out.clear_mask], n)
        {
            telemetry.used_cuda = true;
            telemetry.peak_vram_mb = telemetry.peak_vram_mb.max(out.peak_vram_mb);
            return out;
        }
        cressman_cpu(nx, ny, nz, observations, rh, rz)
    };
    let mut inc = pass(obs, 8.0, 3.0);
    // Successive corrections: never fit the original departure twice.
    let residual: Vec<_> = obs
        .par_iter()
        .copied()
        .map(|mut o| {
            let change = match o.kind {
                VELOCITY => {
                    o.beam_ux * sample(bg, &o, &inc.u_inc) + o.beam_uy * sample(bg, &o, &inc.v_inc)
                }
                CLEAR => 0.0,
                _ => sample(bg, &o, &inc.refl_inc),
            };
            o.bg_val += change;
            o.innovation = (o.obs_val - o.bg_val).clamp(-55.0, 55.0);
            o
        })
        .collect();
    let fine = pass(&residual, 4.0, 1.5);
    drop(residual);
    (
        &mut inc.refl_inc,
        &mut inc.u_inc,
        &mut inc.v_inc,
        &mut inc.clear_mask,
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (r, u, v, c))| {
            *r = (*r + fine.refl_inc[i]).clamp(-75.0, 95.0);
            *u += fine.u_inc[i];
            *v += fine.v_inc[i];
            *c = c.max(fine.clear_mask[i]).clamp(0.0, 1.0);
        });
    drop(fine);
    let params = CloudAnalysisParams {
        clear_air_suppression: cfg.clear_air_suppression,
        diabatic_heating: cfg.diabatic_cloud_init,
        cressman_passes: 2,
        ..Default::default()
    };
    apply_physical_cloud_analysis(an, &inc.refl_inc, &inc.clear_mask, &params);
    // Cloud initialization handles strong positive departures and clearing.
    // Also assimilate weaker echoes and negative non-clear departures.
    (
        &mut an.refl_dbz,
        &mut an.qr_kgkg,
        &mut an.qg_kgkg,
        &mut an.qh_kgkg,
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (r, qr, qg, qh))| {
            let dr = inc.refl_inc[i];
            let target = (bg.refl_dbz[i] + dr).clamp(-40.0, 75.0);
            if params.clear_air_suppression && inc.clear_mask[i] > 0.35 {
                // A measured clear-air constraint targets zero dBZ. Avoid
                // overshooting it all the way to the model's no-echo floor.
                if *r >= 0.0 || bg.refl_dbz[i] <= 0.0 {
                    return;
                }
                *r = 0.0;
            } else if dr != 0.0 && !(dr > 1.0 && target >= 22.0) && target != *r {
                *r = target;
            } else {
                return;
            }
            sync_echo(r, qr, qg, qh, an.t_k[i], an.p_pa[i], an.qv_kgkg[i]);
        });
    analyze_winds(bg, an, inc, cfg.mass_continuity_damping, gpu, telemetry);
}

fn apply_refinement(an: &mut WrfFullState3D, result: &FourDEnVarResult) {
    (
        &mut an.u_mps,
        &mut an.v_mps,
        &mut an.w_mps,
        &mut an.t_k,
        &mut an.qv_kgkg,
        &mut an.refl_dbz,
        &mut an.qr_kgkg,
        &mut an.qg_kgkg,
        &mut an.qh_kgkg,
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (u, v, w, t, q, r, qr, qg, qh))| {
            *u += result.du[i].clamp(-10.0, 10.0);
            *v += result.dv[i].clamp(-10.0, 10.0);
            *w += result.dw[i].clamp(-5.0, 5.0);
            *t += result.dt[i].clamp(-2.0, 2.0);
            *q = (*q + result.dqv[i].clamp(-0.002, 0.002)).max(0.0);
            if result.drefl[i] != 0.0 || (result.dt[i] != 0.0 || result.dqv[i] != 0.0) && *r > -40.0
            {
                *r = (*r + result.drefl[i].clamp(-15.0, 15.0)).clamp(-40.0, 75.0);
                sync_echo(r, qr, qg, qh, *t, an.p_pa[i], *q);
            }
        });
}

// When multiple borrowed frames must be packed contiguously, copy only
// the six trajectory fields read by CompactEnsemble. No terrain, surface,
// polarimetric, pressure or hydrometeor arrays are needed in these views.
fn trajectory_frame(w: &WrfFullState3D) -> WrfFullState3D {
    WrfFullState3D {
        nx: w.nx,
        ny: w.ny,
        nz: w.nz,
        dx_m: w.dx_m,
        timestamp_utc: w.timestamp_utc,
        source_label: w.source_label.clone(),
        u_mps: w.u_mps.clone(),
        v_mps: w.v_mps.clone(),
        w_mps: w.w_mps.clone(),
        t_k: w.t_k.clone(),
        qv_kgkg: w.qv_kgkg.clone(),
        refl_dbz: w.refl_dbz.clone(),
        lats: vec![],
        lons: vec![],
        hgt_m: vec![],
        t2_k: vec![],
        q2_kgkg: vec![],
        psfc_pa: vec![],
        u10_mps: vec![],
        v10_mps: vec![],
        z_agl_m: vec![],
        p_pa: vec![],
        qr_kgkg: vec![],
        qg_kgkg: vec![],
        qh_kgkg: vec![],
        zdr_db: None,
        cc: None,
    }
}

fn stage_two(
    an: &mut WrfFullState3D,
    history: &[&WrfFullState3D],
    obs: &[RadarSuperOb],
    cfg: &FlashDaConfig,
) -> FourDEnVarResult {
    let latest = obs.iter().map(|o| o.time_slot).max().unwrap_or(0);
    let first = latest.saturating_sub(cfg.da_window_minutes / 5);
    let options = FourDEnVarConfig {
        ensemble_size: cfg.ensemble_members as usize,
        time_slots: (latest - first + 1) as usize,
        localization_h_cells: (1000.0 * cfg.localization_h_km / an.dx_m).max(0.5),
        localization_z_levels: (1000.0 * cfg.localization_z_km / layer_spacing(an)).max(0.5),
        ..Default::default()
    };
    let residuals: Vec<_> = obs
        .par_iter()
        .filter(|o| o.time_slot >= first)
        .map(|o| FourDEnVarObs {
            ix: o.ix,
            iy: o.iy,
            iz: o.iz,
            time_slot: (o.time_slot - first) as usize,
            innovation: o.obs_val - simulate(an, o),
            obs_err_var: o.obs_err_var,
            is_velocity: o.kind == VELOCITY,
            beam_ux: o.beam_ux,
            beam_uy: o.beam_uy,
            beam_uz: o.beam_uz,
        })
        .collect();

    // The solver needs a contiguous slice, oldest first, including one
    // extra lag for material tendencies. Borrow a single frame directly.
    let mut frames: Vec<_> = history
        .iter()
        .rev()
        .copied()
        .take(options.time_slots)
        .take_while(|w| {
            (w.nx, w.ny, w.nz, w.dx_m) == (an.nx, an.ny, an.nz, an.dx_m)
                && [
                    &w.u_mps,
                    &w.v_mps,
                    &w.w_mps,
                    &w.t_k,
                    &w.qv_kgkg,
                    &w.refl_dbz,
                ]
                .iter()
                .all(|f| f.len() == an.refl_dbz.len())
        })
        .collect();
    frames.reverse();
    let packed: Vec<_>;
    let previous = match frames.as_slice() {
        [] => None,
        [only] => Some(std::slice::from_ref(*only)),
        _ => {
            packed = frames.into_iter().map(trajectory_frame).collect();
            Some(packed.as_slice())
        }
    };
    let ensemble = build_compact_ensemble(an, previous, options);
    let result = solve_4denvar(&ensemble, &residuals);
    drop(residuals);
    apply_refinement(an, &result);
    result
}

fn keep_extreme(value: &mut f32, change: f32) {
    if change.abs() > value.abs() {
        *value = change;
    }
}

fn diagnostics(
    bg: &WrfFullState3D,
    an: &WrfFullState3D,
    obs: &[RadarSuperOb],
    spread: Vec<f32>,
    telemetry: &mut FlashDaTelemetry,
) -> FlashDaIncrements2D {
    let (nx, ny) = (bg.nx, bg.ny);
    let plane = nx * ny;
    let mut maps = FlashDaIncrements2D {
        nx,
        ny,
        delta_dbz: vec![0.0; plane],
        delta_w_mps: vec![0.0; plane],
        delta_t_k: vec![0.0; plane],
        delta_wind_mps: vec![0.0; plane],
        delta_qv_kgkg: vec![0.0; plane],
        delta_vr_mps: vec![0.0; plane],
        spread_dbz: spread,
    };
    if obs.is_empty() {
        return maps;
    }
    (
        maps.delta_dbz.par_chunks_mut(nx),
        maps.delta_w_mps.par_chunks_mut(nx),
        maps.delta_t_k.par_chunks_mut(nx),
        maps.delta_wind_mps.par_chunks_mut(nx),
        maps.delta_qv_kgkg.par_chunks_mut(nx),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(y, (r, w, t, wind, q))| {
            for (x, value) in wind.iter_mut().enumerate() {
                let i = y * nx + x;
                *value = (an.u_mps[i] - bg.u_mps[i]).hypot(an.v_mps[i] - bg.v_mps[i]);
            }
            for k in 0..bg.nz {
                for x in 0..nx {
                    let i = k * plane + y * nx + x;
                    keep_extreme(&mut r[x], an.refl_dbz[i] - bg.refl_dbz[i]);
                    keep_extreme(&mut w[x], an.w_mps[i] - bg.w_mps[i]);
                    keep_extreme(&mut q[x], an.qv_kgkg[i] - bg.qv_kgkg[i]);
                    if (1500.0..=10000.0).contains(&bg.z_agl_m[i]) {
                        keep_extreme(&mut t[x], an.t_k[i] - bg.t_k[i]);
                    }
                }
            }
        });
    // Verify exactly the same accepted super-obs, including clear air.
    // Re-running QC could drop corrected echoes. Compare unclipped RMS at
    // their centroids for both states, independent of solver linearization.
    let mut count = [0usize; 2];
    let mut before = [0.0; 2];
    let mut after = [0.0; 2];
    for o in obs {
        let b = simulate(bg, o);
        let a = simulate(an, o);
        let kind = usize::from(o.kind == VELOCITY);
        count[kind] += 1;
        before[kind] += f64::from(o.obs_val - b).powi(2);
        after[kind] += f64::from(o.obs_val - a).powi(2);
        if o.kind == VELOCITY {
            let i = o.iy.round() as usize * nx + o.ix.round() as usize;
            keep_extreme(&mut maps.delta_vr_mps[i], a - b);
        }
    }
    let rms = |sum: f64, n: usize| (sum / n.max(1) as f64).sqrt() as f32;
    telemetry.bg_refl_rms_dbz = rms(before[0], count[0]);
    telemetry.an_refl_rms_dbz = rms(after[0], count[0]);
    telemetry.bg_vel_rms_mps = rms(before[1], count[1]);
    telemetry.an_vel_rms_mps = rms(after[1], count[1]);
    maps
}

fn nowcast(frames: &[(u32, &CompactFrame)], lead: u32) -> Vec<CompactFrame> {
    let scans = frames.iter().map(|&(_, frame)| frame).filter(|f| {
        f.sweeps.iter().any(|s| {
            matches!(
                s.product,
                Product::Reflectivity | Product::CompositeReflectivity
            )
        })
    });
    let Some(latest) = scans.clone().max_by_key(|f| f.timestamp_utc) else {
        return Vec::new();
    };
    let prev = scans
        .filter(|f| f.site_id == latest.site_id && f.timestamp_utc < latest.timestamp_utc)
        .max_by_key(|f| f.timestamp_utc);
    generate_5min_nowcast_frames(
        prev,
        latest,
        StormMotion::default(),
        &NowcastFlowConfig {
            total_lead_minutes: lead,
            ..Default::default()
        },
    )
}

/// Cycle a complete WRF mass-grid state. History is oldest first, at
/// five-minute spacing. Radar slots increase toward the latest scan (0..=3).
/// Timings are wall-clock milliseconds, including transfers and CPU retries.
pub fn run_flash_da_cycle(
    background: &WrfFullState3D,
    history_states: &[&WrfFullState3D],
    radar_frames: &[(u32, &CompactFrame)],
    cfg: &FlashDaConfig,
    cycle_index: u32,
    gpu: Option<&dyn FlashDaGpuAccelerator>,
    on_stage: &mut dyn FnMut(&str),
) -> FlashDaCycleOutput {
    let start = Instant::now();
    let mut telemetry = FlashDaTelemetry {
        cycle_index,
        active: cfg.enabled,
        ..Default::default()
    };
    let mut analysis_state = background.clone();
    let stride = if background.nx.max(background.ny) >= 400 {
        2
    } else {
        1
    };
    let mut batch = if cfg.enabled {
        on_stage("Super-obbing");
        build_superobs_for_wrf(radar_frames, background, stride, cfg.clear_air_suppression)
    } else {
        Default::default()
    };
    telemetry.radar_sites_used = batch.radar_sites.len() as u32;
    telemetry.superobs_count = batch.obs.len();
    let mut spread = vec![0.0; background.nx * background.ny];
    if !batch.obs.is_empty() {
        on_stage("Stage 1 FlashDA");
        let stage = Instant::now();
        rotate_beams(background, &mut batch.obs);
        stage_one(
            background,
            &mut analysis_state,
            &batch.obs,
            cfg,
            gpu,
            &mut telemetry,
        );
        telemetry.stage1_ms = ms(stage);
        if cfg.enable_4denvar {
            on_stage("Stage 2 4DEnVar");
            let stage = Instant::now();
            let result = stage_two(&mut analysis_state, history_states, &batch.obs, cfg);
            telemetry.iterations_4denvar = result.iterations;
            spread = result.spread_refl_2d;
            telemetry.stage2_4denvar_ms = ms(stage);
        }
    }
    if cfg.enabled {
        on_stage("Post-Analysis Verification");
    }
    let increments_2d = diagnostics(
        background,
        &analysis_state,
        &batch.obs,
        spread,
        &mut telemetry,
    );
    drop(batch);
    let nowcast_frames = if cfg.enabled && cfg.instant_5min_nowcast && !radar_frames.is_empty() {
        on_stage("Instant 5-Min Nowcast");
        nowcast(radar_frames, cfg.nowcast_lead_minutes)
    } else {
        Vec::new()
    };
    telemetry.stage_label = if !cfg.enabled {
        "FlashDA disabled"
    } else if telemetry.superobs_count == 0 {
        "No accepted radar observations"
    } else {
        "Analysis complete"
    }
    .into();
    telemetry.total_da_ms = ms(start);
    FlashDaCycleOutput {
        analysis_state,
        increments_2d,
        telemetry,
        nowcast_frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::CompactSweep;
    use std::sync::Mutex;

    fn background(nx: usize, nz: usize) -> WrfFullState3D {
        let plane = nx * nx;
        let n = plane * nz;
        let km = |i: usize| i as f32 - (nx / 2) as f32;
        let mut bg = WrfFullState3D {
            nx,
            ny: nx,
            nz,
            dx_m: 1000.0,
            timestamp_utc: Default::default(),
            source_label: "synthetic".into(),
            lats: (0..plane).map(|i| 35.0 + km(i / nx) / 111.2).collect(),
            lons: (0..plane).map(|i| -97.0 + km(i % nx) / 91.1).collect(),
            hgt_m: vec![200.0; plane],
            t2_k: vec![],
            q2_kgkg: vec![],
            psfc_pa: vec![],
            u10_mps: vec![],
            v10_mps: vec![],
            z_agl_m: vec![0.0; n],
            p_pa: vec![0.0; n],
            t_k: vec![0.0; n],
            qv_kgkg: vec![0.002; n],
            qr_kgkg: vec![0.0; n],
            qg_kgkg: vec![0.0; n],
            qh_kgkg: vec![0.0; n],
            u_mps: vec![2.0; n],
            v_mps: vec![1.0; n],
            w_mps: vec![0.0; n],
            refl_dbz: vec![-10.0; n],
            zdr_db: None,
            cc: None,
        };
        for i in 0..n {
            let z = 100.0 + 500.0 * (i / plane) as f32;
            bg.z_agl_m[i] = z;
            bg.t_k[i] = (294.0 - 0.006 * z).max(215.0);
            bg.p_pa[i] = 98000.0 * (-z / 8200.0).exp();
            if z > 7000.0 {
                continue;
            }
            let x = km(i % nx);
            let y = km(i / nx % nx);
            // Core displaced north, independent false storm to the west.
            let displaced = 39.0 - 0.52 * ((x - 16.0).powi(2) + (y - 7.0).powi(2));
            let false_storm = 44.0 - 0.6 * ((x + 16.0).powi(2) + y * y);
            if displaced.max(false_storm) > -10.0 {
                bg.refl_dbz[i] = displaced.max(false_storm);
                sync_echo(
                    &mut bg.refl_dbz[i],
                    &mut bg.qr_kgkg[i],
                    &mut bg.qg_kgkg[i],
                    &mut bg.qh_kgkg[i],
                    bg.t_k[i],
                    bg.p_pa[i],
                    bg.qv_kgkg[i],
                );
            }
        }
        bg
    }

    fn radar(center: f32, minute: i64) -> CompactFrame {
        swept_storm(center, minute, 1.0, 60)
    }

    fn swept_storm(center: f32, minute: i64, scale: f32, gates: usize) -> CompactFrame {
        let mut sweeps = Vec::new();
        let az: Vec<_> = (0..180).map(|ray| ray as f32 * 2.0).collect();
        for el in [0.5_f32, 5.0, 11.0, 17.0] {
            let mut refl = Vec::new();
            let mut vr = Vec::new();
            for a in &az {
                let (s, c) = a.to_radians().sin_cos();
                for gate in 0..gates {
                    let range = (gate as f32 + 0.5) * 0.5 * el.to_radians().cos();
                    let (x, y) = ((range * s - center) / scale, range * c / scale);
                    let dbz = (54.0 - 0.55 * (x * x + y * y)).max(0.0);
                    refl.push(dbz);
                    vr.push(if dbz >= 5.0 {
                        (14.0 - 0.7 * y) * s + (4.0 + 0.7 * x) * c
                    } else {
                        f32::NAN
                    });
                }
            }
            for (product, values) in [(Product::Reflectivity, refl), (Product::Velocity, vr)] {
                sweeps.push(CompactSweep::from_f32_grid(
                    product, el, 48.0, 0.0, 500.0, &az, &values, None,
                ));
            }
        }
        CompactFrame {
            id: 1,
            site_id: "KAAA".into(),
            site_lat: 35.0,
            site_lon: -97.0,
            site_elev_m: 200.0,
            timestamp_utc: chrono::DateTime::UNIX_EPOCH + chrono::Duration::minutes(minute),
            source_label: "synthetic".into(),
            vcp: None,
            sweeps,
        }
    }

    fn improved(t: &FlashDaTelemetry) {
        assert!(
            t.bg_refl_rms_dbz > 0.0 && t.an_refl_rms_dbz < t.bg_refl_rms_dbz,
            "{t:?}"
        );
        assert!(
            t.bg_vel_rms_mps > 0.0 && t.an_vel_rms_mps < t.bg_vel_rms_mps,
            "{t:?}"
        );
        assert!(t.stage1_ms > 0.0 && t.stage2_4denvar_ms > 0.0 && t.iterations_4denvar > 0);
        assert!(t.total_da_ms >= t.stage1_ms + t.stage2_4denvar_ms);
    }

    #[test]
    fn hybrid_cycle_moves_echo_clears_false_storm_and_reduces_both_errors() {
        let bg = background(64, 14);
        let mut old = bg.clone();
        old.u_mps.fill(1.0);
        let latest = radar(16.0, 10);
        let prev = radar(15.0, 5);
        let mut other = radar(14.0, 0);
        other.site_id = "KBBB".into();
        let frames = [(2, &latest), (0, &other), (1, &prev)];
        let cfg = FlashDaConfig {
            nowcast_lead_minutes: 10,
            ..Default::default()
        };
        let mut stages = Vec::new();
        let out = run_flash_da_cycle(&bg, &[&old, &bg], &frames, &cfg, 9, None, &mut |s| {
            stages.push(s.to_owned())
        });
        let t = &out.telemetry;
        eprintln!("{t:?}");
        improved(t);
        assert_eq!((t.cycle_index, t.radar_sites_used), (9, 2));
        assert!(!t.used_cuda && t.peak_vram_mb == 0.0);
        assert_eq!(
            stages,
            [
                "Super-obbing",
                "Stage 1 FlashDA",
                "Stage 2 4DEnVar",
                "Post-Analysis Verification",
                "Instant 5-Min Nowcast"
            ]
        );
        assert_eq!(out.nowcast_frames.len(), 2);
        assert_eq!(out.nowcast_frames[0].site_id, latest.site_id);
        assert_eq!(
            out.nowcast_frames[1].timestamp_utc,
            latest.timestamp_utc + chrono::Duration::minutes(10)
        );
        let an = &out.analysis_state;
        let core = 32 * 64 + 48;
        let false_echo = 32 * 64 + 16;
        assert!(an.refl_dbz[core] > bg.refl_dbz[core] + 10.0);
        assert!(an.refl_dbz[false_echo] < bg.refl_dbz[false_echo] - 10.0);
        let rho = an.p_pa[core] / (287.05 * an.t_k[core] * (1.0 + an.qv_kgkg[core] / 0.622));
        let z = hydrometeors_to_dbz(an.qr_kgkg[core], an.qg_kgkg[core], an.qh_kgkg[core], rho);
        assert!((z - an.refl_dbz[core]).abs() < 0.001);
        let maps = &out.increments_2d;
        assert!(maps.delta_dbz[false_echo] < 0.0 && maps.delta_dbz[core] > 0.0);
        for field in [
            &maps.delta_dbz,
            &maps.delta_t_k,
            &maps.delta_w_mps,
            &maps.delta_wind_mps,
            &maps.spread_dbz,
            &maps.delta_vr_mps,
            &maps.delta_qv_kgkg,
        ] {
            assert_eq!(field.len(), 64 * 64);
            assert!(field.iter().all(|x| x.is_finite()) && field.iter().any(|x| *x > 0.0));
        }
    }

    #[derive(Default)]
    struct MockGpu {
        passes: Mutex<Vec<(f32, f32)>>,
        fail: bool,
    }

    impl FlashDaGpuAccelerator for MockGpu {
        fn cressman_3d(
            &self,
            nx: usize,
            ny: usize,
            nz: usize,
            obs: &[RadarSuperOb],
            rh: f32,
            rz: f32,
        ) -> Result<DaGpuIncrements, String> {
            self.passes.lock().unwrap().push((rh, rz));
            if self.fail {
                return Err("device unavailable".into());
            }
            let mut out = cressman_cpu(nx, ny, nz, obs, rh, rz);
            out.peak_vram_mb = rh * 10.0;
            Ok(out)
        }
        fn damp_divergence_3d(
            &self,
            nx: usize,
            ny: usize,
            nz: usize,
            dx: f32,
            dz: f32,
            u: &mut [f32],
            v: &mut [f32],
            w: &mut [f32],
            iters: u32,
        ) -> Result<f32, String> {
            assert_eq!((dx, dz), (1000.0, 500.0));
            assert_eq!(nx * ny * nz, u.len());
            assert!(iters > 0 && w.iter().any(|x| *x > 0.0));
            u[0] = 3.0;
            v[0] = -4.0;
            w[0] = 2.0;
            if self.fail {
                Err("partial readback".into())
            } else {
                Ok(1.0)
            }
        }
    }

    #[test]
    fn gpu_reports_peak_and_applies_balanced_winds_or_retries_cleanly() {
        let bg = background(64, 14);
        let scan = radar(16.0, 0);
        let cfg = FlashDaConfig {
            enable_4denvar: false,
            instant_5min_nowcast: false,
            ..Default::default()
        };
        let run = |gpu: Option<&dyn FlashDaGpuAccelerator>| {
            run_flash_da_cycle(&bg, &[], &[(0, &scan)], &cfg, 1, gpu, &mut |_| {})
        };
        let mut gpu = MockGpu::default();
        let out = run(Some(&gpu));
        assert_eq!(*gpu.passes.lock().unwrap(), [(8.0, 3.0), (4.0, 1.5)]);
        assert!(out.telemetry.used_cuda);
        assert_eq!(out.telemetry.peak_vram_mb, 80.0);
        assert_eq!(out.telemetry.stage2_4denvar_ms, 0.0);
        assert!(out.nowcast_frames.is_empty());
        assert_eq!(out.increments_2d.delta_wind_mps[0], 5.0);
        assert_eq!(out.analysis_state.w_mps[0], 2.0);
        gpu.fail = true;
        let retry = run(Some(&gpu));
        let cpu = run(None);
        assert!(!retry.telemetry.used_cuda && retry.telemetry.peak_vram_mb == 0.0);
        assert_eq!(retry.analysis_state, cpu.analysis_state);
        assert_eq!(retry.telemetry.an_vel_rms_mps, cpu.telemetry.an_vel_rms_mps);
    }

    #[test]
    fn stage_two_reprojects_instead_of_reusing_original_departures() {
        let mut state = background(4, 2);
        // Rotated grid: positive i points north and positive j points west.
        for i in 0..16 {
            state.lats[i] = 35.0 + (i % 4) as f32 * 0.01;
            state.lons[i] = -97.0 - (i / 4) as f32 * 0.01;
        }
        state.refl_dbz.fill(43.1);
        state.v_mps[..16].fill(-5.0);
        state.v_mps[16..].fill(-15.0);
        state.w_mps.fill(5.4);
        let velocity = RadarSuperOb {
            ix: 1.5,
            iy: 1.5,
            iz: 0.5,
            obs_val: 8.0,
            bg_val: 0.0,
            innovation: 8.0,
            obs_err_var: 2.25,
            beam_ux: 0.8,
            beam_uy: 0.0,
            beam_uz: 0.6,
            time_slot: 0,
            kind: VELOCITY,
        };
        let mut obs = [
            velocity,
            RadarSuperOb {
                obs_val: 43.1,
                innovation: 43.1,
                kind: ObsKind::ReflectivityDbz as u32,
                ..velocity
            },
        ];
        rotate_beams(&state, &mut obs);
        assert_eq!(simulate(&state, &obs[0]), 8.0);
        let before = state.clone();
        let result = stage_two(&mut state, &[], &obs, &Default::default());
        assert_eq!(result.iterations, 0);
        assert_eq!(state, before);
    }

    #[test]
    fn disabled_cycle_is_a_noop_and_single_scan_can_nowcast_without_damping() {
        let bg = background(64, 14);
        let scan = radar(16.0, 0);
        let gpu = MockGpu::default();
        let mut cfg = FlashDaConfig {
            enabled: false,
            enable_4denvar: false,
            mass_continuity_damping: false,
            nowcast_lead_minutes: 5,
            ..Default::default()
        };
        let run = |cfg: &FlashDaConfig| {
            run_flash_da_cycle(&bg, &[], &[(0, &scan)], cfg, 1, Some(&gpu), &mut |_| {})
        };
        let disabled = run(&cfg);
        assert!(!disabled.telemetry.active);
        assert_eq!(disabled.analysis_state, bg);
        assert!(disabled.nowcast_frames.is_empty() && gpu.passes.lock().unwrap().is_empty());
        cfg.enabled = true;
        let out = run(&cfg);
        assert!(out.telemetry.used_cuda);
        assert_eq!(out.nowcast_frames.len(), 1);
        assert_eq!(out.analysis_state.w_mps[0], 0.0);
        assert!(out.increments_2d.delta_w_mps.iter().any(|&w| w > 0.0));
    }

    #[test]
    fn empty_window_does_not_adjust_background() {
        let bg = background(16, 4);
        let out = run_flash_da_cycle(&bg, &[], &[], &Default::default(), 4, None, &mut |_| {});
        assert_eq!(out.analysis_state, bg);
        assert_eq!(out.telemetry.superobs_count, 0);
        assert_eq!(out.telemetry.iterations_4denvar, 0);
        assert!(out.increments_2d.spread_dbz.iter().all(|&x| x == 0.0));
        assert!(out.nowcast_frames.is_empty());
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "wall-clock budget requires an optimized build"
    )]
    fn full_cycle_240x240x49_under_seven_seconds() {
        let bg = background(240, 49);
        let prev = swept_storm(42.0, 0, 4.0, 200);
        let latest = swept_storm(44.0, 5, 4.0, 200);
        let start = Instant::now();
        let out = run_flash_da_cycle(
            &bg,
            &[],
            &[(0, &prev), (1, &latest)],
            &Default::default(),
            1,
            None,
            &mut |_| {},
        );
        let elapsed = start.elapsed();
        eprintln!("240x240x49 in {elapsed:?}, {:?}", out.telemetry);
        improved(&out.telemetry);
        assert_eq!(out.nowcast_frames.len(), 12);
        assert!(out.telemetry.superobs_count > 40_000);
        assert!(elapsed.as_secs_f32() < 7.0, "{elapsed:?}");
    }
}
