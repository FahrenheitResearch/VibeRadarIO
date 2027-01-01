//! Scan-time scheduling for FlashDA. Keep one scheduler per forecast domain
//! and supply the current radar window and one surface report per station.

use crate::barnes_oi::{BarnesConfig, SurfaceStationOb, barnes_surface_increments_for_wrf};
use crate::flash_da_engine::{FlashDaCycleOutput, FlashDaGpuAccelerator, run_flash_da_cycle};
use crate::wrfout_thermo::WrfFullState3D;
use chrono::{DateTime, Utc};
use rayon::prelude::*;
use rs_core::{CompactFrame, FlashDaConfig};
use std::borrow::Cow;
use std::f32::consts::FRAC_PI_2;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RapidCycleConfig {
    pub enabled: bool,
    pub min_cycle_interval_secs: u64,
    pub blend_surface_barnes: bool,
    pub surface_blend_weight: f32,
    pub adaptive_core_localization: bool,
    pub max_history_cycles: usize,
}

impl Default for RapidCycleConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_cycle_interval_secs: 300,
            blend_surface_barnes: true,
            surface_blend_weight: 0.45,
            adaptive_core_localization: true,
            max_history_cycles: 12,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RapidCycleMetrics {
    pub completed_cycles: u32,
    /// Newest scan in the last completed window, independent of wall time.
    pub last_cycle_utc: Option<DateTime<Utc>>,
    pub surface_stations_blended: usize,
    pub effective_loc_km: f32,
    pub bg_dbz_rms_history: Vec<f32>,
    pub an_dbz_rms_history: Vec<f32>,
    pub total_cycle_ms_history: Vec<f32>,
}

// Barnes returns gridded departures only. Count eligible reports inside the
// actual grid perimeter, including stations on edges of rotated domains.
fn station_count(state: &WrfFullState3D, obs: &[SurfaceStationOb]) -> usize {
    let (nx, ny) = (state.nx, state.ny);
    let origin = f64::from(state.lons[(ny / 2) * nx + nx / 2]);
    let x = |lon: f64| (lon - origin + 180.0).rem_euclid(360.0) - 180.0;
    let boundary: Vec<_> = (0..nx)
        .chain((1..ny).map(|j| j * nx + nx - 1))
        .chain((0..nx - 1).rev().map(|i| (ny - 1) * nx + i))
        .chain((0..ny - 1).rev().map(|j| j * nx))
        .map(|i| (x(state.lons[i].into()), f64::from(state.lats[i])))
        .collect();
    obs.iter()
        .filter(|o| {
            o.lat.abs() <= 90.0
                && o.lon.abs() <= 180.0
                && o.elev_m.is_finite()
                && [o.temp_f, o.dewpoint_f, o.mslp_hpa, o.u10_mps, o.v10_mps]
                    .into_iter()
                    .flatten()
                    .any(f32::is_finite)
        })
        .filter(|o| {
            let (px, py) = (x(o.lon), o.lat);
            let mut inside = false;
            for &[(ax, ay), (bx, by)] in boundary.array_windows() {
                let cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax);
                if cross.abs() < 1e-12
                    && (ax.min(bx)..=ax.max(bx)).contains(&px)
                    && (ay.min(by)..=ay.max(by)).contains(&py)
                {
                    return true;
                }
                if (ay > py) != (by > py) && (cross < 0.0) == (by > ay) {
                    inside = !inside;
                }
            }
            inside
        })
        .count()
}

fn blend_weight(weight: f32) -> f32 {
    if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Blend grid-relative departures into the surface and mass levels below
/// 1.2 km AGL. Moisture and pressure corrections are limited to 20 g/kg
/// and 50 hPa. Returns the number of in-domain reports with usable fields
/// supplied to Barnes (its internal per-field QC flags are private).
pub fn blend_barnes_surface_into_wrf(
    state: &mut WrfFullState3D,
    obs: &[SurfaceStationOb],
    weight: f32,
) -> usize {
    let weight = blend_weight(weight);
    if weight == 0.0 || obs.is_empty() {
        return 0;
    }
    let (mut dt, mut dq, mut du, mut dv, mut dp) =
        barnes_surface_increments_for_wrf(obs, state, BarnesConfig::default());
    let plane = dt.len();
    if plane == 0 {
        return 0;
    }
    let count = station_count(state, obs);
    if count == 0 {
        return 0;
    }

    // Limit the weighted correction once, before tapering. Clipping each
    // level separately would flatten the profile for large innovations.
    let limit = |d: f32, cap: f32| {
        if d.is_finite() {
            (weight * d).clamp(-cap, cap)
        } else {
            0.0
        }
    };
    for i in 0..plane {
        dt[i] = limit(dt[i], 8.0);
        dq[i] = limit(dq[i], 0.02);
        du[i] = limit(du[i], 12.0);
        dv[i] = limit(dv[i], 12.0);
        dp[i] = limit(dp[i], 5000.0);
    }
    type Fields<'a> = (
        &'a mut f32,
        &'a mut f32,
        &'a mut f32,
        &'a mut f32,
        &'a mut f32,
    );
    let apply = |i: usize, taper: f32, (t, q, u, v, p): Fields<'_>| {
        let update = |value: f32, delta: f32, fallback: f32| {
            if value.is_finite() {
                value + taper * delta
            } else {
                fallback
            }
        };
        *t = update(*t, dt[i], 288.15);
        *q = update(*q, dq[i], 0.0).max(0.0);
        *u = update(*u, du[i], 0.0);
        *v = update(*v, dv[i], 0.0);
        *p = update(*p, dp[i], 100_000.0).max(1.0);
    };
    (
        &mut state.t2_k,
        &mut state.q2_kgkg,
        &mut state.u10_mps,
        &mut state.v10_mps,
        &mut state.psfc_pa,
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(i, fields)| apply(i, 1.0, fields));
    (
        &mut state.t_k,
        &mut state.qv_kgkg,
        &mut state.u_mps,
        &mut state.v_mps,
        &mut state.p_pa,
    )
        .into_par_iter()
        .zip(&state.z_agl_m)
        .enumerate()
        .for_each(|(i, (fields, &z))| {
            if (0.0..1200.0).contains(&z) {
                let taper = (FRAC_PI_2 * (z / 1200.0)).cos().powi(2);
                apply(i % plane, taper, fields);
            }
        });
    count
}

/// Use column maxima so the core area fraction is independent of vertical
/// resolution. A single intense cell can tighten the domain-wide 4DEnVar
/// radius even on a large grid. Missing columns contribute to neither count.
pub fn compute_adaptive_localization_km(state: &WrfFullState3D, base_km: f32) -> f32 {
    let Some(plane) = state.nx.checked_mul(state.ny) else {
        return base_km;
    };
    if plane == 0 || state.refl_dbz.is_empty() {
        return base_km;
    }
    let (valid, cores, peak) = (0..plane)
        .into_par_iter()
        .with_min_len(256)
        .map(|i| {
            let peak = state
                .refl_dbz
                .chunks_exact(plane)
                .take(state.nz)
                .map(|level| level[i])
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            (
                usize::from(peak.is_finite()),
                usize::from(peak >= 45.0),
                peak,
            )
        })
        .reduce(
            || (0, 0, f32::NEG_INFINITY),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2)),
        );
    if cores == 0 {
        return base_km;
    }
    let smooth = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    // Saturate at 65 dBZ and 5% core coverage. Peak intensity carries
    // most of the weight to preserve isolated storms.
    let intensity = smooth((peak - 45.0) / 20.0);
    let density = smooth(cores as f32 / valid as f32 / 0.05);
    base_km * (1.0 - 0.45 * (0.75 * intensity + 0.25 * density))
}

#[derive(Clone, Debug, Default)]
pub struct RapidRefreshScheduler {
    pub config: RapidCycleConfig,
    pub metrics: RapidCycleMetrics,
}

impl RapidRefreshScheduler {
    pub fn new(mut config: RapidCycleConfig) -> Self {
        config.surface_blend_weight = blend_weight(config.surface_blend_weight);
        Self {
            config,
            metrics: RapidCycleMetrics::default(),
        }
    }

    /// Replayed and out-of-order scans never trigger, even at zero interval.
    pub fn should_trigger(&self, newest_radar_utc: DateTime<Utc>) -> bool {
        self.config.enabled
            && self.metrics.last_cycle_utc.is_none_or(|last| {
                newest_radar_utc > last
                    && (newest_radar_utc - last).num_seconds() as u64
                        >= self.config.min_cycle_interval_secs
            })
    }

    /// Run once per eligible radar window. Disabled, empty or premature
    /// windows return an inactive output without changing cycle history.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rapid_cycle(
        &mut self,
        background: &WrfFullState3D,
        history_states: &[&WrfFullState3D],
        radar_frames: &[(u32, &CompactFrame)],
        surface_obs: &[SurfaceStationOb],
        da_cfg: &FlashDaConfig,
        gpu: Option<&dyn FlashDaGpuAccelerator>,
        on_stage: &mut dyn FnMut(&str),
    ) -> FlashDaCycleOutput {
        let start = Instant::now();
        let newest = radar_frames
            .iter()
            .map(|(_, frame)| frame.timestamp_utc)
            .max();
        let mut cfg = da_cfg.clone();
        if !cfg.enabled || !newest.is_some_and(|t| self.should_trigger(t)) {
            // Preserve the engine's zero-filled, domain-sized diagnostic maps.
            cfg.enabled = false;
            let mut skipped = run_flash_da_cycle(
                background,
                &[],
                &[],
                &cfg,
                self.metrics.completed_cycles,
                None,
                on_stage,
            );
            skipped.telemetry.stage_label = "Rapid cycle skipped".into();
            return skipped;
        }

        if self.config.adaptive_core_localization {
            on_stage("Adaptive localization");
            cfg.localization_h_km =
                compute_adaptive_localization_km(background, cfg.localization_h_km);
        }
        let mut initial = Cow::Borrowed(background);
        let weight = blend_weight(self.config.surface_blend_weight);
        let stations =
            if self.config.blend_surface_barnes && weight > 0.0 && !surface_obs.is_empty() {
                on_stage("Surface Barnes blending");
                blend_barnes_surface_into_wrf(initial.to_mut(), surface_obs, weight)
            } else {
                0
            };
        let cycle = self.metrics.completed_cycles.saturating_add(1);
        let output = run_flash_da_cycle(
            &initial,
            history_states,
            radar_frames,
            &cfg,
            cycle,
            gpu,
            on_stage,
        );
        let m = &mut self.metrics;
        m.completed_cycles = cycle;
        m.last_cycle_utc = newest;
        m.surface_stations_blended = stations;
        m.effective_loc_km = cfg.localization_h_km;
        for (history, sample) in [
            (&mut m.bg_dbz_rms_history, output.telemetry.bg_refl_rms_dbz),
            (&mut m.an_dbz_rms_history, output.telemetry.an_refl_rms_dbz),
            (
                &mut m.total_cycle_ms_history,
                start.elapsed().as_secs_f32() * 1000.0,
            ),
        ] {
            history.push(sample);
            history.drain(..history.len().saturating_sub(self.config.max_history_cycles));
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use rs_core::{CompactSweep, Product};

    const SIDE: usize = 17;
    const PLANE: usize = SIDE * SIDE;
    const CENTER: usize = PLANE / 2;

    fn background() -> WrfFullState3D {
        let n = PLANE * 6;
        let offset = |i: usize| i as f32 - (SIDE / 2) as f32;
        let z = |i: usize| (i / PLANE) as f32 * 300.0;
        WrfFullState3D {
            nx: SIDE,
            ny: SIDE,
            nz: 6,
            dx_m: 1000.0,
            timestamp_utc: DateTime::UNIX_EPOCH,
            source_label: "synthetic".into(),
            lats: (0..PLANE)
                .map(|i| 35.0 + offset(i / SIDE) / 111.2)
                .collect(),
            lons: (0..PLANE)
                .map(|i| -97.0 + offset(i % SIDE) / 91.1)
                .collect(),
            hgt_m: vec![0.0; PLANE],
            t2_k: vec![299.0; PLANE],
            q2_kgkg: vec![0.010; PLANE],
            psfc_pa: vec![100_000.0; PLANE],
            u10_mps: vec![0.0; PLANE],
            v10_mps: vec![0.0; PLANE],
            z_agl_m: (0..n).map(z).collect(),
            p_pa: (0..n).map(|i| 100_000.0 * (-z(i) / 8200.0).exp()).collect(),
            t_k: (0..n).map(|i| 299.0 - z(i) * 0.0065).collect(),
            qv_kgkg: vec![0.010; n],
            qr_kgkg: vec![0.0; n],
            qg_kgkg: vec![0.0; n],
            qh_kgkg: vec![0.0; n],
            u_mps: vec![0.0; n],
            v_mps: vec![0.0; n],
            w_mps: vec![0.0; n],
            refl_dbz: vec![-10.0; n],
            zdr_db: None,
            cc: None,
        }
    }

    fn dryline(w: &WrfFullState3D) -> [SurfaceStationOb; 2] {
        [
            (CENTER - 5, 86.0, 42.0, 6.0),
            (CENTER + 5, 72.0, 66.0, -6.0),
        ]
        .map(|(i, t, td, u)| SurfaceStationOb {
            station_id: format!("S{i}"),
            lat: w.lats[i].into(),
            lon: w.lons[i].into(),
            elev_m: 0.0,
            temp_f: Some(t),
            dewpoint_f: Some(td),
            mslp_hpa: Some(1004.0),
            u10_mps: Some(u),
            v10_mps: Some(3.0),
            timestamp_utc: w.timestamp_utc,
        })
    }

    fn scan(minute: i64) -> CompactFrame {
        let az: Vec<_> = (0..36).map(|ray| ray as f32 * 10.0).collect();
        let mut echo = Vec::new();
        for a in &az {
            let (s, c) = a.to_radians().sin_cos();
            for gate in 0..14 {
                let r = 0.5 * (gate as f32 + 0.5);
                let x = r * s - (minute as f32 / 5.0 - 2.0);
                let y = r * c;
                echo.push((54.0 - 1.8 * (x * x + y * y)).max(0.0));
            }
        }
        CompactFrame {
            id: minute as u64,
            site_id: "KAAA".into(),
            site_lat: 35.0,
            site_lon: -97.0,
            site_elev_m: 0.0,
            timestamp_utc: DateTime::UNIX_EPOCH + Duration::minutes(minute),
            source_label: "synthetic".into(),
            vcp: None,
            sweeps: vec![CompactSweep::from_f32_grid(
                Product::Reflectivity,
                5.0,
                0.0,
                0.0,
                500.0,
                &az,
                &echo,
                None,
            )],
        }
    }

    #[test]
    fn debounce_uses_elapsed_scan_time_and_rejects_replays() {
        let mut scheduler = RapidRefreshScheduler::default();
        let t = DateTime::UNIX_EPOCH + Duration::milliseconds(750);
        assert!(scheduler.should_trigger(t));
        scheduler.metrics.last_cycle_utc = Some(t);
        assert!(!scheduler.should_trigger(t - Duration::minutes(10)));
        assert!(!scheduler.should_trigger(t + Duration::milliseconds(299_999)));
        assert!(scheduler.should_trigger(t + Duration::seconds(300)));
        scheduler.config.min_cycle_interval_secs = 900;
        assert!(!scheduler.should_trigger(t + Duration::minutes(14)));
        assert!(scheduler.should_trigger(t + Duration::minutes(15)));
        scheduler.config.min_cycle_interval_secs = u64::MAX;
        assert!(!scheduler.should_trigger(t + Duration::days(1)));
        scheduler.config.min_cycle_interval_secs = 0;
        assert!(!scheduler.should_trigger(t));
        assert!(scheduler.should_trigger(t + Duration::milliseconds(1)));
        scheduler.config.enabled = false;
        assert!(!scheduler.should_trigger(t + Duration::days(1)));
    }

    #[test]
    fn dryline_errors_decrease_and_all_five_fields_taper_with_agl() {
        let before = background();
        let mut w = before.clone();
        let obs = dryline(&w);
        assert_eq!(blend_barnes_surface_into_wrf(&mut w, &obs, 0.45), 2);
        for (i, ob) in [CENTER - 5, CENTER + 5].into_iter().zip(obs) {
            let errors = |state: &WrfFullState3D| {
                let q = state.q2_kgkg[i];
                let vapor_hpa = state.psfc_pa[i] * 0.01 * q / (0.622 + q);
                let log = (vapor_hpa / 6.112).ln();
                let td_c = 243.5 * log / (17.67 - log);
                let t_f = (state.t2_k[i] - 273.15) * 1.8 + 32.0;
                [
                    (t_f - ob.temp_f.unwrap()).abs(),
                    (td_c * 1.8 + 32.0 - ob.dewpoint_f.unwrap()).abs(),
                ]
            };
            for (after, prior) in errors(&w).into_iter().zip(errors(&before)) {
                assert!(after < prior, "{after} vs {prior}");
            }
            for (surface, levels, old, tolerance) in [
                (w.t2_k[i] - before.t2_k[i], &w.t_k, &before.t_k, 0.0001),
                (
                    w.q2_kgkg[i] - before.q2_kgkg[i],
                    &w.qv_kgkg,
                    &before.qv_kgkg,
                    1e-8,
                ),
                (w.u10_mps[i], &w.u_mps, &before.u_mps, 1e-5),
                (w.v10_mps[i], &w.v_mps, &before.v_mps, 1e-5),
                (
                    w.psfc_pa[i] - before.psfc_pa[i],
                    &w.p_pa,
                    &before.p_pa,
                    0.01,
                ),
            ] {
                assert!(surface.abs() > tolerance);
                for (k, factor) in [1.0, 0.8535534, 0.5, 0.1464466].into_iter().enumerate() {
                    let j = i + k * PLANE;
                    assert!((levels[j] - old[j] - surface * factor).abs() < tolerance);
                }
                assert_eq!(levels[4 * PLANE..], old[4 * PLANE..]);
            }
        }
        assert!(w.u10_mps[CENTER - 5] > 0.0 && w.u10_mps[CENTER + 5] < 0.0);
    }

    #[test]
    fn blend_limits_extremes_and_skips_unusable_reports() {
        let mut w = background();
        let [mut ob, mut outside] = dryline(&w);
        outside.lon = 0.0;
        ob.temp_f = Some(150.0);
        ob.u10_mps = Some(99.0);
        ob.v10_mps = Some(-99.0);
        let obs = [ob, outside];
        for weight in [-1.0, 0.0, f32::NAN] {
            assert_eq!(blend_barnes_surface_into_wrf(&mut w, &obs, weight), 0);
            assert_eq!(w, background());
        }
        assert_eq!(blend_barnes_surface_into_wrf(&mut w, &obs[1..], 1.0), 0);
        w.qv_kgkg[0] = 0.0001;
        w.u_mps[0] = f32::NAN;
        let mut full = w.clone();
        assert_eq!(blend_barnes_surface_into_wrf(&mut w, &obs, 2.0), 1);
        blend_barnes_surface_into_wrf(&mut full, &obs, 1.0);
        assert_eq!(w, full);
        assert_eq!(w.t2_k[CENTER], 307.0);
        assert_eq!((w.u10_mps[CENTER], w.v10_mps[CENTER]), (12.0, -12.0));
        assert_eq!(w.qv_kgkg[0], 0.0);
        assert!(w.u_mps.iter().chain(&w.v_mps).all(|x| x.abs() <= 12.0));
        assert!((w.u_mps[2 * PLANE + CENTER] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn core_peak_and_area_tighten_localization_with_a_floor() {
        let mut w = background();
        let radius = |w: &WrfFullState3D| compute_adaptive_localization_km(w, 20.0);
        assert_eq!(radius(&w), 20.0);
        w.refl_dbz.fill(35.0);
        w.refl_dbz[0] = f32::INFINITY;
        w.refl_dbz[1] = f32::NAN;
        assert_eq!(radius(&w), 20.0);
        w.refl_dbz[PLANE + CENTER] = 45.0;
        let weak = radius(&w);
        w.refl_dbz[PLANE + CENTER] = 65.0;
        let isolated = radius(&w);
        assert!(isolated < weak && weak < 20.0);
        w.refl_dbz[CENTER] = 65.0;
        assert_eq!(radius(&w), isolated);
        w.refl_dbz.fill(70.0);
        assert!(radius(&w) < isolated);
        assert!((radius(&w) - 11.0).abs() < 1e-5);
    }

    #[test]
    fn skipped_windows_leave_metrics_untouched_and_optional_steps_can_be_disabled() {
        let mut scheduler = RapidRefreshScheduler::new(RapidCycleConfig {
            max_history_cycles: 0,
            blend_surface_barnes: false,
            adaptive_core_localization: false,
            ..Default::default()
        });
        let mut bg = background();
        bg.refl_dbz[CENTER] = 65.0;
        let obs = dryline(&bg);
        let cfg = FlashDaConfig {
            instant_5min_nowcast: false,
            ..Default::default()
        };
        let older = scan(5);
        let latest = scan(10);
        let frames = [(1, &latest), (0, &older)];
        let disabled = FlashDaConfig {
            enabled: false,
            ..cfg.clone()
        };
        for (settings, window) in [(&cfg, &[][..]), (&disabled, frames.as_slice())] {
            let out = scheduler.run_rapid_cycle(
                &bg,
                &[],
                window,
                &obs,
                settings,
                None,
                &mut |_| panic!(),
            );
            assert!(!out.telemetry.active);
            assert_eq!(out.analysis_state, bg);
            assert_eq!(scheduler.metrics.completed_cycles, 0);
            assert_eq!(scheduler.metrics.last_cycle_utc, None);
        }
        let out = scheduler.run_rapid_cycle(&bg, &[], &frames, &obs, &cfg, None, &mut |_| {});
        assert!(out.telemetry.active);
        assert_eq!(out.analysis_state.t2_k, bg.t2_k);
        let replay =
            scheduler.run_rapid_cycle(&bg, &[], &frames, &obs, &cfg, None, &mut |_| panic!());
        assert!(!replay.telemetry.active);
        assert_eq!(replay.analysis_state, bg);
        assert_eq!(replay.increments_2d.delta_dbz, vec![0.0; PLANE]);
        let m = &scheduler.metrics;
        assert_eq!(m.completed_cycles, 1);
        assert_eq!(m.last_cycle_utc, Some(latest.timestamp_utc));
        assert_eq!(m.effective_loc_km, cfg.localization_h_km);
        assert_eq!(m.surface_stations_blended, 0);
        assert!(m.bg_dbz_rms_history.is_empty());
        assert!(m.an_dbz_rms_history.is_empty());
        assert!(m.total_cycle_ms_history.is_empty());
    }

    #[test]
    fn five_moving_storm_cycles_reduce_rms_and_keep_a_rolling_history() {
        let mut scheduler = RapidRefreshScheduler::new(RapidCycleConfig {
            max_history_cycles: 3,
            ..Default::default()
        });
        let cfg = FlashDaConfig {
            ensemble_members: 4,
            nowcast_lead_minutes: 5,
            ..Default::default()
        };
        let mut bg = background();
        let mut previous = None;
        let mut expected_bg = Vec::new();
        let mut expected_an = Vec::new();
        for cycle in 1..=5 {
            let latest = scan(i64::from(cycle - 1) * 5);
            let history: Vec<_> = previous.iter().collect();
            let obs = dryline(&bg);
            let output = scheduler.run_rapid_cycle(
                &bg,
                &history,
                &[(0, &latest)],
                &obs,
                &cfg,
                None,
                &mut |_| {},
            );
            let t = &output.telemetry;
            assert_eq!(t.cycle_index, cycle);
            assert!(t.superobs_count > 0 && t.bg_refl_rms_dbz > 0.0);
            assert!(t.an_refl_rms_dbz < t.bg_refl_rms_dbz, "{t:?}");
            assert_eq!(output.nowcast_frames.len(), 1);
            assert_eq!(
                output.nowcast_frames[0].timestamp_utc,
                latest.timestamp_utc + Duration::minutes(5)
            );
            assert_ne!(bg.t2_k, output.analysis_state.t2_k);
            expected_bg.push(t.bg_refl_rms_dbz);
            expected_an.push(t.an_refl_rms_dbz);
            let start = expected_bg.len().saturating_sub(3);
            let m = &scheduler.metrics;
            assert_eq!(m.completed_cycles, cycle);
            assert_eq!(m.last_cycle_utc, Some(latest.timestamp_utc));
            assert_eq!(m.surface_stations_blended, 2);
            assert_eq!(
                m.effective_loc_km,
                compute_adaptive_localization_km(&bg, cfg.localization_h_km)
            );
            assert_eq!(m.bg_dbz_rms_history, expected_bg[start..]);
            assert_eq!(m.an_dbz_rms_history, expected_an[start..]);
            assert_eq!(m.total_cycle_ms_history.len(), expected_bg.len() - start);
            assert!(m.total_cycle_ms_history.last().unwrap() >= &t.total_da_ms);
            assert!(!scheduler.should_trigger(latest.timestamp_utc));
            previous = Some(bg);
            bg = output.analysis_state;
        }
    }
}
