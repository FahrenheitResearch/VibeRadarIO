//! Neighborhood-maximum ensemble probabilities (Schwartz & Sobash, 2017).
//! A member has one vote per disk, regardless of the number of hits inside it.
//! Average those votes before applying any Gaussian smoothing.

use crate::flash_da_4denvar::EnsemblePerturbation;
use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use rs_core::MesoGrid2D;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct EnsProbConfig {
    pub neighborhood_radius_km: f32,
    pub gaussian_sigma_km: f32,
    pub refl_threshold_dbz: f32,
    pub severe_refl_threshold_dbz: f32,
    pub uh_threshold_m2s2: f32,
    pub wind_threshold_kt: f32,
}

impl Default for EnsProbConfig {
    fn default() -> Self {
        Self {
            neighborhood_radius_km: 15.0,
            gaussian_sigma_km: 10.0,
            refl_threshold_dbz: 45.0,
            severe_refl_threshold_dbz: 55.0,
            uh_threshold_m2s2: 75.0,
            wind_threshold_kt: 50.0,
        }
    }
}

/// Row-major percentages. Field names refer to the default thresholds.
#[derive(Clone, Debug, Default)]
pub struct EnsembleProbabilityGrid {
    pub nx: usize,
    pub ny: usize,
    pub dx_m: f32,
    pub member_count: usize,
    pub prob_refl_45: Vec<f32>,
    pub prob_refl_55: Vec<f32>,
    pub prob_uh_75: Vec<f32>,
    pub prob_wind_50kt: Vec<f32>,
    pub elapsed_ms: f32,
}

/// One co-registered forecast, with x varying fastest.
#[derive(Clone, Debug)]
pub struct EnsembleMember2D {
    pub nx: usize,
    pub ny: usize,
    pub dx_m: f32,
    pub comp_refl_dbz: Vec<f32>,
    pub uh_2_5km: Vec<f32>,
    pub wind10_kt: Vec<f32>,
}

impl EnsembleMember2D {
    fn validate(&self) {
        let n = self.nx.checked_mul(self.ny).expect("grid size overflow");
        assert!(n > 0 && self.dx_m.is_finite() && self.dx_m > 0.0);
        assert_eq!(self.comp_refl_dbz.len(), n);
        assert_eq!(self.uh_2_5km.len(), n);
        assert_eq!(self.wind10_kt.len(), n);
    }
}

/// Project a time-lagged frame, reusing UH from a matching mesoanalysis.
/// Reflectivity and 10 m winds always come from the supplied WRF frame.
pub fn member_from_wrf_and_meso(
    wrf: &WrfFullState3D,
    meso: Option<&MesoGrid2D>,
) -> EnsembleMember2D {
    let uh = meso
        .filter(|m| {
            (m.nx, m.ny, m.dx_m) == (wrf.nx, wrf.ny, wrf.dx_m)
                && m.timestamp_utc == wrf.timestamp_utc
                && m.uh25.len() == wrf.nx * wrf.ny
        })
        .map(|m| m.uh25.as_slice());
    project(wrf, uh, None)
}

/// Project one compact ensemble export against its corresponding WRF frame.
/// Pass the full ensemble size to undo the sample normalization of `member_at`.
/// Use the lowest mass-level wind increments as a proxy for 10 m increments.
/// The caller can drop each volume immediately after this projection.
pub fn member_from_perturbation(
    wrf: &WrfFullState3D,
    perturbation: &EnsemblePerturbation,
    member_count: usize,
) -> EnsembleMember2D {
    assert!(member_count > 1);
    project(
        wrf,
        None,
        Some((perturbation, ((member_count - 1) as f32).sqrt())),
    )
}

fn project(
    wrf: &WrfFullState3D,
    cached_uh: Option<&[f32]>,
    delta: Option<(&EnsemblePerturbation, f32)>,
) -> EnsembleMember2D {
    let (nx, ny, dx_m) = (wrf.nx, wrf.ny, wrf.dx_m);
    let n = nx.checked_mul(ny).expect("grid size overflow");
    let volume = n.checked_mul(wrf.nz).expect("volume size overflow");
    assert!(volume > 0 && dx_m.is_finite() && dx_m > 0.0);
    assert_eq!(wrf.refl_dbz.len(), volume);
    let u = |i: usize| wrf.u_mps[i] + delta.map_or(0.0, |(d, s)| s * d.du[i]);
    let v = |i: usize| wrf.v_mps[i] + delta.map_or(0.0, |(d, s)| s * d.dv[i]);
    let w = |i: usize| wrf.w_mps[i] + delta.map_or(0.0, |(d, s)| s * d.dw[i]);
    let mut out = EnsembleMember2D {
        nx,
        ny,
        dx_m,
        comp_refl_dbz: vec![f32::NAN; n],
        uh_2_5km: vec![0.0; n],
        wind10_kt: vec![0.0; n],
    };
    (
        &mut out.comp_refl_dbz,
        &mut out.uh_2_5km,
        &mut out.wind10_kt,
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (refl, uh, wind))| {
            let u10 = wrf.u10_mps[i] + delta.map_or(0.0, |(d, s)| s * d.du[i]);
            let v10 = wrf.v10_mps[i] + delta.map_or(0.0, |(d, s)| s * d.dv[i]);
            *wind = u10.hypot(v10) * 1.943844;
            let (x, y) = (i % nx, i / nx);
            let (west, east) = (usize::from(x > 0), usize::from(x + 1 < nx));
            let (south, north) = (usize::from(y > 0), usize::from(y + 1 < ny));
            let vort = |j: usize| {
                let dv = (v(j + east) - v(j - west)) / (east + west).max(1) as f32;
                let du = (u(j + north * nx) - u(j - south * nx)) / (north + south).max(1) as f32;
                (dv - du) / dx_m
            };
            let supplied = cached_uh.map(|a| a[i]).filter(|a| a.is_finite());
            *uh = supplied.unwrap_or(0.0);
            for j in (i..volume).step_by(n) {
                *refl = refl.max(wrf.refl_dbz[j] + delta.map_or(0.0, |(d, s)| s * d.drefl[j]));
                if supplied.is_some() || j < n {
                    continue;
                }
                let (z0, z1) = (wrf.z_agl_m[j - n], wrf.z_agl_m[j]);
                if z0 < 5000.0 && z1 > 2000.0 && z1 > z0 {
                    *uh += layer_uh(z0, z1, w(j - n), w(j), vort(j - n), vort(j));
                }
            }
        });
    out
}

// Match meso_compute's positive-updraft integral. Clip to the layer and
// zero crossing, then integrate the quadratic product of linear profiles.
fn layer_uh(z0: f32, z1: f32, w0: f32, w1: f32, v0: f32, v1: f32) -> f32 {
    if w0 <= 0.0 && w1 <= 0.0 {
        return 0.0;
    }
    let dz = z1 - z0;
    let mut a = ((2000.0 - z0) / dz).max(0.0);
    let mut b = ((5000.0 - z0) / dz).min(1.0);
    if w0 < 0.0 {
        a = a.max(w0 / (w0 - w1));
    }
    if w1 < 0.0 {
        b = b.min(w0 / (w0 - w1));
    }
    if a >= b {
        return 0.0;
    }
    let product = |t: f32| (w0 + t * (w1 - w0)) * (v0 + t * (v1 - v0));
    dz * (b - a) * (product(a) + 4.0 * product((a + b) * 0.5) + product(b)) / 6.0
}

/// Deterministic fallback for a single frame. Paired translations preserve the
/// relative positions of the three fields. Before translation the centered
/// amplitudes have the supplied sample SD (default 4 dBZ, as in FlashDA's
/// growth mode). An odd ensemble includes the unmodified forecast.
///
/// Translation and UH/wind responses are heuristic. Zero spread everywhere
/// reproduces the deterministic member. Invalid local spreads count as zero.
pub fn synthesize_perturbed_members(
    base: &EnsembleMember2D,
    spread_dbz: Option<&[f32]>,
    n_members: usize,
) -> Vec<EnsembleMember2D> {
    if n_members == 0 {
        return Vec::new();
    }
    base.validate();
    let (nx, ny, dx_m) = (base.nx, base.ny, base.dx_m);
    let n = nx * ny;
    if let Some(s) = spread_dbz {
        assert_eq!(s.len(), n);
    }
    let spread = |i: usize| match spread_dbz {
        Some(a) if a[i].is_finite() => a[i].max(0.0),
        Some(_) => 0.0,
        None => 4.0,
    };
    // Use the RMS of active spread values so quiet areas don't suppress
    // displacement. Allow 750 m/dBZ, capped at three model cells.
    let (sum, count) = (0..n)
        .map(spread)
        .filter(|&s| s > 0.0)
        .fold((0.0, 0usize), |(sum, count), s| {
            (sum + f64::from(s).powi(2), count + 1)
        });
    let rms = (sum / count.max(1) as f64).sqrt() as f32;
    let shift = (750.0 * rms / dx_m).min(3.0);
    let k = n_members as f32;
    // The centered, step-two sequence has sample variance k(k+1)/3.
    let scale = (3.0 / (k * (k + 1.0))).sqrt();
    (0..n_members)
        .into_par_iter()
        .map(|m| {
            let score = (2.0 * m as f32 - (k - 1.0)) * scale;
            if score == 0.0 || rms == 0.0 {
                return base.clone();
            }
            let pair = m.min(n_members - 1 - m);
            // Rotate each opposing pair by the golden angle.
            let (sin, cos) = (pair as f32 * 2.399_963_1).sin_cos();
            let distance = score.signum() * shift * score.abs().min(1.0).sqrt();
            let dx = (distance * cos).round() as isize;
            let dy = (distance * sin).round() as isize;
            let mut out = EnsembleMember2D {
                nx,
                ny,
                dx_m,
                comp_refl_dbz: Vec::with_capacity(n),
                uh_2_5km: Vec::with_capacity(n),
                wind10_kt: Vec::with_capacity(n),
            };
            for y in 0..ny {
                let row = y.saturating_add_signed(dy).min(ny - 1) * nx;
                for x in 0..nx {
                    let i = row + x.saturating_add_signed(dx).min(nx - 1);
                    let change = score * spread(i);
                    let growth = change.clamp(-16.0, 16.0);
                    out.comp_refl_dbz.push(base.comp_refl_dbz[i] + change);
                    out.uh_2_5km.push(base.uh_2_5km[i] * (1.0 + 0.05 * growth));
                    out.wind10_kt
                        .push(base.wind10_kt[i] * (1.0 + 0.02 * growth));
                }
            }
            out
        })
        .collect()
}

// For horizontal distance d, store 1 + the vertical half-width of the disk.
// Zero means out of range. The final entry is the sentinel for a clear row.
fn disk_reach(nx: usize, ny: usize, radius: f64) -> Vec<usize> {
    let mut reach = vec![0; nx + 1];
    for (d, value) in reach[..nx].iter_mut().enumerate() {
        let remaining = radius * radius - (d as f64).powi(2);
        if remaining < 0.0 {
            break;
        }
        *value = 1 + (remaining.sqrt() as usize).min(ny - 1);
    }
    reach
}

// A one-sided sliding maximum deque for binary events needs just the
// latest hit: it dominates every earlier hit and expires last. Scan both
// ways to retain the nearest hit, then refine the box to a disk via reach.
// In y, keep only the furthest expiry (all live candidates vote one).
// Each scan is O(nx * ny), independent of the radius and number of hits.
fn disk_votes(field: &[f32], threshold: f32, reach: &[usize]) -> Vec<u8> {
    let nx = reach.len() - 1;
    if reach[0] == 1 && reach[1] == 0 {
        return field.iter().map(|&v| u8::from(v >= threshold)).collect();
    }
    let mut spans = vec![0usize; field.len()];
    let mut active = vec![0usize; nx];
    for (row, spans) in field.chunks_exact(nx).zip(spans.chunks_exact_mut(nx)) {
        let mut distance = nx;
        for (&value, span) in row.iter().zip(spans.iter_mut()) {
            distance = if value >= threshold { 0 } else { distance + 1 };
            *span = distance;
        }
        distance = nx;
        for span in spans.iter_mut().rev() {
            distance = (*span).min(distance + 1).min(nx);
            *span = reach[distance];
        }
        for (span, life) in spans.iter_mut().zip(&mut active) {
            *life = (*span).max(life.saturating_sub(1));
            *span = *life;
        }
    }
    // A propagated span shrinks by one per step, so reflecting it back
    // can never extend the interval of the originating hit.
    active.fill(0);
    let mut votes = vec![0; field.len()];
    for (row, out) in spans.rchunks_exact(nx).zip(votes.rchunks_exact_mut(nx)) {
        for ((&span, life), vote) in row.iter().zip(&mut active).zip(out) {
            *life = span.max(life.saturating_sub(1));
            *vote = u8::from(*life != 0);
        }
    }
    votes
}

// Symmetric kernel truncated at three standard deviations. Cap the support
// at the domain edge and renormalize using only in-domain samples.
fn gaussian(sigma: f64, size: usize) -> Vec<f32> {
    if sigma <= 0.0 {
        return vec![1.0];
    }
    let radius = (3.0 * sigma).ceil().min((size - 1) as f64) as usize;
    (0..=radius)
        .map(|d| (-0.5 * (d as f64 / sigma).powi(2)).exp() as f32)
        .collect()
}

fn add_scaled(dst: &mut [f32], src: &[f32], weight: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += weight * s;
    }
}

fn smooth(field: &mut [f32], nx: usize, kernel: &[f32]) {
    let ny = field.len() / nx;
    let rx = (kernel.len() - 1).min(nx - 1);
    let ry = (kernel.len() - 1).min(ny - 1);
    // Accumulate the weights in the same order as the data so a constant
    // field of ones stays exactly one, even at the corners.
    let mut norm = vec![0.0; nx];
    for offset in 0..=2 * rx {
        let start = rx.saturating_sub(offset);
        let len = nx - offset.abs_diff(rx);
        for v in &mut norm[start..start + len] {
            *v += kernel[offset.abs_diff(rx)];
        }
    }
    let mut tmp = vec![0.0; field.len()];
    tmp.par_chunks_mut(nx)
        .with_min_len(4)
        .zip(field.par_chunks(nx))
        .for_each(|(dst, src)| {
            for offset in 0..=2 * rx {
                let start = rx.saturating_sub(offset);
                let from = offset.saturating_sub(rx);
                add_scaled(&mut dst[start..], &src[from..], kernel[offset.abs_diff(rx)]);
            }
            for (v, &den) in dst.iter_mut().zip(&norm) {
                *v /= den;
            }
        });
    field
        .par_chunks_mut(nx)
        .with_min_len(4)
        .enumerate()
        .for_each(|(y, dst)| {
            dst.fill(0.0);
            let mut den = 0.0;
            for j in y.saturating_sub(ry)..=(y + ry).min(ny - 1) {
                let weight = kernel[j.abs_diff(y)];
                add_scaled(dst, &tmp[j * nx..(j + 1) * nx], weight);
                den += weight;
            }
            for v in dst {
                *v /= den;
            }
        });
}

/// Compute equally weighted, inclusive neighborhood exceedances. Nonpositive
/// radius or sigma disables that step. Severe reflectivity is constrained to
/// the higher of the two reflectivity thresholds. No members gives an empty grid.
///
/// # Panics
/// Members must share a nonempty grid with positive finite spacing and
/// complete fields. Thresholds, radius and smoothing scale must be finite.
pub fn compute_neighborhood_probabilities(
    members: &[EnsembleMember2D],
    cfg: EnsProbConfig,
) -> EnsembleProbabilityGrid {
    let start = Instant::now();
    let Some(first) = members.first() else {
        return EnsembleProbabilityGrid::default();
    };
    let (nx, ny, dx_m) = (first.nx, first.ny, first.dx_m);
    for m in members {
        m.validate();
        assert_eq!((m.nx, m.ny, m.dx_m), (nx, ny, dx_m));
    }
    let parameters = [
        cfg.neighborhood_radius_km,
        cfg.gaussian_sigma_km,
        cfg.refl_threshold_dbz,
        cfg.severe_refl_threshold_dbz,
        cfg.uh_threshold_m2s2,
        cfg.wind_threshold_kt,
    ];
    assert!(parameters.into_iter().all(f32::is_finite));
    // Round to the same precision as dx_m in meters before division. A
    // nominal 0.7 km should include a point exactly 700 m away.
    let cells = |km: f32| f64::from(km.max(0.0) * 1000.0) / f64::from(dx_m);
    let reach = disk_reach(nx, ny, cells(cfg.neighborhood_radius_km));
    let kernel = gaussian(cells(cfg.gaussian_sigma_km), nx.max(ny));
    let probability = |field: fn(&EnsembleMember2D) -> &[f32], threshold: f32| {
        let masks: Vec<_> = members
            .par_iter()
            .map(|m| disk_votes(field(m), threshold, &reach))
            .collect();
        let mut p = vec![0.0; nx * ny];
        for mask in masks {
            for (v, &vote) in p.iter_mut().zip(&mask) {
                *v += f32::from(vote);
            }
        }
        for v in &mut p {
            *v /= members.len() as f32;
        }
        if kernel.len() > 1 {
            smooth(&mut p, nx, &kernel);
        }
        for v in &mut p {
            *v = (*v * 100.0).clamp(0.0, 100.0);
        }
        p
    };
    let ((prob_refl_45, prob_refl_55), (prob_uh_75, prob_wind_50kt)) = rayon::join(
        || {
            rayon::join(
                || probability(|m| &m.comp_refl_dbz, cfg.refl_threshold_dbz),
                || {
                    probability(
                        |m| &m.comp_refl_dbz,
                        cfg.severe_refl_threshold_dbz.max(cfg.refl_threshold_dbz),
                    )
                },
            )
        },
        || {
            rayon::join(
                || probability(|m| &m.uh_2_5km, cfg.uh_threshold_m2s2),
                || probability(|m| &m.wind10_kt, cfg.wind_threshold_kt),
            )
        },
    );
    EnsembleProbabilityGrid {
        nx,
        ny,
        dx_m,
        member_count: members.len(),
        prob_refl_45,
        prob_refl_55,
        prob_uh_75,
        prob_wind_50kt,
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(nx: usize, ny: usize, value: f32) -> EnsembleMember2D {
        EnsembleMember2D {
            nx,
            ny,
            dx_m: 1000.0,
            comp_refl_dbz: vec![value; nx * ny],
            uh_2_5km: vec![value; nx * ny],
            wind10_kt: vec![value; nx * ny],
        }
    }

    fn fields(p: &EnsembleProbabilityGrid) -> [&[f32]; 4] {
        [
            &p.prob_refl_45,
            &p.prob_refl_55,
            &p.prob_uh_75,
            &p.prob_wind_50kt,
        ]
    }

    fn storms(nx: usize, ny: usize) -> Vec<EnsembleMember2D> {
        let mut base = uniform(nx, ny, 0.0);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let a = (x as f32 * 0.081).sin() * (y as f32 * 0.113).cos();
                let b = ((x + y) as f32 * 0.13).cos();
                base.comp_refl_dbz[i] = 20.0 + 38.0 * a + 12.0 * b;
                base.uh_2_5km[i] = 120.0 * a + 40.0 * b;
                base.wind10_kt[i] = 34.0 + 24.0 * b;
            }
        }
        synthesize_perturbed_members(&base, None, 10)
    }

    fn rotating_frame() -> WrfFullState3D {
        let plane = 6;
        let volume = 3 * plane;
        let levels = |a, b, c| [vec![a; plane], vec![b; plane], vec![c; plane]].concat();
        WrfFullState3D {
            nx: 3,
            ny: 2,
            nz: 3,
            dx_m: 1000.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![35.0; plane],
            lons: vec![-97.0; plane],
            hgt_m: vec![300.0; plane],
            t2_k: vec![300.0; plane],
            q2_kgkg: vec![0.012; plane],
            psfc_pa: vec![100000.0; plane],
            u10_mps: vec![3.0; plane],
            v10_mps: vec![4.0; plane],
            z_agl_m: levels(1000.0, 3000.0, 6000.0),
            p_pa: levels(90000.0, 70000.0, 46000.0),
            t_k: levels(294.0, 277.0, 256.0),
            qv_kgkg: levels(0.01, 0.004, 0.001),
            qr_kgkg: vec![0.0; volume],
            qg_kgkg: vec![0.0; volume],
            qh_kgkg: vec![0.0; volume],
            u_mps: vec![0.0; volume],
            v_mps: [0.0, 10.0, 20.0].repeat(6),
            w_mps: vec![4.0; volume],
            refl_dbz: levels(42.0, 52.0, 35.0),
            zdr_db: None,
            cc: None,
        }
    }

    #[test]
    fn projection_matches_meso_and_reuses_only_valid_uh() {
        let wrf = rotating_frame();
        let mut meso = crate::meso_compute::compute_meso_grid(&wrf);
        let p = member_from_wrf_and_meso(&wrf, None);
        assert_eq!(p.comp_refl_dbz, vec![52.0; 6]);
        assert_eq!(p.wind10_kt, meso.wind10_kt);
        assert!((p.wind10_kt[0] - 9.71922).abs() < 1e-5);
        for (&uh, &reference) in p.uh_2_5km.iter().zip(&meso.uh25) {
            assert!((uh - 120.0).abs() < 1e-4 && (uh - reference).abs() < 1e-4);
        }
        meso.uh25[0] = 10.0;
        meso.uh25[1] = f32::NAN;
        let cached = member_from_wrf_and_meso(&wrf, Some(&meso));
        assert_eq!(cached.uh_2_5km[0], 10.0);
        assert_eq!(cached.uh_2_5km[1], p.uh_2_5km[1]);
        meso.dx_m *= 2.0;
        assert_eq!(
            member_from_wrf_and_meso(&wrf, Some(&meso)).uh_2_5km,
            p.uh_2_5km
        );
    }

    #[test]
    fn compact_projection_matches_explicitly_perturbed_state() {
        use crate::flash_da_4denvar;
        let mut wrf = rotating_frame();
        let cfg = flash_da_4denvar::FourDEnVarConfig {
            ensemble_size: 5,
            ..Default::default()
        };
        let ensemble = flash_da_4denvar::build_compact_ensemble(&wrf, None, cfg);
        let delta = ensemble.member_at(cfg.time_slots - 1, 0);
        let p = member_from_perturbation(&wrf, &delta, cfg.ensemble_size);
        // Five members give a sample-normalization factor of sqrt(5-1).
        for (values, changes) in [
            (&mut wrf.u_mps, &delta.du),
            (&mut wrf.v_mps, &delta.dv),
            (&mut wrf.w_mps, &delta.dw),
            (&mut wrf.refl_dbz, &delta.drefl),
            (&mut wrf.u10_mps, &delta.du),
            (&mut wrf.v10_mps, &delta.dv),
        ] {
            for (v, d) in values.iter_mut().zip(changes) {
                *v += 2.0 * d;
            }
        }
        let reference = crate::meso_compute::compute_meso_grid(&wrf);
        assert_eq!(p.comp_refl_dbz, reference.refl_comp_dbz);
        assert_eq!(p.wind10_kt, reference.wind10_kt);
        for (a, b) in p.uh_2_5km.iter().zip(&reference.uh25) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn unanimous_and_clear_are_exact_through_both_passes() {
        let cfg = EnsProbConfig::default();
        let empty = compute_neighborhood_probabilities(&[], cfg);
        assert!(fields(&empty).iter().all(|f| f.is_empty()));
        for (value, expected) in [(75.0, 100.0), (0.0, 0.0)] {
            let p = compute_neighborhood_probabilities(&vec![uniform(63, 47, value); 7], cfg);
            assert_eq!((p.nx, p.ny, p.member_count), (63, 47, 7));
            for field in fields(&p) {
                assert!(field.iter().all(|&v| v == expected));
            }
        }
    }

    #[test]
    fn disk_includes_boundary_excludes_box_corners_and_counts_each_member_once() {
        let mut a = uniform(13, 13, 0.0);
        a.dx_m = 500.0;
        let clear = a.clone();
        let i = 6 * 13 + 6;
        a.comp_refl_dbz[i] = 55.0;
        a.comp_refl_dbz[i + 1] = 45.0;
        a.uh_2_5km[i] = 75.0;
        a.wind10_kt[i] = 50.0;
        let cfg = EnsProbConfig {
            neighborhood_radius_km: 2.5,
            gaussian_sigma_km: 0.0,
            ..Default::default()
        };
        let p = compute_neighborhood_probabilities(&[a, clear], cfg);
        for f in fields(&p) {
            assert_eq!(f[i], 50.0);
            assert_eq!(f[i - 3 * 13 - 4], 50.0);
            assert_eq!(f[i + 5 * 13], 50.0);
            assert_eq!(f[i + 4 * 13 - 4], 0.0);
            assert_eq!(f[i - 6], 0.0);
        }
        assert_eq!(p.prob_refl_45[i + 6], 50.0);
        assert_eq!(p.prob_refl_55[i + 6], 0.0);
    }

    #[test]
    fn fractional_kilometers_include_exact_meter_boundary() {
        let mut m = uniform(9, 1, 0.0);
        m.dx_m = 100.0;
        m.wind10_kt[0] = 50.0;
        let cfg = EnsProbConfig {
            neighborhood_radius_km: 0.7,
            gaussian_sigma_km: 0.0,
            ..Default::default()
        };
        let p = compute_neighborhood_probabilities(&[m], cfg);
        assert_eq!(&p.prob_wind_50kt[7..], &[100.0, 0.0]);
    }

    #[test]
    fn exact_disks_match_exhaustive_search() {
        for (nx, ny) in [(17, 13), (1, 23), (21, 1), (1, 1)] {
            let values: Vec<_> = (0..nx * ny)
                .map(|i| match (i * 37 + 3) % 41 {
                    0..=2 => 45.0,
                    3 => f32::NAN,
                    _ => 44.99,
                })
                .collect();
            for r in [0.0, 0.99, 1.0, 1.41, 1.42, 2.3, 5.0, 12.5, 100.0] {
                let votes = disk_votes(&values, 45.0, &disk_reach(nx, ny, r));
                for (i, &vote) in votes.iter().enumerate() {
                    let hit = values.iter().enumerate().any(|(j, &v)| {
                        let dx = (i % nx).abs_diff(j % nx);
                        let dy = (i / nx).abs_diff(j / nx);
                        v >= 45.0 && (dx * dx + dy * dy) as f64 <= r * r
                    });
                    assert_eq!(vote, u8::from(hit), "grid={nx}x{ny}, i={i}, r={r}");
                }
            }
        }
    }

    #[test]
    fn gaussian_matches_normalized_two_dimensional_kernel_at_edges() {
        let mut m = uniform(7, 5, 0.0);
        m.comp_refl_dbz[0] = 45.0;
        let cfg = EnsProbConfig {
            neighborhood_radius_km: 0.0,
            gaussian_sigma_km: 1.0,
            ..Default::default()
        };
        let p = compute_neighborhood_probabilities(&[m], cfg);
        for (i, &actual) in p.prob_refl_45.iter().enumerate() {
            let weight = |j: usize| {
                let dx = (i % 7).abs_diff(j % 7);
                let dy = (i / 7).abs_diff(j / 7);
                if dx > 3 || dy > 3 {
                    0.0
                } else {
                    (-0.5 * (dx * dx + dy * dy) as f64).exp()
                }
            };
            let expected = 100.0 * weight(0) / (0..35).map(weight).sum::<f64>();
            assert!((f64::from(actual) - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn smoothed_probabilities_are_bounded_and_nested() {
        let members = storms(79, 57);
        for severe in [55.0, 30.0] {
            let cfg = EnsProbConfig {
                severe_refl_threshold_dbz: severe,
                ..Default::default()
            };
            let p = compute_neighborhood_probabilities(&members, cfg);
            for f in fields(&p) {
                assert!(f.iter().all(|v| (0.0..=100.0).contains(v)));
                assert!(f.iter().any(|&v| v > 0.0 && v < 100.0));
            }
            let mut pairs = p.prob_refl_45.iter().zip(&p.prob_refl_55);
            assert!(pairs.all(|(&a, &b)| b <= a));
        }
    }

    #[test]
    fn synthetic_sample_spread_and_translation() {
        let mut base = uniform(19, 17, 45.0);
        assert!(synthesize_perturbed_members(&base, None, 0).is_empty());
        for k in [2, 5, 10] {
            let members = synthesize_perturbed_members(&base, Some(&vec![3.0; 19 * 17]), k);
            let mean = members.iter().map(|m| m.comp_refl_dbz[0]).sum::<f32>() / k as f32;
            let var = members
                .iter()
                .map(|m| (m.comp_refl_dbz[0] - mean).powi(2))
                .sum::<f32>()
                / (k - 1) as f32;
            assert!((mean - 45.0).abs() < 1e-5 && (var.sqrt() - 3.0).abs() < 1e-5);
        }
        let i = 8 * 19 + 9;
        base.comp_refl_dbz[i] = 65.0;
        let members = synthesize_perturbed_members(&base, None, 3);
        assert_eq!(members[1].comp_refl_dbz, base.comp_refl_dbz);
        assert!(members[0].comp_refl_dbz[i + 3] > 55.0);
        assert!(members[2].comp_refl_dbz[i - 3] > 55.0);
        let copies = synthesize_perturbed_members(&base, Some(&vec![0.0; 19 * 17]), 2);
        assert!(copies.iter().all(|m| m.comp_refl_dbz == base.comp_refl_dbz));
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn release_240_square_ten_members() {
        use std::hint::black_box;
        let members = storms(240, 240);
        let run =
            || compute_neighborhood_probabilities(black_box(&members), EnsProbConfig::default());
        black_box(run());
        let mut times = [0.0; 21];
        for t in &mut times {
            let start = Instant::now();
            let result = black_box(run());
            *t = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(result.prob_wind_50kt.len(), 240 * 240);
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "NMEP 240x240x10, 1 km spacing, ms: median {:.3}, max {:.3}",
            times[10], times[20]
        );
        assert!(times[10] < 10.0, "release median was {:.3} ms", times[10]);
    }
}
