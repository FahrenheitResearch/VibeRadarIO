//! Paired radar verification on a single storm-relative Cartesian grid.
//! All statistics use the intersection of the two sweeps' data masks.

use std::time::Instant;

use rayon::prelude::*;
use rs_core::{
    CompactFrame, CompactSweep, GateSample, Product, destination_lat_lon, haversine_bearing_km,
};

const THRESHOLDS: [f32; 3] = [20.0, 35.0, 50.0];
const FSS_DBZ: f32 = 35.0;
const RADII_KM: [f32; 3] = [10.0, 25.0, 50.0];

/// Event counts and scores for reflectivity at or above one threshold.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContingencyScores {
    pub threshold_dbz: f32,
    pub hits: u32,
    pub misses: u32,
    pub false_alarms: u32,
    pub correct_negatives: u32,
    pub csi: f32,
    pub pod: f32,
    /// False alarm ratio, the fraction of SIM events unobserved.
    pub far: f32,
    /// Frequency bias, SIM event count divided by OBS event count.
    pub bias: f32,
    /// Equitable threat score, with chance hits removed.
    pub ets: f32,
}

/// Fractions skill score and uniform-forecast benchmark at one radius.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FssScore {
    pub radius_km: f32,
    pub threshold_dbz: f32,
    pub fss: f32,
    pub fss_uniform: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairVerificationReport {
    pub obs_frame_id: u64,
    pub sim_frame_id: u64,
    /// Signed time difference, SIM minus OBS.
    pub delta_minutes: f64,
    pub valid_cells: usize,
    /// Errors use cells with at least one reflectivity >= 10 dBZ.
    pub dbz_rmse: f32,
    /// Mean SIM minus OBS on the same active cells.
    pub dbz_bias: f32,
    /// Spatial correlation across all valid pairs, including quiet cells.
    pub pearson_r: f32,
    pub scores_20dbz: ContingencyScores,
    pub scores_35dbz: ContingencyScores,
    pub scores_50dbz: ContingencyScores,
    pub fss_35dbz_10km: FssScore,
    pub fss_35dbz_25km: FssScore,
    pub fss_35dbz_50km: FssScore,
    pub elapsed_ms: f32,
}

fn reflectivity(frame: &CompactFrame) -> Option<&CompactSweep> {
    frame
        .sweeps
        .iter()
        .filter(|s| {
            matches!(
                s.product,
                Product::Reflectivity | Product::CompositeReflectivity
            ) && s.elevation_deg.is_finite()
                && s.gate_spacing_m.is_finite()
                && s.gate_spacing_m > 0.0
                && s.first_gate_m.is_finite()
                && s.scale.is_finite()
                && s.offset.is_finite()
                && s.num_gates > 0
                && s.num_radials > 0
                && s.azimuths_deg.len() == s.num_radials as usize
                && (s.num_radials as usize).checked_mul(s.num_gates as usize) == Some(s.gates.len())
        })
        .min_by(|a, b| {
            (a.product != Product::Reflectivity)
                .cmp(&(b.product != Product::Reflectivity))
                .then_with(|| a.elevation_deg.total_cmp(&b.elevation_deg))
        })
}

// Polar gate area scales with range and angular width. Cap each half-sector
// at the same 3 degrees used by CompactSweep::nearest_radial for scan gaps.
fn storm_center_m(s: &CompactSweep) -> (f32, f32) {
    let echo: [bool; 256] = std::array::from_fn(
        |code| matches!(s.decode_code(code as u8), GateSample::Value(z) if z.is_finite() && z >= FSS_DBZ),
    );
    let az = &s.azimuths_deg;
    let rays: Vec<_> = s
        .gates
        .par_chunks_exact(s.num_gates as usize)
        .enumerate()
        .with_min_len(16)
        .map(|(i, row)| {
            let mut area = 0.0;
            let mut moment = 0.0;
            for (g, &code) in row.iter().enumerate() {
                if echo[code as usize] {
                    let r = s.first_gate_m as f64 + (g as f64 + 0.5) * s.gate_spacing_m as f64;
                    area += r;
                    moment += r * r;
                }
            }
            let prev = if i == 0 {
                az[az.len() - 1] - 360.0
            } else {
                az[i - 1]
            };
            let next = if i + 1 == az.len() {
                az[0] + 360.0
            } else {
                az[i + 1]
            };
            let width = ((az[i] - prev).min(6.0) + (next - az[i]).min(6.0)) as f64 * 0.5;
            let (east, north) = (az[i] as f64).to_radians().sin_cos();
            (area * width, moment * width * east, moment * width * north)
        })
        .collect();
    // Fixed summation order keeps the grid identical across Rayon pool sizes.
    let (area, x, y) = rays
        .into_iter()
        .fold((0.0, 0.0, 0.0), |(a, x, y), (b, u, v)| {
            (a + b, x + u, y + v)
        });
    if area > 0.0 {
        ((x / area) as f32, (y / area) as f32)
    } else {
        (0.0, 0.0)
    }
}

fn project(obs: &CompactFrame, sim: &CompactFrame, n: usize, dx_m: f32) -> Vec<[f32; 2]> {
    let (Some(a), Some(b)) = (reflectivity(obs), reflectivity(sim)) else {
        return Vec::new();
    };
    let same_site = obs.site_lat == sim.site_lat && obs.site_lon == sim.site_lon;
    let (cx, cy) = storm_center_m(a);
    let mid = (n - 1) as f32 * 0.5;
    let mut pairs = vec![[f32::NAN; 2]; n * n];
    pairs
        .par_chunks_mut(n)
        .enumerate()
        .with_min_len(4)
        .for_each(|(j, row)| {
            let y = cy + (j as f32 - mid) * dx_m;
            for (i, pair) in row.iter_mut().enumerate() {
                let x = cx + (i as f32 - mid) * dx_m;
                let r = (x * x + y * y).sqrt();
                let az = x.atan2(y).to_degrees();
                let GateSample::Value(o) = a.sample_at(az, r) else {
                    continue;
                };
                // Match nowcast_flow's range convention. For distinct origins,
                // locate the same physical point in the second radar's coordinates.
                let (az_b, r_b) = if same_site {
                    (az, r)
                } else {
                    let (lat, lon) = destination_lat_lon(
                        obs.site_lat,
                        obs.site_lon,
                        r as f64 * 0.001,
                        az as f64,
                    );
                    let (km, bearing) = haversine_bearing_km(sim.site_lat, sim.site_lon, lat, lon);
                    (bearing as f32, (km * 1000.0) as f32)
                };
                if let GateSample::Value(s) = b.sample_at(az_b, r_b)
                    && o.is_finite()
                    && s.is_finite()
                {
                    *pair = [o, s];
                }
            }
        });
    pairs
}

fn ratio(num: f64, den: f64) -> f32 {
    if den > 0.0 { (num / den) as f32 } else { 0.0 }
}

impl ContingencyScores {
    fn finish(&mut self) {
        let h = self.hits as f64;
        let m = self.misses as f64;
        let f = self.false_alarms as f64;
        let c = self.correct_negatives as f64;
        self.csi = ratio(h, h + m + f);
        self.pod = ratio(h, h + m);
        self.far = ratio(f, h + f);
        self.bias = ratio(h + f, h + m);
        // N * (H - H_random) = H * CN - M * FA.
        let adjusted = h * c - m * f;
        self.ets = ratio(adjusted, adjusted + (m + f) * (h + m + f + c));
    }
}

fn pixel_scores(pairs: &[[f32; 2]], report: &mut PairVerificationReport) {
    let mut scores = THRESHOLDS.map(|threshold_dbz| ContingencyScores {
        threshold_dbz,
        ..Default::default()
    });
    let (mut active, mut error, mut squared_error) = (0usize, 0.0, 0.0);
    let (mut mean_o, mut mean_s) = (0.0, 0.0);
    let (mut var_o, mut var_s, mut cov) = (0.0, 0.0, 0.0);
    for &[o, s] in pairs {
        if !o.is_finite() {
            continue;
        }
        for t in &mut scores {
            match (o >= t.threshold_dbz, s >= t.threshold_dbz) {
                (true, true) => t.hits += 1,
                (true, false) => t.misses += 1,
                (false, true) => t.false_alarms += 1,
                (false, false) => t.correct_negatives += 1,
            }
        }
        let (o, s) = (o as f64, s as f64);
        if o >= 10.0 || s >= 10.0 {
            active += 1;
            error += s - o;
            squared_error += (s - o) * (s - o);
        }
        // Welford's centered sums avoid cancellation for nearly uniform fields.
        report.valid_cells += 1;
        let (delta_o, delta_s) = (o - mean_o, s - mean_s);
        let weight = 1.0 / report.valid_cells as f64;
        mean_o += delta_o * weight;
        mean_s += delta_s * weight;
        var_o += delta_o * (o - mean_o);
        var_s += delta_s * (s - mean_s);
        cov += delta_o * (s - mean_s);
    }
    if active > 0 {
        report.dbz_rmse = (squared_error / active as f64).sqrt() as f32;
        report.dbz_bias = (error / active as f64) as f32;
    }
    report.pearson_r = ratio(cov, (var_o * var_s).sqrt()).clamp(-1.0, 1.0);
    for t in &mut scores {
        t.finish();
    }
    [
        report.scores_20dbz,
        report.scores_35dbz,
        report.scores_50dbz,
    ] = scores;
}

// One padded integral image with three channels: paired coverage, OBS and
// SIM exceedances. An invalid pair is represented by two NaNs throughout.
fn summed_area(pairs: &[[f32; 2]], n: usize) -> Vec<[u32; 3]> {
    let stride = n + 1;
    let mut table = vec![[0; 3]; stride * stride];
    for (y, row) in pairs.chunks_exact(n).enumerate() {
        let (prev, next) = table.split_at_mut((y + 1) * stride);
        let above = &prev[y * stride + 1..];
        let mut prefix = [0; 3];
        for ((&[o, s], top), dst) in row.iter().zip(above).zip(&mut next[1..stride]) {
            prefix[0] += o.is_finite() as u32;
            prefix[1] += (o >= FSS_DBZ) as u32;
            prefix[2] += (s >= FSS_DBZ) as u32;
            for k in 0..3 {
                dst[k] = top[k] + prefix[k];
            }
        }
    }
    table
}

// Roberts & Lean (2008): 1 - FBS / FBS_ref = 2 sum(O S) / sum(O^2 + S^2).
// The fractions share the same local valid count, including at clipped edges.
fn fractions_skill(pairs: &[[f32; 2]], n: usize, dx_m: f32) -> [f32; 3] {
    if pairs.is_empty() {
        return [0.0; 3];
    }
    let table = summed_area(pairs, n);
    let stride = n + 1;
    let radii = RADII_KM.map(|km| ((km * 1000.0 / dx_m).floor() as usize).min(n));
    let rows: Vec<_> = pairs
        .par_chunks_exact(n)
        .enumerate()
        .with_min_len(4)
        .map(|(y, row)| {
            radii.map(|r| {
                let top = y.saturating_sub(r) * stride;
                let bottom = (y + r + 1).min(n) * stride;
                let a = &table[top..top + stride];
                let b = &table[bottom..bottom + stride];
                let (mut cross, mut power) = (0.0, 0.0);
                for (x, pair) in row.iter().enumerate() {
                    if !pair[0].is_finite() {
                        continue;
                    }
                    let left = x.saturating_sub(r);
                    let right = (x + r + 1).min(n);
                    let count =
                        |k: usize| ((b[right][k] - a[right][k]) - (b[left][k] - a[left][k])) as f64;
                    let valid = count(0);
                    let o = count(1);
                    let s = count(2);
                    let weight = 1.0 / (valid * valid);
                    cross += o * s * weight;
                    power += (o * o + s * s) * weight;
                }
                (cross, power)
            })
        })
        .collect();
    std::array::from_fn(|i| {
        let (cross, power) = rows
            .iter()
            .fold((0.0, 0.0), |(c, p), row| (c + row[i].0, p + row[i].1));
        ratio(2.0 * cross, power).clamp(0.0, 1.0)
    })
}

/// Compare the lowest reflectivity sweeps, falling back to stored composites.
/// Pass `192, 192.0` for a 384 km square with 2 km cells. The shared origin
/// is the OBS >= 35 dBZ area centroid, or the OBS site without such echoes.
/// Cell centers use the OBS radar's east/north axes. FSS uses square windows
/// including all cell centers within the stated radius along each axis.
///
/// Undefined ratios (including zero variance or no events) and empty error
/// samples return zero. Invalid geometry or missing sweeps yield zero valid
/// cells. Use the counts to distinguish missing coverage from a dry domain.
pub fn verify_obs_vs_sim_frames(
    obs: &CompactFrame,
    sim: &CompactFrame,
    grid_size: usize,
    range_km: f32,
) -> PairVerificationReport {
    let start = Instant::now();
    let mut report = PairVerificationReport {
        obs_frame_id: obs.id,
        sim_frame_id: sim.id,
        delta_minutes: (sim.timestamp_utc - obs.timestamp_utc).as_seconds_f64() / 60.0,
        ..Default::default()
    };
    let dx_m = range_km * 2000.0 / grid_size as f32;
    // A cell count must fit every u32 contingency and integral-image channel.
    let pairs = if (1..=u16::MAX as usize).contains(&grid_size)
        && dx_m.is_normal()
        && dx_m > 0.0
        && [obs, sim]
            .iter()
            .all(|f| (-90.0..=90.0).contains(&f.site_lat) && f.site_lon.is_finite())
    {
        project(obs, sim, grid_size, dx_m)
    } else {
        Vec::new()
    };
    pixel_scores(&pairs, &mut report);
    let t = report.scores_35dbz;
    let fss_uniform = 0.5 + 0.5 * ratio((t.hits + t.misses) as f64, report.valid_cells as f64);
    let values = fractions_skill(&pairs, grid_size, dx_m);
    [
        report.fss_35dbz_10km,
        report.fss_35dbz_25km,
        report.fss_35dbz_50km,
    ] = std::array::from_fn(|i| FssScore {
        radius_km: RADII_KM[i],
        threshold_dbz: FSS_DBZ,
        fss: values[i],
        fss_uniform,
    });
    report.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    // A 13 km diameter core on a 0.5 degree, 250 m polar scan. Use an
    // exactly representable dBZ encoding so boundary tests are unambiguous.
    fn storm(x_km: f32) -> CompactFrame {
        let azimuths_deg: Vec<_> = (0..720).map(|i| i as f32 * 0.5).collect();
        let mut gates = vec![5; 720 * 1200];
        for (&az, ray) in azimuths_deg.iter().zip(gates.chunks_exact_mut(1200)) {
            let (east, north) = az.to_radians().sin_cos();
            for (g, code) in ray.iter_mut().enumerate() {
                let r = (g as f32 + 0.5) * 0.25;
                if (east * r - x_km).powi(2) + (north * r).powi(2) <= 6.5_f32.powi(2) {
                    *code = 55;
                }
            }
        }
        CompactFrame {
            id: 10,
            site_id: "TEST".into(),
            site_lat: 0.0,
            site_lon: 0.0,
            site_elev_m: 0.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            vcp: None,
            sweeps: vec![CompactSweep {
                product: Product::Reflectivity,
                elevation_deg: 0.5,
                nyquist_mps: 0.0,
                num_radials: 720,
                num_gates: 1200,
                first_gate_m: 0.0,
                gate_spacing_m: 250.0,
                scale: 1.0,
                offset: 0.0,
                azimuths_deg,
                gates,
            }],
        }
    }

    fn close(value: f32, expected: f32) {
        assert!((value - expected).abs() < 1e-6, "{value} vs {expected}");
    }

    #[test]
    fn identical_storm_has_perfect_skill() {
        let obs = storm(40.0);
        let mut sim = obs.clone();
        sim.id = 22;
        sim.timestamp_utc += Duration::from_secs(330);
        let r = verify_obs_vs_sim_frames(&obs, &sim, 192, 192.0);
        assert_eq!(
            (r.obs_frame_id, r.sim_frame_id, r.delta_minutes),
            (10, 22, 5.5)
        );
        assert_eq!(r.valid_cells, 192 * 192);
        for (t, dbz) in [r.scores_20dbz, r.scores_35dbz, r.scores_50dbz]
            .into_iter()
            .zip(THRESHOLDS)
        {
            assert_eq!(t.threshold_dbz, dbz);
            assert!(t.hits > 0 && t.correct_negatives > 0);
            assert_eq!((t.misses, t.false_alarms), (0, 0));
            assert_eq!(
                (t.csi, t.pod, t.far, t.bias, t.ets),
                (1.0, 1.0, 0.0, 1.0, 1.0)
            );
        }
        for (f, km) in [r.fss_35dbz_10km, r.fss_35dbz_25km, r.fss_35dbz_50km]
            .into_iter()
            .zip(RADII_KM)
        {
            assert_eq!((f.threshold_dbz, f.radius_km, f.fss), (35.0, km, 1.0));
            close(
                f.fss_uniform,
                0.5 + 0.5 * r.scores_35dbz.hits as f32 / r.valid_cells as f32,
            );
        }
        assert_eq!((r.dbz_rmse, r.dbz_bias, r.pearson_r), (0.0, 0.0, 1.0));
    }

    #[test]
    fn displaced_15_km_recovers_skill_at_larger_radii() {
        let r = verify_obs_vs_sim_frames(&storm(40.0), &storm(55.0), 192, 192.0);
        assert_eq!(r.scores_35dbz.csi, 0.0);
        assert!(r.scores_35dbz.misses > 0 && r.scores_35dbz.false_alarms > 0);
        assert!(r.scores_35dbz.ets < 0.0);
        let small = r.fss_35dbz_10km;
        let medium = r.fss_35dbz_25km;
        let large = r.fss_35dbz_50km;
        eprintln!(
            "15 km displacement at 35 dBZ: CSI {:.3}, FSS (10, 25, 50 km) {:.3}, {:.3}, {:.3}",
            r.scores_35dbz.csi, small.fss, medium.fss, large.fss
        );
        assert!(small.fss < small.fss_uniform, "{small:?}");
        assert!(medium.fss > 0.7, "{medium:?}");
        assert!(large.fss > 0.85 && large.fss > medium.fss, "{large:?}");
        assert_eq!(r.dbz_rmse, 50.0);
    }

    #[test]
    fn centroid_preserves_geographic_alignment_across_sites() {
        let obs = storm(40.0);
        let mut sim = storm(25.0);
        (sim.site_lat, sim.site_lon) = destination_lat_lon(0.0, 0.0, 15.0, 90.0);
        // The echo is well outside a radar-centered domain this small.
        let r = verify_obs_vs_sim_frames(&obs, &sim, 64, 16.0);
        assert!(r.scores_35dbz.csi > 0.93, "{r:?}");
    }

    #[test]
    fn exact_contingencies_and_active_errors() {
        let pairs = [
            [35.0, 35.0],
            [50.0, 40.0],
            [40.0, 10.0],
            [20.0, 35.0],
            [10.0, 50.0],
            [0.0, 10.0],
            [0.0, 9.0],
            [9.0, 0.0],
            [f32::NAN; 2],
        ];
        let mut r = PairVerificationReport::default();
        pixel_scores(&pairs, &mut r);
        assert_eq!(r.valid_cells, 8);
        let t = r.scores_35dbz;
        assert_eq!(
            (t.hits, t.misses, t.false_alarms, t.correct_negatives),
            (2, 1, 2, 3)
        );
        close(t.csi, 2.0 / 5.0);
        close(t.pod, 2.0 / 3.0);
        close(t.far, 0.5);
        close(t.bias, 4.0 / 3.0);
        close(t.ets, (2.0 - 1.5) / (5.0 - 1.5));
        assert_eq!(r.scores_20dbz.hits, 3);
        assert_eq!(
            (
                r.scores_50dbz.hits,
                r.scores_50dbz.misses,
                r.scores_50dbz.false_alarms
            ),
            (0, 1, 1)
        );
        close(r.dbz_bias, 25.0 / 6.0);
        close(r.dbz_rmse, (2925.0_f32 / 6.0).sqrt());
        let mut inverse = PairVerificationReport::default();
        pixel_scores(&[[1.0, 9.0], [3.0, 5.0], [5.0, 1.0]], &mut inverse);
        assert_eq!(
            (inverse.pearson_r, inverse.dbz_rmse, inverse.dbz_bias),
            (-1.0, 0.0, 0.0)
        );
    }

    #[test]
    fn integral_image_matches_direct_masked_windows() {
        let n: usize = 13;
        let pairs: Vec<_> = (0..n * n)
            .map(|i| match i % 7 {
                0 | 6 => [f32::NAN; 2],
                1 => [35.0, 15.0],
                2 => [15.0, 40.0],
                3 => [45.0, 35.0],
                _ => [5.0; 2],
            })
            .collect();
        for spacing in [2.0, 10.0, 30.0] {
            let scores = fractions_skill(&pairs, n, spacing * 1000.0);
            for (score, km) in scores.into_iter().zip(RADII_KM) {
                let (mut error, mut reference) = (0.0, 0.0);
                for (i, pair) in pairs.iter().enumerate() {
                    if pair[0].is_nan() {
                        continue;
                    }
                    let (mut count, mut obs, mut sim) = (0.0, 0.0, 0.0);
                    for (j, &[o, s]) in pairs.iter().enumerate() {
                        if o.is_finite()
                            && (i % n).abs_diff(j % n) as f32 * spacing <= km
                            && (i / n).abs_diff(j / n) as f32 * spacing <= km
                        {
                            count += 1.0;
                            obs += f64::from(o >= 35.0);
                            sim += f64::from(s >= 35.0);
                        }
                    }
                    obs /= count;
                    sim /= count;
                    error += (obs - sim).powi(2);
                    reference += obs * obs + sim * sim;
                }
                close(score, (1.0 - error / reference) as f32);
            }
        }
    }

    #[test]
    fn lowest_tilt_composite_and_common_coverage() {
        let mut obs = storm(40.0);
        let mut sim = obs.clone();
        let mut higher = obs.sweeps[0].clone();
        higher.elevation_deg = 1.5;
        higher.gates.fill(10);
        obs.sweeps.insert(0, higher);
        sim.sweeps[0].product = Product::CompositeReflectivity;
        // The same physical reflectivity can have different gate encodings.
        sim.sweeps[0].scale = 0.5;
        sim.sweeps[0].offset = -20.0;
        for code in &mut sim.sweeps[0].gates {
            *code = 2 * (*code + 20);
        }
        let baseline = verify_obs_vs_sim_frames(&obs, &sim, 64, 64.0);
        assert_eq!(baseline.scores_35dbz.csi, 1.0);
        assert_eq!(baseline.dbz_rmse, 0.0);
        obs.sweeps[1].gates[..120 * 1200].fill(0);
        sim.sweeps[0].gates[240 * 1200..360 * 1200].fill(1);
        let masked = verify_obs_vs_sim_frames(&obs, &sim, 64, 64.0);
        assert!(masked.valid_cells > 0 && masked.valid_cells < baseline.valid_cells);
        assert_eq!(masked.scores_35dbz.csi, 1.0);
        assert_eq!(masked.fss_35dbz_10km.fss, 1.0);
        let t = masked.scores_35dbz;
        assert_eq!((t.hits + t.correct_negatives) as usize, masked.valid_cells);
    }

    #[test]
    fn dry_missing_and_invalid_inputs_keep_metadata() {
        let mut dry = storm(40.0);
        dry.sweeps[0].gates.fill(5);
        let r = verify_obs_vs_sim_frames(&dry, &dry, 16, 16.0);
        assert_eq!(r.scores_35dbz.correct_negatives, 256);
        assert_eq!(
            (r.fss_35dbz_25km.fss, r.fss_35dbz_25km.fss_uniform),
            (0.0, 0.5)
        );
        assert_eq!((r.scores_35dbz.ets, r.pearson_r), (0.0, 0.0));
        let mut bad = dry.clone();
        bad.sweeps[0].gates.pop();
        let mut missing = dry.clone();
        missing.sweeps.clear();
        for (sim, n, range) in [
            (&bad, 16, 16.0),
            (&missing, 16, 16.0),
            (&dry, 0, 16.0),
            (&dry, usize::MAX, 16.0),
            (&dry, 16, f32::NAN),
            (&dry, 16, -1.0),
        ] {
            let r = verify_obs_vs_sim_frames(&dry, sim, n, range);
            assert_eq!(r.valid_cells, 0);
            assert_eq!(r.obs_frame_id, 10);
            assert_eq!(r.scores_20dbz.threshold_dbz, 20.0);
            assert_eq!(r.fss_35dbz_50km.radius_km, 50.0);
        }
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "latency budgets require an optimized build"
    )]
    fn verification_latency_192_square() {
        use std::hint::black_box;
        let obs = storm(40.0);
        let sim = storm(55.0);
        let pairs = project(&obs, &sim, 192, 2000.0);
        let verify = || verify_obs_vs_sim_frames(&obs, &sim, 192, 192.0);
        assert_eq!(verify().valid_cells, 192 * 192);
        // Warm pool, median wall time to reduce sensitivity to preemption.
        let mut total = [0.0_f64; 31];
        let mut fss = [0.0_f64; 31];
        for (full, windows) in total.iter_mut().zip(&mut fss) {
            let start = Instant::now();
            black_box(verify());
            *full = start.elapsed().as_secs_f64() * 1000.0;
            let start = Instant::now();
            black_box(fractions_skill(black_box(&pairs), 192, 2000.0));
            *windows = start.elapsed().as_secs_f64() * 1000.0;
        }
        total.sort_by(f64::total_cmp);
        fss.sort_by(f64::total_cmp);
        eprintln!(
            "192x192 median: {:.3} ms full, {:.3} ms FSS including integral image",
            total[15], fss[15]
        );
        assert!(total[15] < 5.0, "{total:?}");
        assert!(fss[15] < 0.5, "{fss:?}");
    }
}
