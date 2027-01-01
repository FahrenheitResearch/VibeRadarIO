//! Volume diagnostics from packed polar moments. Heights are relative to the
//! radar, without terrain correction. A debris signature is a radar candidate,
//! not confirmation of a tornado.

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use rs_core::{CompactFrame, CompactSweep, Product, beam_height_m_43, destination_lat_lon};

#[derive(Clone, Debug, PartialEq)]
pub struct ZdrColumnSignature {
    pub lat: f64,
    pub lon: f64,
    pub max_height_above_0c_km: f32,
    pub peak_zdr_db: f32,
    /// Largest horizontal cross-section on any one tilt.
    pub area_km2: f32,
    pub tilts_detected: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tds3DSignature {
    pub lat: f64,
    pub lon: f64,
    pub debris_top_km_agl: f32,
    pub min_cc: f32,
    pub peak_ref_dbz: f32,
    pub max_delta_vr_mps: f32,
    pub tilts_detected: u8,
}

#[derive(Clone, Debug, Default)]
pub struct DualPolNowcastReport {
    pub zdr_columns: Vec<ZdrColumnSignature>,
    pub tds_3d: Vec<Tds3DSignature>,
    pub freezing_level_km_agl: f32,
    pub elapsed_ms: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct DualPolConfig {
    pub freezing_level_km_agl: f32,
    pub zdr_threshold_db: f32,
    pub zdr_min_ref_dbz: f32,
    pub tds_max_cc: f32,
    pub tds_min_ref_dbz: f32,
    pub tds_min_delta_vr_mps: f32,
}

impl Default for DualPolConfig {
    fn default() -> Self {
        Self {
            freezing_level_km_agl: 3.8,
            zdr_threshold_db: 1.5,
            zdr_min_ref_dbz: 35.0,
            tds_max_cc: 0.80,
            tds_min_ref_dbz: 35.0,
            tds_min_delta_vr_mps: 22.0,
        }
    }
}

const MAX_SEED_KM: f32 = 5.0;
const MAX_TILT_ERROR_DEG: f32 = 0.20;

fn usable(s: &CompactSweep) -> bool {
    s.num_gates > 0
        && s.num_radials > 0
        && s.azimuths_deg.len() == s.num_radials as usize
        && s.gates.len() == s.num_gates as usize * s.num_radials as usize
        && s.elevation_deg.abs() < 90.0
        && s.first_gate_m.is_finite()
        && s.gate_spacing_m > 0.0
        && s.max_range_m().is_finite()
        && s.scale.is_finite()
        && s.scale > 0.0
        && s.offset.is_finite()
}

fn value(s: &CompactSweep, code: u8) -> f32 {
    code as f32 * s.scale + s.offset
}

// Compare inclusive limits at the precision at which the radar data was
// packed. Avoid encode_value's endpoint saturation for impossible thresholds.
fn threshold(s: &CompactSweep, limit: f32, minimum: bool) -> Option<u8> {
    (limit.is_finite()
        && if minimum {
            limit <= value(s, 255)
        } else {
            limit >= value(s, 2)
        })
    .then(|| s.encode_value(limit))
}

fn row(s: &CompactSweep, radial: usize) -> &[u8] {
    let len = s.num_gates as usize;
    &s.gates[radial * len..][..len]
}

fn gate_at(s: &CompactSweep, range_m: f32) -> Option<usize> {
    let index = (range_m - s.first_gate_m) / s.gate_spacing_m;
    (index >= 0.0 && index < s.num_gates as f32).then_some(index as usize)
}

fn separation(a: f32, b: f32) -> f32 {
    let d = (a - b).abs();
    d.min(360.0 - d)
}

fn matched_ray(s: &CompactSweep, az: f32) -> Option<usize> {
    s.nearest_radial(az)
        .filter(|&r| separation(s.azimuths_deg[r], az) <= 1.0)
}

/// Same-range shear across the candidate or between it and a direct
/// neighbor. Check both senses of rotation, including across north.
fn delta_vr(s: &CompactSweep, r: usize, range_m: f32) -> Option<f32> {
    let g = gate_at(s, range_m)?;
    let n = s.azimuths_deg.len();
    let mut best = None;
    for (left, right) in [(1, 0), (0, 1), (1, 1), (2, 2)] {
        if left + right >= n {
            continue;
        }
        let a = (r + n - left) % n;
        let b = (r + right) % n;
        let span = (s.azimuths_deg[b] - s.azimuths_deg[a]).rem_euclid(360.0);
        if span <= 0.0 || span > 4.0 || span.to_radians() * range_m > 4000.0 {
            continue;
        }
        let (u, v) = (row(s, a)[g], row(s, b)[g]);
        if u >= 2 && v >= 2 {
            best = best.max(Some(u.abs_diff(v)));
        }
    }
    best.map(|diff| diff as f32 * s.scale)
}

// One-kilometer Cartesian bins connect adjacent beams across the north seam
// and across tilts with different radial resolutions. Keep the actual polar
// area and first moments so a small core isn't inflated to an entire bin.
type Cell = (i32, i32);
type Layer = HashMap<Cell, Stats>;

#[derive(Clone, Copy)]
struct Stats {
    area: f32,
    east: f32,
    north: f32,
    top: f32,
    peak_zdr: f32,
    min_cc: f32,
    peak_ref: f32,
    delta: f32,
    seeded: bool,
}

impl Stats {
    fn merge(&mut self, other: Self) {
        self.area += other.area;
        self.east += other.east;
        self.north += other.north;
        self.top = self.top.max(other.top);
        self.peak_zdr = self.peak_zdr.max(other.peak_zdr);
        self.min_cc = self.min_cc.min(other.min_cc);
        self.peak_ref = self.peak_ref.max(other.peak_ref);
        self.delta = self.delta.max(other.delta);
        self.seeded |= other.seeded;
    }
}

struct Tilt<'a> {
    reflectivity: &'a CompactSweep,
    zdr: Option<&'a CompactSweep>,
    cc: Option<&'a CompactSweep>,
    velocity: [Option<&'a CompactSweep>; 2],
}

fn tilts(frame: &CompactFrame) -> Vec<Tilt<'_>> {
    let mut refs: Vec<_> = frame
        .sweeps
        .iter()
        .filter(|s| s.product == Product::Reflectivity && usable(s))
        .collect();
    refs.sort_by(|a, b| a.elevation_deg.total_cmp(&b.elevation_deg));
    refs.dedup_by(|a, b| (a.elevation_deg - b.elevation_deg).abs() < 0.08);
    let mut levels: Vec<_> = refs
        .into_iter()
        .map(|reflectivity| Tilt {
            reflectivity,
            zdr: None,
            cc: None,
            velocity: [None; 2],
        })
        .collect();
    // Assign each moment once, even where adjacent tilt tolerances overlap.
    for sweep in frame.sweeps.iter().filter(|s| usable(s)) {
        let distance = |t: &Tilt<'_>| (t.reflectivity.elevation_deg - sweep.elevation_deg).abs();
        let Some(level) = levels
            .iter_mut()
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        else {
            break;
        };
        let error = distance(level);
        if error > MAX_TILT_ERROR_DEG {
            continue;
        }
        let slot = match sweep.product {
            Product::DifferentialReflectivity => &mut level.zdr,
            Product::CorrelationCoefficient => &mut level.cc,
            Product::Velocity => &mut level.velocity[0],
            Product::StormRelativeVelocity => &mut level.velocity[1],
            _ => continue,
        };
        if slot.is_none_or(|s| error < (s.elevation_deg - level.reflectivity.elevation_deg).abs()) {
            *slot = Some(sweep);
        }
    }
    levels
}

fn scan(tilt: &Tilt<'_>, moment: Option<&CompactSweep>, cfg: DualPolConfig) -> Layer {
    let mut bins = Layer::new();
    let Some(pol) = moment else {
        return bins;
    };
    let zdr = pol.product == Product::DifferentialReflectivity;
    let refl = tilt.reflectivity;
    let (min_ref, limit) = if zdr {
        (cfg.zdr_min_ref_dbz, cfg.zdr_threshold_db)
    } else {
        (cfg.tds_min_ref_dbz, cfg.tds_max_cc)
    };
    let (Some(ref_code), Some(pol_code)) =
        (threshold(refl, min_ref, true), threshold(pol, limit, zdr))
    else {
        return bins;
    };
    let (lo, hi) = if zdr { (pol_code, 255) } else { (2, pol_code) };
    let aligned =
        pol.first_gate_m == refl.first_gate_m && pol.gate_spacing_m == refl.gate_spacing_m;
    let same_rays = pol.azimuths_deg == refl.azimuths_deg;
    let cos_el = pol.elevation_deg.to_radians().cos();
    let dr = pol.gate_spacing_m * 0.001 * cos_el;
    let azimuths = &pol.azimuths_deg;
    let n = azimuths.len();
    for (r, &az) in azimuths.iter().enumerate() {
        let rr = if same_rays {
            r
        } else if let Some(i) = matched_ray(refl, az) {
            i
        } else {
            continue;
        };
        let dbz = row(refl, rr);
        let ray = row(pol, r);
        let prev = azimuths[(r + n - 1) % n];
        let next = azimuths[(r + 1) % n];
        let width = 0.5 * (separation(az, prev).min(1.0) + separation(az, next).min(1.0));
        let width_rad = if width > 0.0 {
            width.to_radians()
        } else {
            1_f32.to_radians()
        };
        let (sin, cos) = az.to_radians().sin_cos();
        let velocity = if zdr {
            [None; 2]
        } else {
            tilt.velocity
                .map(|s| s.and_then(|s| matched_ray(s, az).map(|r| (s, r))))
        };

        let mut hit = |g: usize, code: u8, reflectivity: u8| {
            let range_m = pol.first_gate_m + (g as f32 + 0.5) * pol.gate_spacing_m;
            if range_m <= 0.0 {
                return;
            }
            let height =
                (beam_height_m_43(range_m as f64, pol.elevation_deg as f64, 0.0).1 * 0.001) as f32;
            if zdr && height <= cfg.freezing_level_km_agl {
                return;
            }
            // SRV can also be stored explicitly. Only fall back when the
            // base velocity pair is missing, folded or outside coverage.
            let (delta, seeded) = velocity
                .iter()
                .flatten()
                .find_map(|&(s, r)| {
                    let dv = delta_vr(s, r, range_m)?;
                    let threshold = (cfg.tds_min_delta_vr_mps / s.scale).round() * s.scale;
                    Some((dv, height <= MAX_SEED_KM && dv > 0.0 && dv >= threshold))
                })
                .unwrap_or_default();
            let distance = range_m * 0.001 * cos_el;
            let span = distance * width_rad;
            // Split wide beams transversely so distant neighboring rays touch.
            let parts = span.ceil().max(1.0) as usize;
            let area = dr * span / parts as f32;
            for i in 0..parts {
                let offset = ((i as f32 + 0.5) / parts as f32 - 0.5) * span;
                let east = distance * sin + offset * cos;
                let north = distance * cos - offset * sin;
                let key = (east.round() as i32, north.round() as i32);
                let sample = Stats {
                    area,
                    east: area * east,
                    north: area * north,
                    top: height,
                    peak_zdr: if zdr {
                        value(pol, code)
                    } else {
                        f32::NEG_INFINITY
                    },
                    min_cc: if zdr { f32::INFINITY } else { value(pol, code) },
                    peak_ref: value(refl, reflectivity),
                    delta,
                    seeded,
                };
                bins.entry(key)
                    .and_modify(|b| b.merge(sample))
                    .or_insert(sample);
            }
        };
        if aligned {
            // LLVM vectorizes the block maximum. Skip weak or empty blocks
            // without decoding any gates or touching the polarimetric row.
            let len = dbz.len().min(ray.len());
            for (block, chunk) in dbz[..len].chunks(64).enumerate() {
                if chunk.iter().copied().max().unwrap_or(0) < ref_code {
                    continue;
                }
                let base = block * 64;
                for (i, &z) in chunk.iter().enumerate() {
                    if z >= ref_code && (lo..=hi).contains(&ray[base + i]) {
                        hit(base + i, ray[base + i], z);
                    }
                }
            }
        } else {
            for (g, &code) in ray.iter().enumerate() {
                if (lo..=hi).contains(&code)
                    && let Some(j) = gate_at(
                        refl,
                        pol.first_gate_m + (g as f32 + 0.5) * pol.gate_spacing_m,
                    )
                    && dbz[j] >= ref_code
                {
                    hit(g, code, dbz[j]);
                }
            }
        }
    }
    bins
}

fn neighbors((x, y): Cell) -> impl Iterator<Item = Cell> {
    (-1..=1).flat_map(move |dx| (-1..=1).map(move |dy| (x + dx, y + dy)))
}

// A low-level couplet must anchor every track. Higher tilts need continuous
// CC and REF support, but may lack usable velocity above the circulation.
fn track_debris(layers: &mut [Layer]) {
    for i in 0..layers.len() {
        let (lower, current) = layers.split_at_mut(i);
        current[0].retain(|&cell, s| {
            s.seeded
                || lower
                    .last()
                    .is_some_and(|prev| neighbors(cell).any(|p| prev.contains_key(&p)))
        });
    }
}

struct Cluster {
    lat: f64,
    lon: f64,
    stats: Stats,
    max_area: f32,
    tilts: u8,
}

fn clusters(frame: &CompactFrame, layers: Vec<Layer>) -> Vec<Cluster> {
    let mut areas = vec![0.0_f32; layers.len()];
    let mut grid: HashMap<Cell, Vec<(usize, Stats)>> = HashMap::new();
    for (level, layer) in layers.into_iter().enumerate() {
        for (cell, stats) in layer {
            grid.entry(cell).or_default().push((level, stats));
        }
    }
    // Visit in a stable order even when Rayon schedules the tilts differently.
    let mut seeds: Vec<_> = grid.keys().copied().collect();
    seeds.sort_unstable();
    let mut stack = Vec::new();
    let mut result = Vec::new();
    for seed in seeds {
        let Some(mut initial) = grid.remove(&seed) else {
            continue;
        };
        areas.fill(0.0);
        let (level, mut sum) = initial.pop().expect("each occupied cell has a sample");
        areas[level] = sum.area;
        stack.push((seed, initial));
        while let Some((cell, samples)) = stack.pop() {
            for (level, s) in samples {
                areas[level] += s.area;
                sum.merge(s);
            }
            for key in neighbors(cell) {
                if let Some(samples) = grid.remove(&key) {
                    stack.push((key, samples));
                }
            }
        }
        let (lat, lon) = destination_lat_lon(
            frame.site_lat,
            frame.site_lon,
            (sum.east.hypot(sum.north) / sum.area) as f64,
            sum.east.atan2(sum.north).to_degrees() as f64,
        );
        result.push(Cluster {
            lat,
            lon,
            stats: sum,
            max_area: areas.iter().copied().fold(0.0, f32::max),
            tilts: areas.iter().filter(|&&area| area > 0.0).count().min(255) as u8,
        });
    }
    result.sort_by(|a, b| b.stats.top.total_cmp(&a.stats.top));
    result
}

/// Analyze all distinct reflectivity tilts. Products must match within 0.2°
/// elevation and 1° azimuth. Results are ordered from highest top to lowest.
pub fn analyze_dualpol_volume(frame: &CompactFrame, cfg: DualPolConfig) -> DualPolNowcastReport {
    let start = Instant::now();
    let levels = tilts(frame);
    let (zdr, debris) = rayon::join(
        || {
            clusters(
                frame,
                levels.par_iter().map(|t| scan(t, t.zdr, cfg)).collect(),
            )
        },
        || {
            let mut layers: Vec<_> = levels.par_iter().map(|t| scan(t, t.cc, cfg)).collect();
            track_debris(&mut layers);
            clusters(frame, layers)
        },
    );
    let zdr_columns = zdr
        .into_iter()
        .map(|c| ZdrColumnSignature {
            lat: c.lat,
            lon: c.lon,
            max_height_above_0c_km: c.stats.top - cfg.freezing_level_km_agl,
            peak_zdr_db: c.stats.peak_zdr,
            area_km2: c.max_area,
            tilts_detected: c.tilts,
        })
        .collect();
    let tds_3d = debris
        .into_iter()
        .map(|c| Tds3DSignature {
            lat: c.lat,
            lon: c.lon,
            debris_top_km_agl: c.stats.top,
            min_cc: c.stats.min_cc,
            peak_ref_dbz: c.stats.peak_ref,
            max_delta_vr_mps: c.stats.delta,
            tilts_detected: c.tilts,
        })
        .collect();
    DualPolNowcastReport {
        zdr_columns,
        tds_3d,
        freezing_level_km_agl: cfg.freezing_level_km_agl,
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::Product::{
        CorrelationCoefficient as Cc, DifferentialReflectivity as Zdr, Reflectivity as Ref,
        StormRelativeVelocity as Srv, Velocity as Vel,
    };
    use rs_core::haversine_bearing_km;

    fn frame() -> CompactFrame {
        CompactFrame {
            id: 1,
            site_id: "KTLX".into(),
            site_lat: 35.333,
            site_lon: -97.278,
            site_elev_m: 370.0,
            timestamp_utc: Default::default(),
            source_label: "synthetic".into(),
            vcp: None,
            sweeps: Vec::new(),
        }
    }

    // A three-ray by three-gate patch centered on north at 50 km.
    fn patch(product: Product, tilt: f32, core: f32) -> CompactSweep {
        let az = [-2., -1.5, -1., -0.5, 0., 0.5, 1., 1.5, 2.];
        let mut data = [f32::NAN; 9 * 8];
        for r in 3..=5 {
            let v = if product.is_velocity() {
                (r as f32 - 4.) * core
            } else {
                core
            };
            data[r * 8 + 2..=r * 8 + 4].fill(v);
        }
        CompactSweep::from_f32_grid(product, tilt, 30., 49125., 250., &az, &data, None)
    }

    fn debris(f: &mut CompactFrame, tilt: f32, velocity: Option<Product>) {
        f.sweeps.push(patch(Ref, tilt, 54.0));
        f.sweeps.push(patch(Cc, tilt, 0.52));
        if let Some(product) = velocity {
            f.sweeps.push(patch(product, tilt, 21.0));
        }
    }

    fn analyze(f: &CompactFrame) -> DualPolNowcastReport {
        analyze_dualpol_volume(f, DualPolConfig::default())
    }

    #[test]
    fn lofted_column_crosses_north_and_counts_area_once() {
        let mut f = frame();
        for el in [7.26, 2.4, 4.5, 6.0] {
            f.sweeps.push(patch(Ref, el, 48.));
            f.sweeps
                .push(patch(Zdr, el, if el < 3.0 { 6.0 } else { 3.2 }));
        }
        let report = analyze(&f);
        assert_eq!(report.freezing_level_km_agl, 3.8);
        assert_eq!(report.zdr_columns.len(), 1);
        let col = &report.zdr_columns[0];
        let (lat, lon) = destination_lat_lon(f.site_lat, f.site_lon, 50.0, 0.0);
        assert!(haversine_bearing_km(lat, lon, col.lat, col.lon).0 < 2.0);
        assert!((col.max_height_above_0c_km - 2.7).abs() < 0.04);
        assert!((col.peak_zdr_db - 3.2).abs() < 0.03);
        assert_eq!(col.tilts_detected, 3);
        // 0.75 km radially and 1.5 degrees across at 50 km.
        assert!((col.area_km2 - 0.976).abs() < 0.01);
        assert!(report.tds_3d.is_empty());
    }

    #[test]
    fn tornado_three_tilts_measures_couplet_and_beam_top() {
        let mut f = frame();
        for el in [2.4, 0.5, 1.5] {
            debris(&mut f, el, Some(Vel));
        }
        let report = analyze(&f);
        assert_eq!(report.tds_3d.len(), 1);
        let t = &report.tds_3d[0];
        assert!((t.debris_top_km_agl - 2.253).abs() < 0.005);
        assert!((t.min_cc - 0.52).abs() < 0.002);
        assert!((t.peak_ref_dbz - 54.0).abs() < 0.2);
        assert!((t.max_delta_vr_mps - 42.0).abs() < 0.51);
        assert_eq!(t.tilts_detected, 3);
        let (lat, lon) = destination_lat_lon(f.site_lat, f.site_lon, 50.0, 0.);
        assert!(haversine_bearing_km(lat, lon, t.lat, t.lon).0 < 0.5);
    }

    #[test]
    fn continuous_lofting_can_exceed_seed_ceiling_but_not_skip_a_tilt() {
        let mut f = frame();
        debris(&mut f, 2.4, Some(Srv));
        debris(&mut f, 4.5, None);
        debris(&mut f, 6.0, None);
        f.sweeps.push(patch(Ref, 7.0, 54.0));
        f.sweeps.push(patch(Cc, 7.0, 0.98));
        debris(&mut f, 8.0, Some(Vel));
        let report = analyze(&f);
        assert_eq!(report.tds_3d.len(), 1);
        let t = &report.tds_3d[0];
        assert_eq!(t.tilts_detected, 3);
        assert!((t.debris_top_km_agl - 5.4).abs() < 0.02);
    }

    #[test]
    fn stratiform_rain_clutter_and_unrelated_velocity_are_rejected() {
        let mut f = frame();
        for (el, dbz, cc, zdr, wind) in [
            (0.5, 44., 0.52, 1., 0.),
            (1.5, 45., 0.99, 2., 21.),
            (2.4, 12., 0.35, 4., 21.),
            (4.5, 38., 0.98, 0.4, 0.),
            (6.0, 20., 0.45, 3.2, 21.),
        ] {
            for (p, v) in [(Ref, dbz), (Cc, cc), (Zdr, zdr), (Vel, wind)] {
                f.sweeps.push(patch(p, el, v));
            }
        }
        let report = analyze(&f);
        assert!(report.tds_3d.is_empty());
        assert!(report.zdr_columns.is_empty());
    }

    #[test]
    fn missing_and_range_folded_codes_never_supply_evidence() {
        for product in [Ref, Cc, Vel, Zdr] {
            let mut f = frame();
            debris(&mut f, 4.5, Some(Vel));
            f.sweeps.push(patch(Zdr, 4.5, 3.2));
            let s = f.sweeps.iter_mut().find(|s| s.product == product).unwrap();
            for (i, code) in s.gates.iter_mut().enumerate() {
                *code = (i % 2) as u8;
            }
            let report = analyze(&f);
            assert_eq!(report.tds_3d.is_empty(), product != Zdr);
            assert_eq!(report.zdr_columns.is_empty(), matches!(product, Ref | Zdr));
        }
    }

    #[test]
    fn separated_columns_and_custom_limits_on_mismatched_grids() {
        let mut f = frame();
        let mut reflectivity = patch(Ref, 4.5, 35.);
        let code = reflectivity.encode_value(35.0);
        reflectivity.gates.fill(code);
        reflectivity.gate_spacing_m = 1000.;
        f.sweeps.push(reflectivity);
        f.sweeps.push(CompactSweep::from_f32_grid(
            Zdr,
            4.52,
            30.,
            49500.,
            250.,
            &[0.1],
            &[1.5; 24],
            None,
        ));
        let pol = f.sweeps.last_mut().unwrap();
        pol.gates[4..20].fill(0);
        assert_eq!(analyze(&f).zdr_columns.len(), 2);
        for cfg in [
            DualPolConfig {
                freezing_level_km_agl: 5.,
                ..Default::default()
            },
            DualPolConfig {
                zdr_threshold_db: 2.,
                ..Default::default()
            },
            DualPolConfig {
                zdr_min_ref_dbz: 40.,
                ..Default::default()
            },
        ] {
            assert!(analyze_dualpol_volume(&f, cfg).zdr_columns.is_empty());
        }
    }

    #[test]
    fn upper_only_and_displaced_echoes_cannot_start_or_extend_tracks() {
        let mut f = frame();
        debris(&mut f, 6.0, Some(Vel));
        assert!(analyze(&f).tds_3d.is_empty());
        for s in &mut f.sweeps {
            s.first_gate_m += 5000.;
        }
        debris(&mut f, 4.5, Some(Vel));
        let report = analyze(&f);
        assert_eq!(report.tds_3d.len(), 1);
        assert_eq!(report.tds_3d[0].tilts_detected, 1);
    }

    #[test]
    fn quantized_thresholds_and_explicit_storm_relative_fallback() {
        let mut f = frame();
        let mut folded = patch(Vel, 0.5, 0.);
        folded.gates.fill(1);
        f.sweeps.extend([
            folded,
            patch(Srv, 0.5, 11.),
            patch(Ref, 0.5, 35.),
            patch(Cc, 0.5, 0.80),
        ]);
        assert_eq!(analyze(&f).tds_3d.len(), 1);
        for cfg in [
            DualPolConfig {
                tds_min_delta_vr_mps: 23.,
                ..Default::default()
            },
            DualPolConfig {
                tds_max_cc: 0.79,
                ..Default::default()
            },
            DualPolConfig {
                tds_min_ref_dbz: 36.,
                ..Default::default()
            },
        ] {
            assert!(analyze_dualpol_volume(&f, cfg).tds_3d.is_empty());
        }
    }

    #[test]
    fn do_not_borrow_velocity_from_a_different_range_or_elevation() {
        let mut f = frame();
        debris(&mut f, 0.5, None);
        f.sweeps.push(patch(Vel, 1.5, 21.));
        let mut displaced = patch(Vel, 0.5, 21.);
        displaced.first_gate_m += 3000.;
        f.sweeps.push(displaced);
        assert!(analyze(&f).tds_3d.is_empty());
    }

    #[test]
    fn repeated_and_partial_sweeps_do_not_inflate_tilt_counts() {
        let mut f = frame();
        assert!(analyze(&f).tds_3d.is_empty());
        debris(&mut f, 0.5, Some(Vel));
        debris(&mut f, 0.52, Some(Vel));
        let mut partial = patch(Ref, 1.5, 54.);
        partial.gates.pop();
        f.sweeps.push(partial);
        f.sweeps.push(patch(Cc, 1.5, 0.52));
        assert_eq!(analyze(&f).tds_3d[0].tilts_detected, 1);
    }

    #[test]
    #[ignore = "release-mode timing diagnostic"]
    fn full_volume_timing() {
        let mut f = frame();
        let angles = [
            0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8.0, 10.0, 12.5, 15.6, 19.5,
        ];
        for el in angles {
            for (product, background, core) in [
                (Ref, 18., 54.),
                (Zdr, 0.3, 3.2),
                (Cc, 0.98, 0.52),
                (Vel, 0., 21.),
            ] {
                let (scale, offset) = product.quantization();
                let mut s = CompactSweep {
                    product,
                    elevation_deg: el,
                    nyquist_mps: 30.,
                    num_radials: 720,
                    num_gates: 1840,
                    first_gate_m: 0.,
                    gate_spacing_m: 250.,
                    scale,
                    offset,
                    azimuths_deg: (0..720).map(|r| r as f32 * 0.5).collect(),
                    gates: Vec::new(),
                };
                s.gates = vec![s.encode_value(background); 720 * 1840];
                for r in 0..720 {
                    let base = r * 1840;
                    if product == Ref && r % 90 < 24 {
                        let code = s.encode_value(42.);
                        s.gates[base + 120..base + 400].fill(code);
                    }
                    if r % 90 < 8 && el < 8.0 {
                        let code = s.encode_value(if product == Vel && r % 90 < 4 {
                            -core
                        } else {
                            core
                        });
                        s.gates[base + 194..base + 206].fill(code);
                    }
                }
                f.sweeps.push(s);
            }
        }
        let first = analyze(&f);
        assert_eq!(first.zdr_columns.len(), 8);
        assert_eq!(first.tds_3d.len(), 8);
        let mut ms: Vec<_> = (0..101)
            .map(|_| analyze(std::hint::black_box(&f)).elapsed_ms)
            .collect();
        ms.sort_by(f32::total_cmp);
        eprintln!(
            "14 tilts, {} workers, first {:.3} ms, median {:.3} ms, p95 {:.3} ms",
            rayon::current_num_threads(),
            first.elapsed_ms,
            ms[50],
            ms[95]
        );
    }
}
