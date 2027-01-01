use std::ops::Range;

use rayon::prelude::*;
use rs_core::{
    CompactFrame, CompactSweep, DetectionKind, DetectionMarker, Product, destination_lat_lon,
    frame::nms_markers,
};

use crate::render::velocity_for_sampling;

const MIN_DETECT_RANGE_M: f32 = 10_000.0;
const MAX_DETECT_RANGE_M: f32 = 250_000.0;

fn valid_grid(sweep: &CompactSweep, min_radials: usize, min_gates: usize) -> bool {
    let nr = sweep.num_radials as usize;
    let ng = sweep.num_gates as usize;
    nr >= min_radials
        && ng >= min_gates
        && sweep.azimuths_deg.len() >= nr
        && sweep.gates.len() >= nr.saturating_mul(ng)
}

#[inline]
fn row(sweep: &CompactSweep, r: usize) -> &[u8] {
    let ng = sweep.num_gates as usize;
    &sweep.gates[r * ng..(r + 1) * ng]
}

#[inline]
fn decode(sweep: &CompactSweep, code: u8) -> f32 {
    f32::from(code) * sweep.scale + sweep.offset
}

/// Resolve a supporting product's azimuth once, even when its gate grid
/// differs from the velocity sweep. Keep `sample_at`'s division at gate edges.
struct Radial<'a> {
    sweep: &'a CompactSweep,
    gates: &'a [u8],
}

impl<'a> Radial<'a> {
    fn nearest(sweep: &'a CompactSweep, az: f32) -> Option<Self> {
        let r = sweep.nearest_radial(az)?;
        (r < sweep.num_radials as usize).then(|| Self {
            sweep,
            gates: row(sweep, r),
        })
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "truncate a nonnegative range to its containing gate"
    )]
    fn sample(&self, range: f32) -> Option<f32> {
        let offset = range - self.sweep.first_gate_m;
        if offset < 0.0 {
            return None;
        }
        let g = (offset / self.sweep.gate_spacing_m) as usize;
        let &code = self.gates.get(g)?;
        (code >= 2).then(|| decode(self.sweep, code))
    }

    #[inline]
    fn neighborhood(&self, range: f32) -> impl Iterator<Item = f32> {
        let spacing = self.sweep.gate_spacing_m;
        [range, range - spacing, range + spacing]
            .into_iter()
            .filter_map(move |r| self.sample(r))
    }

    fn correlation(&self, range: f32, az: f32, shear: f32) -> Option<(f32, bool)> {
        let mut low = 0;
        let cc = self
            .neighborhood(range)
            .filter(|&v| v >= 0.25)
            .inspect(|&v| {
                if v <= 0.88 {
                    low += 1;
                }
            })
            .reduce(f32::min)?;
        // A potential TDS already has one low-CC gate. Only weak shear
        // requires a second, and cross-radial values never set the minimum.
        let tds = cc <= 0.80
            && (shear >= 8.0
                || low >= 2
                || [az - 0.6, az + 0.6].into_iter().any(|angle| {
                    Self::nearest(self.sweep, angle)
                        .and_then(|r| r.sample(range))
                        .is_some_and(|v| (0.25..=0.88).contains(&v))
                }));
        Some((cc, tds))
    }
}

struct Scan<'a> {
    sweep: &'a CompactSweep,
    gates: Range<usize>,
    cos_elev: f64,
}

impl<'a> Scan<'a> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded nonnegative gate bounds, limited by sweep length"
    )]
    fn new(sweep: &'a CompactSweep) -> Self {
        let spacing = sweep.gate_spacing_m.max(1.0);
        let first = ((MIN_DETECT_RANGE_M - sweep.first_gate_m) / spacing)
            .ceil()
            .max(1.0) as usize;
        let end = ((MAX_DETECT_RANGE_M - sweep.first_gate_m) / spacing)
            .floor()
            .max(0.0) as usize;
        Self {
            sweep,
            gates: first..end.min(sweep.num_gates as usize - 1),
            cos_elev: f64::from(sweep.elevation_deg).to_radians().cos().max(1e-4),
        }
    }

    fn radials(&self) -> impl IndexedParallelIterator<Item = usize> {
        let nr = self.sweep.num_radials as usize;
        // Keep enough blocks to steal work in sparse storms, while sharing
        // candidate buffers across adjacent radials in each fold.
        (0..nr)
            .into_par_iter()
            .with_min_len((nr / (4 * rayon::current_num_threads())).max(1))
    }

    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "gate centers use the sweep's f32 grid"
    )]
    fn range(&self, g: usize) -> f32 {
        self.sweep.first_gate_m + (g as f32 + 0.5) * self.sweep.gate_spacing_m
    }

    fn location(&self, frame: &CompactFrame, range: f32, az: f32) -> (f64, f64) {
        let ground_km = (f64::from(range) * self.cos_elev) * 0.001;
        destination_lat_lon(frame.site_lat, frame.site_lon, ground_km, f64::from(az))
    }
}

struct VelocityPair<'a> {
    prev: &'a [u8],
    next: &'a [u8],
    span_rad: f32,
}

impl<'a> VelocityPair<'a> {
    fn new(sweep: &'a CompactSweep, r: usize, step: usize) -> Option<Self> {
        let nr = sweep.num_radials as usize;
        let prev = (r + nr - step) % nr;
        let next = (r + step) % nr;
        let span = (sweep.azimuths_deg[next] - sweep.azimuths_deg[prev]).rem_euclid(360.0);
        if span <= 1e-4 || span > 6.0 {
            return None;
        }
        Some(Self {
            prev: row(sweep, prev),
            next: row(sweep, next),
            span_rad: span.to_radians(),
        })
    }

    #[inline]
    fn difference(&self, sweep: &CompactSweep, g: usize) -> f32 {
        let (a, b) = (self.prev[g], self.next[g]);
        if a < 2 || b < 2 {
            return 0.0;
        }
        decode(sweep, b) - decode(sweep, a)
    }
}

type Markers = Vec<DetectionMarker>;

fn merge(mut left: Markers, right: Markers) -> Markers {
    if left.is_empty() {
        return right;
    }
    left.extend(right);
    left
}

fn scan_velocity(
    frame: &CompactFrame,
    velocity: &CompactSweep,
    reflectivity: &CompactSweep,
    cc: Option<&CompactSweep>,
) -> (Markers, Markers) {
    let scan = Scan::new(velocity);
    scan.radials()
        .fold(
            || (Markers::new(), Markers::new()),
            |(mut debris, mut meso), r| {
                let az = velocity.azimuths_deg[r];
                let Some(reference) = Radial::nearest(reflectivity, az) else {
                    return (debris, meso);
                };
                let center = row(velocity, r);
                let [near, mid, far] = [1, 2, 3].map(|step| VelocityPair::new(velocity, r, step));
                let mut correlation = None;

                for g in scan.gates.clone() {
                    if center[g] < 2 {
                        continue;
                    }
                    let range = scan.range(g);
                    if !(MIN_DETECT_RANGE_M..=MAX_DETECT_RANGE_M).contains(&range) {
                        continue;
                    }
                    let mut shear = 0.0_f32;
                    let mut rotation = 0.0_f32;
                    for pair in [&near, &mid].into_iter().flatten() {
                        let dv = pair.difference(velocity, g);
                        if dv > 0.0 {
                            rotation = rotation.max(dv);
                            shear = shear.max(dv / (pair.span_rad * range) * 1000.0);
                        }
                    }
                    if shear < 5.0 {
                        continue;
                    }
                    let Some(ref_dbz) = reference.neighborhood(range).reduce(f32::max) else {
                        continue;
                    };
                    if !(38.0..).contains(&ref_dbz) {
                        continue;
                    }

                    // The widest pair affects rotation only. Preserve the upper
                    // bound to reject extreme jumps from residual velocity folds.
                    let is_meso = shear >= 14.0 && ref_dbz >= 42.0 && {
                        if let Some(pair) = &far {
                            rotation = rotation.max(pair.difference(velocity, g));
                        }
                        (26.0..=75.0).contains(&rotation)
                    };
                    let (cc_value, is_tds) = correlation
                        .get_or_insert_with(|| cc.and_then(|s| Radial::nearest(s, az)))
                        .as_ref()
                        .and_then(|c| c.correlation(range, az, shear))
                        .unwrap_or((1.0, false));
                    if !is_tds && !is_meso {
                        continue;
                    }

                    let (lat, lon) = scan.location(frame, range, az);
                    if is_tds {
                        debris.push(DetectionMarker {
                            kind: DetectionKind::Tds,
                            lat,
                            lon,
                            strength: (1.0 - cc_value) * 40.0 + shear,
                            ref_dbz,
                            cc: cc_value,
                            shear_1e3: shear,
                        });
                    }
                    if is_meso {
                        meso.push(DetectionMarker {
                            kind: DetectionKind::Mesocyclone,
                            lat,
                            lon,
                            strength: shear + 0.25 * rotation,
                            ref_dbz,
                            cc: cc_value,
                            shear_1e3: shear,
                        });
                    }
                }
                (debris, meso)
            },
        )
        .reduce_with(|(a, b), (c, d)| (merge(a, c), merge(b, d)))
        .unwrap_or_default()
}

fn scan_hail(
    frame: &CompactFrame,
    reflectivity: &CompactSweep,
    cc: Option<&CompactSweep>,
) -> Markers {
    if reflectivity.num_radials < 3 || reflectivity.num_gates < 3 {
        return Vec::new();
    }
    let scan = Scan::new(reflectivity);
    let nr = reflectivity.num_radials as usize;
    let supported = |code| code >= 2 && decode(reflectivity, code) >= 55.0;
    scan.radials()
        .fold(Markers::new, |mut hail, r| {
            let az = reflectivity.azimuths_deg[r];
            let center = row(reflectivity, r);
            let prev = row(reflectivity, (r + nr - 1) % nr);
            let next = row(reflectivity, (r + 1) % nr);
            let mut correlation = None;
            for g in scan.gates.clone() {
                let code = center[g];
                if code < 2 {
                    continue;
                }
                let dbz = decode(reflectivity, code);
                if dbz < 62.0 {
                    continue;
                }
                if ![center[g - 1], center[g + 1], prev[g], next[g]]
                    .into_iter()
                    .any(supported)
                {
                    continue;
                }
                let range = scan.range(g);
                let (lat, lon) = scan.location(frame, range, az);
                let cc_value = correlation
                    .get_or_insert_with(|| cc.and_then(|s| Radial::nearest(s, az)))
                    .as_ref()
                    .and_then(|c| c.sample(range))
                    .unwrap_or(1.0);
                hail.push(DetectionMarker {
                    kind: DetectionKind::HailCore,
                    lat,
                    lon,
                    strength: dbz,
                    ref_dbz: dbz,
                    cc: cc_value,
                    shear_1e3: 0.0,
                });
            }
            hail
        })
        .reduce_with(merge)
        .unwrap_or_default()
}

/// Detect supported severe weather signatures at `target_tilt_deg`.
///
/// - TDS requires REF >= 38 dBZ, CC in 0.25..=0.80 and cyclonic shear >= 5e-3 s^-1.
/// - Mesocyclones require shear >= 14e-3 s^-1, a 26..=75 m/s velocity difference
///   and REF >= 42 dBZ. Five nearby gates must qualify.
/// - Hail cores require REF >= 62 dBZ and a neighbor at or above 55 dBZ.
#[must_use]
pub fn detect_signatures_cpu(frame: &CompactFrame, target_tilt_deg: f32) -> Vec<DetectionMarker> {
    // All three signatures require reflectivity. Avoid unfolding an unusable volume.
    let Some(reference) = frame
        .sweep_for(Product::Reflectivity, target_tilt_deg)
        .filter(|s| valid_grid(s, 1, 1))
    else {
        return Vec::new();
    };
    let cc = frame
        .sweep_for(Product::CorrelationCoefficient, target_tilt_deg)
        .filter(|s| valid_grid(s, 1, 1));
    let hail = || nms_markers(scan_hail(frame, reference, cc), 2, &[]);
    let Some(velocity) = frame
        .sweep_for(Product::Velocity, target_tilt_deg)
        .filter(|s| valid_grid(s, 5, 3))
    else {
        return hail();
    };

    let (rotation, hail) = rayon::join(
        || {
            let (debris, meso) =
                scan_velocity(frame, &velocity_for_sampling(velocity), reference, cc);
            merge(nms_markers(debris, 2, &[]), nms_markers(meso, 5, &[]))
        },
        hail,
    );
    merge(rotation, hail)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only the middle radial has a valid pair. Each qualifying range gate
    // therefore contributes exactly one candidate to the support count.
    fn meso_count(first_gate_m: f32, jump: u8, dbz: u8, support: usize) -> usize {
        let mut velocity = CompactSweep {
            product: Product::Velocity,
            elevation_deg: 0.5,
            nyquist_mps: 0.0,
            num_radials: 5,
            num_gates: 7,
            first_gate_m,
            gate_spacing_m: 250.0,
            scale: 1.0,
            offset: -100.0,
            azimuths_deg: vec![0.0, 0.5, 1.0, 1.5, 2.0],
            gates: vec![0; 35],
        };
        velocity.gates[7..14].fill(100);
        velocity.gates[15..15 + support].fill(110);
        velocity.gates[21..28].fill(100 + jump);
        let reference = CompactSweep {
            product: Product::Reflectivity,
            offset: 0.0,
            gates: vec![dbz; 35],
            ..velocity.clone()
        };
        let frame = CompactFrame {
            id: 0,
            site_id: String::new(),
            site_lat: 35.0,
            site_lon: -97.0,
            site_elev_m: 0.0,
            timestamp_utc: chrono::DateTime::UNIX_EPOCH,
            source_label: String::new(),
            vcp: None,
            sweeps: vec![reference, velocity],
        };
        detect_signatures_cpu(&frame, 0.5)
            .iter()
            .filter(|m| m.kind == DetectionKind::Mesocyclone)
            .count()
    }

    #[test]
    fn meso_requires_range_shear_rotation_reflectivity_and_support() {
        assert_eq!(meso_count(10_000.0, 26, 42, 5), 1);
        assert_eq!(meso_count(10_000.0, 75, 42, 5), 1);
        assert_eq!(meso_count(0.0, 40, 50, 5), 0);
        assert_eq!(meso_count(110_000.0, 26, 42, 5), 0);
        assert_eq!(meso_count(10_000.0, 25, 42, 5), 0);
        assert_eq!(meso_count(10_000.0, 76, 42, 5), 0);
        assert_eq!(meso_count(10_000.0, 26, 41, 5), 0);
        assert_eq!(meso_count(10_000.0, 26, 42, 4), 0);
    }
}
