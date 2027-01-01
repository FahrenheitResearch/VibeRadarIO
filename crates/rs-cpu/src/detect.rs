use std::borrow::Cow;

use rayon::prelude::*;
use rs_core::{
    CompactFrame, CompactSweep, DetectionKind, DetectionMarker, GateSample, Product,
    destination_lat_lon, haversine_bearing_km,
};

use crate::dealias::dealias_sweep_cpu;

const MIN_DETECT_RANGE_M: f32 = 10_000.0;
const MAX_DETECT_RANGE_M: f32 = 250_000.0;

#[inline]
fn decode_valid(sweep: &CompactSweep, r: usize, g: usize) -> Option<f32> {
    let ng = sweep.num_gates as usize;
    let c = sweep.gates[r * ng + g];
    if c >= 2 {
        Some((c as f32) * sweep.scale + sweep.offset)
    } else {
        None
    }
}

#[inline]
fn sample_max_ref(ref_sweep: &CompactSweep, az_deg: f32, range_m: f32) -> Option<f32> {
    let dr = ref_sweep.gate_spacing_m;
    let mut best: Option<f32> = None;
    for offset in [0.0f32, -dr, dr] {
        if let GateSample::Value(v) = ref_sweep.sample_at(az_deg, range_m + offset) {
            best = Some(best.map_or(v, |cur| cur.max(v)));
        }
    }
    best
}

#[inline]
fn sample_min_cc_with_support(cc_sweep: &CompactSweep, az_deg: f32, range_m: f32) -> Option<(f32, bool)> {
    let dr = cc_sweep.gate_spacing_m;
    let mut min_cc: Option<f32> = None;
    let mut low_count = 0u32;
    for (da, d_range) in [
        (0.0f32, 0.0f32),
        (0.0, -dr),
        (0.0, dr),
        (-0.6, 0.0),
        (0.6, 0.0),
    ] {
        if let GateSample::Value(cc) = cc_sweep.sample_at(az_deg + da, range_m + d_range)
            && cc >= 0.25
        {
            if d_range.abs() <= dr && da == 0.0 {
                min_cc = Some(min_cc.map_or(cc, |cur| cur.min(cc)));
            }
            if cc <= 0.88 {
                low_count += 1;
            }
        }
    }
    min_cc.map(|cc| (cc, low_count >= 2))
}

fn nms_markers(
    mut candidates: Vec<DetectionMarker>,
    radius_km: f64,
    max_kept: usize,
) -> Vec<DetectionMarker> {
    candidates.sort_by(|a, b| {
        b.strength
            .total_cmp(&a.strength)
            .then_with(|| b.ref_dbz.total_cmp(&a.ref_dbz))
            .then_with(|| a.lat.total_cmp(&b.lat))
            .then_with(|| a.lon.total_cmp(&b.lon))
    });

    let mut kept: Vec<DetectionMarker> = Vec::new();
    for (idx, cand) in candidates.iter().enumerate() {
        let too_close = kept.iter().any(|existing| {
            haversine_bearing_km(existing.lat, existing.lon, cand.lat, cand.lon).0 < radius_km
        });
        if too_close {
            continue;
        }
        let has_support = candidates.iter().enumerate().any(|(j, other)| {
            j != idx && haversine_bearing_km(cand.lat, cand.lon, other.lat, other.lon).0 < 5.0
        });
        if !has_support {
            continue;
        }
        kept.push(*cand);
        if kept.len() >= max_kept {
            break;
        }
    }
    kept
}

/// Parallel severe weather signature detector scanning REF, VEL, and CC sweeps at `target_tilt_deg`.
///
/// Detects:
/// - **TDS** (`DetectionKind::Tds`): REF >= 38 dBZ, 0.25 <= CC <= 0.80, azimuthal shear >= 5.0e-3 s^-1
/// - **Mesocyclone** (`DetectionKind::Mesocyclone`): cyclonic shear >= 6.0e-3 s^-1, gate-to-gate rot vel >= 22 m/s, REF >= 30 dBZ
/// - **HailCore** (`DetectionKind::HailCore`): REF >= 60 dBZ
///
/// Applies 8 km non-maximum suppression per signature type, sorted by severity, capped at 24 markers.
pub fn detect_signatures_cpu(frame: &CompactFrame, target_tilt_deg: f32) -> Vec<DetectionMarker> {
    let ref_sweep = frame.sweep_for(Product::Reflectivity, target_tilt_deg);
    let raw_vel_sweep = frame.sweep_for(Product::Velocity, target_tilt_deg);
    let cc_sweep = frame.sweep_for(Product::CorrelationCoefficient, target_tilt_deg);

    // Ensure velocity is unfolded before computing shear / rotational velocity.
    let vel_sweep_owned: Option<Cow<'_, CompactSweep>> = raw_vel_sweep.map(|vs| {
        if vs.nyquist_mps.is_finite() && vs.nyquist_mps > 1.0 {
            Cow::Owned(dealias_sweep_cpu(vs))
        } else {
            Cow::Borrowed(vs)
        }
    });
    let vel_sweep = vel_sweep_owned.as_deref();

    // 1. Scan VEL (with co-located REF & CC) in parallel for Mesocyclone & TDS candidates.
    let (tds_raw, meso_raw): (Vec<DetectionMarker>, Vec<DetectionMarker>) = if let Some(vs) = vel_sweep {
        let nr = vs.num_radials as usize;
        let ng = vs.num_gates as usize;
        if nr >= 5
            && ng >= 3
            && vs.azimuths_deg.len() >= nr
            && vs.gates.len() >= nr.saturating_mul(ng)
        {
            let cos_elev = (vs.elevation_deg as f64).to_radians().cos().max(1e-4);
            let min_g = ((MIN_DETECT_RANGE_M - vs.first_gate_m) / vs.gate_spacing_m.max(1.0))
                .ceil()
                .max(1.0) as usize;
            let max_g = (((MAX_DETECT_RANGE_M - vs.first_gate_m) / vs.gate_spacing_m.max(1.0))
                .floor()
                .max(0.0) as usize)
                .min(ng.saturating_sub(1));

            (0..nr)
                .into_par_iter()
                .fold(
                    || (Vec::<DetectionMarker>::new(), Vec::<DetectionMarker>::new()),
                    |(mut local_tds, mut local_meso), r| {
                        let az_deg = vs.azimuths_deg[r];
                        for g in min_g..max_g {
                            let Some(_v_center) = decode_valid(vs, r, g) else {
                                continue;
                            };
                            let range_m = vs.first_gate_m + (g as f32 + 0.5) * vs.gate_spacing_m;
                            if !(MIN_DETECT_RANGE_M..=MAX_DETECT_RANGE_M).contains(&range_m) {
                                continue;
                            }

                            let mut best_shear = 0.0f32;
                            let mut best_rot_vel = 0.0f32;
                            let mut valid_pairs = 0u32;

                            for step in [1usize, 2usize, 3usize] {
                                let r_prev = (r + nr - step) % nr;
                                let r_next = (r + step) % nr;
                                let az_span_deg =
                                    (vs.azimuths_deg[r_next] - vs.azimuths_deg[r_prev])
                                        .rem_euclid(360.0);
                                if az_span_deg <= 1e-4 || az_span_deg > 6.0 {
                                    continue;
                                }
                                let (Some(v_prev), Some(v_next)) =
                                    (decode_valid(vs, r_prev, g), decode_valid(vs, r_next, g))
                                else {
                                    continue;
                                };
                                valid_pairs += 1;
                                let dv = v_next - v_prev;
                                if dv > best_rot_vel {
                                    best_rot_vel = dv;
                                }
                                if step <= 2 {
                                    let sh =
                                        dv / (az_span_deg.to_radians() * range_m) * 1000.0;
                                    if sh > best_shear {
                                        best_shear = sh;
                                    }
                                }
                            }

                            if valid_pairs == 0 || best_shear < 5.0 {
                                continue;
                            }

                            let ref_dbz = match ref_sweep {
                                Some(rs) => match sample_max_ref(rs, az_deg, range_m) {
                                    Some(v) => v,
                                    None => continue,
                                },
                                None => continue,
                            };

                            if ref_dbz < 30.0 {
                                continue;
                            }

                            let cc_info = cc_sweep
                                .and_then(|cs| sample_min_cc_with_support(cs, az_deg, range_m));
                            let cc_val = cc_info.map_or(1.0, |(c, _)| c);

                            let ground_km = (range_m as f64 * cos_elev) * 0.001;
                            let (lat, lon) = destination_lat_lon(
                                frame.site_lat,
                                frame.site_lon,
                                ground_km,
                                az_deg as f64,
                            );

                            // Check TDS: REF >= 38 dBZ, 0.25 <= CC <= 0.80, shear >= 5.0e-3 s^-1
                            if ref_dbz >= 38.0
                                && let Some((cc, supported)) = cc_info
                                && (0.25..=0.80).contains(&cc)
                                && (supported || best_shear >= 8.0)
                            {
                                let strength = (1.0 - cc) * 40.0 + best_shear;
                                local_tds.push(DetectionMarker {
                                    kind: DetectionKind::Tds,
                                    lat,
                                    lon,
                                    strength,
                                    ref_dbz,
                                    cc,
                                    shear_1e3: best_shear,
                                });
                            }

                            // Check Mesocyclone: shear >= 10.0e-3 s^-1, rot_vel >= 22 m/s, REF >= 35 dBZ
                            if best_shear >= 10.0 && best_rot_vel >= 22.0 && ref_dbz >= 35.0 {
                                let strength = best_shear + 0.25 * best_rot_vel;
                                local_meso.push(DetectionMarker {
                                    kind: DetectionKind::Mesocyclone,
                                    lat,
                                    lon,
                                    strength,
                                    ref_dbz,
                                    cc: cc_val,
                                    shear_1e3: best_shear,
                                });
                            }
                        }
                        (local_tds, local_meso)
                    },
                )
                .reduce(
                    || (Vec::new(), Vec::new()),
                    |(mut t1, mut m1), (t2, m2)| {
                        t1.extend(t2);
                        m1.extend(m2);
                        (t1, m1)
                    },
                )
        } else {
            (Vec::new(), Vec::new())
        }
    } else {
        (Vec::new(), Vec::new())
    };

    // 2. Scan REF in parallel for HailCore candidates (>= 60 dBZ).
    let hail_raw: Vec<DetectionMarker> = if let Some(rs) = ref_sweep {
        let nr = rs.num_radials as usize;
        let ng = rs.num_gates as usize;
        if nr >= 3
            && ng >= 3
            && rs.azimuths_deg.len() >= nr
            && rs.gates.len() >= nr.saturating_mul(ng)
        {
            let cos_elev = (rs.elevation_deg as f64).to_radians().cos().max(1e-4);
            let min_g = ((MIN_DETECT_RANGE_M - rs.first_gate_m) / rs.gate_spacing_m.max(1.0))
                .ceil()
                .max(1.0) as usize;
            let max_g = (((MAX_DETECT_RANGE_M - rs.first_gate_m) / rs.gate_spacing_m.max(1.0))
                .floor()
                .max(0.0) as usize)
                .min(ng.saturating_sub(1));

            (0..nr)
                .into_par_iter()
                .fold(Vec::<DetectionMarker>::new, |mut local_hail, r| {
                    let az_deg = rs.azimuths_deg[r];
                    let r_prev = if r == 0 { nr - 1 } else { r - 1 };
                    let r_next = if r + 1 >= nr { 0 } else { r + 1 };
                    for g in min_g..max_g {
                        let Some(dbz) = decode_valid(rs, r, g) else {
                            continue;
                        };
                        if dbz < 60.0 {
                            continue;
                        }
                        // Require neighbor support >= 55 dBZ to reject isolated clutter spikes.
                        let supported = decode_valid(rs, r, g - 1).is_some_and(|v| v >= 55.0)
                            || decode_valid(rs, r, g + 1).is_some_and(|v| v >= 55.0)
                            || decode_valid(rs, r_prev, g).is_some_and(|v| v >= 55.0)
                            || decode_valid(rs, r_next, g).is_some_and(|v| v >= 55.0);
                        if !supported {
                            continue;
                        }

                        let range_m = rs.first_gate_m + (g as f32 + 0.5) * rs.gate_spacing_m;
                        let ground_km = (range_m as f64 * cos_elev) * 0.001;
                        let (lat, lon) = destination_lat_lon(
                            frame.site_lat,
                            frame.site_lon,
                            ground_km,
                            az_deg as f64,
                        );
                        let cc_val = cc_sweep
                            .and_then(|cs| match cs.sample_at(az_deg, range_m) {
                                GateSample::Value(v) => Some(v),
                                _ => None,
                            })
                            .unwrap_or(1.0);

                        local_hail.push(DetectionMarker {
                            kind: DetectionKind::HailCore,
                            lat,
                            lon,
                            strength: dbz,
                            ref_dbz: dbz,
                            cc: cc_val,
                            shear_1e3: 0.0,
                        });
                    }
                    local_hail
                })
                .reduce(Vec::new, |mut a, b| {
                    a.extend(b);
                    a
                })
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    // 3. Per-kind spatial suppression with tight caps (TDS > Meso > HailCore).
    let mut out = Vec::with_capacity(11);
    out.extend(nms_markers(tds_raw, 16.0, 3));
    out.extend(nms_markers(meso_raw, 22.0, 4));
    out.extend(nms_markers(hail_raw, 22.0, 4));
    out
}
