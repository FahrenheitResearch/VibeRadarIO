//! Multi-elevation reflectivity products and multi-frame cyclonic shear peaks.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
#[cfg(test)]
use rs_core::colortable::sample_stops;
use rs_core::colortable::sample_stops_with_palette;
use rs_core::{
    CompactFrame, CompactSweep, MercatorCamera, Product, RenderParams, RotationTrackPoint,
    destination_lat_lon, merc_norm_to_lat_lon,
};

use crate::volume3d::{EARTH_M, Ground, Tilt, parallel, usable};

/// Witt et al. (1998) hail kinetic energy flux weighted by temperature.
/// CompactFrame has no sounding. Assume 0 C at 3 km and -20 C at 6 km MSL.
fn hail_flux(height_m: f32, dbz: f32) -> f32 {
    let temperature = ((height_m - 3000.0) / 3000.0).clamp(0.0, 1.0);
    let hail = ((dbz - 40.0) / 10.0).clamp(0.0, 1.0);
    if hail * temperature == 0.0 {
        return 0.0;
    }
    5e-6 * 10.0f32.powf(0.084 * dbz) * hail * temperature
}

/// Reduce an ascending column of (height MSL in metres, dBZ) without per-pixel allocations.
fn derive(product: Product, samples: impl Iterator<Item = (f32, f32)>) -> f32 {
    let mut result = f32::NAN;
    let mut previous = None;
    for (h, dbz) in samples {
        if !dbz.is_finite() {
            // Never integrate through missing coverage or interpolate a top across a gap.
            previous = None;
            continue;
        }
        match product {
            Product::CompositeReflectivity => result = result.max(dbz),
            Product::EchoTops => {
                if dbz >= 18.0 {
                    result = h;
                } else if let Some((z, v)) = previous
                    && v >= 18.0
                {
                    result = z + (h - z) * (v - 18.0) / (v - dbz);
                }
                previous = Some((h, dbz));
            }
            Product::Vil | Product::Mesh => {
                let value = if product == Product::Vil {
                    10.0f32.powf(0.1 * dbz)
                } else {
                    hail_flux(h, dbz)
                };
                if let Some((z, v)) = previous {
                    let mean = 0.5 * (v + value);
                    let layer = if product == Product::Vil {
                        // Greene & Clark (1972), mean linear Z truncated at 56 dBZ.
                        3.44e-6 * mean.min(398_107.16).powf(4.0 / 7.0)
                    } else {
                        0.1 * mean
                    };
                    result = result.max(0.0) + layer * (h - z);
                }
                previous = Some((h, value));
            }
            _ => return f32::NAN,
        }
    }
    match product {
        Product::EchoTops => result / 304.8,
        // MESH = 2.54 sqrt(SHI) mm, converted to inches.
        Product::Mesh => 0.1 * result.sqrt(),
        _ => result,
    }
}

/// Render CREF, 18 dBZ tops (kft MSL), VIL (kg/m²), or MESH (inches).
/// MESH uses fixed 3/6 km MSL thermal levels in the absence of a sounding.
/// Returns elapsed microseconds.
pub fn render_derived_mercator_cpu(
    frame: &CompactFrame,
    camera: &MercatorCamera,
    params: &RenderParams,
    out_rgba: &mut Vec<u8>,
) -> f64 {
    let start = Instant::now();
    let (w, h) = (params.width as usize, params.height as usize);
    out_rgba.resize(w * h * 4, 0);
    let tilts = Tilt::sorted(frame, Product::Reflectivity, false);
    if out_rgba.is_empty() || tilts.is_empty() || !params.product.is_multi_tilt_derived() {
        out_rgba.fill(0);
        return start.elapsed().as_secs_f64() * 1e6;
    }

    // Same pixel centres and local tangent-plane projection as render_sweep_cpu.
    let bounds = camera.viewport_bounds(w as f64, h as f64);
    let longitudes: Vec<_> = (0..w)
        .map(|x| {
            let mx = bounds.mx_min + (x as f64 + 0.5) / bounds.world_px;
            let lon = merc_norm_to_lat_lon(mx, 0.5).1;
            ((lon - frame.site_lon + 180.0).rem_euclid(360.0) - 180.0).to_radians()
        })
        .collect();
    let site = frame.site_lat.to_radians();
    let opacity = params.opacity.clamp(0.0, 1.0);
    let max_range = frame
        .sweeps
        .iter()
        .filter(|s| s.product == Product::Reflectivity)
        .map(|s| s.max_range_m())
        .fold(0.0, f32::max) as f64;
    parallel(|| {
        out_rgba
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let my = bounds.my_min + (y as f64 + 0.5) / bounds.world_px;
                let lat = merc_norm_to_lat_lon(0.5, my).0.to_radians();
                let dy = EARTH_M * (lat - site);
                let scale = EARTH_M * (0.5 * (lat + site)).cos();
                row.fill(0);
                for (px, &dlon) in row.chunks_exact_mut(4).zip(&longitudes) {
                    let dx = dlon * scale;
                    let r2 = dx * dx + dy * dy;
                    if r2 > max_range * max_range {
                        continue;
                    }
                    let ground = Ground::new(r2.sqrt());
                    let az = dx.atan2(dy).to_degrees().rem_euclid(360.0) as f32;
                    let value = derive(
                        params.product,
                        tilts.iter().map(|tilt| {
                            let (h, dbz) = tilt.sample(ground, az, params.smooth_bilinear);
                            (h + frame.site_elev_m, dbz)
                        }),
                    );
                    if value.is_finite() {
                        let mut color = sample_stops_with_palette(
                            params.product,
                            value,
                            frame.is_arwen_model(),
                        );
                        color[3] = (color[3] as f32 * opacity).round() as u8;
                        px.copy_from_slice(&color);
                    }
                }
            });
    });
    start.elapsed().as_secs_f64() * 1e6
}

const MIN_SHEAR: f32 = 6.5;
const MAX_FRAMES: usize = 240;

struct Peak {
    east: f32,
    north: f32,
    shear: f32,
    dbz: f32,
}

fn scan_frame(frame: &CompactFrame, index: usize, target: f32) -> Vec<RotationTrackPoint> {
    let (Some(raw_vel), Some(refl)) = (
        frame.sweep_for(Product::Velocity, target),
        frame.sweep_for(Product::Reflectivity, target),
    ) else {
        return Vec::new();
    };
    if !usable(raw_vel) || !usable(refl) || raw_vel.num_radials < 3 {
        return Vec::new();
    }
    let dealiased_vel = if raw_vel.nyquist_mps.is_finite() && raw_vel.nyquist_mps > 1.0 {
        Some(crate::dealias_sweep_cpu(raw_vel))
    } else {
        None
    };
    let vel = dealiased_vel.as_ref().unwrap_or(raw_vel);

    let nr = vel.num_radials as usize;
    let ng = vel.num_gates as usize;
    let same_az = vel.azimuths_deg == refl.azimuths_deg;
    let same_gates = vel.elevation_deg == refl.elevation_deg
        && vel.first_gate_m == refl.first_gate_m
        && vel.gate_spacing_m == refl.gate_spacing_m
        && vel.num_gates == refl.num_gates;
    let el = vel.elevation_deg.to_radians();
    let ref_el = refl.elevation_deg.to_radians();
    let (sin_el, cos_el) = el.sin_cos();
    let cos_ref = ref_el.cos();
    let radius = (EARTH_M * 4.0 / 3.0) as f32;
    let correction = (el - ref_el).sin() / radius;
    let mut candidates = Vec::new();
    for r in 0..nr {
        let prev = (r + nr - 1) % nr;
        let next = (r + 1) % nr;
        let az = vel.azimuths_deg[r];
        let left = (az - vel.azimuths_deg[prev]).rem_euclid(360.0);
        let right = (vel.azimuths_deg[next] - az).rem_euclid(360.0);
        if left > 3.0 || right > 3.0 || left + right < 1e-4 {
            continue;
        }
        let rr = if same_az {
            r
        } else if let Some(rr) = refl.nearest_radial(az) {
            rr
        } else {
            continue;
        };
        let ref_row = radial(refl, rr);
        let (before, center, after) = (radial(vel, prev), radial(vel, r), radial(vel, next));
        let span = (left + right).to_radians();
        let (east, north) = az.to_radians().sin_cos();
        for g in 0..ng {
            if center[g] < 2 || before[g] < 2 || after[g] <= before[g] {
                continue;
            }
            let range = vel.first_gate_m + (g as f32 + 0.5) * vel.gate_spacing_m;
            if !(10_000.0..=230_000.0).contains(&range) {
                continue;
            }
            let delta_mps = (after[g] - before[g]) as f32 * vel.scale;
            let shear = delta_mps * 1000.0 / (span * range);
            if shear < MIN_SHEAR {
                continue;
            }
            // Intersect the REF beam at the same surface distance, even with
            // different first gates, resolutions or elevation angles.
            let rg = if same_gates {
                g
            } else {
                let slant = range * cos_el / (cos_ref + range * correction);
                let gate = (slant - refl.first_gate_m) / refl.gate_spacing_m;
                if gate < 0.0 || gate >= ref_row.len() as f32 {
                    continue;
                }
                gate as usize
            };
            let code = ref_row[rg];
            let dbz = code as f32 * refl.scale + refl.offset;
            if code < 2 || dbz < 30.0 {
                continue;
            }
            let km = 0.001 * radius * (range * cos_el).atan2(radius + range * sin_el);
            candidates.push(Peak {
                east: km * east,
                north: km * north,
                shear,
                dbz,
            });
        }
    }

    // Suppress nearby peaks (14 km radius) and cap to the top 6 strongest per scan.
    candidates.sort_by(|a, b| b.shear.total_cmp(&a.shear).then(b.dbz.total_cmp(&a.dbz)));
    let mut peaks: Vec<Peak> = Vec::new();
    for p in candidates {
        if !peaks
            .iter()
            .any(|q| (p.east - q.east).powi(2) + (p.north - q.north).powi(2) < 196.0)
        {
            peaks.push(p);
            if peaks.len() >= 6 {
                break;
            }
        }
    }
    peaks
        .into_iter()
        .map(|p| {
            let (lat, lon) = destination_lat_lon(
                frame.site_lat,
                frame.site_lon,
                p.east.hypot(p.north) as f64,
                p.east.atan2(p.north).to_degrees() as f64,
            );
            RotationTrackPoint {
                lat,
                lon,
                shear_1e3: p.shear,
                ref_dbz: p.dbz,
                frame_index: index,
            }
        })
        .collect()
}

fn radial(s: &CompactSweep, r: usize) -> &[u8] {
    let n = s.num_gates as usize;
    &s.gates[r * n..(r + 1) * n]
}

/// Scan at most 240 evenly spaced frames, including both ends of the ring.
/// Results retain original ring indices and are ordered by timestamp.
pub fn compute_rotation_tracks(
    frames: &[Arc<CompactFrame>],
    target_tilt_deg: f32,
) -> Vec<RotationTrackPoint> {
    let count = frames.len().min(MAX_FRAMES);
    if count == 0 {
        return Vec::new();
    }
    let mut indices: Vec<_> = (0..count)
        .map(|i| {
            let intervals = (count - 1).max(1);
            (i * (frames.len() - 1) + intervals / 2) / intervals
        })
        .collect();
    indices.sort_by_key(|&i| frames[i].timestamp_utc);
    parallel(|| {
        indices
            .into_par_iter()
            .flat_map_iter(|i| scan_frame(&frames[i], i, target_tilt_deg))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesize_stress_loop;
    use rs_core::StormMotion;

    fn frame(sweeps: Vec<CompactSweep>) -> CompactFrame {
        CompactFrame {
            id: rs_core::frame::next_frame_id(),
            site_id: "TEST".into(),
            site_lat: 0.0,
            site_lon: 0.0,
            site_elev_m: 0.0,
            timestamp_utc: chrono::Utc::now(),
            source_label: String::new(),
            vcp: None,
            sweeps,
        }
    }

    #[test]
    fn physical_column_products() {
        let profile = [(1000.0, 28.0), (3000.0, 48.0), (5000.0, 8.0)];
        assert_eq!(
            derive(Product::CompositeReflectivity, profile.into_iter()),
            48.0
        );
        let et = derive(Product::EchoTops, profile.into_iter());
        assert!((et * 304.8 - 4500.0).abs() < 0.01);
        let vil = derive(Product::Vil, [(0.0, 30.0), (1000.0, 40.0)].into_iter());
        assert!((vil - 0.00344 * 5500.0f32.powf(4.0 / 7.0)).abs() < 1e-5);
        let capped = derive(Product::Vil, [(0.0, 70.0), (1000.0, 70.0)].into_iter());
        assert!((capped - 0.00344 * 10.0f32.powf(3.2)).abs() < 1e-4);
        let mesh = derive(Product::Mesh, [(3000.0, 60.0), (6000.0, 60.0)].into_iter());
        let expected = 0.1 * (150.0 * 5e-6 * 10.0f32.powf(5.04)).sqrt();
        assert!((mesh - expected).abs() < 1e-5);
        assert_eq!(
            derive(Product::Mesh, [(1000.0, 65.0), (2900.0, 65.0)].into_iter()),
            0.0
        );
        assert!(
            derive(
                Product::Vil,
                [(1.0, 40.0), (2.0, f32::NAN), (3.0, 50.0)].into_iter()
            )
            .is_nan()
        );
    }

    #[test]
    fn all_derived_layers_render_unsorted_tilts_and_apply_opacity() {
        let sweep = |e, dbz| {
            CompactSweep::from_f32_grid(
                Product::Reflectivity,
                e,
                0.0,
                0.0,
                1000.0,
                &[359.0, 1.0],
                &vec![dbz; 200],
                None,
            )
        };
        let frame = frame(vec![sweep(9.0, 60.0), sweep(0.5, 25.0), sweep(5.0, 60.0)]);
        let camera = MercatorCamera {
            center_lat: 0.5,
            center_lon: 0.0,
            zoom: 11.0,
        };
        let mut pixels = Vec::new();
        for product in [
            Product::CompositeReflectivity,
            Product::EchoTops,
            Product::Vil,
            Product::Mesh,
        ] {
            let mut params = RenderParams {
                product,
                width: 9,
                height: 9,
                opacity: 1.0,
                smooth_bilinear: false,
                dealias: false,
                storm_motion: StormMotion::default(),
            };
            let us = render_derived_mercator_cpu(&frame, &camera, &params, &mut pixels);
            assert!(us.is_finite() && us >= 0.0);
            assert_eq!(pixels.len(), 9 * 9 * 4);
            let center = pixels[160..164].to_vec();
            assert!(center[3] > 0, "{product:?}");
            if product == Product::CompositeReflectivity {
                let high = &frame.sweeps[0];
                let dbz = high.gates[0] as f32 * high.scale + high.offset;
                assert_eq!(center, sample_stops(product, dbz));
            }
            params.opacity = 0.5;
            params.smooth_bilinear = true;
            render_derived_mercator_cpu(&frame, &camera, &params, &mut pixels);
            assert_eq!(pixels[163], center[3].div_ceil(2));
        }
    }

    #[test]
    fn tracks_match_different_gate_grids_and_keep_original_indices() {
        let vel = CompactSweep::from_f32_grid(
            Product::Velocity,
            0.5,
            0.0,
            29_500.0,
            1000.0,
            &[359.0, 0.0, 1.0],
            &[-12.0, 0.0, 12.0],
            None,
        );
        let refl = CompactSweep::from_f32_grid(
            Product::Reflectivity,
            0.5,
            0.0,
            29_250.0,
            500.0,
            &[0.1],
            &[10.0, 40.0, 10.0],
            None,
        );
        let mut scan = frame(vec![vel, refl]);
        let mut earlier = scan.clone();
        earlier.timestamp_utc -= chrono::Duration::seconds(1);
        let tracks = compute_rotation_tracks(&[Arc::new(scan.clone()), Arc::new(earlier)], 0.5);
        assert_eq!(tracks.len(), 2);
        assert_eq!((tracks[0].frame_index, tracks[1].frame_index), (1, 0));
        assert!((tracks[0].lat - 0.2698).abs() < 1e-3 && tracks[0].lon.abs() < 1e-6);
        assert!((tracks[0].shear_1e3 - 22.92).abs() < 0.5);
        scan.sweeps[1].gates[1] = scan.sweeps[1].encode_value(29.0);
        assert!(scan_frame(&scan, 0, 0.5).is_empty());
        scan.sweeps[1].gates[1] = scan.sweeps[1].encode_value(40.0);
        scan.sweeps[0].gates.fill(128);
        assert!(scan_frame(&scan, 0, 0.5).is_empty());
        assert!(compute_rotation_tracks(&[], 0.5).is_empty());
    }

    #[test]
    fn tracks_apply_inclusive_thresholds_and_suppress_nearby_gates() {
        // At this range the two flanking rays are 1000 m apart.
        let vel = CompactSweep {
            product: Product::Velocity,
            elevation_deg: 0.5,
            nyquist_mps: 0.0,
            num_radials: 3,
            num_gates: 2,
            first_gate_m: 1000.0 / 2.0f32.to_radians() - 250.0,
            gate_spacing_m: 500.0,
            scale: 0.5,
            offset: -64.0,
            azimuths_deg: vec![0.0, 1.0, 2.0],
            gates: vec![122, 122, 128, 128, 135, 135],
        };
        let refl = CompactSweep {
            product: Product::Reflectivity,
            scale: 1.0,
            offset: 0.0,
            gates: vec![30; 6],
            ..vel.clone()
        };
        let mut scan = frame(vec![vel, refl]);
        let peaks = scan_frame(&scan, 0, 0.5);
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].shear_1e3, 6.5);
        assert_eq!(peaks[0].ref_dbz, 30.0);
        scan.sweeps[0].gates[4] = 134;
        assert!(scan_frame(&scan, 0, 0.5).is_empty());
        scan.sweeps[0].gates[4..].fill(150);
        assert_eq!(scan_frame(&scan, 0, 0.5).len(), 1);
        scan.sweeps[0].gates[..2].fill(1);
        assert!(scan_frame(&scan, 0, 0.5).is_empty());
    }

    #[test]
    fn stress_ring_tracks_are_evenly_sampled() {
        let frames = synthesize_stress_loop(None, 481, "KTLX", 35.3331, -97.2778);
        let start = Instant::now();
        let tracks = compute_rotation_tracks(&frames, 0.5);
        eprintln!(
            "481-frame rotation scan: {} points in {:?}",
            tracks.len(),
            start.elapsed()
        );
        assert!(
            tracks
                .iter()
                .all(|p| p.shear_1e3 >= 6.5 && p.ref_dbz >= 30.0)
        );
        let mut indices: Vec<_> = tracks.iter().map(|p| p.frame_index).collect();
        assert!(indices.is_sorted());
        indices.dedup();
        assert!(indices.len() > 180 && indices.len() <= 240);
        assert_eq!(indices.first(), Some(&0));
        assert_eq!(indices.last(), Some(&480));
        assert!(indices.windows(2).all(|pair| pair[1] - pair[0] >= 2));
    }
}
