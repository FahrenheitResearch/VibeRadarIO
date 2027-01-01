//! Multi-threaded Rayon CPU reference polar renderer, dealiaser, signature detector.

pub mod dealias;
pub mod derived;
pub mod detect;
pub mod meso_render;
pub mod render;
#[cfg(test)]
mod synth;
pub mod volume3d;

pub use dealias::dealias_sweep_cpu;
pub use derived::{compute_rotation_tracks, render_derived_mercator_cpu};
pub use detect::detect_signatures_cpu;
pub use meso_render::{
    ContourPolyline, MesoGridLookup, WindBarbSample, extract_meso_contours,
    render_meso_mercator_cpu, sample_wind_barbs,
};
pub use render::render_sweep_cpu;
#[cfg(test)]
use synth::{synthesize_demo_supercell, synthesize_stress_loop};
pub use volume3d::{CpuVolume3dCache, render_cross_section_cpu, render_volume_3d_cpu};

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use rs_core::{
        CompactSweep, DetectionKind, GateSample, MercatorCamera, Product, RenderParams,
        StormMotion, haversine_bearing_km, range_folded_color,
    };

    use super::*;

    fn count_visible_pixels(rgba: &[u8]) -> usize {
        rgba.chunks_exact(4).filter(|px| px[3] > 0).count()
    }

    #[test]
    fn render_products_nearest_and_bilinear_and_features() {
        let frame = synthesize_demo_supercell("KTLX", 35.3331, -97.2778);
        let camera = MercatorCamera {
            center_lat: 35.20,
            center_lon: -97.45,
            zoom: 8.2,
        };
        let mut rgba = Vec::new();

        let products = [
            Product::Reflectivity,
            Product::Velocity,
            Product::StormRelativeVelocity,
            Product::CorrelationCoefficient,
            Product::AzimuthalShear,
        ];

        for product in products {
            let sweep = frame
                .sweep_for(product, 0.5)
                .expect("demo supercell has required source sweep");
            for smooth in [false, true] {
                let params = RenderParams {
                    width: 640,
                    height: 360,
                    product,
                    smooth_bilinear: smooth,
                    dealias: false,
                    opacity: 1.0,
                    storm_motion: StormMotion::default(),
                };
                let us = render_sweep_cpu(&frame, sweep, &camera, &params, &mut rgba);
                assert!(us >= 0.0 && us.is_finite());
                assert_eq!(rgba.len(), 640 * 360 * 4);
                let visible = count_visible_pixels(&rgba);
                assert!(
                    visible > 200,
                    "product={product:?} smooth={smooth} had only {visible} visible pixels"
                );
            }
        }

        // Verify SRV actually differs from base VEL when storm motion is non-zero.
        let vel_sweep = frame.sweep_for(Product::Velocity, 0.5).expect("vel sweep");
        let mut vel_rgba = Vec::new();
        let mut srv_rgba = Vec::new();
        let base_params = RenderParams {
            width: 320,
            height: 240,
            product: Product::Velocity,
            smooth_bilinear: false,
            dealias: false,
            opacity: 1.0,
            storm_motion: StormMotion {
                speed_mps: 20.0,
                heading_deg: 65.0,
            },
        };
        render_sweep_cpu(&frame, vel_sweep, &camera, &base_params, &mut vel_rgba);
        let srv_params = RenderParams {
            product: Product::StormRelativeVelocity,
            ..base_params
        };
        render_sweep_cpu(&frame, vel_sweep, &camera, &srv_params, &mut srv_rgba);
        assert_ne!(
            vel_rgba, srv_rgba,
            "SRV must shift velocity by storm motion"
        );

        // Verify opacity scaling halves alpha cleanly.
        let ref_sweep = frame.sweep_for(Product::Reflectivity, 0.5).expect("ref");
        let mut full_rgba = Vec::new();
        let mut half_rgba = Vec::new();
        let full_params = RenderParams {
            width: 256,
            height: 256,
            product: Product::Reflectivity,
            smooth_bilinear: false,
            dealias: false,
            opacity: 1.0,
            storm_motion: StormMotion::default(),
        };
        let half_params = RenderParams {
            opacity: 0.5,
            ..full_params
        };
        render_sweep_cpu(&frame, ref_sweep, &camera, &full_params, &mut full_rgba);
        render_sweep_cpu(&frame, ref_sweep, &camera, &half_params, &mut half_rgba);
        let max_a_full = full_rgba.chunks_exact(4).map(|p| p[3]).max().unwrap_or(0);
        let max_a_half = half_rgba.chunks_exact(4).map(|p| p[3]).max().unwrap_or(0);
        assert_eq!(max_a_full, 255);
        assert!((126..=129).contains(&max_a_half), "max_a_half={max_a_half}");

        // Verify range-folded purple (`code == 1`) & sector gap rejection (`> 3.0 deg`).
        let mut rf_sweep = CompactSweep {
            product: Product::Velocity,
            elevation_deg: 0.5,
            nyquist_mps: 28.0,
            num_radials: 3,
            num_gates: 200,
            first_gate_m: 1_000.0,
            gate_spacing_m: 500.0,
            scale: Product::Velocity.quantization().0,
            offset: Product::Velocity.quantization().1,
            azimuths_deg: vec![0.0, 2.0, 180.0], // Huge > 3 deg gap everywhere else
            gates: vec![1u8; 3 * 200],
        };
        let rf_cam = MercatorCamera {
            center_lat: frame.site_lat,
            center_lon: frame.site_lon,
            zoom: 7.5,
        };
        let mut rf_out = Vec::new();
        render_sweep_cpu(
            &frame,
            &rf_sweep,
            &rf_cam,
            &RenderParams {
                width: 256,
                height: 256,
                product: Product::Velocity,
                smooth_bilinear: false,
                dealias: false,
                opacity: 1.0,
                storm_motion: StormMotion::default(),
            },
            &mut rf_out,
        );
        let expected_rf = range_folded_color();
        let rf_pixels = rf_out
            .chunks_exact(4)
            .filter(|px| *px == expected_rf)
            .count();
        let total_visible = count_visible_pixels(&rf_out);
        assert!(rf_pixels > 20, "expected range-folded purple pixels");
        assert_eq!(rf_pixels, total_visible);
        // Because of the huge gap, < 10% of pixels should be filled.
        assert!(total_visible < (256 * 256) / 10);

        // Make sure bilinear doesn't crash on gap sweep either.
        rf_sweep.gates[0] = 0;
        render_sweep_cpu(
            &frame,
            &rf_sweep,
            &rf_cam,
            &RenderParams {
                width: 256,
                height: 256,
                product: Product::Velocity,
                smooth_bilinear: true,
                dealias: false,
                opacity: 1.0,
                storm_motion: StormMotion::default(),
            },
            &mut rf_out,
        );
    }

    #[test]
    fn dealias_unfolds_aliased_velocity_couplet() {
        let nr = 360usize;
        let ng = 160usize;
        let nyq = 24.0f32;
        let two_nyq = 2.0 * nyq;
        let azimuths: Vec<f32> = (0..nr)
            .map(|r| (r as f32 + 0.5) * (360.0 / nr as f32))
            .collect();

        // Build a true unaliased velocity field with a strong mesocyclone couplet (+/- 42 m/s)
        // embedded in smooth background flow, then wrap it modulo 2 * nyq into [-nyq, +nyq].
        let mut true_vals = vec![f32::NAN; nr * ng];
        let mut aliased_vals = vec![f32::NAN; nr * ng];
        let mut rf_mask = vec![false; nr * ng];

        // Couplet centered at (cx=0, cy=32 km) -> due north of radar.
        let cx = 0.0f32;
        let cy = 32.0f32;
        for r in 0..nr {
            let az = azimuths[r].to_radians();
            let (sx, sy) = (az.sin(), az.cos());
            for g in 10..ng {
                let range_km = 1.0 + (g as f32) * 0.4;
                let x = range_km * sx;
                let y = range_km * sy;
                let dx = x - cx;
                let dy = y - cy;
                let dist = dx.hypot(dy);
                if dist > 28.0 {
                    continue;
                }
                if r == 10 && g == 60 {
                    rf_mask[r * ng + g] = true;
                    continue;
                }
                let r_core = 4.5f32;
                let vt = if dist < 1e-4 {
                    0.0
                } else if dist < r_core {
                    42.0 * (dist / r_core)
                } else {
                    42.0 * (r_core / dist).powf(0.75) * (-((dist - r_core) / 16.0).powi(2)).exp()
                };
                // Cyclonic tangential velocity projected onto beam.
                let (u, v) = if dist > 1e-4 {
                    (-vt * dy / dist, vt * dx / dist)
                } else {
                    (0.0, 0.0)
                };
                let vr = u * sx + v * sy;
                true_vals[r * ng + g] = vr;
                // Wrap into [-nyq, +nyq].
                let wrapped = ((vr + nyq).rem_euclid(two_nyq)) - nyq;
                aliased_vals[r * ng + g] = wrapped;
            }
        }

        let aliased_sweep = CompactSweep::from_f32_grid(
            Product::Velocity,
            0.5,
            nyq,
            1_000.0,
            400.0,
            &azimuths,
            &aliased_vals,
            Some(&rf_mask),
        );

        let dealiased = dealias_sweep_cpu(&aliased_sweep);

        // Verify range-folded sentinel preserved.
        assert_eq!(dealiased.gates[10 * ng + 60], 1);

        // Verify aliased gates (where |true| > nyq) were unfolded back to true velocity!
        let mut folded_total = 0usize;
        let mut folded_fixed = 0usize;
        let mut max_err_all = 0.0f32;
        let mut total_valid = 0usize;
        let mut accurate_valid = 0usize;

        for (idx, &tv) in true_vals.iter().enumerate() {
            if !tv.is_finite() {
                continue;
            }
            total_valid += 1;
            let GateSample::Value(dv) = dealiased.decode_code(dealiased.gates[idx]) else {
                panic!("valid gate lost during dealiasing");
            };
            let err = (dv - tv).abs();
            max_err_all = max_err_all.max(err);
            if err < 2.0 {
                accurate_valid += 1;
            }
            if tv.abs() > nyq + 2.0 {
                folded_total += 1;
                if err < 2.0 {
                    folded_fixed += 1;
                }
            }
        }

        assert!(folded_total > 100, "test must contain folded couplet gates");
        let fix_rate = folded_fixed as f64 / folded_total as f64;
        let overall_rate = accurate_valid as f64 / total_valid as f64;
        eprintln!(
            "dealias couplet: folded_fixed={folded_fixed}/{folded_total} ({:.1}%), overall={accurate_valid}/{total_valid} ({:.2}%), max_err={max_err_all:.2} m/s",
            fix_rate * 100.0,
            overall_rate * 100.0
        );
        assert!(
            fix_rate >= 0.98,
            "expected >= 98% folded gates restored, got {:.2}%",
            fix_rate * 100.0
        );
        assert!(
            overall_rate >= 0.99,
            "expected >= 99% overall accuracy, got {:.2}%",
            overall_rate * 100.0
        );
    }

    #[test]
    fn detect_signatures_finds_tds_meso_and_hail_on_demo_supercell() {
        let frame = synthesize_demo_supercell("KTLX", 35.3331, -97.2778);
        let t0 = Instant::now();
        let markers = detect_signatures_cpu(&frame, 0.5);
        let detect_ms = t0.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "detect_signatures_cpu found {} markers in {:.2} ms:",
            markers.len(),
            detect_ms
        );
        for m in &markers {
            eprintln!(
                "  {:?} at ({:.4}, {:.4}) strength={:.1} ref={:.1} dBZ cc={:.2} shear={:.1}e-3/s",
                m.kind, m.lat, m.lon, m.strength, m.ref_dbz, m.cc, m.shear_1e3
            );
        }

        assert!(markers.len() <= 24);
        assert!(
            markers.iter().any(|m| m.kind == DetectionKind::Tds),
            "must detect TDS debris ball"
        );
        assert!(
            markers.iter().any(|m| m.kind == DetectionKind::Mesocyclone),
            "must detect Mesocyclone"
        );
        assert!(
            markers.iter().any(|m| m.kind == DetectionKind::HailCore),
            "must detect HailCore"
        );

        // Verify 8 km NMS per kind.
        for i in 0..markers.len() {
            for j in (i + 1)..markers.len() {
                if markers[i].kind == markers[j].kind {
                    let dist = haversine_bearing_km(
                        markers[i].lat,
                        markers[i].lon,
                        markers[j].lat,
                        markers[j].lon,
                    )
                    .0;
                    assert!(
                        dist >= 8.0 - 1e-3,
                        "same-kind markers {:?} too close: {:.2} km",
                        markers[i].kind,
                        dist
                    );
                }
            }
        }
    }

    #[test]
    fn synthesize_seeded_loop_advects_cleanly() {
        let seed = synthesize_demo_supercell("KTLX", 35.3331, -97.2778);
        let loop_frames = synthesize_stress_loop(Some(&seed), 32, "KTLX", 35.3331, -97.2778);
        assert_eq!(loop_frames.len(), 32);
        assert!(loop_frames[0].timestamp_utc < loop_frames[31].timestamp_utc);
        assert_ne!(loop_frames[0].id, loop_frames[31].id);
        let s0 = loop_frames[0]
            .sweep_for(Product::Reflectivity, 0.5)
            .expect("ref sweep");
        let s31 = loop_frames[31]
            .sweep_for(Product::Reflectivity, 0.5)
            .expect("ref sweep");
        assert_ne!(
            s0.gates, s31.gates,
            "seeded loop must advect echoes across frames"
        );
    }

    #[test]
    fn benchmark_2000_frame_synth_and_1280x720_render() {
        let t_synth = Instant::now();
        let frames = synthesize_stress_loop(None, 2000, "KTLX", 35.3331, -97.2778);
        let synth_secs = t_synth.elapsed().as_secs_f64();

        assert_eq!(frames.len(), 2000);
        let total_bytes: usize = frames.iter().map(|f| f.byte_size()).sum();
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);

        let mid_frame = &frames[1000];
        let sweep = mid_frame
            .sweep_for(Product::Reflectivity, 0.5)
            .expect("mid frame ref sweep");
        let camera = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 7.4,
        };
        let mut rgba = Vec::new();

        // Warmup + 15 timed runs for nearest and bilinear at 1280x720.
        let mut nearest_us = Vec::with_capacity(15);
        let mut bilinear_us = Vec::with_capacity(15);

        let params_nn = RenderParams {
            width: 1280,
            height: 720,
            product: Product::Reflectivity,
            smooth_bilinear: false,
            dealias: false,
            opacity: 1.0,
            storm_motion: StormMotion::default(),
        };
        let params_bl = RenderParams {
            smooth_bilinear: true,
            ..params_nn
        };

        // Warmup
        render_sweep_cpu(mid_frame, sweep, &camera, &params_nn, &mut rgba);
        for _ in 0..15 {
            nearest_us.push(render_sweep_cpu(
                mid_frame, sweep, &camera, &params_nn, &mut rgba,
            ));
        }
        render_sweep_cpu(mid_frame, sweep, &camera, &params_bl, &mut rgba);
        for _ in 0..15 {
            bilinear_us.push(render_sweep_cpu(
                mid_frame, sweep, &camera, &params_bl, &mut rgba,
            ));
        }

        nearest_us.sort_by(f64::total_cmp);
        bilinear_us.sort_by(f64::total_cmp);
        let med_nn_ms = nearest_us[nearest_us.len() / 2] / 1000.0;
        let med_bl_ms = bilinear_us[bilinear_us.len() / 2] / 1000.0;

        eprintln!("=== rs-cpu BENCHMARK ===");
        eprintln!(
            "synthesize_stress_loop(2000 frames): {:.3} s | total RAM: {:.1} MB ({:.2} MB/frame)",
            synth_secs,
            total_mb,
            total_mb / 2000.0
        );
        eprintln!(
            "render_sweep_cpu 1280x720 median: nearest={:.3} ms | bilinear={:.3} ms",
            med_nn_ms, med_bl_ms
        );

        assert!(count_visible_pixels(&rgba) > 10_000);
        // Assert < 1.5s budget in release mode (debug builds are slower so only enforce in release).
        #[cfg(not(debug_assertions))]
        assert!(
            synth_secs < 1.5,
            "2000-frame synthesis took {synth_secs:.3}s (budget < 1.5s)"
        );
    }
}
