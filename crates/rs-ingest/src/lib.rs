//! Ultra-fast global radar site catalog, live AWS Level II chunk streamer, 32-stream parallel
//! S3 historical archive downloader, international live feed loader, and Rayon local loader.

pub mod convert;
pub mod fetch;
pub mod presets;
pub mod sites;
pub mod sounding_obs;
pub mod surface_obs;

pub use convert::volume_to_compact_frame;
pub use fetch::{
    IngestError, LoadProgress, default_cache_dir, fetch_archive_window_parallel, fetch_live_site,
    fetch_live_us_latest, fetch_recent_us_loop, load_local_dir_parallel, load_local_file,
};
pub use presets::{HISTORIC_STORM_PRESETS, StormPreset, historic_storm_presets};
pub use sites::{SiteInfo, SiteNetwork, all_radar_sites, find_site, nearest_site, search_sites};
pub use sounding_obs::{
    ObservedRaobSounding, RAOB_STATIONS, RaobStation, fetch_latest_observed_raob,
    find_raob_station, nearest_raob_station, parse_iem_raob_json, parse_uwyo_text_raob,
};
pub use surface_obs::{
    MetarFields, RawSurfaceOb, fetch_live_surface_obs, parse_awc_metar_json,
    parse_raw_metar_temp_dewp_wind,
};

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use rs_core::product::Product;

    use super::*;

    #[test]
    fn global_site_catalog_contains_us_tdwr_and_international_sites() {
        let sites = all_radar_sites();
        assert!(
            sites.len() > 150,
            "expected > 150 global sites, got {}",
            sites.len()
        );

        let ktlx = find_site("ktlx").expect("KTLX must exist (case-insensitive)");
        assert_eq!(ktlx.code, "KTLX");
        assert_eq!(ktlx.network, SiteNetwork::Wsr88d);
        assert!((ktlx.lat - 35.333).abs() < 0.05);
        assert!((ktlx.lon - (-97.278)).abs() < 0.05);

        let kfws = find_site("KFWS").expect("KFWS must exist");
        assert_eq!(kfws.network, SiteNetwork::Wsr88d);

        let tokc = find_site("TOKC").expect("TOKC TDWR must exist");
        assert_eq!(tokc.network, SiteNetwork::Tdwr);

        let intl_count = sites
            .iter()
            .filter(|s| matches!(s.network, SiteNetwork::International { .. }))
            .count();
        assert!(
            intl_count > 50,
            "expected > 50 international sites, got {intl_count}"
        );

        // Verify ordering: US WSR-88D comes before TDWR, which comes before International.
        let first_tdwr = sites
            .iter()
            .position(|s| s.network == SiteNetwork::Tdwr)
            .expect("TDWR present");
        let first_intl = sites
            .iter()
            .position(|s| matches!(s.network, SiteNetwork::International { .. }))
            .expect("International present");
        assert!(first_tdwr > 0 && first_tdwr < first_intl);

        // Smart search and nearest site checks.
        let search_prefix = search_sites("KTL", 5);
        assert!(search_prefix.iter().any(|s| s.code == "KTLH"));
        assert!(search_prefix.iter().any(|s| s.code == "KTLX"));

        let search_exact = search_sites("ktlx", 5);
        assert_eq!(search_exact[0].code, "KTLX");

        let search_name = search_sites("Norman", 10);
        assert!(search_name.iter().any(|s| s.code == "KTLX"));

        let search_country = search_sites("Germany", 10);
        assert!(!search_country.is_empty());
        assert!(search_country.iter().all(|s| s.country == "Germany"));

        let (nearest, dist_km) = nearest_site(35.3331, -97.2778).expect("nearest site");
        assert_eq!(nearest.code, "KTLX");
        assert!(
            dist_km < 1.0,
            "expected < 1 km to KTLX, got {dist_km:.2} km"
        );

        assert!(nearest_site(f64::NAN, 0.0).is_none());
        assert!(!default_cache_dir().as_os_str().is_empty());

        // All curated historic presets must parse valid UTC windows and resolve sites.
        assert_eq!(HISTORIC_STORM_PRESETS.len(), 8);
        for preset in historic_storm_presets() {
            let (start, end) = preset
                .utc_window()
                .unwrap_or_else(|| panic!("invalid window for preset {}", preset.name));
            assert!(end > start, "preset {} end <= start", preset.name);
            assert!(
                find_site(preset.site_id).is_some(),
                "preset {} site {} not in catalog",
                preset.name,
                preset.site_id
            );
        }

        println!(
            "Global site catalog: {} total sites ({intl_count} international)",
            sites.len()
        );
    }

    #[test]
    fn load_local_file_moore_ef5_decodes_dual_pol_sweeps_and_coords() {
        let dir = std::env::var("VIBERADARIO_TESTDATA_DIR").unwrap_or_else(|_| String::new());
        let path = Path::new(&dir).join("KTLX20130520_201643.trim.V06");
        if !path.is_file() {
            return;
        }

        let frame = load_local_file(&path).expect("Moore EF5 Level II decode");
        assert_eq!(frame.site_id, "KTLX");
        assert!(
            (frame.site_lat - 35.333).abs() < 0.05,
            "unexpected KTLX lat: {}",
            frame.site_lat
        );
        assert!(
            (frame.site_lon - (-97.278)).abs() < 0.05,
            "unexpected KTLX lon: {}",
            frame.site_lon
        );

        for product in [
            Product::Reflectivity,
            Product::Velocity,
            Product::CorrelationCoefficient,
            Product::DifferentialReflectivity,
        ] {
            let sweep = frame
                .sweep_for(product, 0.5)
                .unwrap_or_else(|| panic!("missing {product:?} sweep in Moore EF5 volume"));
            assert!(sweep.num_radials >= 360, "{product:?} too few radials");
            assert!(sweep.num_gates >= 200, "{product:?} too few gates");
            assert!(
                sweep.azimuths_deg.windows(2).all(|w| w[0] <= w[1]),
                "{product:?} azimuths must be sorted ascending"
            );
        }

        let vel = frame.sweep_for(Product::Velocity, 0.5).unwrap();
        assert!(
            vel.nyquist_mps > 10.0,
            "expected positive Nyquist velocity, got {}",
            vel.nyquist_mps
        );

        println!(
            "Moore EF5 KTLX: {} sweeps, {:.2} MB compact, VCP {:?}, Nyquist {:.2} m/s, lat={:.4}, lon={:.4}, ts={}",
            frame.sweeps.len(),
            frame.byte_size() as f64 / (1024.0 * 1024.0),
            frame.vcp,
            vel.nyquist_mps,
            frame.site_lat,
            frame.site_lon,
            frame.timestamp_utc
        );
    }

    #[test]
    fn benchmark_load_local_dir_parallel_16_level2_storms() {
        let dir_str = std::env::var("VIBERADARIO_TESTDATA_DIR").unwrap_or_else(|_| String::new());
        let dir = Path::new(&dir_str);
        if !dir.is_dir() {
            return;
        }

        let streamed_count = AtomicUsize::new(0);
        let t0 = Instant::now();
        let frames = load_local_dir_parallel(dir, |_frame, _progress| {
            streamed_count.fetch_add(1, Ordering::Relaxed);
        })
        .expect("parallel dir load");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(frames.len(), 16, "expected 16 Level II storm volumes");
        assert_eq!(streamed_count.load(Ordering::Relaxed), 16);
        assert!(
            frames
                .windows(2)
                .all(|w| w[0].timestamp_utc <= w[1].timestamp_utc),
            "frames must be sorted chronologically"
        );

        let total_sweeps: usize = frames.iter().map(|f| f.sweeps.len()).sum();
        let total_mb: f64 =
            frames.iter().map(|f| f.byte_size()).sum::<usize>() as f64 / (1024.0 * 1024.0);
        println!(
            "BENCHMARK load_local_dir_parallel (16 Level II storms, {total_sweeps} sweeps, {total_mb:.2} MB compact): {elapsed_ms:.2} ms"
        );
    }

    #[test]
    fn volume_converter_handles_f32_and_quantized_range_folded_fields() {
        use chrono::Utc;
        use recast_radar_core::model::{
            Field, FieldData, FieldName, FloatCoding, GateMapping, IntCoding, RangeCoord, Sweep,
            SweepMode, Volume,
        };
        use rs_core::frame::GateSample;
        use std::sync::atomic::AtomicBool;

        let mut vol = Volume::new("KTLX", Utc::now());
        vol.scan.vcp_pattern = Some(215);

        let mut sweep = Sweep::new(0, SweepMode::AzimuthSurveillance, 0.5);
        sweep.range = RangeCoord::Uniform {
            first_center_m: 2125.0,
            spacing_m: 250.0,
            ngates: 4,
        };
        sweep.push_ray(0.0, 180.0, 0.5);
        sweep.push_ray(0.1, 90.0, 0.5);
        sweep.ray_vars.nyquist_velocity_mps = Some(vec![28.5, 28.5]);

        // Quantized U8 velocity with code 1 = range-folded, code 0 = nodata.
        // NEXRAD ICD: physical = (raw - 129.0) / 2.0 -> raw 169 = +20.0 m/s.
        let vel_field = Field::new(
            FieldName::Vradh,
            GateMapping::IDENTITY,
            4,
            FieldData::U8 {
                values: vec![0, 1, 169, 89, 169, 1, 0, 129],
                coding: IntCoding::nexrad(2.0, 129.0),
            },
        );
        // Contiguous F32 reflectivity.
        let ref_field = Field::new(
            FieldName::Other("REF".into()),
            GateMapping::IDENTITY,
            4,
            FieldData::F32 {
                values: vec![f32::NAN, 35.0, 55.0, 65.0, 10.0, 20.0, 30.0, 40.0],
                coding: FloatCoding::default(),
            },
        );
        sweep.fields.push(vel_field);
        sweep.fields.push(ref_field);
        vol.sweeps.push(sweep);

        let frame = volume_to_compact_frame(&vol, find_site("KTLX"), "synthetic");
        assert_eq!(frame.site_id, "KTLX");
        assert_eq!(frame.vcp, Some(215));
        assert!((frame.site_lat - 35.333).abs() < 0.05);

        let vel = frame.sweep_for(Product::Velocity, 0.5).expect("VEL sweep");
        assert!((vel.nyquist_mps - 28.5).abs() < 1e-3);
        // Radials were sorted ascending: ray 0 is 90 deg, ray 1 is 180 deg.
        assert_eq!(vel.azimuths_deg, vec![90.0, 180.0]);
        assert_eq!(vel.sample_at(180.0, 2125.0), GateSample::NoData);
        assert_eq!(vel.sample_at(180.0, 2375.0), GateSample::RangeFolded);
        match vel.sample_at(180.0, 2625.0) {
            GateSample::Value(v) => assert!((v - 20.0).abs() < 0.6, "got {v}"),
            other => panic!("expected Value(~20.0), got {other:?}"),
        }

        let refl = frame
            .sweep_for(Product::Reflectivity, 0.5)
            .expect("REF sweep");
        match refl.sample_at(180.0, 2625.0) {
            GateSample::Value(v) => assert!((v - 55.0).abs() < 0.5, "got {v}"),
            other => panic!("expected Value(~55.0), got {other:?}"),
        }

        // Verify immediate cancellation and invalid window handling without network calls.
        let cancelled = AtomicBool::new(true);
        let now = Utc::now();
        assert!(matches!(
            fetch_recent_us_loop("KTLX", 10, None, &cancelled, |_, _| {}),
            Err(IngestError::Cancelled)
        ));
        assert!(matches!(
            fetch_archive_window_parallel("KTLX", now, now, 10, None, &cancelled, |_, _| {}),
            Err(IngestError::Cancelled)
        ));
        let active = AtomicBool::new(false);
        assert!(matches!(
            fetch_archive_window_parallel(
                "KTLX",
                now,
                now - chrono::Duration::minutes(5),
                10,
                None,
                &active,
                |_, _| {}
            ),
            Err(IngestError::InvalidArgument(_))
        ));
    }
}
