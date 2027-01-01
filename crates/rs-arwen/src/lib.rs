//! ArWen GPU WRF weather model integration (Windows + Linux + `[tiles]` out-of-core Tile Streaming),
//! multi-tilt 4/3-Earth polar radar forward simulator, built-in real-time 3D convective storm engine,
//! and live radar file exporter.

pub mod barnes_oi;
pub mod bootstrap;
pub mod boundary_detect;
pub mod bridge;
pub mod cleanup;
pub mod da_overlay_grid;
pub mod dualpol_nowcast;
pub mod ens_probs;
pub mod export;
pub mod flash_da_4denvar;
pub mod flash_da_cloud;
pub mod flash_da_engine;
pub mod flash_da_obs;
pub mod forward_op;
pub mod hrrr_runner;
pub mod live_sim;
pub mod meso_compute;
pub mod meso_sota;
pub mod nowcast_flow;
pub mod progress;
pub mod radar_da;
pub mod rapid_cycle;
pub mod sharppyrs_engine;
pub mod storm_tracker;
pub mod storm_verify;
pub mod tile_plan;
pub mod vorticity_budget;
pub mod wrf_patcher;
pub mod wrfout_reader;
pub mod wrfout_thermo;

pub use barnes_oi::{
    BarnesConfig, BarnesSurfaceGrid, BarnesSurfaceIncrements, SurfaceStationOb,
    barnes_surface_increments_for_wrf, estimate_station_spacing_km, run_barnes_surface_analysis,
};
pub use bootstrap::*;
pub use boundary_detect::{
    BoundaryDetectConfig, BoundaryKind, MesoscaleBoundary, detect_mesoscale_boundaries,
};
pub use bridge::{
    ArwenEnvironment, ArwenSupervisedRun, detect_arwen_environment, generate_arwen_launch_script,
    managed_arwen_venv_dir, spawn_arwen_run,
};
pub use cleanup::{
    CleanupPolicy, CleanupReport, disk_usage_bytes, prune_ingested_wrfout, purge_run_dir,
    sweep_stale_arwen_runs,
};
pub use da_overlay_grid::{
    TacticalLayerStats, TacticalRasterLayer, rasterize_tactical_layer_rgba,
    sample_tactical_layer_rgba, summarize_layer_stats,
};
pub use dualpol_nowcast::{
    DualPolConfig, DualPolNowcastReport, Tds3DSignature, ZdrColumnSignature, analyze_dualpol_volume,
};
pub use ens_probs::{
    EnsProbConfig, EnsembleMember2D, EnsembleProbabilityGrid, compute_neighborhood_probabilities,
    member_from_perturbation, member_from_wrf_and_meso, synthesize_perturbed_members,
};
pub use export::{read_vrio_file, write_cfradial_nc, write_vrio_file};
pub use flash_da_4denvar::{
    FourDEnVarConfig, FourDEnVarObs, FourDEnVarResult, build_compact_ensemble, solve_4denvar,
};
pub use flash_da_cloud::{
    CloudAnalysisParams, CloudAnalysisReport, apply_physical_cloud_analysis, damp_3d_divergence_cpu,
};
pub use flash_da_engine::{
    DaGpuIncrements, FlashDaCycleOutput, FlashDaGpuAccelerator, FlashDaIncrements2D,
    run_flash_da_cycle,
};
pub use flash_da_obs::{ObsKind, RadarSuperOb, SuperObBatch, build_superobs_for_wrf};
pub use forward_op::{ForwardGridRef, simulate_nexrad_volume};
pub use hrrr_runner::*;
pub use live_sim::{LiveWeatherSimulator, SCENARIO_NAMES};
pub use meso_compute::*;
pub use meso_sota::{
    SotaMesoOutputs, SotaPointDiagnostics, compute_sota_meso, compute_sota_point_diagnostics,
};
pub use nowcast_flow::{
    MotionVectorField, NowcastFlowConfig, blend_nowcast_with_wrf_dbz, estimate_storm_motion,
    generate_5min_nowcast_frames,
};
pub use progress::{ParsedProgress, SimPhase, SimProgressTracker};
pub use radar_da::*;
pub use rapid_cycle::{
    RapidCycleConfig, RapidCycleMetrics, RapidRefreshScheduler, blend_barnes_surface_into_wrf,
    compute_adaptive_localization_km,
};
pub use sharppyrs_engine::{
    analyze_sounding_from_levels, analyze_sounding_from_profile, analyze_sounding_from_wrf,
};
pub use storm_tracker::{
    CellTrend, ForecastConeRing, StormCellDetection, StormTrackerConfig, TrackedStormCell,
    extract_storm_cells_from_frame, track_storm_cells,
};
pub use storm_verify::{
    ContingencyScores, FssScore, PairVerificationReport, verify_obs_vs_sim_frames,
};
pub use tile_plan::{TilePlanReport, plan_arwen_tiles, render_arwen_tiles_toml};
pub use vorticity_budget::{VorticityBudget2D, compute_vorticity_budget_2d};
pub use wrf_patcher::{
    ConsumerGpuPreset, ConsumerGpuTier, NowcastDomainRecommendation, auto_tier_for_vram,
    discover_overlapping_radars, patch_classic_netcdf_var_f32, read_flashda_snapshot,
    recommend_nowcast_domain, write_flashda_snapshot,
};
pub use wrfout_reader::{
    ModelGrid3D, is_wrfout_path, read_arwgrid_file, read_netcdf3_wrfout, scan_new_model_outputs,
    write_arwgrid_file,
};
pub use wrfout_thermo::*;

use rs_core::CompactFrame;

/// Default NEXRAD VCP-12 elevation tilts used when sampling an ArWen 3D model grid.
pub const DEFAULT_NEXRAD_TILTS: &[f32] = &[
    0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8.0, 10.0, 12.5, 15.6, 19.5,
];

/// Sample an owned [`ModelGrid3D`] (from `.arwgrid` or NetCDF-3/4 `wrfout_d0*`) into a multi-tilt
/// dual-pol polar [`CompactFrame`] using 4/3-Earth beam geometry and Sun & Crook fall speeds.
pub fn simulate_model_grid(
    grid: &ModelGrid3D,
    site_id: &str,
    radar_lat: f64,
    radar_lon: f64,
    radar_elev_m: f32,
    source_label: &str,
) -> CompactFrame {
    let fref = ForwardGridRef {
        nx: grid.nx,
        ny: grid.ny,
        nz: grid.nz,
        center_lat: grid.center_lat,
        center_lon: grid.center_lon,
        dx_m: grid.dx_m,
        timestamp_utc: grid.timestamp_utc,
        z_levels_m: &grid.z_levels_m,
        refl_dbz: &grid.refl_dbz,
        u_mps: &grid.u_mps,
        v_mps: &grid.v_mps,
        w_mps: &grid.w_mps,
        zdr_db: grid.zdr_db.as_deref(),
        cc: grid.cc.as_deref(),
    };
    simulate_nexrad_volume(
        &fref,
        site_id,
        radar_lat,
        radar_lon,
        radar_elev_m,
        DEFAULT_NEXRAD_TILTS,
        source_label,
    )
}
