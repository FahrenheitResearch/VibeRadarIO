//! Shared 3D volumetric ray-marching, vertical cross-section (RHI), rotation track,
//! mPING storm report, and ArWen GPU WRF simulator types.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::Product;

/// 3D voxel grid dimensions matching the GPU PTX & CPU volumetric engine.
pub const VOL3D_XY: u32 = 256;
pub const VOL3D_Z: u32 = 96;
pub const VOL3D_RANGE_KM: f32 = 160.0;
pub const VOL3D_HEIGHT_KM: f32 = 20.0;

/// Orbiting 3D volumetric camera centered on the radar storm domain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera3D {
    /// Horizontal orbit angle in degrees (0 = viewing from South looking North).
    pub orbit_deg: f32,
    /// Vertical elevation angle above horizon in degrees (`5.0..=85.0`).
    pub tilt_deg: f32,
    /// Distance from look-at target in km (`30.0..=520.0`).
    pub distance_km: f32,
    /// Horizontal look-at offset from radar in km `(east_km, north_km)`.
    pub target_x_km: f32,
    pub target_y_km: f32,
    /// Look-at altitude in km (`0.0..=18.0`).
    pub target_z_km: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            orbit_deg: 215.0,
            tilt_deg: 24.0,
            distance_km: 195.0,
            target_x_km: 0.0,
            target_y_km: 0.0,
            target_z_km: 5.5,
        }
    }
}

impl Camera3D {
    pub fn orbit(&mut self, delta_yaw_deg: f32, delta_pitch_deg: f32) {
        self.orbit_deg = (self.orbit_deg + delta_yaw_deg).rem_euclid(360.0);
        self.tilt_deg = (self.tilt_deg + delta_pitch_deg).clamp(5.0, 85.0);
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance_km = (self.distance_km * factor).clamp(30.0, 520.0);
    }

    pub fn pan(&mut self, dx_km: f32, dy_km: f32) {
        self.target_x_km = (self.target_x_km + dx_km).clamp(-VOL3D_RANGE_KM, VOL3D_RANGE_KM);
        self.target_y_km = (self.target_y_km + dy_km).clamp(-VOL3D_RANGE_KM, VOL3D_RANGE_KM);
    }
}

/// Parameters controlling 3D volumetric storm ray-marching on CUDA PTX or CPU Rayon.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Volume3DParams {
    pub width: u32,
    pub height: u32,
    pub product: Product,
    /// Minimum physical threshold rendered (e.g. `15.0` dBZ for REF; `0.0` for VEL/CC).
    pub min_threshold: f32,
    /// Vertical exaggeration factor (`1.0..=12.0`, default `5.0`).
    pub z_exaggeration: f32,
    /// Ray step size in km (`0.4..=2.0`, default `0.75`).
    pub ray_step_km: f32,
    /// Volumetric density/opacity multiplier (`0.2..=3.0`, default `1.2`).
    pub density: f32,
    /// Cutaway slice fraction along X (`0.0..=1.0`, `1.0` = full volume).
    pub clip_x: f32,
    /// Cutaway slice fraction along Y (`0.0..=1.0`, `1.0` = full volume).
    pub clip_y: f32,
    /// Cutaway ceiling fraction along Z (`0.0..=1.0`, `1.0` = full height).
    pub clip_z: f32,
    /// Number of 3D box-smoothing passes (`0..=2`).
    pub smooth_passes: u32,
    /// Draw translucent range/ground reference grid inside the 3D scene.
    pub show_ground_grid: bool,
}

impl Default for Volume3DParams {
    fn default() -> Self {
        Self {
            width: 960,
            height: 600,
            product: Product::Reflectivity,
            min_threshold: 18.0,
            z_exaggeration: 5.5,
            ray_step_km: 0.75,
            density: 1.35,
            clip_x: 1.0,
            clip_y: 1.0,
            clip_z: 1.0,
            smooth_passes: 1,
            show_ground_grid: true,
        }
    }
}

/// Geographic baseline for a vertical cross-section (RHI) slice across a storm.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossSectionLine {
    pub start_lat: f64,
    pub start_lon: f64,
    pub end_lat: f64,
    pub end_lon: f64,
}

/// Parameters controlling vertical cross-section (RHI) rendering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossSectionParams {
    pub width: u32,
    pub height: u32,
    pub product: Product,
    pub max_height_km: f32,
    pub smooth_bilinear: bool,
    pub dealias: bool,
}

impl Default for CrossSectionParams {
    fn default() -> Self {
        Self {
            width: 900,
            height: 280,
            product: Product::Reflectivity,
            max_height_km: 20.0,
            smooth_bilinear: true,
            dealias: false,
        }
    }
}

/// Single point on a multi-frame rotation track swath (tornado / mesocyclone track).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RotationTrackPoint {
    pub lat: f64,
    pub lon: f64,
    pub shear_1e3: f32,
    pub ref_dbz: f32,
    pub frame_index: usize,
}

/// Crowdsourced mPING severe weather report category.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MpingCategory {
    Tornado,
    Hail,
    WindDamage,
    Flooding,
    WinterPrecip,
    Other,
}

/// Live mPING ground-truth weather report plotted on the radar map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MpingReport {
    pub id: String,
    pub category: MpingCategory,
    pub description: String,
    pub lat: f64,
    pub lon: f64,
    pub time_utc: Option<DateTime<Utc>>,
}

/// ArWen `[tiles]` out-of-core tile streaming mode (exact match to ArWen `TILES.md`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenTileMode {
    Off,
    #[default]
    Auto,
    On,
}

impl ArwenTileMode {
    pub const fn as_toml_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

/// ArWen `[tiles]` storage backend (`host` = pinned RAM out-of-core, `device` = resident VRAM).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenTileStore {
    #[default]
    Host,
    Device,
}

impl ArwenTileStore {
    pub const fn as_toml_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Device => "device",
        }
    }
}

/// ArWen `[tiles]` write mode (`ring` = single store + minimal overhead, `shadow` = dual store).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenTileWriteMode {
    #[default]
    Ring,
    Shadow,
}

impl ArwenTileWriteMode {
    pub const fn as_toml_str(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Shadow => "shadow",
        }
    }
}

/// Exact ArWen `[tiles]` configuration for running arbitrarily large km/sub-km domains on any NVIDIA GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArwenTileConfig {
    pub mode: ArwenTileMode,
    pub tile_nx: u32,
    pub tile_ny: u32,
    pub nbuffers: u8,
    pub store: ArwenTileStore,
    pub write_mode: ArwenTileWriteMode,
}

impl Default for ArwenTileConfig {
    fn default() -> Self {
        Self {
            mode: ArwenTileMode::Auto,
            tile_nx: 128,
            tile_ny: 128,
            nbuffers: 1,
            store: ArwenTileStore::Host,
            write_mode: ArwenTileWriteMode::Ring,
        }
    }
}

/// WRF microphysics / physics suite supported by ArWen (`gpuwm`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenPhysicsSuite {
    #[default]
    Nssl2Mom,
    Thompson,
    Morrison2Mom,
    Wsm6,
    HrrrNext,
}

impl ArwenPhysicsSuite {
    pub const ALL: &'static [Self] = &[
        Self::Nssl2Mom,
        Self::Thompson,
        Self::Morrison2Mom,
        Self::Wsm6,
        Self::HrrrNext,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Nssl2Mom => "NSSL 2-Moment Hail (mp=18 · Default)",
            Self::Thompson => "Thompson (mp=8 · HRRR)",
            Self::Morrison2Mom => "Morrison 2-Moment (mp=10)",
            Self::Wsm6 => "WSM6 (mp=6)",
            Self::HrrrNext => "HRRR-Next (TEMPO Wet Hail · 3.1.5)",
        }
    }

    pub const fn mp_physics_id(self) -> u16 {
        match self {
            Self::Nssl2Mom => 18,
            Self::Thompson => 8,
            Self::Morrison2Mom => 10,
            Self::Wsm6 => 6,
            Self::HrrrNext => 900,
        }
    }

    pub const fn physics_suite_toml(self) -> Option<&'static str> {
        match self {
            Self::HrrrNext => Some("hrrr_next"),
            _ => None,
        }
    }

    /// Exact ArWen `physics_registry_v2.json` profile identifier.
    pub const fn profile_id(self) -> &'static str {
        match self {
            Self::Nssl2Mom => "nssl2-mp18-ysu-mm5-noah-kf-rte-rrtmgp-validation-candidate-v1",
            Self::Thompson => "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1",
            Self::Morrison2Mom => "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1",
            Self::Wsm6 => "wsm6-ysu-mm5-noah-no-radiation-v1",
            // gpuwm.named_suite.BASE_PROFILE, before the named suite overrides.
            Self::HrrrNext => "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1",
        }
    }
}

/// Initialization / reanalysis atmospheric data source supported by ArWen (`gpuwm fetch --source`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenInitSource {
    #[default]
    Hrrr,
    HrrrPrs,
    Gfs,
    Era5,
    Rap,
    Rrfs,
}

impl ArwenInitSource {
    pub const ALL: &'static [Self] = &[
        Self::Hrrr,
        Self::HrrrPrs,
        Self::Gfs,
        Self::Era5,
        Self::Rap,
        Self::Rrfs,
    ];

    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Hrrr => "hrrr",
            Self::HrrrPrs => "hrrr-prs",
            Self::Gfs => "gfs",
            Self::Era5 => "era5",
            Self::Rap => "rap",
            Self::Rrfs => "rrfs",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hrrr => "HRRR (3 km CONUS · Hourly)",
            Self::HrrrPrs => "HRRR Pressure (Fast · 5× smaller)",
            Self::Gfs => "GFS (0.25° Global)",
            Self::Era5 => "ERA5 Reanalysis (Global Archive)",
            Self::Rap => "RAP (13 km North America)",
            Self::Rrfs => "RRFS (3 km CONUS)",
        }
    }
}

/// First-class real ArWen operational launch mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenLaunchMode {
    /// Live real-time HRRR -> 1 km NSSL2 forecast & live mesoanalysis.
    #[default]
    Hrrr1kmLive,
    /// Historical reanalysis launch from archived HRRR / GFS / ERA5 cycle for arbitrary duration.
    ReanalysisHistorical,
    /// Live ArWen Radar DA cycling GPU LETKF radar data assimilation (NEXRAD + HRRR 1 km).
    RadarDaLetkf,
    /// Watch an existing ArWen / WRF `wrfout_d0*` directory live.
    WatchWrfoutDir,
    /// Find rotating storms and rerun them in two storm-following nests.
    HuntStorm,
    /// Initialize a nowcast with FlashDA and optional 4DEnVar refinement.
    FlashDaNowcast,
}

impl ArwenLaunchMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hrrr1kmLive => "Live HRRR 1 km + NSSL2",
            Self::ReanalysisHistorical => "Historical Reanalysis",
            Self::RadarDaLetkf => "Radar DA",
            Self::WatchWrfoutDir => "Watch wrfout Dir",
            Self::HuntStorm => "Hunt Storm (300m/100m)",
            Self::FlashDaNowcast => "FlashDA 7s + 4DEnVar Nowcast",
        }
    }
}

/// Active ArWen simulation engine backend (retained for engine/bridge compatibility).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenSimBackend {
    /// Legacy zero-install fallback (superseded by real ArWen HRRR / ArWen Radar DA).
    BuiltInLiveStormSim,
    /// Real ArWen (`gpuwm`) CUDA WRF-ARW / HRRR / ArWen Radar DA supervised live on Windows or Linux.
    #[default]
    ExternalArwenGpuwm,
    /// Watch an existing ArWen `wrfout_d0*` output directory live as forecast steps land.
    WatchWrfinOutDir,
}

/// Two-stage radar assimilation and nowcasting settings for consumer GPUs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FlashDaConfig {
    pub enabled: bool,
    /// Refine the Stage 1 FlashDA analysis with Stage 2 4DEnVar.
    pub enable_4denvar: bool,
    /// GPU memory budget in GB.
    pub target_vram_gb: f32,
    /// Number of compact ensemble perturbations held in host RAM (`4..=24`).
    #[serde(deserialize_with = "deserialize_ensemble_members")]
    pub ensemble_members: u32,
    /// Horizontal Gaspari-Cohn cutoff radius in km.
    pub localization_h_km: f32,
    /// Vertical Gaspari-Cohn cutoff radius in km.
    pub localization_z_km: f32,
    /// Length of the 4DEnVar assimilation window in minutes.
    pub da_window_minutes: u32,
    pub diabatic_cloud_init: bool,
    pub clear_air_suppression: bool,
    pub mass_continuity_damping: bool,
    /// Extrapolate five-minute nowcast frames while WRF integrates.
    pub instant_5min_nowcast: bool,
    /// Extrapolation horizon in minutes (60 minutes yields 12 frames).
    pub nowcast_lead_minutes: u32,
    /// Maximum number of overlapping NEXRAD sites to select within 250 km.
    pub max_radar_sites: u32,
}

fn deserialize_ensemble_members<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<u32, D::Error> {
    let members = u32::deserialize(deserializer)?;
    if !(4..=24).contains(&members) {
        return Err(serde::de::Error::custom(
            "ensemble_members must be in 4..=24",
        ));
    }
    Ok(members)
}

impl Default for FlashDaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            enable_4denvar: true,
            target_vram_gb: 8.0,
            ensemble_members: 10,
            localization_h_km: 18.0,
            localization_z_km: 3.5,
            da_window_minutes: 15,
            diabatic_cloud_init: true,
            clear_air_suppression: true,
            mass_continuity_damping: true,
            instant_5min_nowcast: true,
            nowcast_lead_minutes: 60,
            max_radar_sites: 4,
        }
    }
}

/// Timing, resource use and background/analysis RMS errors for one assimilation cycle.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FlashDaTelemetry {
    pub active: bool,
    pub stage_label: String,
    pub cycle_index: u32,
    pub radar_sites_used: u32,
    pub superobs_count: usize,
    pub stage1_ms: f32,
    pub stage2_4denvar_ms: f32,
    pub total_da_ms: f32,
    pub peak_vram_mb: f32,
    pub bg_refl_rms_dbz: f32,
    pub an_refl_rms_dbz: f32,
    pub bg_vel_rms_mps: f32,
    pub an_vel_rms_mps: f32,
    pub iterations_4denvar: u32,
    pub used_cuda: bool,
}

/// Configuration for ArWen forecasts, reanalysis, radar assimilation and nowcasting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArwenRunConfig {
    pub launch_mode: ArwenLaunchMode,
    pub init_source: ArwenInitSource,
    pub backend: ArwenSimBackend,
    pub site_id: String,
    pub center_lat: f64,
    pub center_lon: f64,
    /// Cycle UTC for historical reanalysis (`YYYY-MM-DD HH:00Z`) or `"latest"` for live HRRR.
    pub reanalysis_cycle_utc: String,
    /// Forecast horizon in hours (`0.5..=48.0`, configurable to however long the user wants).
    pub duration_hours: f32,
    /// Time to follow each storm. Zero follows its full lifetime.
    #[serde(default = "default_hunt_minutes")]
    pub hunt_minutes: u32,
    #[serde(default = "default_hunt_storms")]
    pub hunt_storms: u32,
    /// Horizontal grid spacing in meters (`3000`, `1000`, `500`).
    pub dx_m: u32,
    pub domain_nx: u32,
    pub domain_ny: u32,
    pub physics: ArwenPhysicsSuite,
    pub tiles: ArwenTileConfig,
    /// Legacy scenario index (unused in real HRRR/Reanalysis/ArWen Radar DA modes).
    pub scenario_idx: usize,
    /// History output interval in simulated minutes (`1.0..=60.0`).
    pub scan_interval_min: f32,
    /// Polling/cadence seconds for directory/stream updates (`0.2..=5.0`).
    pub wall_cadence_sec: f32,
    /// Write simulated radar volumes to disk as CfRadial `.nc` / `.vrio` as scans arrive.
    pub export_radar_files: bool,
    pub export_dir: String,
    /// Optional path to `gpuwm` / `python` executable or watched `wrfout` directory.
    pub arwen_python_or_dir: String,
    /// Optional custom `WPS_GEOG` static geography tree path.
    pub geog_root: String,
    /// ArWen Radar DA ensemble size (`4..=36`, default `10`).
    pub rda_members: u32,
    /// ArWen Radar DA free forecast legs after analysis (`1..=12`, default `6`).
    pub rda_free_legs: u32,
    /// ArWen Radar DA free-forecast leg duration in seconds (default `900` = 15 min).
    pub rda_leg_seconds: u32,
    /// ArWen Radar DA auto-discover overlapping NEXRAD sites (`--discover-sites`).
    pub rda_multi_radar: bool,
    /// ArWen Radar DA radial velocity dealiasing (`--dealias`).
    pub rda_dealias: bool,
    /// Inputs for a standalone WOOF-RDA 4D-Var cycle.
    #[serde(default)]
    pub rda_mesh_receipt: String,
    #[serde(default)]
    pub rda_obs_dir: String,
    #[serde(default)]
    pub flash_da: FlashDaConfig,
}

fn default_hunt_minutes() -> u32 {
    30
}

fn default_hunt_storms() -> u32 {
    1
}

impl Default for ArwenRunConfig {
    fn default() -> Self {
        Self {
            launch_mode: ArwenLaunchMode::Hrrr1kmLive,
            init_source: ArwenInitSource::Hrrr,
            backend: ArwenSimBackend::ExternalArwenGpuwm,
            site_id: "KTLX".to_owned(),
            center_lat: 35.3331,
            center_lon: -97.2778,
            reanalysis_cycle_utc: "latest".to_owned(),
            duration_hours: 3.0,
            hunt_minutes: default_hunt_minutes(),
            hunt_storms: default_hunt_storms(),
            dx_m: 1000,
            domain_nx: 600,
            domain_ny: 600,
            physics: ArwenPhysicsSuite::Nssl2Mom,
            tiles: ArwenTileConfig::default(),
            scenario_idx: 0,
            scan_interval_min: 5.0,
            wall_cadence_sec: 0.5,
            export_radar_files: false,
            export_dir: String::new(),
            arwen_python_or_dir: String::new(),
            geog_root: String::new(),
            rda_members: 10,
            rda_free_legs: 6,
            rda_leg_seconds: 900,
            rda_multi_radar: true,
            rda_dealias: true,
            rda_mesh_receipt: String::new(),
            rda_obs_dir: String::new(),
            flash_da: FlashDaConfig::default(),
        }
    }
}

/// First-time ArWen installation & runtime health telemetry (`gpuwm doctor` + `WPS_GEOG`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArwenBootstrapStatus {
    pub probed: bool,
    pub probing: bool,
    pub python_ok: bool,
    pub python_info: String,
    pub gpuwm_ok: bool,
    pub gpuwm_info: String,
    pub gpuwm_version: String,
    pub woof_rda_detected: bool,
    pub woof_rda_info: String,
    pub checkout_da_path: Option<String>,
    pub cupy_ok: bool,
    pub cuda_major: u32,
    pub bridges_ok: bool,
    pub tables_ok: bool,
    pub geog_ok: bool,
    pub geog_path: String,
    pub recommended_pip_cmd: String,
    pub installing: bool,
    pub install_stage: String,
    pub install_progress: f32,
    pub install_log: Vec<String>,
    pub last_error: Option<String>,
}

impl ArwenBootstrapStatus {
    pub fn upgrade_available(&self) -> bool {
        let mut parts = self.gpuwm_version.trim_start_matches('v').split('.');
        let mut version = [0; 3];
        for part in &mut version {
            let Some(raw) = parts.next() else { break };
            let Ok(n) = raw
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("")
                .parse::<u32>()
            else {
                return false;
            };
            *part = n;
        }
        version < [3, 1, 5]
    }

    /// The public forecast runtime is independent of optional radar assimilation.
    pub fn ready_for_real_runs(&self) -> bool {
        self.gpuwm_ok
            && self.cupy_ok
            && self.bridges_ok
            && self.tables_ok
            && self.geog_ok
            && !self.upgrade_available()
    }
}

/// Live runtime status of the ArWen real-time weather model, ArWen Radar DA & mesoanalysis engine.
#[derive(Clone, Debug, Default)]
pub struct ArwenStatus {
    pub running: bool,
    pub external_gpuwm_detected: bool,
    pub external_gpuwm_info: String,
    pub tile_streaming_active: bool,
    pub estimated_vram_gb: f32,
    pub sim_lead_minutes: f32,
    pub frames_generated: usize,
    pub files_exported: usize,
    pub stage: String,
    pub rda_cycle: u32,
    pub rda_members_done: u32,
    pub meso_ready: bool,
    pub last_message: String,
    pub bootstrap: ArwenBootstrapStatus,
    /// Human-readable name of the current run phase.
    pub phase: String,
    /// 0 idle, 1 domain, 2 fetch, 3 prep, 4 FlashDA, 5 integrate/stream, 6 done.
    pub phase_step: u8,
    /// Overall progress in `0.0..=1.0`, or `None` while indeterminate.
    pub progress_fraction: Option<f32>,
    pub expected_frames: usize,
    pub elapsed_secs: f32,
    pub eta_secs: Option<f32>,
    pub current_valid_utc: Option<String>,
    pub recent_log: Vec<String>,
    pub da: FlashDaTelemetry,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::value::{Error, MapDeserializer};

    #[test]
    fn flash_da_defaults_to_two_stages_and_an_hour_of_nowcasts() {
        let config = ArwenRunConfig::default().flash_da;
        assert!(config.enabled && config.enable_4denvar);
        assert_eq!(config.target_vram_gb, 8.0);
        assert_eq!(config.ensemble_members, 10);
        assert!(config.instant_5min_nowcast);
        assert_eq!(config.nowcast_lead_minutes, 60);
        assert_eq!(
            ArwenLaunchMode::FlashDaNowcast.label(),
            "FlashDA 7s + 4DEnVar Nowcast"
        );
    }

    #[test]
    fn flash_da_partial_config_checks_ensemble_size_and_defaults_other_fields() {
        let load = |members: u32| {
            let fields = [("ensemble_members", members)];
            FlashDaConfig::deserialize(MapDeserializer::<_, Error>::new(fields.into_iter()))
        };
        for ensemble_members in [4, 24] {
            assert_eq!(
                load(ensemble_members).unwrap(),
                FlashDaConfig {
                    ensemble_members,
                    ..Default::default()
                }
            );
        }
        assert!(load(3).is_err());
        assert!(load(25).is_err());
    }
}
