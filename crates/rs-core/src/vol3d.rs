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
            tile_nx: 256,
            tile_ny: 256,
            nbuffers: 2,
            store: ArwenTileStore::Host,
            write_mode: ArwenTileWriteMode::Ring,
        }
    }
}

/// WRF microphysics / physics suite supported by ArWen (`gpuwm`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenPhysicsSuite {
    #[default]
    Thompson,
    Morrison2Mom,
    Nssl2Mom,
    Wsm6,
}

impl ArwenPhysicsSuite {
    pub const ALL: &'static [Self] = &[
        Self::Thompson,
        Self::Morrison2Mom,
        Self::Nssl2Mom,
        Self::Wsm6,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Thompson => "Thompson (mp=8 · HRRR default)",
            Self::Morrison2Mom => "Morrison 2-Moment (mp=10)",
            Self::Nssl2Mom => "NSSL 2-Moment Hail (mp=18)",
            Self::Wsm6 => "WSM6 (mp=6)",
        }
    }

    pub const fn mp_physics_id(self) -> u8 {
        match self {
            Self::Thompson => 8,
            Self::Morrison2Mom => 10,
            Self::Nssl2Mom => 18,
            Self::Wsm6 => 6,
        }
    }
}

/// Active ArWen simulation engine backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Default)]
pub enum ArwenSimBackend {
    /// Zero-install built-in real-time 3D convective storm physics + radar forward simulator.
    #[default]
    BuiltInLiveStormSim,
    /// External ArWen (`gpuwm`) CUDA WRF-ARW model supervised live on Windows or Linux.
    ExternalArwenGpuwm,
    /// Watch an existing ArWen `wrfout_d0*` output directory live as forecast steps land.
    WatchWrfinOutDir,
}

/// Full configuration for running a live ArWen weather simulation + radar forward operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArwenRunConfig {
    pub backend: ArwenSimBackend,
    pub site_id: String,
    pub center_lat: f64,
    pub center_lon: f64,
    /// Horizontal grid spacing in meters (`3000`, `1000`, `500`).
    pub dx_m: u32,
    pub domain_nx: u32,
    pub domain_ny: u32,
    pub physics: ArwenPhysicsSuite,
    pub tiles: ArwenTileConfig,
    /// Scenario preset for built-in live convective storm simulator (`0=Classic EF5 Supercell`, `1=Splitting Supercell Pair`, `2=Derecho Bow Echo`).
    pub scenario_idx: usize,
    /// Simulated minutes elapsed per generated radar volume scan (`1.0..=5.0`).
    pub scan_interval_min: f32,
    /// Real-time wall-clock seconds between emitted scans (`0.2..=5.0`).
    pub wall_cadence_sec: f32,
    /// Write generated radar frames to disk as `.vrio` / CfRadial-compatible files as the simulation runs.
    pub export_radar_files: bool,
    pub export_dir: String,
    /// Optional path to `gpuwm` / `python` executable or existing ArWen run directory.
    pub arwen_python_or_dir: String,
}

impl Default for ArwenRunConfig {
    fn default() -> Self {
        Self {
            backend: ArwenSimBackend::BuiltInLiveStormSim,
            site_id: "KTLX".to_owned(),
            center_lat: 35.3331,
            center_lon: -97.2778,
            dx_m: 1000,
            domain_nx: 320,
            domain_ny: 320,
            physics: ArwenPhysicsSuite::Thompson,
            tiles: ArwenTileConfig::default(),
            scenario_idx: 0,
            scan_interval_min: 2.0,
            wall_cadence_sec: 0.45,
            export_radar_files: false,
            export_dir: String::new(),
            arwen_python_or_dir: String::new(),
        }
    }
}

/// Live runtime status of the ArWen weather model / radar simulator.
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
    pub last_message: String,
}
