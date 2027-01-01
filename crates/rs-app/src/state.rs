//! Shared UI state, overlay toggles, modals, and command queue for RecastScope Pro.

use rs_core::{
    ArwenRunConfig, Camera3D, CrossSectionLine, CrossSectionParams, MercatorCamera,
    MesoOverlaySettings, Product, RenderMode, SoundingProfile, StormMotion, Volume3DParams,
    haversine_bearing_km,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ViewMode {
    #[default]
    Map2D,
    Volume3D,
    Split2D3D,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum CompareMode {
    #[default]
    Off,
    SideBySide,
    Swipe,
}

/// Multi-pane synchronized viewport arrangement (RadarScope Pro Single / Dual / Quad).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum PaneLayout {
    Single,
    Dual,
    Quad,
}

impl PaneLayout {
    pub const ALL: &'static [PaneLayout] =
        &[PaneLayout::Single, PaneLayout::Dual, PaneLayout::Quad];

    /// Number of visible synchronized radar panes in this layout.
    pub const fn pane_count(self) -> usize {
        match self {
            PaneLayout::Single => 1,
            PaneLayout::Dual => 2,
            PaneLayout::Quad => 4,
        }
    }

    /// Human-readable toolbar label.
    pub const fn label(self) -> &'static str {
        match self {
            PaneLayout::Single => "Single",
            PaneLayout::Dual => "Dual",
            PaneLayout::Quad => "Quad",
        }
    }
}

/// Timeline loop playback direction behavior.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum LoopMode {
    Forward,
    Rock,
}

impl LoopMode {
    #[allow(dead_code)]
    pub const fn label(self) -> &'static str {
        match self {
            LoopMode::Forward => "Loop",
            LoopMode::Rock => "Rock",
        }
    }
}

/// Active radar data ingest source displayed in the workstation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum DataFeedMode {
    Live,
    Archive,
    Local,
    ArwenSim,
}

impl DataFeedMode {
    pub const fn label(self) -> &'static str {
        match self {
            DataFeedMode::Live => "LIVE",
            DataFeedMode::Archive => "ARCHIVE",
            DataFeedMode::Local => "LOCAL",
            DataFeedMode::ArwenSim => "ARWEN",
        }
    }
}

/// Interactive great-circle distance & bearing measurement tool on the radar canvas.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RulerState {
    pub active: bool,
    pub start: Option<(f64, f64)>,
    pub end: Option<(f64, f64)>,
}

impl RulerState {
    /// Reset measurement endpoints while keeping tool activation unchanged.
    pub fn clear(&mut self) {
        self.start = None;
        self.end = None;
    }

    /// Compute `(distance_km, initial_bearing_deg)` when both endpoints are set.
    #[allow(dead_code)]
    pub fn distance_bearing_km(&self) -> Option<(f64, f64)> {
        let (lat1, lon1) = self.start?;
        let (lat2, lon2) = self.end?;
        Some(haversine_bearing_km(lat1, lon1, lat2, lon2))
    }
}

/// Visibility toggles for basemap, GIS vector layers, NWS alerts, and HUD widgets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OverlaySettings {
    pub show_basemap: bool,
    pub show_us_states: bool,
    pub show_cities: bool,
    pub show_sites: bool,
    pub show_warnings: bool,
    pub show_range_rings: bool,
    pub show_detections: bool,
    pub show_rotation_tracks: bool,
    pub show_mping: bool,
    pub show_inspector: bool,
    pub show_colorbar: bool,
}

impl Default for OverlaySettings {
    fn default() -> Self {
        Self {
            show_basemap: true,
            show_us_states: true,
            show_cities: true,
            show_sites: true,
            show_warnings: true,
            show_range_rings: true,
            show_detections: true,
            show_rotation_tracks: true,
            show_mping: true,
            show_inspector: true,
            show_colorbar: true,
        }
    }
}

/// State for the AWS NEXRAD Level II Historical Archive Browser modal.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchiveModalState {
    pub open: bool,
    pub site_input: String,
    pub date_input: String,
    pub start_hhmm: String,
    pub end_hhmm: String,
    pub max_frames: usize,
    pub selected_preset: Option<usize>,
}

impl Default for ArchiveModalState {
    fn default() -> Self {
        Self {
            open: false,
            site_input: "KTLX".to_owned(),
            date_input: "2013-05-20".to_owned(),
            start_hhmm: "19:45".to_owned(),
            end_hhmm: "21:00".to_owned(),
            max_frames: 120,
            selected_preset: None,
        }
    }
}

/// State for the global NEXRAD / TDWR / International Radar Site Picker modal.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SitePickerState {
    pub open: bool,
    pub query: String,
    /// Network filter: `0 = All`, `1 = WSR-88D`, `2 = TDWR`, `3 = Intl`.
    pub filter_network: u8,
}

/// Complete mutable UI state for the RecastScope Pro workstation.
#[derive(Clone, Debug)]
pub struct UiState {
    pub layout: PaneLayout,
    pub compare_mode: CompareMode,
    pub verify_report: Option<rs_arwen::storm_verify::PairVerificationReport>,
    pub compare_swipe_pos: f32,
    pub compare_obs_product: Product,
    pub compare_sim_product: Product,
    pub pane_products: [Product; 4],
    pub active_pane: usize,
    pub target_tilt_deg: f32,
    pub render_mode: RenderMode,
    pub renderer_user_selected: bool,
    pub smooth_bilinear: bool,
    pub dealias_enabled: bool,
    pub radar_opacity: f32,
    pub storm_motion: StormMotion,
    pub camera: MercatorCamera,
    pub view_mode: ViewMode,
    pub camera_3d: Camera3D,
    pub volume_3d_params: Volume3DParams,
    pub rhi_open: bool,
    pub rhi_drawing: bool,
    pub rhi_line: Option<CrossSectionLine>,
    pub rhi_params: CrossSectionParams,
    pub arwen_modal_open: bool,
    pub arwen_config: ArwenRunConfig,
    pub last_da_increments: Option<rs_arwen::flash_da_engine::FlashDaIncrements2D>,
    pub da_hud_open: bool,
    pub rapid_cycle_metrics: rs_arwen::RapidCycleMetrics,
    pub active_tactical_layer: Option<rs_arwen::TacticalRasterLayer>,
    pub barnes_status: Option<String>,
    pub disk_reclaimed_mb: f32,
    pub meso: MesoOverlaySettings,
    pub meso_bar_open: bool,
    pub show_storm_cones: bool,
    pub show_boundaries: bool,
    pub show_dualpol_badges: bool,
    pub dualpol_report: rs_arwen::DualPolNowcastReport,
    pub tracked_cells: Vec<rs_arwen::TrackedStormCell>,
    pub detected_boundaries: Vec<rs_arwen::MesoscaleBoundary>,
    pub sounding_open: bool,
    pub active_sounding: Option<SoundingProfile>,
    pub sharppyrs_open: bool,
    pub active_sharp_analysis: Option<rs_core::SharpSoundingAnalysis>,
    pub sharp_ui_state: crate::sharppyrs_ui::SharpUiState,
    pub meteogram_open: bool,
    pub active_meteogram: Option<crate::meteogram::PointMeteogram>,
    pub playing: bool,
    pub loop_mode: LoopMode,
    pub loop_dir_forward: bool,
    pub playback_fps: f32,
    pub current_frame_idx: usize,
    pub feed_mode: DataFeedMode,
    pub current_site_id: String,
    pub overlays: OverlaySettings,
    pub ruler: RulerState,
    pub hover_lat_lon: Option<(f64, f64)>,
    pub cursor_probe_enabled: bool,
    pub show_right_drawer: bool,
    pub command_palette: crate::command_palette::CommandPaletteState,
    pub site_picker: SitePickerState,
    pub archive_modal: ArchiveModalState,
    pub onboarding: crate::onboarding::OnboardingState,
    pub selected_alert_id: Option<String>,
    pub local_path_input: String,
    pub status_banner: String,
    pub loading_progress: Option<(usize, usize, String)>,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            layout: PaneLayout::Single,
            compare_mode: CompareMode::Off,
            verify_report: None,
            compare_swipe_pos: 0.5,
            compare_obs_product: Product::Reflectivity,
            compare_sim_product: Product::CompositeReflectivity,
            pane_products: Product::QUAD_DEFAULTS,
            active_pane: 0,
            target_tilt_deg: 0.5,
            render_mode: RenderMode::CudaPtx,
            renderer_user_selected: false,
            smooth_bilinear: false,
            dealias_enabled: false,
            radar_opacity: 0.90,
            storm_motion: StormMotion::default(),
            camera: MercatorCamera::default(),
            view_mode: ViewMode::Map2D,
            camera_3d: Camera3D::default(),
            volume_3d_params: Volume3DParams::default(),
            rhi_open: false,
            rhi_drawing: false,
            rhi_line: None,
            rhi_params: CrossSectionParams::default(),
            arwen_modal_open: false,
            arwen_config: ArwenRunConfig::default(),
            last_da_increments: None,
            da_hud_open: false,
            rapid_cycle_metrics: Default::default(),
            active_tactical_layer: None,
            barnes_status: None,
            disk_reclaimed_mb: 0.0,
            meso: MesoOverlaySettings::default(),
            meso_bar_open: false,
            show_storm_cones: true,
            show_boundaries: true,
            show_dualpol_badges: true,
            dualpol_report: Default::default(),
            tracked_cells: Vec::new(),
            detected_boundaries: Vec::new(),
            sounding_open: false,
            active_sounding: None,
            sharppyrs_open: false,
            active_sharp_analysis: None,
            sharp_ui_state: Default::default(),
            meteogram_open: false,
            active_meteogram: None,
            playing: false,
            loop_mode: LoopMode::Forward,
            loop_dir_forward: true,
            playback_fps: 15.0,
            current_frame_idx: 0,
            feed_mode: DataFeedMode::Archive,
            current_site_id: "KTLX".to_owned(),
            overlays: OverlaySettings::default(),
            ruler: RulerState::default(),
            hover_lat_lon: None,
            cursor_probe_enabled: true,
            show_right_drawer: false,
            command_palette: Default::default(),
            site_picker: SitePickerState::default(),
            archive_modal: ArchiveModalState::default(),
            onboarding: Default::default(),
            selected_alert_id: None,
            local_path_input: String::new(),
            status_banner: "Ready — VibeRadarIO".to_owned(),
            loading_progress: None,
        }
    }
}

impl UiState {
    pub fn comparing(&self) -> bool {
        self.compare_mode != CompareMode::Off
    }

    pub fn toggle_compare_mode(&mut self) {
        if self.comparing() {
            self.set_layout(self.layout);
        } else {
            self.compare_mode = CompareMode::SideBySide;
            self.active_pane = self.active_pane.min(1);
            self.view_mode = ViewMode::Map2D;
        }
    }

    pub fn set_layout(&mut self, layout: PaneLayout) {
        self.compare_mode = CompareMode::Off;
        self.verify_report = None;
        self.layout = layout;
        self.active_pane = self.active_pane.min(layout.pane_count() - 1);
    }

    pub fn pane_count(&self) -> usize {
        if self.comparing() {
            2
        } else {
            self.layout.pane_count()
        }
    }

    pub fn pane_product(&self, idx: usize) -> Product {
        match (self.comparing(), idx) {
            (true, 0) => self.compare_obs_product,
            (true, _) => self.compare_sim_product,
            _ => self.pane_products[idx.min(self.pane_products.len() - 1)],
        }
    }

    pub fn toggle_renderer(&mut self) {
        self.renderer_user_selected = true;
        self.render_mode = match self.render_mode {
            RenderMode::CudaPtx => RenderMode::CpuRayon,
            RenderMode::CpuRayon => RenderMode::CudaPtx,
        };
    }

    pub fn toggle_meso(&mut self, has_grid: bool) {
        self.meso_bar_open = !self.meso_bar_open;
        if !self.meso_bar_open {
            self.set_sounding_mode(false);
        }
        if has_grid {
            self.meso.enabled = self.meso_bar_open;
        }
    }

    pub fn set_sounding_mode(&mut self, active: bool) {
        self.meso.sounding_click_mode = active;
        if active {
            self.rhi_drawing = false;
            self.ruler = RulerState::default();
            self.meso_bar_open = true;
            if self.view_mode == ViewMode::Volume3D {
                self.view_mode = ViewMode::Split2D3D;
            }
        }
    }

    pub fn begin_rhi_line(&mut self) {
        self.meso.sounding_click_mode = false;
        self.rhi_open = true;
        self.rhi_drawing = true;
        self.ruler = RulerState::default();
        if self.view_mode == ViewMode::Volume3D {
            self.view_mode = ViewMode::Split2D3D;
        }
    }

    pub fn close_rhi(&mut self) {
        self.rhi_open = false;
        self.rhi_drawing = false;
    }

    pub fn toggle_ruler(&mut self) {
        self.meso.sounding_click_mode = false;
        self.rhi_drawing = false;
        self.ruler.active = !self.ruler.active;
        if !self.ruler.active {
            self.ruler.clear();
        }
    }

    /// Product currently selected in the focused pane.
    #[inline]
    pub fn active_product(&self) -> Product {
        self.pane_product(self.active_pane)
    }

    /// Assign a product to the focused pane.
    #[inline]
    pub fn set_active_product(&mut self, product: Product) {
        let idx = self.active_pane.min(self.pane_products.len() - 1);
        match (self.comparing(), idx) {
            (true, 0) => self.compare_obs_product = product,
            (true, _) => self.compare_sim_product = product,
            _ => self.pane_products[idx] = product,
        }
    }

    /// Clamped playback FPS in `1.0..=120.0`.
    #[inline]
    pub fn clamped_fps(&self) -> f32 {
        self.playback_fps.clamp(1.0, 120.0)
    }

    /// Advance `current_frame_idx` by one playback step according to `loop_mode`.
    pub fn step_playback(&mut self, total_frames: usize) {
        if total_frames <= 1 {
            self.current_frame_idx = 0;
            return;
        }
        let last = total_frames - 1;
        match self.loop_mode {
            LoopMode::Forward => {
                self.current_frame_idx = if self.current_frame_idx >= last {
                    0
                } else {
                    self.current_frame_idx + 1
                };
            }
            LoopMode::Rock => {
                if self.loop_dir_forward {
                    if self.current_frame_idx >= last {
                        self.loop_dir_forward = false;
                        self.current_frame_idx = last.saturating_sub(1);
                    } else {
                        self.current_frame_idx += 1;
                    }
                } else if self.current_frame_idx == 0 {
                    self.loop_dir_forward = true;
                    self.current_frame_idx = 1.min(last);
                } else {
                    self.current_frame_idx -= 1;
                }
            }
        }
    }

    /// Step one frame backward (wrapping cleanly).
    pub fn step_prev(&mut self, total_frames: usize) {
        if total_frames <= 1 {
            self.current_frame_idx = 0;
            return;
        }
        self.current_frame_idx = if self.current_frame_idx == 0 {
            total_frames - 1
        } else {
            self.current_frame_idx - 1
        };
    }

    /// Step one frame forward (wrapping cleanly).
    pub fn step_next(&mut self, total_frames: usize) {
        if total_frames <= 1 {
            self.current_frame_idx = 0;
            return;
        }
        self.current_frame_idx = (self.current_frame_idx + 1) % total_frames;
    }
}

/// Command queue emitted by toolbars, modals, and viewport interactions for the app engine to handle.
#[derive(Clone, Debug, PartialEq)]
pub enum UiCommand {
    SelectSite(String),
    FetchLiveNow,
    FetchMatchingObsForSim,
    FetchRecentLoop(usize),
    FetchArchiveWindow {
        site_id: String,
        date_ymd: String,
        start_hhmm: String,
        end_hhmm: String,
        max_frames: usize,
    },
    LoadLocalDir(String),
    CancelLoading,
    RefreshWarnings,
    StartArwenSim,
    LaunchFlashDaNowcast,
    TriggerRapidDaCycle,
    RefreshBarnesSurface,
    PurgeArwenDiskCache,
    StopArwenSim,
    ProbeArwenEnv,
    InstallArwenFullStack,
    InstallArwenGpuwm,
    RunArwenSetup,
    DownloadWpsGeog,
    CancelArwenBootstrap,
    ProbeSoundingAt(f64, f64),
    ClearSounding,
    FetchNearestRaob,
    FetchRaobStation(String),
    OpenSharpPyRs,
    ComputeMeteogramAt(f64, f64),
    ExportCurrentFrameNc,
    ExportSnapshotPng,
    ExportNowcastLoopApng,
    RefreshMping,
    CopyText(String),
    PreloadAllToVram,
    ClearVramCache,
    RecenterOnSite,
    ResetZoom,
    JumpToFrame(usize),
}

pub use UiCommand as UiAction;
