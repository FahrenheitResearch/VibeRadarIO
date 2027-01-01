//! Core RecastScope Pro runtime engine coordinating the 6,000-frame polar ring,
//! live CUDA PTX / CPU Rayon backend switching, per-pane GPU texture caching,
//! async background data ingest, RTX VRAM preloading, and signature detection.

use std::collections::{HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDate, NaiveTime, Utc};
use rayon::prelude::*;
use rs_arwen::barnes_oi::{BarnesConfig, SurfaceStationOb, run_barnes_surface_analysis};
use rs_arwen::cleanup::{
    CleanupPolicy, prune_ingested_wrfout, purge_run_dir, sweep_stale_arwen_runs,
};
use rs_arwen::flash_da_engine::{
    DaGpuIncrements, FlashDaCycleOutput, FlashDaGpuAccelerator, run_flash_da_cycle,
};
use rs_arwen::{ArwenInstallTask, RapidRefreshScheduler, TacticalRasterLayer, WrfFullState3D};
use rs_core::{
    ArwenBootstrapStatus, ArwenLaunchMode, ArwenRunConfig, ArwenStatus, BackendTelemetry, Camera3D,
    CompactFrame, CrossSectionLine, CrossSectionParams, DetectionMarker, FrameRing, MercatorCamera,
    MesoField, MesoGrid2D, Product, RenderMode, RenderParams, RotationTrackPoint, ViewportBounds,
    Volume3DParams,
};
use rs_cuda::CudaEngine;
use rs_ingest::{IngestError, SiteNetwork};
use rs_map::{AlertManager, BasemapStyle, TileManager, VectorTileManager};

use crate::crash_guard::guard_ui_pass;
use crate::loop_export::{self, ExportFrame};
use crate::state::{DataFeedMode, UiAction, UiCommand, UiState};
use crate::toasts::ToastKind;

/// Maximum number of compact radar volumes held simultaneously in system RAM.
pub const FRAME_RING_CAPACITY: usize = 6000;

/// Optional override path for a local seed volume via `VIBERADARIO_SEED_FILE`.
const SEED_ENV_VAR: &str = "VIBERADARIO_SEED_FILE";

/// Interval between quiet background live-chunk polls when in `DataFeedMode::Live`.
const LIVE_POLL_INTERVAL: Duration = Duration::from_secs(20);

/// Default fallback coordinates (KTLX Norman, OK).
const DEFAULT_SITE_ID: &str = "KTLX";
const DEFAULT_SITE_LAT: f64 = 35.3331;
const DEFAULT_SITE_LON: f64 = -97.2778;

struct CudaFlashDaAdapter<'a>(&'a CudaEngine);

impl FlashDaGpuAccelerator for CudaFlashDaAdapter<'_> {
    fn cressman_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        obs: &[rs_arwen::RadarSuperOb],
        radius_h: f32,
        radius_z: f32,
    ) -> Result<DaGpuIncrements, String> {
        let started = Instant::now();
        let packed: Vec<_> = obs
            .iter()
            .map(|o| rs_cuda::GpuSuperOb {
                ix: o.ix,
                iy: o.iy,
                iz: o.iz,
                innov: o.innovation,
                inv_err_var: o.obs_err_var.recip(),
                beam_ux: o.beam_ux,
                beam_uy: o.beam_uy,
                kind: o.kind,
            })
            .collect();
        let mut out = self
            .0
            .run_flash_da_cressman_3d(nx, ny, nz, &packed, radius_h, radius_z)
            .map_err(|err| err.to_string())?;
        Ok(DaGpuIncrements {
            refl_inc: std::mem::take(&mut out.refl_inc),
            u_inc: std::mem::take(&mut out.u_inc),
            v_inc: std::mem::take(&mut out.v_inc),
            clear_mask: std::mem::take(&mut out.clear_mask),
            elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
            peak_vram_mb: self.0.flash_da_peak_vram_mb(),
        })
    }

    fn damp_divergence_3d(
        &self,
        nx: usize,
        ny: usize,
        nz: usize,
        dx_m: f32,
        dz_m: f32,
        u_inc: &mut [f32],
        v_inc: &mut [f32],
        w_inc: &mut [f32],
        iters: u32,
    ) -> Result<f32, String> {
        self.0
            .damp_flash_da_divergence_3d(nx, ny, nz, dx_m, dz_m, u_inc, v_inc, w_inc, iters)
            .map(|us| (us / 1000.0) as f32)
            .map_err(|err| err.to_string())
    }
}

/// Cache key uniquely identifying the rendered output of a single radar pane.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RenderCacheKey {
    pub frame_id: u64,
    pub sweep_idx: usize,
    pub product: Product,
    pub render_mode: RenderMode,
    pub smooth_bilinear: bool,
    pub dealias: bool,
    pub opacity_u8: u8,
    pub storm_u_q: i32,
    pub storm_v_q: i32,
    pub width: u32,
    pub height: u32,
    pub cam_lat_q: i64,
    pub cam_lon_q: i64,
    pub cam_zoom_q: i64,
}

/// Cached GPU texture and exact geographic bounds for a rendered radar pane.
pub struct PaneTextureSlot {
    pub texture: egui::TextureHandle,
    pub bounds: ViewportBounds,
    pub sweep_tilt_deg: Option<f32>,
    pub sweep_nyquist_mps: Option<f32>,
    pub cache_key: RenderCacheKey,
}

/// Asynchronous events sent from background ingest / VRAM preload workers back to the UI thread.
enum EngineEvent {
    ObsCompareFrame(Arc<CompactFrame>),
    ObsCompareDone(Result<String, String>),
    ReplaceFrames {
        frames: Vec<Arc<CompactFrame>>,
        status: String,
        focus_site: bool,
        jump_to_last: bool,
    },
    PushFrame {
        frame: Arc<CompactFrame>,
        progress: Option<(usize, usize, String)>,
        jump_to_new: bool,
        clear_ring_first: bool,
    },
    Progress(usize, usize, String),
    Finished {
        status: String,
    },
    Warning(String),
    Error(String),
    ArwenScan {
        frame: Arc<CompactFrame>,
        analysis: Option<Analysis>,
        lead: f32,
    },
    ArwenNowcast {
        frames: Vec<CompactFrame>,
        base: DateTime<Utc>,
        elapsed_ms: f32,
        standalone: bool,
    },
    FlashDaStage(String),
    FlashDaComplete {
        output: Box<FlashDaCycleOutput>,
        base: DateTime<Utc>,
        standalone: bool,
        rapid: Option<Box<rs_arwen::RapidCycleMetrics>>,
    },
    RapidFailed(String),
    ArwenExported(usize),
    ArwenProgress(String, String),
    RadarDaProgress(rs_arwen::RadarDaProgress),
    ArwenMessage(String),
    ArwenStopped(Result<(), String>),
}

#[derive(Clone, Copy, PartialEq)]
struct TrackKey {
    count: usize,
    first: u64,
    last: u64,
    tilt: f32,
}

// These jobs are independent of feed changes and have their own event channel.
enum BackgroundResult {
    Warning(String),
    SharpAnalysis(u64, Result<Box<rs_core::SharpSoundingAnalysis>, String>),
    Reclaimed(u64),
    Barnes(u64, Result<BarnesAnalysis, String>),
    CudaReady(Result<Arc<CudaEngine>, String>),
    Tracks(TrackKey, Result<Vec<RotationTrackPoint>, String>),
    Probe(u64, Result<Box<ArwenBootstrapStatus>, String>),
    InstallProgress(String, f32),
    Installed(Result<String, String>),
    Export(Result<PathBuf, String>),
    ImageSaved(Result<(PathBuf, usize), String>),
}

// Route both OS thread creation failures and unwinds through each job's
// normal completion channel so pending flags and progress indicators recover.
fn spawn_worker<E: Send + 'static>(
    name: &'static str,
    ctx: &egui::Context,
    tx: &Sender<E>,
    failure: impl Fn(String) -> E + Copy + Send + 'static,
    work: impl FnOnce() + Send + 'static,
) -> Option<thread::JoinHandle<()>> {
    let errors = tx.clone();
    let repaint = ctx.clone();
    let spawned = thread::Builder::new().name(name.into()).spawn(move || {
        if catch_unwind(AssertUnwindSafe(work)).is_err() {
            let _ = errors.send(failure(format!("{name} stopped unexpectedly")));
            repaint.request_repaint();
        }
    });
    match spawned {
        Ok(handle) => Some(handle),
        Err(err) => {
            let _ = tx.send(failure(format!("Could not start {name}: {err}")));
            ctx.request_repaint();
            None
        }
    }
}

fn valid_rgba(width: u32, height: u32, rgba: &[u8]) -> bool {
    width > 0
        && height > 0
        && (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            == Some(rgba.len())
}

fn update_texture(
    ctx: &egui::Context,
    texture: &mut Option<egui::TextureHandle>,
    name: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) {
    if !valid_rgba(width, height, rgba) {
        *texture = None;
        return;
    }
    let image = egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], rgba);
    if let Some(handle) = texture {
        handle.set(image, egui::TextureOptions::LINEAR);
    } else {
        *texture = Some(ctx.load_texture(name, image, egui::TextureOptions::LINEAR));
    }
}

type Analysis = (Arc<MesoGrid2D>, Arc<WrfFullState3D>);
type BarnesAnalysis = (Arc<MesoGrid2D>, String, Vec<SurfaceStationOb>);

/// This receiver is independent of the running feed. Replacing it also discards
/// queued results from a superseded window, even if a download is still in flight.
struct ObsRequest {
    rx: Receiver<EngineEvent>,
    cancel: Arc<AtomicBool>,
    received: bool,
    live: bool,
}

impl Drop for ObsRequest {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

enum ObsWindow {
    Live,
    Archive(DateTime<Utc>, DateTime<Utc>),
}

impl ObsWindow {
    fn for_sim(sim: &FrameRing, cfg: &ArwenRunConfig) -> Result<(String, Self), String> {
        let frames = sim.frames();
        let site = frames
            .first()
            .map(|f| f.site_id.trim())
            .filter(|id| !id.is_empty())
            .unwrap_or(cfg.site_id.trim());
        if site.is_empty() {
            return Err("Choose a NEXRAD site in ArWen Studio".into());
        }
        let site = rs_ingest::find_site(site)
            .map(|s| s.code.clone())
            .unwrap_or_else(|| site.to_ascii_uppercase());
        let cycle = cfg.reanalysis_cycle_utc.trim();
        let window = if let (Some(first), Some(last)) = (frames.first(), frames.last()) {
            let pad = chrono::Duration::minutes(15);
            Self::Archive(
                first
                    .timestamp_utc
                    .checked_sub_signed(pad)
                    .ok_or("Invalid first scan time")?,
                last.timestamp_utc
                    .checked_add_signed(pad)
                    .ok_or("Invalid last scan time")?,
            )
        } else if cycle.eq_ignore_ascii_case("latest") {
            Self::Live
        } else {
            let start = chrono::NaiveDateTime::parse_from_str(cycle, "%Y-%m-%d %H:%MZ")
                .map_err(|_| "Enter the ArWen cycle as YYYY-MM-DD HH:MMZ")?
                .and_utc();
            let duration =
                chrono::Duration::try_seconds((cfg.duration_hours * 3600.0).round() as i64)
                    .filter(|d| *d > chrono::Duration::zero())
                    .ok_or("Invalid ArWen duration")?;
            Self::Archive(
                start,
                start
                    .checked_add_signed(duration)
                    .ok_or("Invalid ArWen window")?,
            )
        };
        Ok((site, window))
    }
}

#[derive(Clone, Copy, PartialEq)]
struct MesoCacheKey {
    grid_id: u64,
    camera: MercatorCamera,
    size: (u32, u32),
    backend: RenderMode,
    fill: Option<MesoField>,
    opacity: f32,
    contour: Option<MesoField>,
    barbs: bool,
}

// Move completed overlays between the active UI and a bounded replay cache.
// Only the small analysis results survive scrubbing, never the source volumes.
struct OverlayCache<K, T> {
    active: Option<K>,
    recent: VecDeque<(K, T)>,
}

impl<K: Eq, T: Default> OverlayCache<K, T> {
    fn new() -> Self {
        Self {
            active: None,
            recent: VecDeque::new(),
        }
    }

    /// Return true only when the new selection needs to be computed.
    fn select(&mut self, key: Option<K>, displayed: &mut T) -> bool {
        if self.active == key {
            if key.is_none() {
                *displayed = T::default();
            }
            return false;
        }
        let Some(key) = key else {
            self.active = None;
            self.recent.clear();
            *displayed = T::default();
            return false;
        };
        let cached = self
            .recent
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|i| self.recent.remove(i));
        if let Some(old) = self.active.replace(key) {
            self.recent.push_front((old, std::mem::take(displayed)));
            self.recent.truncate(32);
        }
        if let Some((_, values)) = cached {
            *displayed = values;
            false
        } else {
            true
        }
    }
}

#[derive(PartialEq, Eq)]
struct StormWindow {
    count: usize,
    // Include each source ID so a replaced or evicted scan cannot leave stale tracks.
    ids: [Option<u64>; 6],
}

struct AtomicFlagGuard(Arc<AtomicBool>);

impl Drop for AtomicFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Central runtime engine driving rendering, frame management, live/archive/local ingest,
/// basemap tiles, NWS warnings, CUDA VRAM preloading, and severe-weather signature detection.
pub struct RadarEngine {
    pub ring: FrameRing,
    pub obs_ring: FrameRing,
    pub sim_ring: FrameRing,
    obs_request: Option<ObsRequest>,
    // Keep 2D fields for scrubbing, but only one full 3D sounding volume.
    sim_grids: VecDeque<(u64, Arc<MesoGrid2D>)>,
    pub cuda: Option<Arc<CudaEngine>>,
    pub cuda_init_error: Option<String>,
    pub tile_manager: Arc<TileManager>,
    pub vector_tile_manager: Arc<VectorTileManager>,
    pub alert_manager: Arc<AlertManager>,
    pub mping_manager: Arc<rs_map::MpingManager>,
    pub rotation_tracks: Vec<RotationTrackPoint>,
    toast_queue: Vec<(ToastKind, String, Option<String>)>,
    sharp_generation: u64,
    storms: OverlayCache<StormWindow, Vec<rs_arwen::TrackedStormCell>>,
    boundaries: OverlayCache<u64, Vec<rs_arwen::MesoscaleBoundary>>,
    dualpol: OverlayCache<(u64, i32), rs_arwen::DualPolNowcastReport>,
    track_key: Option<TrackKey>,
    tracks_pending: bool,
    pub arwen_status: ArwenStatus,
    progress_tracker: rs_arwen::progress::SimProgressTracker,
    showing_nowcast: bool,
    da_leads: HashSet<u64>,
    arwen_cancel: Option<Arc<AtomicBool>>,
    arwen_worker: Option<thread::JoinHandle<()>>,
    bootstrap_cancel: Option<Arc<AtomicBool>>,
    bootstrap_worker: Option<thread::JoinHandle<()>>,
    probe_generation: u64,
    pub current_meso_grid: Option<Arc<MesoGrid2D>>,
    barnes_generation: u64,
    barnes_active: bool,
    surface_obs: Vec<SurfaceStationOb>,
    rapid_scheduler: RapidRefreshScheduler,
    rapid_pending: bool,
    current_wrf_state: Option<Arc<WrfFullState3D>>,
    da_bounds: Option<ViewportBounds>,
    tactical_raster_texture: Option<egui::TextureHandle>,
    tactical_bounds: Option<ViewportBounds>,
    tactical_key: Option<(TacticalRasterLayer, u32)>,
    meso_texture: Option<egui::TextureHandle>,
    meso_cache_key: Option<MesoCacheKey>,
    pub meso_contours: Vec<(f32, Vec<(f64, f64)>)>,
    pub meso_barbs: Vec<(f64, f64, f32, f32)>,
    pub last_meso_us: f64,
    background_tx: Sender<BackgroundResult>,
    background_rx: Receiver<BackgroundResult>,
    pub basemap_style: BasemapStyle,
    pub pane_slots: [Option<PaneTextureSlot>; 4],
    cpu_vol3d_cache: rs_cpu::CpuVolume3dCache,
    vol3d_texture: Option<egui::TextureHandle>,
    vol3d_cache_key: Option<(u64, RenderMode, Camera3D, Volume3DParams)>,
    pub last_vol3d_us: f64,
    pub last_vol3d_cuda: bool,
    rhi_texture: Option<egui::TextureHandle>,
    rhi_cache_key: Option<(u64, RenderMode, CrossSectionLine, CrossSectionParams)>,
    last_rhi_rgba: Vec<u8>,
    last_rhi_dims: (u32, u32),
    pub last_rhi_us: f64,
    pub last_rhi_cuda: bool,
    pub detections: Vec<DetectionMarker>,
    detection_cache_key: Option<(u64, i32, RenderMode)>,
    last_cpu_render_us: f64,
    last_cpu_detect_us: f64,
    active_cancel: Option<Arc<AtomicBool>>,
    rx_events: Receiver<EngineEvent>,
    tx_events: Sender<EngineEvent>,
    last_live_poll: Instant,
    reusable_rgba: Vec<u8>,
    live_poll_in_flight: Arc<AtomicBool>,
    auto_play_armed: bool,
    repaint_ctx: egui::Context,
}

/// Overlap cached Level II decoding with native window and graphics setup.
#[derive(Default)]
pub struct ShowcaseCache {
    first: Option<Arc<CompactFrame>>,
    remaining: std::vec::IntoIter<PathBuf>,
}

impl ShowcaseCache {
    pub fn prefetch() -> thread::JoinHandle<Self> {
        thread::spawn(|| {
            let cache = rs_ingest::default_cache_dir().join("level2/KTLX");
            let mut paths: Vec<_> = cache
                .read_dir()
                .into_iter()
                .flatten()
                .flatten()
                .map(|entry| entry.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|name| name.to_str())
                        .and_then(|name| name.strip_prefix("KTLX20130520_"))
                        .and_then(|suffix| suffix.get(..6))
                        .is_some_and(|time| ("192000"..="210000").contains(&time))
                })
                .collect();
            paths.sort();
            let mut remaining = paths.into_iter();
            let first = remaining.find_map(|path| Self::load(&path));
            Self { first, remaining }
        })
    }

    fn window() -> Result<(DateTime<Utc>, DateTime<Utc>), String> {
        // Ingest keeps the latest N scans. Include the Moore preset plus
        // 25 minutes of development, even with a full day of scans on disk.
        parse_archive_window_utc("2013-05-20", "19:20", "21:00")
    }

    fn load(path: &Path) -> Option<Arc<CompactFrame>> {
        // Skip a damaged cached volume without aborting the remaining loop.
        let frame = catch_unwind(|| rs_ingest::load_local_file(path))
            .ok()?
            .ok()?;
        let (start, end) = Self::window().ok()?;
        (frame.site_id == "KTLX" && (start..=end).contains(&frame.timestamp_utc)).then_some(frame)
    }
}

impl RadarEngine {
    pub fn take_toast_events(&mut self) -> Vec<(ToastKind, String, Option<String>)> {
        std::mem::take(&mut self.toast_queue)
    }

    fn toast(&mut self, kind: ToastKind, title: &str, detail: impl Into<String>) {
        self.toast_queue
            .push((kind, title.into(), Some(detail.into())));
    }

    /// Start with a real local volume if configured, otherwise wait for archive ingest.
    pub fn new(state: &mut UiState, repaint_ctx: egui::Context) -> Self {
        state.render_mode = RenderMode::CpuRayon;
        let (background_tx, background_rx) = mpsc::channel();
        let tx = background_tx.clone();
        let ctx = repaint_ctx.clone();
        spawn_worker(
            "rs-cuda-init",
            &repaint_ctx,
            &background_tx,
            |err| BackgroundResult::CudaReady(Err(err)),
            move || {
                let result = CudaEngine::try_init()
                    .map(Arc::new)
                    .map_err(|e| e.to_string());
                let _ = tx.send(BackgroundResult::CudaReady(result));
                ctx.request_repaint();
            },
        );

        let tiles_cache_dir = rs_ingest::default_cache_dir().join("tiles");
        let tile_manager = Arc::new(TileManager::new(tiles_cache_dir.clone()));
        {
            let ctx_tiles = repaint_ctx.clone();
            tile_manager.set_repaint_callback(Arc::new(move || {
                ctx_tiles.request_repaint();
            }));
        }

        let vector_tile_manager = Arc::new(VectorTileManager::new(tiles_cache_dir));
        {
            let ctx_vtiles = repaint_ctx.clone();
            vector_tile_manager.set_repaint_callback(Arc::new(move || {
                ctx_vtiles.request_repaint();
            }));
        }

        let alert_manager = Arc::new(AlertManager::new());
        {
            let ctx_alerts = repaint_ctx.clone();
            alert_manager.refresh_async(Some(Arc::new(move || {
                ctx_alerts.request_repaint();
            })));
        }

        let mut ring = FrameRing::new(FRAME_RING_CAPACITY);
        let mut obs_ring = FrameRing::new(FRAME_RING_CAPACITY);
        let env_seed = std::env::var(SEED_ENV_VAR).ok();
        if let Some(ref p) = env_seed
            && Path::new(p).is_file()
            && let Ok(Ok(frame)) = catch_unwind(|| rs_ingest::load_local_file(Path::new(p)))
        {
            state.current_site_id = frame.site_id.clone();
            state.feed_mode = DataFeedMode::Local;
            state.camera.focus_site(frame.site_lat, frame.site_lon, 7.8);
            state.status_banner = format!(
                "Loaded local seed ({} {})",
                frame.site_id,
                frame.timestamp_utc.format("%Y-%m-%d %H:%MZ"),
            );
            obs_ring.push_chronological(frame.clone());
            ring.push_chronological(frame);
        } else {
            state.current_site_id = DEFAULT_SITE_ID.into();
            state.feed_mode = DataFeedMode::Archive;
            state
                .camera
                .focus_site(DEFAULT_SITE_LAT, DEFAULT_SITE_LON, 7.8);
            state.status_banner = "Waiting for KTLX Level II volumes".into();
        }
        state.current_frame_idx = 0;

        let (tx_events, rx_events) = mpsc::channel();

        let bootstrap = rs_arwen::quick_probe_arwen_bootstrap(&state.arwen_config.geog_root);
        let mut engine = Self {
            mping_manager: Arc::new(rs_map::MpingManager::new()),
            rotation_tracks: Vec::new(),
            toast_queue: Vec::new(),
            sharp_generation: 0,
            storms: OverlayCache::new(),
            boundaries: OverlayCache::new(),
            dualpol: OverlayCache::new(),
            track_key: None,
            tracks_pending: false,
            arwen_status: ArwenStatus {
                external_gpuwm_detected: bootstrap.gpuwm_ok,
                external_gpuwm_info: bootstrap.gpuwm_info.clone(),
                bootstrap,
                ..Default::default()
            },
            progress_tracker: Default::default(),
            showing_nowcast: false,
            da_leads: HashSet::new(),
            arwen_cancel: None,
            arwen_worker: None,
            bootstrap_cancel: None,
            bootstrap_worker: None,
            probe_generation: 0,
            current_meso_grid: None,
            barnes_generation: 0,
            barnes_active: false,
            surface_obs: Vec::new(),
            rapid_scheduler: RapidRefreshScheduler::default(),
            rapid_pending: false,
            current_wrf_state: None,
            da_bounds: None,
            tactical_raster_texture: None,
            tactical_bounds: None,
            tactical_key: None,
            meso_texture: None,
            meso_cache_key: None,
            meso_contours: Vec::new(),
            meso_barbs: Vec::new(),
            last_meso_us: 0.0,
            background_tx,
            background_rx,
            ring,
            obs_ring,
            sim_ring: FrameRing::new(FRAME_RING_CAPACITY),
            obs_request: None,
            sim_grids: VecDeque::new(),
            cuda: None,
            cuda_init_error: None,
            tile_manager,
            vector_tile_manager,
            alert_manager,
            basemap_style: BasemapStyle::OpenFreeMapVector,
            pane_slots: [None, None, None, None],
            cpu_vol3d_cache: rs_cpu::CpuVolume3dCache::new(),
            vol3d_texture: None,
            vol3d_cache_key: None,
            last_vol3d_us: 0.0,
            last_vol3d_cuda: false,
            rhi_texture: None,
            rhi_cache_key: None,
            last_rhi_rgba: Vec::new(),
            last_rhi_dims: (0, 0),
            last_rhi_us: 0.0,
            last_rhi_cuda: false,
            detections: Vec::new(),
            detection_cache_key: None,
            last_cpu_render_us: 0.0,
            last_cpu_detect_us: 0.0,
            active_cancel: None,
            rx_events,
            tx_events,
            last_live_poll: Instant::now(),
            reusable_rgba: Vec::new(),
            live_poll_in_flight: Arc::new(AtomicBool::new(false)),
            auto_play_armed: false,
            repaint_ctx,
        };
        // Unit tests must never sweep the user's live cache or temporary runs.
        if !cfg!(test) {
            engine.sweep_arwen_cache(CleanupPolicy::default());
        }
        engine.refresh_mping();
        engine
    }

    /// Stream archived KTLX volumes and reuse the local Level II cache when offline.
    pub fn start_startup_showcase(
        &mut self,
        state: &mut UiState,
        ctx: &egui::Context,
        cache: thread::JoinHandle<ShowcaseCache>,
    ) {
        let (start_utc, end_utc) = match ShowcaseCache::window() {
            Ok(window) => window,
            Err(err) => {
                state.status_banner = err;
                return;
            }
        };
        self.cancel_active_job();
        state.current_site_id = "KTLX".to_owned();
        state.feed_mode = DataFeedMode::Archive;
        state.layout = crate::state::PaneLayout::Dual;
        state.playback_fps = 12.0;
        state.camera.focus_site(35.3331, -97.2778, 7.8);
        self.auto_play_armed = true;

        let max_frames = 24usize.min(self.ring.capacity_limit());
        state.loading_progress = Some((
            0,
            max_frames,
            "KTLX · Listing archived Level II volumes…".to_owned(),
        ));
        state.status_banner = "Moore EF5 · KTLX · 2013-05-20 19:20–21:00 UTC".to_owned();

        let cancel = self.begin_job();
        let tx = self.tx_events.clone();
        let ctx_bg = ctx.clone();

        spawn_worker(
            "rs-startup-showcase",
            &self.repaint_ctx,
            &self.tx_events,
            EngineEvent::Error,
            move || {
                let t0 = Instant::now();
                // Count disk and network scans together. Serialize the first send
                // so an out-of-order callback cannot clear a previously sent scan.
                let published = parking_lot::Mutex::new(HashSet::new());
                let publish = |frame: Arc<CompactFrame>, status: String| {
                    let mut times = published.lock();
                    if cancel.load(Ordering::Relaxed)
                        || times.len() >= max_frames
                        || !times.insert(frame.timestamp_utc)
                    {
                        return;
                    }
                    let done = times.len();
                    let _ = tx.send(EngineEvent::PushFrame {
                        frame,
                        progress: Some((done, max_frames, status)),
                        jump_to_new: done == 1,
                        clear_ring_first: done == 1,
                    });
                    drop(times);
                    ctx_bg.request_repaint();
                };
                let cached = cache.join().unwrap_or_else(|_| {
                    let _ = tx.send(EngineEvent::Warning(
                        "Local preview failed, trying the archive".into(),
                    ));
                    ShowcaseCache::default()
                });
                if let Some(frame) = cached.first {
                    publish(frame, "KTLX · Disk cache".into());
                }
                // Limit simultaneous full-resolution decoder scratch buffers.
                // A complete cache can play without waiting for an S3 listing.
                let load = |path: &PathBuf| {
                    if !cancel.load(Ordering::Relaxed)
                        && published.lock().len() < max_frames
                        && let Some(frame) = ShowcaseCache::load(path)
                    {
                        publish(frame, "KTLX · Disk cache".into());
                    }
                };
                let paths = cached.remaining.as_slice();
                if !paths.is_empty() {
                    if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(4).build() {
                        pool.install(|| paths.par_iter().for_each(load));
                    } else {
                        paths.iter().for_each(load);
                    }
                }
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                // The archive loader creates one decoder per selected object.
                // Limit cold-cache scratch space too, without restricting manual loads.
                let mut start = start_utc;
                while start < end_utc && published.lock().len() < max_frames {
                    let end = start
                        .checked_add_signed(chrono::Duration::minutes(20))
                        .unwrap_or(end_utc)
                        .min(end_utc);
                    let res = rs_ingest::fetch_archive_window_parallel(
                        "KTLX",
                        start,
                        end,
                        5.min(max_frames),
                        None,
                        &cancel,
                        |frame, prog| publish(frame, prog.status),
                    );
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if let Err(err) = res {
                        if published.lock().is_empty() {
                            let _ = tx.send(EngineEvent::Error(format!(
                                "KTLX archive unavailable: {err}"
                            )));
                            ctx_bg.request_repaint();
                            return;
                        }
                        let _ = tx.send(EngineEvent::Warning(format!(
                            "Using available KTLX scans: {err}"
                        )));
                        break;
                    }
                    start = end;
                }
                let count = published.lock().len();
                let secs = t0.elapsed().as_secs_f64();
                let _ = tx.send(EngineEvent::Finished {
                    status: format!("Moore EF5 · {count} KTLX volumes loaded in {secs:.1}s"),
                });
                ctx_bg.request_repaint();
            },
        );
    }

    /// In comparison the simulation is the playback clock, even after a feed switch.
    pub fn timeline(&self, state: &UiState) -> &FrameRing {
        if !state.comparing() {
            &self.ring
        } else if self.sim_ring.is_empty() {
            &self.obs_ring
        } else {
            &self.sim_ring
        }
    }

    pub fn compare_frame_pair(
        &self,
        state: &UiState,
    ) -> (
        Option<Arc<CompactFrame>>,
        Option<Arc<CompactFrame>>,
        Option<f64>,
    ) {
        let active = |ring: &FrameRing| {
            ring.get(state.current_frame_idx.min(ring.len().saturating_sub(1)))
                .cloned()
        };
        let Some(sim) = active(&self.sim_ring) else {
            return (active(&self.obs_ring), None, None);
        };
        // The chronological ring brackets the valid time. Prefer the earlier
        // observation when the two distances are exactly equal.
        let frames = self.obs_ring.frames();
        let i = frames.partition_point(|f| f.timestamp_utc < sim.timestamp_utc);
        let obs = i
            .checked_sub(1)
            .and_then(|prev| frames.get(prev))
            .into_iter()
            .chain(frames.get(i))
            .min_by_key(|f| (sim.timestamp_utc - f.timestamp_utc).abs())
            .cloned();
        let delta = obs
            .as_ref()
            .map(|f| (sim.timestamp_utc - f.timestamp_utc).num_seconds() as f64 / 60.0);
        (obs, Some(sim), delta)
    }

    fn update_verification(&self, state: &mut UiState) {
        if state.comparing()
            && let (Some(obs), Some(sim), _) = self.compare_frame_pair(state)
        {
            if !state.verify_report.as_ref().is_some_and(|report| {
                (report.obs_frame_id, report.sim_frame_id) == (obs.id, sim.id)
            }) {
                // Shared 384 km square at 2 km resolution.
                state.verify_report = guard_ui_pass("compare verification", || {
                    rs_arwen::storm_verify::verify_obs_vs_sim_frames(&obs, &sim, 192, 192.0)
                });
            }
        } else {
            state.verify_report = None;
        }
    }

    /// Pane-specific actions (tilt, RHI, export) follow focus, independently
    /// of the simulation clock used by playback and the model overlays.
    pub fn focused_frame(&self, state: &UiState) -> Option<Arc<CompactFrame>> {
        if !state.comparing() {
            return self.current_frame(state).cloned();
        }
        let (obs, sim, _) = self.compare_frame_pair(state);
        if state.active_pane == 0 { obs } else { sim }
    }

    pub fn fetch_matching_obs_for_sim(&mut self, state: &mut UiState) {
        let (site, window) = match ObsWindow::for_sim(&self.sim_ring, &state.arwen_config) {
            Ok(request) => request,
            Err(message) => {
                self.toast(ToastKind::Warn, "NEXRAD Matching", &message);
                state.status_banner = message;
                return;
            }
        };
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.obs_request = Some(ObsRequest {
            rx,
            cancel: cancel.clone(),
            received: false,
            live: matches!(window, ObsWindow::Live),
        });
        state.status_banner = format!("Matching {site} NEXRAD scans to ArWen…");
        let ctx = self.repaint_ctx.clone();
        spawn_worker(
            "rs-compare-nexrad",
            &self.repaint_ctx,
            &tx.clone(),
            |err| EngineEvent::ObsCompareDone(Err(err)),
            move || {
                let publish = |frame| {
                    if !cancel.load(Ordering::Acquire) {
                        let _ = tx.send(EngineEvent::ObsCompareFrame(frame));
                        ctx.request_repaint();
                    }
                };
                let result = match window {
                    ObsWindow::Archive(start, end) => rs_ingest::fetch_archive_window_parallel(
                        &site,
                        start,
                        end,
                        60,
                        None,
                        &cancel,
                        |frame, _| publish(frame),
                    )
                    .map(|frames| frames.len()),
                    ObsWindow::Live => {
                        let live = match rs_ingest::find_site(&site) {
                            Some(s) => rs_ingest::fetch_live_site(s, None),
                            None => rs_ingest::fetch_live_us_latest(&site, None),
                        };
                        live.map(|frame| {
                            publish(frame);
                            1
                        })
                    }
                };
                let status = match result {
                    Ok(n) => Ok(format!("{site} · {n} matching NEXRAD scans")),
                    Err(err) => Err(format!("Could not match {site} NEXRAD scans: {err}")),
                };
                let _ = tx.send(EngineEvent::ObsCompareDone(status));
                ctx.request_repaint();
            },
        );
    }

    /// Currently displayed radar frame, if the ring is non-empty.
    #[inline]
    pub fn current_frame(&self, state: &UiState) -> Option<&Arc<CompactFrame>> {
        let ring = self.timeline(state);
        ring.get(state.current_frame_idx.min(ring.len().saturating_sub(1)))
    }

    /// Look up the cached texture slot for `pane_idx` (`0..4`).
    #[inline]
    pub fn pane_slot(&self, pane_idx: usize) -> Option<&PaneTextureSlot> {
        self.pane_slots.get(pane_idx).and_then(Option::as_ref)
    }

    /// Whether an NVIDIA CUDA PTX engine initialized successfully.
    #[inline]
    pub fn is_cuda_available(&self) -> bool {
        self.cuda.is_some()
    }

    /// Clear cached radar pane textures and detections (forcing fresh re-render next frame).
    pub fn invalidate_render_caches(&mut self) {
        for slot in &mut self.pane_slots {
            *slot = None;
        }
        self.vol3d_cache_key = None;
        self.vol3d_texture = None;
        self.clear_rhi();
        self.rotation_tracks.clear();
        self.track_key = None;
        self.detections.clear();
        self.detection_cache_key = None;
    }

    fn sync_arwen_progress(&mut self) {
        let tracker = &self.progress_tracker;
        let status = &mut self.arwen_status;
        let phase = tracker.phase();
        phase.label().clone_into(&mut status.phase);
        // Keep the failing step highlighted in the strip.
        if phase != rs_arwen::progress::SimPhase::Error {
            status.phase_step = phase.step_index();
        }
        status.progress_fraction = tracker.overall_fraction();
        status.frames_generated = tracker.frames_done();
        // The standalone extrapolation has no lead-zero scan.
        status.expected_frames = if self.showing_nowcast && tracker.frames_done() > 0 {
            self.sim_ring.len()
        } else {
            tracker.expected_frames()
        };
        status.elapsed_secs = tracker.elapsed_secs();
        status.eta_secs = tracker.eta_secs();
        status.sim_lead_minutes = tracker.lead_minutes().unwrap_or_default();
        if status.current_valid_utc.as_deref() != tracker.valid_utc() {
            status.current_valid_utc = tracker.valid_utc().map(str::to_owned);
        }
        if status.recent_log != tracker.recent_log() {
            tracker.recent_log().clone_into(&mut status.recent_log);
        }
    }

    fn arwen_progress(&mut self, state: &mut UiState, stage: &str, message: String) {
        // A runner can announce completion before we read its last scan.
        // Only the final engine event should freeze the clock and counters.
        let stage = if self.arwen_status.running && matches!(stage, "done" | "completed" | "error")
        {
            ""
        } else {
            stage
        };
        if !stage.is_empty() {
            stage.clone_into(&mut self.arwen_status.stage);
        }
        self.progress_tracker.ingest_event(stage, &message);
        self.sync_arwen_progress();
        state.status_banner.clone_from(&message);
        self.arwen_status.last_message = message;
    }

    fn push_sim_frame(&mut self, state: &mut UiState, frame: Arc<CompactFrame>, lead: f32) {
        let valid = frame.timestamp_utc.format("%H:%MZ").to_string();
        state.current_site_id.clone_from(&frame.site_id);
        self.sim_ring.push_chronological(frame.clone());
        state.current_frame_idx = self.ring.push_chronological(frame);
        self.progress_tracker.record_frame(Some(&valid), lead);
        self.sync_arwen_progress();
    }

    fn install_nowcast(
        &mut self,
        state: &mut UiState,
        frames: Vec<CompactFrame>,
        base: DateTime<Utc>,
        standalone: bool,
    ) {
        if standalone {
            self.arwen_status.running = false;
            self.arwen_cancel = None;
        }
        let Some(first) = frames.first() else {
            self.toast(
                ToastKind::Warn,
                "FlashDA",
                "Nowcast needs radar reflectivity",
            );
            self.arwen_progress(
                state,
                if standalone { "error" } else { "" },
                "Nowcast needs radar reflectivity".into(),
            );
            return;
        };
        self.showing_nowcast = true;
        state.camera.focus_site(first.site_lat, first.site_lon, 7.6);
        // Preview leads must not advance the model's clock or skip fetch/prep.
        let forecast = (!standalone).then(|| self.progress_tracker.clone());
        for frame in frames {
            let lead = (frame.timestamp_utc - base).num_seconds() as f32 / 60.0;
            self.push_sim_frame(state, Arc::new(frame), lead);
        }
        if let Some(forecast) = forecast {
            self.progress_tracker = forecast;
        }
        let elapsed_ms = self.arwen_status.da.total_da_ms;
        self.arwen_progress(
            state,
            if standalone { "done" } else { "" },
            format!("5-minute nowcast ready for OBS | SIM ({elapsed_ms:.1} ms)"),
        );
    }

    // Retire extrapolated leads as HRRR reaches their valid times.
    fn retire_da_leads(&mut self, model: &CompactFrame) {
        if self.da_leads.is_empty() {
            return;
        }
        let mut retained = Vec::with_capacity(self.sim_ring.len());
        for frame in self.sim_ring.frames() {
            if self.da_leads.contains(&frame.id)
                && (frame.site_id != model.site_id || frame.timestamp_utc <= model.timestamp_utc)
            {
                self.da_leads.remove(&frame.id);
            } else {
                retained.push(frame.clone());
            }
        }
        if retained.len() != self.sim_ring.len() {
            self.ring.replace_all(retained.clone());
            self.sim_ring.replace_all(retained);
        }
    }

    /// Drain worker events and schedule quiet live polls for the display or a live forecast.
    pub fn poll_events(&mut self, state: &mut UiState) {
        // A poll can replay a volume or deliver several at once. Keep only the newest
        // advance of the observation clock and start at most one job after the drain.
        let previous = self.obs_ring.frames().last().map(|f| f.timestamp_utc);
        let mut newest_live = None;
        let mut note_live_scan = |frame: &CompactFrame| {
            newest_live = newest_live.max(Some(frame.timestamp_utc));
        };
        while let Some(event) = self
            .rx_events
            .try_recv()
            .ok()
            .or_else(|| self.obs_request.as_ref()?.rx.try_recv().ok())
        {
            match event {
                EngineEvent::ObsCompareFrame(frame) => {
                    // Retain existing observations if the new window fails to load.
                    if let Some(request) = &mut self.obs_request
                        && !request.received
                    {
                        self.obs_ring.clear();
                        request.received = true;
                        if request.live {
                            note_live_scan(&frame);
                        }
                    }
                    self.obs_ring.push_chronological(frame);
                }
                EngineEvent::ObsCompareDone(status) => {
                    self.obs_request = None;
                    state.status_banner = status.unwrap_or_else(|err| {
                        self.toast(ToastKind::Warn, "NEXRAD Matching", &err);
                        err
                    });
                }
                EngineEvent::ArwenScan {
                    frame,
                    analysis,
                    lead,
                } => {
                    // Switch clocks only once actual model output is available.
                    if self.showing_nowcast {
                        self.showing_nowcast = false;
                        if self.da_leads.is_empty() {
                            self.sim_ring.clear();
                            self.ring.clear();
                        }
                        self.invalidate_render_caches();
                        state.camera.focus_site(frame.site_lat, frame.site_lon, 7.6);
                    }
                    self.retire_da_leads(&frame);
                    let frame_id = frame.id;
                    self.push_sim_frame(state, frame, lead);
                    if let Some((grid, wrf)) = analysis {
                        if !self.arwen_status.meso_ready {
                            state.meso.enabled = true;
                            state.meso_bar_open = true;
                        }
                        self.arwen_status.meso_ready = true;
                        self.remember_grid(frame_id, grid.clone());
                        self.barnes_active = false;
                        self.current_meso_grid = Some(grid);
                        self.current_wrf_state = Some(wrf);
                        self.tactical_key = None;
                    }
                }
                EngineEvent::ArwenNowcast {
                    frames,
                    base,
                    elapsed_ms,
                    standalone,
                } => {
                    let da = &mut self.arwen_status.da;
                    da.active = false;
                    da.total_da_ms = elapsed_ms;
                    if frames.is_empty() {
                        da.stage_label = "No radar reflectivity".into();
                    } else {
                        da.radar_sites_used = 1;
                        da.stage_label = "5-minute nowcast ready".into();
                    }
                    self.install_nowcast(state, frames, base, standalone);
                }
                EngineEvent::FlashDaStage(stage) => {
                    self.arwen_status.da.active = true;
                    self.arwen_status.da.stage_label = stage;
                }
                EngineEvent::RapidFailed(err) => {
                    self.rapid_pending = false;
                    self.arwen_status.da.active = false;
                    self.arwen_status.da.stage_label = "Rapid cycle failed".into();
                    self.toast(ToastKind::Error, "Rapid FlashDA", err);
                }
                EngineEvent::FlashDaComplete {
                    output,
                    base,
                    standalone,
                    rapid,
                } => {
                    let FlashDaCycleOutput {
                        analysis_state,
                        increments_2d,
                        telemetry,
                        nowcast_frames,
                    } = *output;
                    let is_rapid = rapid.is_some();
                    let title = if let Some(metrics) = rapid {
                        self.rapid_pending = false;
                        // The UI may have changed the settings while this cycle ran.
                        self.rapid_scheduler.metrics = *metrics;
                        state.rapid_cycle_metrics = self.rapid_scheduler.metrics.clone();
                        "Rapid FlashDA Complete"
                    } else {
                        "FlashDA + 4DEnVar Complete"
                    };
                    self.toast(
                        ToastKind::Success,
                        title,
                        format!(
                            "Cycle {} · {} superobs · {:.1} ms",
                            telemetry.cycle_index, telemetry.superobs_count, telemetry.total_da_ms
                        ),
                    );
                    self.arwen_status.da = telemetry;
                    self.arwen_status.da.active = false;
                    self.da_bounds = wrf_bounds(&analysis_state, state.camera);
                    self.tactical_key = None;
                    state.last_da_increments = Some(increments_2d);
                    if is_rapid {
                        // Feed the analysis into the next cycle unless a newer model
                        // volume arrived while the worker was assimilating this scan.
                        if self
                            .current_wrf_state
                            .as_ref()
                            .is_some_and(|w| w.timestamp_utc == analysis_state.timestamp_utc)
                        {
                            self.current_wrf_state = Some(Arc::new(analysis_state));
                        }
                        self.refresh_rapid_leads(state, nowcast_frames);
                        continue;
                    }
                    // HRRR may have overtaken a slow CPU cycle. Keep its newer model clock.
                    if self.showing_nowcast || self.sim_ring.is_empty() {
                        self.current_wrf_state = Some(Arc::new(analysis_state));
                        self.da_leads = nowcast_frames.iter().map(|frame| frame.id).collect();
                        self.install_nowcast(state, nowcast_frames, base, standalone);
                    } else if let Some(model) = self.sim_ring.frames().last().cloned() {
                        for frame in nowcast_frames {
                            if frame.site_id == model.site_id
                                && frame.timestamp_utc > model.timestamp_utc
                            {
                                self.da_leads.insert(frame.id);
                                let frame = Arc::new(frame);
                                self.sim_ring.push_chronological(frame.clone());
                                self.ring.push_chronological(frame);
                            }
                        }
                    }
                }
                EngineEvent::ArwenExported(count) => {
                    self.arwen_status.files_exported =
                        self.arwen_status.files_exported.saturating_add(count)
                }
                EngineEvent::ArwenProgress(stage, message) => {
                    if matches!(stage.as_str(), "error" | "warn" | "warning") {
                        self.toast(ToastKind::Warn, "ArWen", &message);
                    }
                    self.arwen_progress(state, &stage, message);
                }
                EngineEvent::RadarDaProgress(progress) => {
                    self.arwen_status.rda_cycle = progress.cycle;
                    self.arwen_status.rda_members_done = progress.members_done;
                    self.arwen_progress(state, &progress.stage, progress.message);
                }
                EngineEvent::ArwenMessage(message) => {
                    self.toast(ToastKind::Warn, "ArWen", &message);
                    self.arwen_progress(state, "", message);
                }
                EngineEvent::ArwenStopped(result) => {
                    if let Err(err) = &result {
                        self.toast(ToastKind::Error, "ArWen Run Failed", err);
                    }
                    let stage = if result.is_ok() { "done" } else { "error" };
                    let message = result.err().unwrap_or_else(|| "ArWen run completed".into());
                    self.arwen_status.running = false;
                    self.arwen_status.da.active = false;
                    self.arwen_cancel = None;
                    self.arwen_progress(state, stage, message);
                }
                EngineEvent::ReplaceFrames {
                    frames,
                    status,
                    focus_site,
                    jump_to_last,
                } => {
                    if state.feed_mode == DataFeedMode::Live
                        && let Some(frame) = frames.last()
                    {
                        note_live_scan(frame);
                    }
                    self.obs_ring.replace_all(frames.clone());
                    self.ring.replace_all(frames);
                    self.detection_cache_key = None;
                    if self.ring.is_empty() {
                        state.current_frame_idx = 0;
                        self.invalidate_render_caches();
                    } else {
                        state.current_frame_idx = if jump_to_last {
                            self.ring.len().saturating_sub(1)
                        } else {
                            0
                        };
                        if focus_site && let Some(frame) = self.ring.get(state.current_frame_idx) {
                            if !frame.site_id.is_empty() {
                                state.current_site_id = frame.site_id.clone();
                            }
                            state.camera.focus_site(frame.site_lat, frame.site_lon, 7.5);
                        }
                    }
                    state.status_banner = status;
                    state.loading_progress = None;
                }
                EngineEvent::PushFrame {
                    frame,
                    progress,
                    jump_to_new,
                    clear_ring_first,
                } => {
                    // Recent-loop downloads also use Live mode, but carry batch progress.
                    if progress.is_none()
                        && matches!(state.feed_mode, DataFeedMode::Live | DataFeedMode::ArwenSim)
                    {
                        note_live_scan(&frame);
                    }
                    // Quiet polls during a forecast update OBS without touching the model timeline.
                    if state.feed_mode == DataFeedMode::ArwenSim {
                        self.obs_ring.push_chronological(frame);
                        continue;
                    }
                    if clear_ring_first {
                        self.obs_ring.clear();
                        self.ring.clear();
                        self.invalidate_render_caches();
                        state.current_frame_idx = 0;
                    }
                    let was_empty = self.ring.is_empty();
                    self.obs_ring.push_chronological(frame.clone());
                    let idx = self.ring.push_chronological(frame);
                    // Incoming live scans must not advance the simulation clock.
                    if !state.comparing() || self.sim_ring.is_empty() {
                        if jump_to_new || was_empty {
                            state.current_frame_idx = idx;
                        } else if idx <= state.current_frame_idx {
                            state.current_frame_idx = (state.current_frame_idx.saturating_add(1))
                                .min(self.ring.len().saturating_sub(1));
                        }
                    }
                    if self.auto_play_armed && self.ring.len() >= 8 {
                        state.playing = true;
                        self.auto_play_armed = false;
                    }
                    if let Some(p) = progress {
                        state.loading_progress = Some(p);
                    }
                }
                EngineEvent::Progress(done, total, msg) => {
                    state.loading_progress = Some((done, total, msg));
                }
                EngineEvent::Finished { status } => {
                    state.loading_progress = None;
                    state.status_banner = status;
                }
                EngineEvent::Warning(err) => self.toast(ToastKind::Warn, "Radar Ingest", err),
                EngineEvent::Error(err) => {
                    self.toast(ToastKind::Warn, "Radar Ingest", &err);
                    state.loading_progress = None;
                    state.status_banner = format!("Error: {err}");
                }
            }
        }

        if let Some(time) = newest_live
            && previous.is_none_or(|prev| time > prev)
            && self.rapid_session_ready(state)
            && let Some(scan) = self.obs_ring.frames().last()
            && scan.timestamp_utc == time
            && !scan.is_arwen_model()
            && !scan.sweeps.is_empty()
            && self.rapid_scheduler.should_trigger(scan.timestamp_utc)
            && rs_ingest::find_site(&scan.site_id).is_some_and(|s| s.network == SiteNetwork::Wsr88d)
        {
            self.trigger_rapid_cycle(state);
        }

        if self.arwen_status.running {
            self.sync_arwen_progress();
        }
        state.current_frame_idx = state
            .current_frame_idx
            .min(self.timeline(state).len().saturating_sub(1));
        self.update_verification(state);

        while let Ok(result) = self.background_rx.try_recv() {
            match result {
                BackgroundResult::Warning(err) => {
                    self.toast(ToastKind::Warn, "Background Task", err)
                }
                BackgroundResult::SharpAnalysis(generation, result) => {
                    if generation != self.sharp_generation {
                        continue;
                    }
                    match result {
                        Ok(analysis) => {
                            let detail =
                                format!("{} · {}", analysis.station_label, analysis.valid_utc);
                            self.toast(ToastKind::Success, "SHARPpyRS RAOB Loaded", &detail);
                            state.status_banner = detail;
                            state.active_sharp_analysis = Some(*analysis);
                            state.sharppyrs_open = true;
                            state.sounding_open = false;
                        }
                        Err(err) => {
                            self.toast(ToastKind::Warn, "RAOB Sounding", &err);
                            state.status_banner = err;
                        }
                    }
                }
                BackgroundResult::Reclaimed(bytes) => {
                    let mb = bytes as f32 / (1024.0 * 1024.0);
                    state.disk_reclaimed_mb += mb;
                    if mb > 1.0 {
                        self.toast(
                            ToastKind::Success,
                            "C: Cache Auto-Pruned",
                            format!("{mb:.1} MB reclaimed"),
                        );
                    }
                }
                BackgroundResult::Barnes(generation, result) => {
                    if generation != self.barnes_generation {
                        continue;
                    }
                    state.barnes_status = Some(match result {
                        Ok((grid, status, stations)) => {
                            self.surface_obs = stations;
                            self.toast(ToastKind::Success, "Barnes Surface OI", &status);
                            self.barnes_active = true;
                            self.current_meso_grid = Some(grid);
                            self.meso_cache_key = None;
                            self.arwen_status.meso_ready = true;
                            state.meso.enabled = true;
                            state.meso_bar_open = true;
                            let surface = |field: &MesoField| {
                                matches!(
                                    field,
                                    MesoField::Temp2m
                                        | MesoField::Dewpoint2m
                                        | MesoField::Rh2m
                                        | MesoField::Mslp
                                        | MesoField::Wind10m
                                        | MesoField::Mfc
                                        | MesoField::Frontogenesis
                                )
                            };
                            state.meso.fill_field = state
                                .meso
                                .fill_field
                                .filter(surface)
                                .or(Some(MesoField::Dewpoint2m));
                            state.meso.contour_field = state.meso.contour_field.filter(surface);
                            status
                        }
                        Err(err) => {
                            self.toast(ToastKind::Warn, "Barnes Surface OI", &err);
                            format!("BARNES SFC: {err}")
                        }
                    });
                }
                BackgroundResult::CudaReady(Err(err)) => self.cuda_init_error = Some(err),
                BackgroundResult::CudaReady(Ok(cuda)) => {
                    self.cuda = Some(cuda.clone());
                    if !state.renderer_user_selected {
                        state.render_mode = RenderMode::CudaPtx;
                    }
                    if state.render_mode == RenderMode::CudaPtx {
                        self.invalidate_render_caches();
                        self.meso_cache_key = None;
                        if let Some(frame) = self.focused_frame(state)
                            && let Some(i) =
                                frame.sweep_index_for(state.active_product(), state.target_tilt_deg)
                        {
                            spawn_worker(
                                "rs-preload-sweep",
                                &self.repaint_ctx,
                                &self.background_tx,
                                BackgroundResult::Warning,
                                move || {
                                    if let Some(sweep) = frame.sweeps.get(i) {
                                        let _ = cuda.preload_sweep(frame.id, i, sweep);
                                    }
                                },
                            );
                        }
                    }
                }
                BackgroundResult::Tracks(key, points) => {
                    self.tracks_pending = false;
                    if self.track_key == Some(key) {
                        self.rotation_tracks = points.unwrap_or_else(|err| {
                            self.toast(ToastKind::Warn, "Rotation Tracks", err);
                            Vec::new()
                        });
                    }
                }
                BackgroundResult::Probe(generation, health) => {
                    if generation != self.probe_generation {
                        continue;
                    }
                    let mut health = match health {
                        Ok(health) => *health,
                        Err(err) => {
                            self.arwen_status.bootstrap.probing = false;
                            self.arwen_status.bootstrap.last_error = Some(err.clone());
                            self.toast(ToastKind::Warn, "ArWen Probe", err);
                            continue;
                        }
                    };
                    let prev = &mut self.arwen_status.bootstrap;
                    health.install_log = std::mem::take(&mut prev.install_log);
                    health.install_stage = std::mem::take(&mut prev.install_stage);
                    health.install_progress = prev.install_progress;
                    self.arwen_status.external_gpuwm_detected = health.gpuwm_ok;
                    self.arwen_status
                        .external_gpuwm_info
                        .clone_from(&health.gpuwm_info);
                    self.arwen_status.bootstrap = health;
                }
                BackgroundResult::InstallProgress(line, fraction) => {
                    let health = &mut self.arwen_status.bootstrap;
                    if matches!(
                        line.as_str(),
                        "Create ArWen venv" | "pip install" | "gpuwm setup" | "gpuwm fetch-geog"
                    ) {
                        health.install_stage.clone_from(&line);
                    }
                    health.install_progress = fraction;
                    if health.install_log.len() == 200 {
                        health.install_log.remove(0);
                    }
                    health.install_log.push(line);
                }
                BackgroundResult::Installed(result) => {
                    if let Err(err) = &result {
                        self.toast(ToastKind::Error, "ArWen Setup", err);
                    }
                    self.bootstrap_cancel = None;
                    let health = &mut self.arwen_status.bootstrap;
                    health.installing = false;
                    health.install_stage = result.unwrap_or_else(|err| err);
                    state.status_banner.clone_from(&health.install_stage);
                    self.probe_arwen(&state.arwen_config);
                }
                BackgroundResult::ImageSaved(result) => match result {
                    Ok((path, bytes)) => {
                        let title = if has_extension(&path, "apng") {
                            "Nowcast Loop Saved"
                        } else {
                            "Snapshot Saved"
                        };
                        self.toast(
                            ToastKind::Success,
                            title,
                            format!("{} · {} KB", path.display(), bytes.div_ceil(1024)),
                        );
                    }
                    Err(err) => self.toast(ToastKind::Error, "Image Export", err),
                },
                BackgroundResult::Export(result) => {
                    state.status_banner = match result {
                        Ok(path) => format!("Saved scan to {}", path.display()),
                        Err(err) => {
                            self.toast(ToastKind::Warn, "Scan Export", &err);
                            format!("Scan export failed: {err}")
                        }
                    };
                }
            }
        }
        if state.arwen_modal_open && self.probe_generation == 0 {
            self.probe_arwen(&state.arwen_config);
        }
        self.refresh_tracks(state);
        self.refresh_science_overlays(state);

        // ArWen owns the display during a run, so keep its live radar input flowing separately.
        if state.loading_progress.is_none()
            && self.last_live_poll.elapsed() >= LIVE_POLL_INTERVAL
            && (state.feed_mode == DataFeedMode::Live || self.should_poll_rapid_obs(state))
            && self
                .live_poll_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            self.last_live_poll = Instant::now();
            self.spawn_quiet_live_poll(state);
        }
    }

    /// Execute a UI command without ever blocking the main render loop.
    pub fn execute_command(&mut self, cmd: UiCommand, state: &mut UiState, ctx: &egui::Context) {
        if guard_ui_pass("radar command", || self.dispatch_command(cmd, state, ctx)).is_none() {
            state.status_banner = "Radar command failed".into();
        }
    }

    fn dispatch_command(&mut self, cmd: UiCommand, state: &mut UiState, ctx: &egui::Context) {
        match cmd {
            UiCommand::FetchMatchingObsForSim => self.fetch_matching_obs_for_sim(state),
            UiCommand::StartArwenSim => self.start_arwen(state),
            UiCommand::TriggerRapidDaCycle => {
                self.trigger_rapid_cycle(state);
                if self.rapid_pending {
                    state.da_hud_open = true;
                }
            }
            UiCommand::ExportSnapshotPng => self.export_image(state, false),
            UiCommand::ExportNowcastLoopApng => self.export_image(state, true),
            UiAction::LaunchFlashDaNowcast => {
                state.arwen_config.launch_mode = ArwenLaunchMode::FlashDaNowcast;
                self.start_arwen(state);
            }
            UiAction::RefreshBarnesSurface => self.refresh_barnes_surface(state),
            UiAction::PurgeArwenDiskCache => {
                if self.arwen_cancel.is_some() {
                    self.cancel_active_job();
                }
                self.sweep_arwen_cache(CleanupPolicy {
                    max_prepared_bundles: 0,
                    max_raw_cache_mb: 0,
                    ..Default::default()
                });
                state.status_banner = "ArWen cache cleanup requested".into();
            }
            UiCommand::StopArwenSim => {
                if self.arwen_status.running {
                    self.cancel_active_job();
                    state
                        .status_banner
                        .clone_from(&self.arwen_status.last_message);
                }
            }
            UiCommand::ProbeArwenEnv => self.probe_arwen(&state.arwen_config),
            UiCommand::InstallArwenGpuwm => {
                self.install_arwen(&state.arwen_config, ArwenInstallTask::InstallGpuwmAndSetup)
            }
            UiCommand::RunArwenSetup => {
                self.install_arwen(&state.arwen_config, ArwenInstallTask::RunGpuwmSetupOnly)
            }
            UiCommand::InstallArwenFullStack | UiCommand::DownloadWpsGeog => {
                let root = state.arwen_config.geog_root.trim().trim_matches('"');
                let target_dir = (!root.is_empty()).then(|| PathBuf::from(root));
                self.install_arwen(
                    &state.arwen_config,
                    if matches!(cmd, UiCommand::InstallArwenFullStack) {
                        ArwenInstallTask::InstallFullStack {
                            target_geog_dir: target_dir,
                        }
                    } else {
                        ArwenInstallTask::FetchWpsGeog { target_dir }
                    },
                );
            }
            UiCommand::CancelArwenBootstrap => {
                if let Some(flag) = &self.bootstrap_cancel {
                    flag.store(true, Ordering::Release);
                    self.arwen_status.bootstrap.install_stage = "Cancelling…".into();
                }
            }
            UiCommand::FetchNearestRaob => self.fetch_raob(state, None),
            UiCommand::FetchRaobStation(code) => self.fetch_raob(state, Some(&code)),
            UiCommand::OpenSharpPyRs => {
                if state.active_sharp_analysis.is_none() {
                    let Some(profile) = state.active_sounding.as_ref() else {
                        self.fetch_raob(state, None);
                        return;
                    };
                    state.active_sharp_analysis =
                        Some(rs_arwen::analyze_sounding_from_profile(profile, "WRF-1km"));
                }
                state.sharppyrs_open = true;
            }
            UiCommand::ComputeMeteogramAt(lat, lon) => self.compute_meteogram(state, lat, lon),
            UiCommand::ProbeSoundingAt(lat, lon) => {
                let Some(wrf) = self
                    .current_wrf_state
                    .as_ref()
                    .filter(|_| self.analysis_matches_frame(state))
                else {
                    state.status_banner = "No WRF sounding for this scan".into();
                    return;
                };
                if let Some(profile) = rs_arwen::extract_sounding_at_latlon(wrf.as_ref(), lat, lon)
                {
                    self.sharp_generation = self.sharp_generation.wrapping_add(1);
                    state.active_sharp_analysis =
                        Some(rs_arwen::analyze_sounding_from_profile(&profile, "WRF-1km"));
                    state.sharppyrs_open = true;
                    // Keep the profile available, but only open one sounding window.
                    state.active_sounding = Some(profile);
                    state.sounding_open = false;
                } else {
                    state.status_banner = "Select a point inside the WRF domain".into();
                }
            }
            UiCommand::ClearSounding => self.clear_sounding(state),
            UiCommand::ExportCurrentFrameNc => {
                let Some(frame) = self.focused_frame(state) else {
                    state.status_banner = "No scan loaded to export".into();
                    return;
                };
                let dir = export_directory(&state.arwen_config);
                let tx = self.background_tx.clone();
                let ctx = ctx.clone();
                state.status_banner = "Exporting CfRadial scan…".into();
                spawn_worker(
                    "rs-export",
                    &self.repaint_ctx,
                    &self.background_tx,
                    move |err| BackgroundResult::Export(Err(err)),
                    move || {
                        let result = rs_arwen::write_cfradial_nc(&frame, &dir);
                        let _ = tx.send(BackgroundResult::Export(result));
                        ctx.request_repaint();
                    },
                );
            }
            UiCommand::RefreshMping => self.refresh_mping(),
            UiCommand::CopyText(text) => ctx.copy_text(text),
            UiCommand::SelectSite(site_id) => {
                let trimmed = site_id.trim();
                if trimmed.is_empty() {
                    return;
                }
                if let Some(site) = rs_ingest::find_site(trimmed) {
                    state.current_site_id = site.id.clone();
                    state.camera.focus_site(site.lat, site.lon, 7.5);
                } else {
                    state.current_site_id = trimmed.to_ascii_uppercase();
                }
                state.playing = false;
                state.feed_mode = DataFeedMode::Live;
                self.switch_feed(state);
                self.spawn_fetch_live(state, ctx, true);
            }

            UiCommand::FetchLiveNow => {
                let replace_existing = !self.is_live_ring_for_site(state, &state.current_site_id);
                state.feed_mode = DataFeedMode::Live;
                self.switch_feed(state);
                self.spawn_fetch_live(state, ctx, replace_existing);
            }

            UiCommand::FetchRecentLoop(requested) => {
                let max_frames = requested.clamp(1, self.ring.capacity_limit());
                self.switch_feed(state);
                state.feed_mode = DataFeedMode::Live;
                state.playing = false;
                self.last_live_poll = Instant::now();

                let site_query = state.current_site_id.clone();
                if let Some(site) = rs_ingest::find_site(&site_query)
                    && matches!(
                        site.network,
                        SiteNetwork::International { .. } | SiteNetwork::Research
                    )
                {
                    // International & research feeds expose latest scan only; fetch live scan gracefully.
                    state.status_banner = format!(
                        "Recent S3 loop is US NEXRAD/TDWR only; fetching LIVE {}…",
                        site.code
                    );
                    self.spawn_fetch_live(state, ctx, true);
                    return;
                }

                let us_code = rs_ingest::find_site(&site_query)
                    .map(|s| s.code.clone())
                    .unwrap_or_else(|| site_query.trim().to_ascii_uppercase());

                self.ring.clear();
                self.obs_ring.clear();
                self.invalidate_render_caches();
                state.current_frame_idx = 0;
                state.loading_progress = Some((
                    0,
                    max_frames,
                    format!("Listing recent {max_frames} scans for {us_code}…"),
                ));
                state.status_banner = format!("Streaming recent {max_frames} scans for {us_code}…");

                let cancel = self.begin_job();
                let tx = self.tx_events.clone();
                let cuda = self.cuda.clone();
                let ctx_bg = ctx.clone();

                spawn_worker(
                    "rs-fetch-recent",
                    &self.repaint_ctx,
                    &self.tx_events,
                    EngineEvent::Error,
                    move || {
                        let first_pushed = AtomicBool::new(false);
                        let res = rs_ingest::fetch_recent_us_loop(
                            &us_code,
                            max_frames,
                            None,
                            &cancel,
                            |frame, prog| {
                                if cancel.load(Ordering::Relaxed) {
                                    return;
                                }
                                if let Some(ref cuda_arc) = cuda {
                                    let _ = cuda_arc.preload_frame(&frame);
                                }
                                let jump = !first_pushed.swap(true, Ordering::AcqRel);
                                let _ = tx.send(EngineEvent::PushFrame {
                                    frame,
                                    progress: Some((prog.completed, prog.total, prog.status)),
                                    jump_to_new: jump,
                                    clear_ring_first: false,
                                });
                                ctx_bg.request_repaint();
                            },
                        );

                        if !cancel.load(Ordering::Relaxed) {
                            match res {
                                Ok(frames) => {
                                    let _ = tx.send(EngineEvent::Finished {
                                        status: format!(
                                            "Loaded {} recent scans for {us_code}",
                                            frames.len()
                                        ),
                                    });
                                }
                                Err(IngestError::Cancelled) => {}
                                Err(err) => {
                                    let _ = tx.send(EngineEvent::Error(format!(
                                        "Recent loop ({us_code}): {err}"
                                    )));
                                }
                            }
                        }
                        ctx_bg.request_repaint();
                    },
                );
            }

            UiCommand::FetchArchiveWindow {
                site_id,
                date_ymd,
                start_hhmm,
                end_hhmm,
                max_frames,
            } => {
                let (start_utc, end_utc) =
                    match parse_archive_window_utc(&date_ymd, &start_hhmm, &end_hhmm) {
                        Ok(window) => window,
                        Err(msg) => {
                            state.status_banner = format!("Archive window error: {msg}");
                            self.toast(ToastKind::Warn, "Radar Archive", &state.status_banner);
                            return;
                        }
                    };

                let site_code = rs_ingest::find_site(&site_id)
                    .map(|s| s.code.clone())
                    .unwrap_or_else(|| site_id.trim().to_ascii_uppercase());
                if site_code.is_empty() {
                    state.status_banner = "Archive window error: radar site ID is empty".to_owned();
                    self.toast(ToastKind::Warn, "Radar Archive", &state.status_banner);
                    return;
                }

                self.switch_feed(state);
                state.current_site_id = site_code.clone();
                state.feed_mode = DataFeedMode::Archive;
                state.playing = false;

                if let Some(site) = rs_ingest::find_site(&site_code) {
                    state.camera.focus_site(site.lat, site.lon, 7.5);
                }

                let capped_frames = max_frames.clamp(1, self.ring.capacity_limit());
                self.ring.clear();
                self.obs_ring.clear();
                self.invalidate_render_caches();
                state.current_frame_idx = 0;
                state.loading_progress = Some((
                    0,
                    capped_frames,
                    format!(
                        "Listing AWS S3 archive {site_code} ({}..{})…",
                        start_utc.format("%Y-%m-%d %H:%MZ"),
                        end_utc.format("%H:%MZ")
                    ),
                ));
                state.status_banner = format!(
                    "Fetching {site_code} archive {}..{} (32-stream parallel)…",
                    start_utc.format("%Y-%m-%d %H:%MZ"),
                    end_utc.format("%H:%MZ")
                );

                let cancel = self.begin_job();
                let tx = self.tx_events.clone();
                let cuda = self.cuda.clone();
                let ctx_bg = ctx.clone();

                spawn_worker(
                    "rs-fetch-archive",
                    &self.repaint_ctx,
                    &self.tx_events,
                    EngineEvent::Error,
                    move || {
                        let first_pushed = AtomicBool::new(false);
                        let t0 = Instant::now();
                        let res = rs_ingest::fetch_archive_window_parallel(
                            &site_code,
                            start_utc,
                            end_utc,
                            capped_frames,
                            None,
                            &cancel,
                            |frame, prog| {
                                if cancel.load(Ordering::Relaxed) {
                                    return;
                                }
                                if let Some(ref cuda_arc) = cuda {
                                    let _ = cuda_arc.preload_frame(&frame);
                                }
                                let jump = !first_pushed.swap(true, Ordering::AcqRel);
                                let _ = tx.send(EngineEvent::PushFrame {
                                    frame,
                                    progress: Some((prog.completed, prog.total, prog.status)),
                                    jump_to_new: jump,
                                    clear_ring_first: false,
                                });
                                ctx_bg.request_repaint();
                            },
                        );

                        if !cancel.load(Ordering::Relaxed) {
                            match res {
                                Ok(frames) => {
                                    let secs = t0.elapsed().as_secs_f64();
                                    let _ = tx.send(EngineEvent::Finished {
                                        status: format!(
                                            "Archive {site_code}: {} frames loaded in {secs:.1}s ({}..{})",
                                            frames.len(),
                                            start_utc.format("%Y-%m-%d %H:%MZ"),
                                            end_utc.format("%H:%MZ")
                                        ),
                                    });
                                }
                                Err(IngestError::Cancelled) => {}
                                Err(err) => {
                                    let _ = tx.send(EngineEvent::Error(format!(
                                        "Archive {site_code}: {err}"
                                    )));
                                }
                            }
                        }
                        ctx_bg.request_repaint();
                    },
                );
            }

            UiCommand::LoadLocalDir(dir) => {
                let trimmed = dir.trim().to_owned();
                if trimmed.is_empty() {
                    state.status_banner = "Local path is empty".to_owned();
                    self.toast(ToastKind::Warn, "Radar Ingest", &state.status_banner);
                    return;
                }

                self.switch_feed(state);
                state.feed_mode = DataFeedMode::Local;
                state.playing = false;
                state.loading_progress = Some((0, 1, format!("Scanning {trimmed}…")));
                state.status_banner = format!("Loading local radar data from {trimmed}…");

                let cancel = self.begin_job();
                let tx = self.tx_events.clone();
                let cuda = self.cuda.clone();
                let ctx_bg = ctx.clone();

                spawn_worker(
                    "rs-load-local",
                    &self.repaint_ctx,
                    &self.tx_events,
                    EngineEvent::Error,
                    move || {
                        let path = Path::new(&trimmed);
                        let t0 = Instant::now();

                        let result = if path.is_file() {
                            rs_ingest::load_local_file(path).map(|f| vec![f])
                        } else {
                            let tx_prog = tx.clone();
                            let cancel_prog = Arc::clone(&cancel);
                            let ctx_prog = ctx_bg.clone();
                            rs_ingest::load_local_dir_parallel(path, move |_frame, prog| {
                                if !cancel_prog.load(Ordering::Relaxed) {
                                    let _ = tx_prog.send(EngineEvent::Progress(
                                        prog.completed,
                                        prog.total,
                                        prog.status,
                                    ));
                                    ctx_prog.request_repaint();
                                }
                            })
                        };

                        if cancel.load(Ordering::Relaxed) {
                            return;
                        }

                        match result {
                            Ok(frames) => {
                                let count = frames.len();
                                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                let frames_for_vram = frames.clone();
                                let _ = tx.send(EngineEvent::ReplaceFrames {
                                    frames,
                                    status: format!(
                                        "Loaded {count} local volume{} in {ms:.0} ms",
                                        if count == 1 { "" } else { "s" }
                                    ),
                                    focus_site: true,
                                    jump_to_last: false,
                                });
                                ctx_bg.request_repaint();

                                if let Some(cuda_arc) = cuda {
                                    for frame in &frames_for_vram {
                                        if cancel.load(Ordering::Relaxed) {
                                            break;
                                        }
                                        let _ = cuda_arc.preload_frame(frame);
                                    }
                                    ctx_bg.request_repaint();
                                }
                            }
                            Err(err) => {
                                let _ = tx.send(EngineEvent::Error(format!(
                                    "Local load ({trimmed}): {err}"
                                )));
                                ctx_bg.request_repaint();
                            }
                        }
                    },
                );
            }

            UiCommand::CancelLoading => {
                self.cancel_active_job();
                state.loading_progress = None;
                state.status_banner = "Background loading cancelled".to_owned();
            }

            UiCommand::RefreshWarnings => {
                let ctx_alerts = ctx.clone();
                self.alert_manager.refresh_async(Some(Arc::new(move || {
                    ctx_alerts.request_repaint();
                })));
                state.status_banner = "Refreshing live NWS active warnings & watches…".to_owned();
            }

            UiCommand::PreloadAllToVram => {
                if self.arwen_status.running {
                    state.status_banner = "ArWen preloads each scan into VRAM automatically".into();
                    return;
                }
                let Some(cuda_arc) = self.cuda.clone() else {
                    state.status_banner = "CUDA PTX unavailable — VRAM preload skipped".to_owned();
                    return;
                };
                if self.ring.is_empty() {
                    state.status_banner = "No frames loaded to preload into VRAM".to_owned();
                    return;
                }

                self.cancel_active_job();
                let frames: Vec<Arc<CompactFrame>> = self.ring.frames().to_vec();
                let total = frames.len();
                state.loading_progress = Some((
                    0,
                    total,
                    format!("Preloading {total} frames into GPU VRAM…"),
                ));
                state.status_banner = format!("Preloading {total} frames into GPU VRAM…");

                let cancel = self.begin_job();
                let tx = self.tx_events.clone();
                let ctx_bg = ctx.clone();

                spawn_worker(
                    "rs-vram-preload",
                    &self.repaint_ctx,
                    &self.tx_events,
                    EngineEvent::Error,
                    move || {
                        let t0 = Instant::now();
                        let mut sweeps_loaded = 0usize;
                        let step = if total > 64 { 25 } else { 1 };
                        for (i, frame) in frames.iter().enumerate() {
                            if cancel.load(Ordering::Relaxed) {
                                return;
                            }
                            match cuda_arc.preload_frame(frame) {
                                Ok(n) => sweeps_loaded = sweeps_loaded.saturating_add(n),
                                Err(err) => {
                                    let _ = tx.send(EngineEvent::Error(format!(
                                        "VRAM preload failed: {err}"
                                    )));
                                    ctx_bg.request_repaint();
                                    return;
                                }
                            }
                            let done = i + 1;
                            if done % step == 0 || done == total {
                                let _ = tx.send(EngineEvent::Progress(
                                    done,
                                    total,
                                    format!(
                                        "VRAM preloading {done}/{total} frames ({sweeps_loaded} sweeps)"
                                    ),
                                ));
                                ctx_bg.request_repaint();
                            }
                        }

                        if !cancel.load(Ordering::Relaxed) {
                            let secs = t0.elapsed().as_secs_f64();
                            let _ = tx.send(EngineEvent::Finished {
                                status: format!(
                                    "Preloaded {total} frames ({sweeps_loaded} sweeps) to VRAM in {secs:.2}s"
                                ),
                            });
                            ctx_bg.request_repaint();
                        }
                    },
                );
            }

            UiCommand::ClearVramCache => {
                if let Some(ref cuda) = self.cuda {
                    cuda.clear_vram_ring();
                    cuda.invalidate_3d();
                    self.vol3d_cache_key = None;
                    self.clear_rhi();
                    state.status_banner = "Cleared GPU VRAM polar sweep ring".to_owned();
                } else {
                    state.status_banner = "CUDA VRAM ring is not active".to_owned();
                }
            }

            UiCommand::RecenterOnSite => {
                let (lat, lon) = self.active_site_lat_lon(state);
                let zoom = state.camera.zoom;
                state.camera.focus_site(lat, lon, zoom);
            }

            UiCommand::ResetZoom => {
                let (lat, lon) = self.active_site_lat_lon(state);
                state.camera.focus_site(lat, lon, 7.5);
            }

            UiCommand::JumpToFrame(idx) => {
                state.current_frame_idx = idx.min(self.timeline(state).len().saturating_sub(1));
                self.update_verification(state);
                self.refresh_science_overlays(state);
            }
        }
    }

    fn export_image(&mut self, state: &UiState, animated: bool) {
        let export = match PaneExport::capture(self, state, animated) {
            Ok(export) => export,
            Err(err) => {
                self.toast(ToastKind::Warn, "Image Export", err);
                return;
            }
        };
        let tx = self.background_tx.clone();
        let ctx = self.repaint_ctx.clone();
        spawn_worker(
            "rs-image-export",
            &self.repaint_ctx,
            &self.background_tx,
            |err| BackgroundResult::ImageSaved(Err(err)),
            move || {
                let result = export.save(&loop_export::default_export_dir());
                let _ = tx.send(BackgroundResult::ImageSaved(result));
                ctx.request_repaint();
            },
        );
    }

    fn clear_sounding(&mut self, state: &mut UiState) {
        self.sharp_generation = self.sharp_generation.wrapping_add(1);
        state.active_sounding = None;
        state.sounding_open = false;
        state.active_sharp_analysis = None;
        state.sharppyrs_open = false;
    }

    fn fetch_raob(&mut self, state: &mut UiState, code: Option<&str>) {
        use rs_ingest::sounding_obs::{fetch_latest_observed_raob, find_raob_station};
        self.sharp_generation = self.sharp_generation.wrapping_add(1);
        let generation = self.sharp_generation;
        let (lat, lon) = match code {
            Some(code) => {
                let Some(station) = find_raob_station(code.trim()) else {
                    state.status_banner = format!("Unknown RAOB station: {code}");
                    self.toast(ToastKind::Warn, "RAOB Sounding", &state.status_banner);
                    return;
                };
                (station.lat, station.lon)
            }
            None => (state.camera.center_lat, state.camera.center_lon),
        };
        state.status_banner = "Fetching observed RAOB sounding".into();
        let tx = self.background_tx.clone();
        let ctx = self.repaint_ctx.clone();
        spawn_worker(
            "rs-raob",
            &self.repaint_ctx,
            &self.background_tx,
            move |err| BackgroundResult::SharpAnalysis(generation, Err(err)),
            move || {
                // The ingest API selects the nearest station to these coordinates.
                let result = fetch_latest_observed_raob(lat, lon).map(|raob| {
                    Box::new(rs_arwen::analyze_sounding_from_levels(
                        &raob.levels,
                        raob.station.id,
                        "NWS RAOB",
                        &raob.valid_utc,
                        raob.station.lat,
                        raob.station.lon,
                        raob.station.elev_m,
                    ))
                });
                let _ = tx.send(BackgroundResult::SharpAnalysis(generation, result));
                ctx.request_repaint();
            },
        );
    }

    fn compute_meteogram(&self, state: &mut UiState, lat: f64, lon: f64) {
        // Barnes is a single observation time, independent of a retained SIM run.
        let mut grids: Vec<_> = if self.barnes_active || self.sim_grids.is_empty() {
            self.current_meso_grid.as_deref().into_iter().collect()
        } else {
            self.sim_grids
                .iter()
                .map(|(_, grid)| grid.as_ref())
                .collect()
        };
        grids.sort_by_key(|grid| grid.timestamp_utc);
        let mut slices = Vec::with_capacity(grids.len());
        if let Some(first) = grids.first() {
            for grid in &grids {
                let lead = (grid.timestamp_utc - first.timestamp_utc).num_seconds() as f32 / 60.0;
                slices.push((grid.timestamp_utc.format("%H:%MZ").to_string(), lead, *grid));
            }
        }
        state.active_meteogram = crate::meteogram::build_meteogram_from_grids(lat, lon, &slices);
        state.meteogram_open = state.active_meteogram.is_some();
        if !state.meteogram_open {
            state.status_banner = "No analysis grid covers this point".into();
        }
    }

    fn refresh_science_overlays(&mut self, state: &mut UiState) {
        // A closed dock keeps its baseline but stops requesting texture updates.
        if !state.rhi_open {
            self.clear_rhi();
        } else if let Some((id, _, line, _)) = self.rhi_cache_key
            && (state.rhi_line != Some(line)
                || self.focused_frame(state).is_none_or(|frame| frame.id != id))
        {
            self.invalidate_rhi();
        }
        let frame = state
            .show_dualpol_badges
            .then(|| self.focused_frame(state))
            .flatten();
        let freezing_level_km_agl = state
            .active_sharp_analysis
            .as_ref()
            .map(|a| a.freezing_level_m / 1000.0)
            .filter(|km| km.is_finite() && *km > 0.0)
            .unwrap_or(3.8);
        let key = frame
            .as_ref()
            .map(|f| (f.id, (freezing_level_km_agl * 10.0).round() as i32));
        if self.dualpol.select(key, &mut state.dualpol_report)
            && let Some(frame) = frame
        {
            state.dualpol_report = guard_ui_pass("dual-pol analysis", || {
                rs_arwen::analyze_dualpol_volume(
                    &frame,
                    rs_arwen::DualPolConfig {
                        freezing_level_km_agl,
                        ..Default::default()
                    },
                )
            })
            .unwrap_or_default();
        }

        let frames = self.timeline(state).frames();
        let index = state.current_frame_idx.min(frames.len().saturating_sub(1));
        let range = index.saturating_sub(5)..=index;
        let key = (state.show_storm_cones && !frames.is_empty()).then(|| StormWindow {
            count: frames.len(),
            ids: std::array::from_fn(|offset| {
                index
                    .checked_sub(offset)
                    .and_then(|i| frames.get(i))
                    .map(|frame| frame.id)
            }),
        });
        if self.storms.select(key, &mut state.tracked_cells) {
            let recent: Vec<_> = self
                .timeline(state)
                .frames()
                .get(range)
                .unwrap_or_default()
                .iter()
                .map(AsRef::as_ref)
                .collect();
            state.tracked_cells = guard_ui_pass("storm cell tracking", || {
                rs_arwen::track_storm_cells(&recent, rs_arwen::StormTrackerConfig::default())
            })
            .unwrap_or_default();
        }

        let grid = state
            .show_boundaries
            .then(|| self.grid_for_frame(state))
            .flatten()
            .cloned();
        if self
            .boundaries
            .select(grid.as_ref().map(|g| g.id), &mut state.detected_boundaries)
            && let Some(grid) = grid
        {
            state.detected_boundaries = guard_ui_pass("mesoscale boundaries", || {
                rs_arwen::detect_mesoscale_boundaries(
                    &grid,
                    rs_arwen::BoundaryDetectConfig::default(),
                )
            })
            .unwrap_or_default();
        }
    }

    fn refresh_barnes_surface(&mut self, state: &mut UiState) {
        self.barnes_generation = self.barnes_generation.wrapping_add(1);
        let generation = self.barnes_generation;
        let (lat, lon) = (state.camera.center_lat, state.camera.center_lon);
        let tx = self.background_tx.clone();
        let ctx = self.repaint_ctx.clone();
        state.barnes_status = Some("BARNES SFC: Fetching ASOS observations".into());
        spawn_worker(
            "rs-barnes",
            &self.repaint_ctx,
            &self.background_tx,
            move |err| BackgroundResult::Barnes(generation, Err(err)),
            move || {
                let result = fetch_barnes_grid(lat, lon);
                let _ = tx.send(BackgroundResult::Barnes(generation, result));
                ctx.request_repaint();
            },
        );
    }

    fn clear_analysis(&mut self, state: &mut UiState) {
        self.barnes_generation = self.barnes_generation.wrapping_add(1);
        self.barnes_active = false;
        state.barnes_status = None;
        state.last_da_increments = None;
        self.da_bounds = None;
        self.clear_tactical_raster();
        self.rapid_scheduler.metrics = Default::default();
        state.rapid_cycle_metrics = Default::default();
        self.dualpol.select(None, &mut state.dualpol_report);
        self.current_meso_grid = None;
        self.current_wrf_state = None;
        self.arwen_status.meso_ready = false;
        self.clear_meso_layers();
        state.meso.enabled = false;
        state.set_sounding_mode(false);
        self.clear_sounding(state);
        state.active_meteogram = None;
        state.meteogram_open = false;
        self.storms.select(None, &mut state.tracked_cells);
        self.boundaries.select(None, &mut state.detected_boundaries);
    }

    fn remember_grid(&mut self, frame_id: u64, grid: Arc<MesoGrid2D>) {
        // Include all scalar fields plus the coordinate, wind and radar arrays.
        // Bound history by memory, allowing at least the newest grid at any resolution.
        const MAX_CELLS: usize =
            (512 * 1024 * 1024) / ((MesoField::ALL.len() + 7) * size_of::<f32>());
        self.sim_grids.push_back((frame_id, grid));
        let mut cells = self.sim_grids.iter().fold(0usize, |n, (_, g)| {
            n.saturating_add(g.nx.saturating_mul(g.ny))
        });
        while self.sim_grids.len() > 1 && cells > MAX_CELLS {
            if let Some((_, old)) = self.sim_grids.pop_front() {
                cells = cells.saturating_sub(old.nx.saturating_mul(old.ny));
            }
        }
    }

    pub fn grid_for_frame(&self, state: &UiState) -> Option<&Arc<MesoGrid2D>> {
        // A live station analysis has its own valid time, independent of radar playback.
        if self.barnes_active {
            return self.current_meso_grid.as_ref();
        }
        let frame = self.current_frame(state)?;
        self.sim_grids
            .iter()
            .rev()
            .find(|(id, grid)| *id == frame.id && grid.timestamp_utc == frame.timestamp_utc)
            .map(|(_, grid)| grid)
    }

    // Keep only the latest full 3D volume. Never pair it with a different valid time.
    pub fn analysis_matches_frame(&self, state: &UiState) -> bool {
        !self.barnes_active
            && self
                .current_meso_grid
                .as_ref()
                .zip(self.grid_for_frame(state))
                .is_some_and(|(latest, selected)| latest.id == selected.id)
    }

    fn clear_tactical_raster(&mut self) {
        self.tactical_raster_texture = None;
        self.tactical_bounds = None;
        self.tactical_key = None;
    }

    pub fn tactical_raster_overlay(&self) -> Option<(egui::TextureId, ViewportBounds)> {
        Some((
            self.tactical_raster_texture.as_ref()?.id(),
            self.tactical_bounds?,
        ))
    }

    pub fn ensure_tactical_raster(&mut self, ctx: &egui::Context, state: &UiState) {
        use TacticalRasterLayer::*;
        let Some(layer) = state.active_tactical_layer else {
            self.clear_tactical_raster();
            return;
        };
        let members = match layer {
            ProbRefl45 | ProbUh75 => state.arwen_config.flash_da.ensemble_members.clamp(4, 24),
            _ => 0,
        };
        // Source replacements invalidate the key. Camera changes only affect
        // the destination rectangle of this native-resolution grid.
        let key = (layer, members);
        if self.tactical_key == Some(key) {
            if let Some(bounds) = &mut self.tactical_bounds {
                bounds.world_px = state.camera.world_px();
            }
            return;
        }
        let raster = guard_ui_pass("tactical raster", || {
            let wrf = self.current_wrf_state.as_deref();
            let increments = state.last_da_increments.as_ref();
            let budget;
            let probabilities;
            let (values, nx, ny, bounds) = match layer {
                FlashDaDeltaDbz | FlashDaDeltaUpdraft | FlashDaSpreadDbz => {
                    let inc = increments?;
                    let values = match layer {
                        FlashDaDeltaDbz => &inc.delta_dbz,
                        FlashDaDeltaUpdraft => &inc.delta_w_mps,
                        _ => &inc.spread_dbz,
                    };
                    let bounds = self.da_bounds.or_else(|| {
                        let w = wrf.filter(|w| (w.nx, w.ny) == (inc.nx, inc.ny))?;
                        wrf_bounds(w, state.camera)
                    })?;
                    (values, inc.nx, inc.ny, bounds)
                }
                VortTilting | VortStretching | TornadogenesisIndex => {
                    let w = wrf?;
                    let bounds = wrf_bounds(w, state.camera)?;
                    budget = rs_arwen::compute_vorticity_budget_2d(w);
                    let values = match layer {
                        VortTilting => &budget.tilting_0_2km,
                        VortStretching => &budget.stretching_0_2km,
                        _ => &budget.tornadogenesis_index,
                    };
                    (values, w.nx, w.ny, bounds)
                }
                ProbRefl45 | ProbUh75 => {
                    let w = wrf?;
                    let bounds = wrf_bounds(w, state.camera)?;
                    let spread = increments
                        .filter(|inc| {
                            (inc.nx, inc.ny) == (w.nx, w.ny) && inc.spread_dbz.len() == w.nx * w.ny
                        })
                        .map(|inc| inc.spread_dbz.as_slice());
                    // Only one 3D state is retained. Use paired perturbations of
                    // that state instead of counting different valid times as members.
                    let base = rs_arwen::member_from_wrf_and_meso(w, None);
                    let ensemble =
                        rs_arwen::synthesize_perturbed_members(&base, spread, members as usize);
                    probabilities =
                        rs_arwen::compute_neighborhood_probabilities(&ensemble, Default::default());
                    let values = if layer == ProbRefl45 {
                        &probabilities.prob_refl_45
                    } else {
                        &probabilities.prob_uh_75
                    };
                    (values, w.nx, w.ny, bounds)
                }
            };
            let rgba = rs_arwen::rasterize_tactical_layer_rgba(layer, values, nx, ny, 0.78);
            (!rgba.is_empty()).then_some((rgba, nx, ny, bounds))
        });
        let Some(Some((rgba, nx, ny, mut bounds))) = raster else {
            self.clear_tactical_raster();
            return;
        };
        update_texture(
            ctx,
            &mut self.tactical_raster_texture,
            "tactical-raster",
            nx as u32,
            ny as u32,
            &rgba,
        );
        bounds.world_px = state.camera.world_px();
        self.tactical_bounds = Some(bounds);
        self.tactical_key = Some(key);
    }

    pub fn meso_fill(&self) -> Option<(egui::TextureId, ViewportBounds)> {
        let key = self.meso_cache_key?;
        let (w, h) = key.size;
        Some((
            self.meso_texture.as_ref()?.id(),
            key.camera.viewport_bounds(w.into(), h.into()),
        ))
    }

    pub fn ensure_meso_layers(&mut self, ctx: &egui::Context, state: &UiState, size: (u32, u32)) {
        if guard_ui_pass("meso layers", || self.render_meso_layers(ctx, state, size)).is_none() {
            self.clear_meso_layers();
        }
    }

    fn clear_meso_layers(&mut self) {
        self.meso_cache_key = None;
        self.meso_texture = None;
        self.meso_contours.clear();
        self.meso_barbs.clear();
        self.last_meso_us = 0.0;
    }

    fn render_meso_layers(&mut self, ctx: &egui::Context, state: &UiState, size: (u32, u32)) {
        let Some(grid) = self
            .grid_for_frame(state)
            .filter(|_| state.meso.enabled)
            .cloned()
        else {
            self.clear_meso_layers();
            return;
        };
        let (max_w, max_h) = Self::map_texture_limits(ctx, state);
        let (width, height) = (size.0.clamp(1, max_w), size.1.clamp(1, max_h));
        let key = MesoCacheKey {
            grid_id: grid.id,
            camera: state.camera,
            size: (width, height),
            backend: self.effective_render_mode(state),
            fill: state.meso.fill_field,
            opacity: state.meso.opacity,
            contour: state.meso.contour_field,
            barbs: state.meso.show_wind_barbs,
        };
        let prev = self.meso_cache_key;
        if prev == Some(key) {
            return;
        }
        let moved = prev.is_none_or(|p| {
            p.grid_id != key.grid_id || p.camera != key.camera || p.size != key.size
        });
        if moved
            || prev.is_none_or(|p| {
                p.fill != key.fill || p.opacity != key.opacity || p.backend != key.backend
            })
        {
            if let Some(field) = key.fill {
                let gpu_time = if key.backend == RenderMode::CudaPtx
                    && let Some(cuda) = &self.cuda
                {
                    cuda.render_meso_mercator(
                        &grid,
                        field,
                        &key.camera,
                        width,
                        height,
                        key.opacity,
                        &mut self.reusable_rgba,
                    )
                    .ok()
                } else {
                    None
                };
                self.last_meso_us = gpu_time.unwrap_or_else(|| {
                    rs_cpu::render_meso_mercator_cpu(
                        &grid,
                        field,
                        &key.camera,
                        width,
                        height,
                        key.opacity,
                        &mut self.reusable_rgba,
                    )
                });
                update_texture(
                    ctx,
                    &mut self.meso_texture,
                    "meso-fill",
                    width,
                    height,
                    &self.reusable_rgba,
                );
            } else {
                self.meso_texture = None;
                self.last_meso_us = 0.0;
            }
        }
        // Isolines are geographic and survive camera movement and opacity edits.
        if prev.is_none_or(|p| p.grid_id != key.grid_id || p.contour != key.contour) {
            self.meso_contours = key.contour.map_or_else(Vec::new, |field| {
                rs_cpu::extract_meso_contours(&grid, field, field.default_contour_step())
                    .into_iter()
                    .map(|line| (line.level, line.points))
                    .collect()
            });
        }
        if moved || prev.is_none_or(|p| p.barbs != key.barbs) {
            self.meso_barbs.clear();
            if key.barbs {
                self.meso_barbs.extend(
                    rs_cpu::sample_wind_barbs(
                        &grid,
                        &key.camera,
                        width.into(),
                        height.into(),
                        68.0,
                    )
                    .into_iter()
                    .map(|b| (b.lat, b.lon, b.u_mps, b.v_mps)),
                );
            }
        }
        self.meso_cache_key = (key.fill.is_none() || self.meso_texture.is_some()).then_some(key);
    }

    fn map_texture_limits(ctx: &egui::Context, state: &UiState) -> (u32, u32) {
        let max = ctx
            .input(|input| input.max_texture_side.min(u32::MAX as usize) as u32)
            .max(1);
        if state.comparing() {
            // Keep both sides aligned without allocating unbounded textures on bad input.
            (max.min(8192), max.min(4320))
        } else {
            (max.min(2560), max.min(1600))
        }
    }

    /// Ensure every visible radar pane has an up-to-date GPU texture matching the current frame,
    /// camera, product, tilt, opacity, smoothing, dealiasing, and backend mode, and keep severe
    /// weather detections synchronized when enabled.
    pub fn ensure_pane_textures(
        &mut self,
        ctx: &egui::Context,
        state: &UiState,
        pane_sizes: &[(usize, (u32, u32))],
    ) {
        if guard_ui_pass("radar panes", || {
            self.render_pane_textures(ctx, state, pane_sizes)
        })
        .is_none()
        {
            self.invalidate_render_caches();
        }
    }

    fn render_pane_textures(
        &mut self,
        ctx: &egui::Context,
        state: &UiState,
        pane_sizes: &[(usize, (u32, u32))],
    ) {
        let Some(current) = self.current_frame(state).cloned() else {
            self.invalidate_render_caches();
            return;
        };
        let pair = state.comparing().then(|| self.compare_frame_pair(state));
        let (max_w, max_h) = Self::map_texture_limits(ctx, state);
        let plot_only = state.meso.enabled
            && state.meso.plot_only
            && state.meso.fill_field.is_some()
            && self.grid_for_frame(state).is_some();

        let effective_mode = self.effective_render_mode(state);
        let opacity_u8 = (state.radar_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        let cam_lat_q = (state.camera.center_lat * 1_000_000.0).round() as i64;
        let cam_lon_q = (state.camera.center_lon * 1_000_000.0).round() as i64;
        let cam_zoom_q = (state.camera.zoom * 100_000.0).round() as i64;

        for &(pane_idx, (raw_w, raw_h)) in pane_sizes {
            let Some(pane) = self.pane_slots.get_mut(pane_idx) else {
                continue;
            };
            // Avoid rendering a hidden radar volume beneath a WOOF field.
            if plot_only && (!state.comparing() || pane_idx == 1) {
                *pane = None;
                continue;
            }

            let frame = match (&pair, pane_idx) {
                (None, _) => &current,
                (Some((Some(obs), _, _)), 0) => obs,
                (Some((_, Some(sim), _)), 1) => sim,
                _ => {
                    *pane = None;
                    continue;
                }
            };
            let width = raw_w.clamp(64.min(max_w), max_w);
            let height = raw_h.clamp(64.min(max_h), max_h);
            let product = state.pane_product(pane_idx);

            // A column product uses every REF tilt. Keep its cache independent of tilt selection.
            let derived = product.is_multi_tilt_derived();
            let tilt = if derived { 0.0 } else { state.target_tilt_deg };
            let Some(sweep_idx) = frame.sweep_index_for(product, tilt) else {
                *pane = None;
                continue;
            };

            let (storm_u_q, storm_v_q) = if product == Product::StormRelativeVelocity {
                let (u, v) = state.storm_motion.uv_mps();
                ((u * 100.0).round() as i32, (v * 100.0).round() as i32)
            } else {
                (0, 0)
            };

            let params = pane_render_params(state, product, width, height);

            let cache_key = RenderCacheKey {
                frame_id: frame.id,
                sweep_idx,
                product,
                render_mode: effective_mode,
                smooth_bilinear: state.smooth_bilinear,
                dealias: params.dealias,
                opacity_u8,
                storm_u_q,
                storm_v_q,
                width,
                height,
                cam_lat_q,
                cam_lon_q,
                cam_zoom_q,
            };

            if let Some(slot) = pane.as_ref()
                && slot.cache_key == cache_key
            {
                continue;
            }

            let Some(sweep) = frame.sweeps.get(sweep_idx) else {
                *pane = None;
                continue;
            };
            let rendered_with_cuda = if effective_mode == RenderMode::CudaPtx
                && let Some(ref cuda) = self.cuda
            {
                if derived {
                    cuda.render_derived_mercator(
                        frame,
                        &state.camera,
                        &params,
                        &mut self.reusable_rgba,
                    )
                } else {
                    cuda.render_sweep(
                        frame,
                        sweep_idx,
                        &state.camera,
                        &params,
                        &mut self.reusable_rgba,
                    )
                }
                .is_ok()
            } else {
                false
            };

            if !rendered_with_cuda {
                self.last_cpu_render_us = render_pane_cpu(
                    frame,
                    sweep_idx,
                    &state.camera,
                    &params,
                    &mut self.reusable_rgba,
                );
            }

            let expected_bytes = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            if self.reusable_rgba.len() != expected_bytes {
                *pane = None;
                continue;
            }

            let color_image = egui::ColorImage::from_rgba_unmultiplied(
                [width as usize, height as usize],
                &self.reusable_rgba,
            );
            let tex_options = if state.smooth_bilinear {
                egui::TextureOptions::LINEAR
            } else {
                egui::TextureOptions::NEAREST
            };

            let bounds = state.camera.viewport_bounds(width as f64, height as f64);
            let sweep_tilt_deg = (!derived).then_some(sweep.elevation_deg);
            let sweep_nyquist_mps = if sweep.nyquist_mps > 0.0 {
                Some(sweep.nyquist_mps)
            } else {
                None
            };

            if let Some(slot) = pane.as_mut() {
                slot.texture.set(color_image, tex_options);
                slot.bounds = bounds;
                slot.sweep_tilt_deg = sweep_tilt_deg;
                slot.sweep_nyquist_mps = sweep_nyquist_mps;
                slot.cache_key = cache_key;
            } else {
                let texture = ctx.load_texture(
                    format!("rs_radar_pane_{pane_idx}"),
                    color_image,
                    tex_options,
                );
                *pane = Some(PaneTextureSlot {
                    texture,
                    bounds,
                    sweep_tilt_deg,
                    sweep_nyquist_mps,
                    cache_key,
                });
            }
        }

        self.ensure_detections(&current, state);
    }

    pub fn ensure_volume_3d_texture(
        &mut self,
        ctx: &egui::Context,
        state: &UiState,
        size: (u32, u32),
    ) {
        if guard_ui_pass("3D volume", || {
            self.render_volume_3d_texture(ctx, state, size)
        })
        .is_none()
        {
            self.vol3d_cache_key = None;
            self.vol3d_texture = None;
            self.cpu_vol3d_cache = rs_cpu::CpuVolume3dCache::new();
        }
    }

    fn render_volume_3d_texture(&mut self, ctx: &egui::Context, state: &UiState, size: (u32, u32)) {
        let Some(frame) = self.current_frame(state).cloned() else {
            self.vol3d_texture = None;
            self.vol3d_cache_key = None;
            return;
        };
        let (max_w, max_h) = Self::map_texture_limits(ctx, state);
        let params = Volume3DParams {
            width: size.0.clamp(1, max_w.min(2560)),
            height: size.1.clamp(1, max_h.min(1600)),
            ..state.volume_3d_params
        };
        let mode = self.effective_render_mode(state);
        let key = (frame.id, mode, state.camera_3d, params);
        if self.vol3d_cache_key == Some(key) {
            return;
        }
        let gpu_us = self
            .cuda
            .as_ref()
            .filter(|_| mode == RenderMode::CudaPtx)
            .and_then(|cuda| {
                cuda.render_volume_3d(&frame, &state.camera_3d, &params, &mut self.reusable_rgba)
                    .ok()
            });
        self.last_vol3d_cuda = gpu_us.is_some();
        self.last_vol3d_us = gpu_us.unwrap_or_else(|| {
            rs_cpu::render_volume_3d_cpu(
                &mut self.cpu_vol3d_cache,
                &frame,
                &state.camera_3d,
                &params,
                &mut self.reusable_rgba,
            )
        });
        update_texture(
            ctx,
            &mut self.vol3d_texture,
            "storm_volume",
            params.width,
            params.height,
            &self.reusable_rgba,
        );
        self.vol3d_cache_key = self.vol3d_texture.as_ref().map(|_| key);
    }

    pub fn vol3d_texture_id(&self) -> Option<egui::TextureId> {
        self.vol3d_texture.as_ref().map(egui::TextureHandle::id)
    }

    // Reuse the pixel allocation while scrubbing, but release it when the dock closes.
    fn invalidate_rhi(&mut self) {
        self.rhi_cache_key = None;
        self.rhi_texture = None;
        self.last_rhi_rgba.clear();
        self.last_rhi_dims = (0, 0);
    }

    fn clear_rhi(&mut self) {
        self.invalidate_rhi();
        self.last_rhi_rgba = Vec::new();
    }

    pub fn ensure_rhi_texture(&mut self, ctx: &egui::Context, state: &UiState, size: (u32, u32)) {
        if !state.rhi_open
            || guard_ui_pass("RHI slice", || self.render_rhi_texture(ctx, state, size)).is_none()
        {
            self.clear_rhi();
        }
    }

    fn render_rhi_texture(&mut self, ctx: &egui::Context, state: &UiState, size: (u32, u32)) {
        let (Some(frame), Some(line)) = (self.focused_frame(state), state.rhi_line) else {
            self.clear_rhi();
            return;
        };
        let (max_w, max_h) = Self::map_texture_limits(ctx, state);
        let params = CrossSectionParams {
            width: size.0.clamp(1, max_w.min(2560)),
            height: size.1.clamp(1, max_h.min(1600)),
            ..state.rhi_params
        };
        let mode = self.effective_render_mode(state);
        let key = (frame.id, mode, line, params);
        if self.rhi_cache_key == Some(key) {
            return;
        }
        let gpu_us = self
            .cuda
            .as_ref()
            .filter(|_| mode == RenderMode::CudaPtx)
            .and_then(|cuda| {
                cuda.render_cross_section(&frame, &line, &params, &mut self.last_rhi_rgba)
                    .ok()
            });
        self.last_rhi_cuda = gpu_us.is_some();
        self.last_rhi_us = gpu_us.unwrap_or_else(|| {
            rs_cpu::render_cross_section_cpu(&frame, &line, &params, &mut self.last_rhi_rgba)
        });
        update_texture(
            ctx,
            &mut self.rhi_texture,
            "vertical_slice",
            params.width,
            params.height,
            &self.last_rhi_rgba,
        );
        if self.rhi_texture.is_some() {
            self.rhi_cache_key = Some(key);
            self.last_rhi_dims = (params.width, params.height);
        } else {
            self.clear_rhi();
        }
    }

    /// Top-to-bottom straight RGBA8 pixels and dimensions of the displayed RHI.
    pub fn rhi_pixel_buffer(&self) -> Option<(&[u8], u32, u32)> {
        let (w, h) = self.last_rhi_dims;
        valid_rgba(w, h, &self.last_rhi_rgba).then_some((&self.last_rhi_rgba, w, h))
    }

    pub fn rhi_texture_id(&self) -> Option<egui::TextureId> {
        self.rhi_texture.as_ref().map(egui::TextureHandle::id)
    }

    /// Snapshot live GPU/CPU telemetry for the top HUD badge and acceleration drawer.
    pub fn telemetry(&self, state: &UiState) -> BackendTelemetry {
        match &self.cuda {
            Some(cuda) => {
                let mut tel = cuda.telemetry();
                if state.render_mode == RenderMode::CpuRayon {
                    tel.last_render_us = self.last_cpu_render_us;
                    tel.last_detect_us = self.last_cpu_detect_us;
                }
                tel
            }
            None => BackendTelemetry {
                cuda_available: false,
                cuda_device_name: String::new(),
                cuda_compute_cap: (0, 0),
                vram_total_mb: 0,
                vram_free_mb: 0,
                vram_ring_used_mb: 0.0,
                vram_resident_sweeps: 0,
                vram_max_sweeps_est: 0,
                ptx_kernel_launches: 0,
                last_render_us: self.last_cpu_render_us,
                last_detect_us: self.last_cpu_detect_us,
                last_error: self.cuda_init_error.clone(),
            },
        }
    }

    fn effective_render_mode(&self, state: &UiState) -> RenderMode {
        if state.render_mode == RenderMode::CudaPtx && self.cuda.is_some() {
            RenderMode::CudaPtx
        } else {
            RenderMode::CpuRayon
        }
    }

    fn ensure_detections(&mut self, frame: &CompactFrame, state: &UiState) {
        if !state.overlays.show_detections {
            if !self.detections.is_empty() || self.detection_cache_key.is_some() {
                self.detections.clear();
                self.detection_cache_key = None;
            }
            return;
        }

        let effective_mode = self.effective_render_mode(state);
        let tilt_tenths = (state.target_tilt_deg * 10.0).round() as i32;
        let key = (frame.id, tilt_tenths, effective_mode);
        if self.detection_cache_key == Some(key) {
            return;
        }

        let gpu_markers = if effective_mode == RenderMode::CudaPtx
            && let Some(ref cuda) = self.cuda
        {
            cuda.detect_signatures(frame, state.target_tilt_deg).ok()
        } else {
            None
        };

        self.detections = match gpu_markers {
            Some(markers) => markers,
            None => {
                let t0 = Instant::now();
                let markers = rs_cpu::detect_signatures_cpu(frame, state.target_tilt_deg);
                self.last_cpu_detect_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
                markers
            }
        };
        self.detection_cache_key = Some(key);
    }

    fn refresh_mping(&self) {
        let ctx = self.repaint_ctx.clone();
        self.mping_manager
            .refresh_async(Some(Arc::new(move || ctx.request_repaint())));
    }

    fn refresh_tracks(&mut self, state: &UiState) {
        let frames = self.timeline(state).frames();
        let (Some(first), Some(last)) = (frames.first(), frames.last()) else {
            self.track_key = None;
            self.rotation_tracks.clear();
            return;
        };
        let key = TrackKey {
            count: frames.len(),
            first: first.id,
            last: last.id,
            tilt: state.target_tilt_deg,
        };
        if state.loading_progress.is_some()
            || self.track_key == Some(key)
            || self.tracks_pending
            || !state.overlays.show_rotation_tracks
        {
            return;
        }
        let frames = frames.to_vec();
        // Coalesce rapid archive arrivals into a single subsequent Rayon pass.
        if self
            .track_key
            .is_some_and(|old| old.tilt != key.tilt || old.first != key.first)
        {
            self.rotation_tracks.clear();
        }
        self.tracks_pending = true;
        self.track_key = Some(key);
        let ctx = self.repaint_ctx.clone();
        let tx = self.background_tx.clone();
        spawn_worker(
            "rs-tracks",
            &self.repaint_ctx,
            &self.background_tx,
            move |err| BackgroundResult::Tracks(key, Err(err)),
            move || {
                let points = rs_cpu::compute_rotation_tracks(&frames, key.tilt);
                let _ = tx.send(BackgroundResult::Tracks(key, Ok(points)));
                ctx.request_repaint();
            },
        );
    }

    fn probe_arwen(&mut self, cfg: &ArwenRunConfig) {
        if self.bootstrap_cancel.is_some() {
            return;
        }
        self.probe_generation = self.probe_generation.wrapping_add(1);
        self.arwen_status.bootstrap.probing = true;
        let generation = self.probe_generation;
        let cfg = cfg.clone();
        let tx = self.background_tx.clone();
        let ctx = self.repaint_ctx.clone();
        spawn_worker(
            "rs-probe",
            &self.repaint_ctx,
            &self.background_tx,
            move |err| BackgroundResult::Probe(generation, Err(err)),
            move || {
                let status =
                    rs_arwen::probe_arwen_bootstrap(&cfg.arwen_python_or_dir, &cfg.geog_root);
                let _ = tx.send(BackgroundResult::Probe(generation, Ok(Box::new(status))));
                ctx.request_repaint();
            },
        );
    }

    fn install_arwen(&mut self, cfg: &ArwenRunConfig, task: ArwenInstallTask) {
        if self.bootstrap_cancel.is_some() {
            return;
        }
        // Discard a slower runtime probe if installation has already begun.
        self.probe_generation = self.probe_generation.wrapping_add(1);
        let health = &mut self.arwen_status.bootstrap;
        health.probing = false;
        health.installing = true;
        health.install_progress = 0.0;
        health.install_stage = "Locating runtime…".into();
        health.install_log.clear();
        health.last_error = None;
        let cancel = Arc::new(AtomicBool::new(false));
        self.bootstrap_cancel = Some(cancel.clone());
        let hint = cfg.arwen_python_or_dir.clone();
        let tx = self.background_tx.clone();
        let ctx = self.repaint_ctx.clone();
        self.bootstrap_worker = spawn_worker(
            "rs-install",
            &self.repaint_ctx,
            &self.background_tx,
            |err| BackgroundResult::Installed(Err(err)),
            move || {
                let env = rs_arwen::install_environment(&hint);
                let major = rs_arwen::detect_cuda_major();
                let result =
                    rs_arwen::run_install_task(task, &env, major, &cancel, |line, fraction| {
                        let _ =
                            tx.send(BackgroundResult::InstallProgress(line.to_owned(), fraction));
                        ctx.request_repaint();
                    });
                let _ = tx.send(BackgroundResult::Installed(result));
                ctx.request_repaint();
            },
        );
    }

    fn switch_feed(&mut self, state: &mut UiState) {
        self.obs_request = None;
        self.cancel_active_job();
        self.auto_play_armed = false;
        if self.current_meso_grid.is_some() {
            state.meso_bar_open = false;
        }
        self.clear_analysis(state);
    }

    // Serialize sweeps with model launches. The previous worker reaps its process
    // and purges its own run before a sweep can touch shared preparation data.
    fn sweep_arwen_cache(&mut self, policy: CleanupPolicy) {
        let previous = self.arwen_worker.take();
        let tx = self.background_tx.clone();
        let ctx = self.repaint_ctx.clone();
        self.arwen_worker = spawn_worker(
            "rs-cleanup",
            &self.repaint_ctx,
            &self.background_tx,
            BackgroundResult::Warning,
            move || {
                if let Some(previous) = previous {
                    let _ = previous.join();
                }
                let cache_root = rs_ingest::default_cache_dir();
                let report = sweep_stale_arwen_runs(&cache_root, None, &policy);
                if report.bytes_reclaimed > 0 {
                    eprintln!("ArWen cache reclaimed {:.2} MB", report.reclaimed_mb());
                    let _ = tx.send(BackgroundResult::Reclaimed(report.bytes_reclaimed));
                    ctx.request_repaint();
                }
            },
        );
    }

    /// Apply the studio settings without restarting the current domain's scan clock.
    pub fn set_rapid_cycle_config(&mut self, cfg: rs_arwen::RapidCycleConfig) {
        if self.rapid_scheduler.config != cfg {
            self.rapid_scheduler.config = RapidRefreshScheduler::new(cfg).config;
        }
    }

    /// Wall-clock estimate for the HUD. Actual eligibility uses the incoming scan's UTC.
    pub fn rapid_cycle_next_secs(&self) -> Option<u32> {
        self.rapid_cycle_next_secs_at(Utc::now())
    }

    fn rapid_cycle_next_secs_at(&self, now: DateTime<Utc>) -> Option<u32> {
        let cfg = self.rapid_scheduler.config;
        if !cfg.enabled {
            return None;
        }
        let Some(last) = self.rapid_scheduler.metrics.last_cycle_utc else {
            return Some(0);
        };
        let elapsed = (now - last).num_seconds();
        let remaining = cfg.min_cycle_interval_secs.saturating_add_signed(-elapsed);
        Some(u32::try_from(remaining).unwrap_or(u32::MAX))
    }

    fn rapid_session_ready(&self, state: &UiState) -> bool {
        self.rapid_scheduler.config.enabled
            && state.arwen_config.flash_da.enabled
            && (self.arwen_status.running || state.da_hud_open)
            && self.current_wrf_state.is_some()
            && !self.rapid_pending
            && !self.arwen_status.da.active
    }

    fn should_poll_rapid_obs(&self, state: &UiState) -> bool {
        state.feed_mode == DataFeedMode::ArwenSim
            && self.rapid_session_ready(state)
            && self.obs_request.is_none()
            && state.arwen_config.launch_mode != ArwenLaunchMode::ReanalysisHistorical
            && state
                .arwen_config
                .reanalysis_cycle_utc
                .trim()
                .eq_ignore_ascii_case("latest")
            && rs_ingest::find_site(&state.current_site_id)
                .is_some_and(|s| s.network == SiteNetwork::Wsr88d)
    }

    fn trigger_rapid_cycle(&mut self, state: &mut UiState) {
        if self.rapid_pending || self.arwen_status.da.active {
            self.toast(
                ToastKind::Warn,
                "Rapid FlashDA",
                "An analysis is already running",
            );
            return;
        }
        let Some(wrf) = self.current_wrf_state.clone() else {
            self.toast(
                ToastKind::Warn,
                "Rapid FlashDA",
                "Load a WRF background first",
            );
            return;
        };
        let Some(latest) = self
            .obs_ring
            .frames()
            .iter()
            .rev()
            .find(|frame| !frame.is_arwen_model() && !frame.sweeps.is_empty())
        else {
            self.toast(
                ToastKind::Warn,
                "Rapid FlashDA",
                "Load a radar observation first",
            );
            return;
        };
        if !self.rapid_scheduler.should_trigger(latest.timestamp_utc) {
            self.toast(
                ToastKind::Warn,
                "Rapid FlashDA",
                "Waiting for the next radar window",
            );
            return;
        }
        let mut scheduler = self.rapid_scheduler.clone();
        let mut cfg = state.arwen_config.flash_da.clone();
        cfg.enabled = true;
        let job = FlashDaJob::new(
            &self.obs_ring,
            latest,
            &cfg,
            scheduler.metrics.completed_cycles.saturating_add(1),
        );
        // Live station reports must not be blended into historical radar replays.
        let stations: Vec<_> = self
            .surface_obs
            .iter()
            .filter(|ob| (ob.timestamp_utc - job.base).abs() <= chrono::Duration::hours(1))
            .cloned()
            .collect();
        let cuda = self.cuda.clone();
        let tx = self.tx_events.clone();
        let ctx = self.repaint_ctx.clone();
        self.rapid_pending = true;
        self.arwen_status.da.active = true;
        self.arwen_status.da.stage_label = "Rapid FlashDA".into();
        spawn_worker(
            "rs-rapid-cycle",
            &self.repaint_ctx,
            &self.tx_events,
            EngineEvent::RapidFailed,
            move || {
                let scans = job.scan_refs();
                let adapter = cuda.as_deref().map(CudaFlashDaAdapter);
                let output = scheduler.run_rapid_cycle(
                    &wrf,
                    &[],
                    &scans,
                    &stations,
                    &cfg,
                    adapter
                        .as_ref()
                        .map(|gpu| gpu as &dyn FlashDaGpuAccelerator),
                    &mut |stage| {
                        let _ = tx.send(EngineEvent::FlashDaStage(stage.into()));
                        ctx.request_repaint();
                    },
                );
                let _ = tx.send(EngineEvent::FlashDaComplete {
                    output: Box::new(output),
                    base: job.base,
                    standalone: false,
                    rapid: Some(Box::new(scheduler.metrics)),
                });
                ctx.request_repaint();
            },
        );
    }

    // Replace extrapolated leads without moving the camera or advancing the model clock.
    fn refresh_rapid_leads(&mut self, state: &UiState, frames: Vec<CompactFrame>) {
        if frames.is_empty() {
            return;
        }
        let mut retained: Vec<_> = self
            .sim_ring
            .frames()
            .iter()
            .filter(|f| !self.da_leads.contains(&f.id))
            .cloned()
            .collect();
        let model = retained.last().cloned();
        self.da_leads.clear();
        for frame in frames {
            if model
                .as_ref()
                .is_none_or(|m| m.site_id == frame.site_id && m.timestamp_utc < frame.timestamp_utc)
            {
                self.da_leads.insert(frame.id);
                retained.push(Arc::new(frame));
            }
        }
        self.sim_ring.replace_all(retained);
        if state.feed_mode == DataFeedMode::ArwenSim {
            self.ring.replace_all(self.sim_ring.frames().to_vec());
        }
    }

    fn start_arwen(&mut self, state: &mut UiState) {
        let mut cfg = state.arwen_config.clone();
        let flash = cfg.launch_mode == ArwenLaunchMode::FlashDaNowcast;
        let standalone = flash && !self.arwen_status.bootstrap.ready_for_real_runs();
        let mut observations = self.obs_ring.frames().iter().rev().filter(|frame| {
            !frame.is_arwen_model()
                && frame.sweeps.iter().any(|s| {
                    matches!(
                        s.product,
                        Product::Reflectivity | Product::CompositeReflectivity
                    )
                })
        });
        let nowcast = if flash || cfg.flash_da.instant_5min_nowcast {
            observations.next().map(|latest| {
                let prior = observations
                    .find(|f| f.site_id == latest.site_id && f.timestamp_utc < latest.timestamp_utc)
                    .cloned();
                (prior, latest.clone())
            })
        } else {
            None
        };
        if standalone && nowcast.is_none() {
            state.status_banner = "Load a radar reflectivity scan to start a nowcast".into();
            self.toast(ToastKind::Warn, "FlashDA", &state.status_banner);
            if !self.arwen_status.running {
                self.progress_tracker
                    .start(cfg.duration_hours, cfg.scan_interval_min);
                self.arwen_status.da = Default::default();
                self.arwen_progress(state, "error", state.status_banner.clone());
            }
            return;
        }
        if flash {
            cfg.init_source = rs_core::ArwenInitSource::Hrrr;
            cfg.dx_m = 1000;
            cfg.flash_da.enabled = true;
            cfg.flash_da.instant_5min_nowcast = true;
        }
        // switch_feed drops the full sounding volume. Borrow its Arc for one
        // cycle, or defer the cycle to the first decoded HRRR volume.
        let job = nowcast.as_ref().filter(|_| flash).map(|(_, latest)| {
            FlashDaJob::new(
                &self.obs_ring,
                latest,
                &cfg.flash_da,
                self.arwen_status.da.cycle_index.saturating_add(1),
            )
        });
        let background = job.as_ref().and_then(|_| self.current_wrf_state.take());
        let motion = state.storm_motion;
        self.switch_feed(state);
        self.showing_nowcast = false;
        self.da_leads.clear();
        self.sim_ring.clear();
        state.verify_report = None;
        self.sim_grids.clear();
        state.loading_progress = None;
        state.playing = false;
        state.feed_mode = DataFeedMode::ArwenSim;
        state.current_site_id.clone_from(&cfg.site_id);
        state.camera.focus_site(cfg.center_lat, cfg.center_lon, 7.6);
        self.ring.clear();
        self.invalidate_render_caches();
        state.current_frame_idx = 0;
        let message = if nowcast.is_some() {
            "Generating 5-minute radar nowcast".into()
        } else {
            "Starting ArWen…".into()
        };
        let vram = self.telemetry(state).vram_total_mb as f32 / 1024.0;
        let plan = rs_arwen::plan_arwen_tiles(&cfg, vram);
        self.arwen_status = ArwenStatus {
            running: true,
            bootstrap: std::mem::take(&mut self.arwen_status.bootstrap),
            external_gpuwm_detected: self.arwen_status.external_gpuwm_detected,
            external_gpuwm_info: std::mem::take(&mut self.arwen_status.external_gpuwm_info),
            tile_streaming_active: plan.will_stream,
            estimated_vram_gb: if plan.will_stream {
                plan.tile_vram_gb
            } else {
                plan.resident_vram_gb
            },
            ..Default::default()
        };
        self.progress_tracker
            .start(cfg.duration_hours, cfg.scan_interval_min);
        if nowcast.is_some() {
            self.arwen_status.da.active = true;
            self.arwen_status.da.stage_label = "5-minute nowcast".into();
        }
        self.arwen_progress(
            state,
            if standalone { "flash_da" } else { "domain" },
            message,
        );
        let cancel = Arc::new(AtomicBool::new(false));
        self.arwen_cancel = Some(cancel.clone());
        let previous = self.arwen_worker.take();
        let worker = ArwenWorker {
            cancel,
            tx: self.tx_events.clone(),
            background_tx: self.background_tx.clone(),
            ctx: self.repaint_ctx.clone(),
            cuda: self
                .cuda
                .clone()
                .filter(|_| state.render_mode == RenderMode::CudaPtx),
            export_dir: cfg.export_radar_files.then(|| export_directory(&cfg)),
        };
        self.arwen_worker = spawn_worker(
            "rs-arwen",
            &self.repaint_ctx,
            &self.tx_events,
            |err| EngineEvent::ArwenStopped(Err(err)),
            move || {
                // Publish the entire preview in one repaint, ahead of process cleanup,
                // runtime probing, VRAM uploads and disk I/O.
                if let Some((prior, latest)) = nowcast
                    && !worker.cancelled()
                {
                    let started = Instant::now();
                    let frames = rs_arwen::nowcast_flow::generate_5min_nowcast_frames(
                        prior.as_deref(),
                        &latest,
                        motion,
                        &rs_arwen::NowcastFlowConfig {
                            total_lead_minutes: cfg.flash_da.nowcast_lead_minutes,
                            ..Default::default()
                        },
                    );
                    if !worker.cancelled() {
                        worker.send(EngineEvent::ArwenNowcast {
                            frames,
                            base: latest.timestamp_utc,
                            elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
                            standalone: standalone && background.is_none(),
                        });
                    }
                }
                // Reap the previous gpuwm process before launching another, off the UI thread.
                if let Some(previous) = previous {
                    let _ = previous.join();
                }
                if worker.cancelled() {
                    return;
                }
                let result = thread::scope(|scope| {
                    // Never block the output poller on a CPU analysis. On cold
                    // starts it hands off just the first WRF Arc, then drops the
                    // sender. A failed/cancelled launch also closes the channel.
                    let mut first_wrf = None;
                    if let Some(cycle) = job
                        && (background.is_some() || !standalone)
                    {
                        let (tx, rx) = mpsc::channel();
                        if background.is_none() {
                            first_wrf = Some(tx);
                        }
                        let (worker, config) = (&worker, &cfg.flash_da);
                        thread::Builder::new()
                            .name("rs-flash-da".into())
                            .spawn_scoped(scope, move || {
                                if let Some(wrf) = background.or_else(|| rx.recv().ok()) {
                                    worker.assimilate(cycle, &wrf, config, standalone);
                                }
                            })
                            .map_err(|err| format!("Could not start FlashDA: {err}"))?;
                    }
                    if standalone {
                        Ok(None)
                    } else {
                        worker.run(&cfg, first_wrf).map(Some)
                    }
                });
                if let Some(result) = result.transpose()
                    && !worker.cancelled()
                {
                    worker.send(EngineEvent::ArwenStopped(result));
                }
            },
        );
    }

    fn cancel_active_job(&mut self) {
        if self.rapid_pending {
            self.rapid_pending = false;
            self.arwen_status.da.active = false;
        }
        if let Some(flag) = self.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        if let Some(cancel) = self.arwen_cancel.take() {
            cancel.store(true, Ordering::Release);
            if let Some(worker) = &self.arwen_worker {
                worker.thread().unpark();
            }
            self.arwen_status.running = false;
            self.arwen_status.da.active = false;
            self.progress_tracker.ingest_event("", "ArWen stopped");
            self.sync_arwen_progress();
            self.arwen_status.eta_secs = None;
            self.arwen_status.stage = "Stopped".into();
            self.arwen_status.last_message = "ArWen stopped".into();
        }
        // Disconnect old senders, including a quiet LIVE poll already in flight.
        (self.tx_events, self.rx_events) = mpsc::channel();
    }

    fn begin_job(&mut self) -> Arc<AtomicBool> {
        self.cancel_active_job();
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        cancel
    }

    fn active_site_lat_lon(&self, state: &UiState) -> (f64, f64) {
        if let Some(frame) = self.current_frame(state) {
            return (frame.site_lat, frame.site_lon);
        }
        if let Some(site) = rs_ingest::find_site(&state.current_site_id) {
            return (site.lat, site.lon);
        }
        (DEFAULT_SITE_LAT, DEFAULT_SITE_LON)
    }

    fn is_live_ring_for_site(&self, state: &UiState, site_id: &str) -> bool {
        if state.feed_mode != DataFeedMode::Live || self.ring.is_empty() {
            return false;
        }
        let target_code = rs_ingest::find_site(site_id)
            .map(|s| s.code.as_str())
            .unwrap_or(site_id);
        self.ring.frames().first().is_some_and(|f| {
            f.site_id.eq_ignore_ascii_case(site_id) || f.site_id.eq_ignore_ascii_case(target_code)
        })
    }

    fn spawn_fetch_live(&mut self, state: &mut UiState, ctx: &egui::Context, replace_ring: bool) {
        self.last_live_poll = Instant::now();
        let site_query = state.current_site_id.clone();
        let display_code = rs_ingest::find_site(&site_query)
            .map(|s| s.code.clone())
            .unwrap_or_else(|| site_query.trim().to_ascii_uppercase());

        state.loading_progress = Some((0, 1, format!("Fetching LIVE {display_code}…")));
        state.status_banner = format!("Fetching LIVE radar scan for {display_code}…");

        let cancel = self.begin_job();
        let tx = self.tx_events.clone();
        let cuda = self.cuda.clone();
        let ctx_bg = ctx.clone();

        spawn_worker(
            "rs-fetch-live",
            &self.repaint_ctx,
            &self.tx_events,
            EngineEvent::Error,
            move || {
                let res = if let Some(site) = rs_ingest::find_site(&site_query) {
                    rs_ingest::fetch_live_site(site, None)
                } else {
                    rs_ingest::fetch_live_us_latest(&site_query, None)
                };

                if cancel.load(Ordering::Relaxed) {
                    return;
                }

                match res {
                    Ok(frame) => {
                        if let Some(ref cuda_arc) = cuda {
                            let _ = cuda_arc.preload_frame(&frame);
                        }
                        let status = format!(
                            "LIVE {} {} ({})",
                            frame.site_id,
                            frame.timestamp_utc.format("%H:%M:%SZ"),
                            frame.source_label
                        );
                        if replace_ring {
                            let _ = tx.send(EngineEvent::ReplaceFrames {
                                frames: vec![frame],
                                status,
                                focus_site: false,
                                jump_to_last: true,
                            });
                        } else {
                            let _ = tx.send(EngineEvent::PushFrame {
                                frame,
                                progress: None,
                                jump_to_new: true,
                                clear_ring_first: false,
                            });
                            let _ = tx.send(EngineEvent::Finished { status });
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(EngineEvent::Error(format!("LIVE {display_code}: {err}")));
                    }
                }
                ctx_bg.request_repaint();
            },
        );
    }

    fn spawn_quiet_live_poll(&self, state: &UiState) {
        let site_query = state.current_site_id.clone();
        let jump_to_new = !state.playing
            && (self.ring.is_empty()
                || state.current_frame_idx.saturating_add(1) >= self.ring.len());
        let tx = self.tx_events.clone();
        let cuda = self.cuda.clone();
        let ctx_bg = self.repaint_ctx.clone();
        let guard = AtomicFlagGuard(self.live_poll_in_flight.clone());
        spawn_worker(
            "rs-live-poll",
            &self.repaint_ctx,
            &self.tx_events,
            EngineEvent::Warning,
            move || {
                let _guard = guard;
                let res = if let Some(site) = rs_ingest::find_site(&site_query) {
                    rs_ingest::fetch_live_site(site, None)
                } else {
                    rs_ingest::fetch_live_us_latest(&site_query, None)
                };

                let frame = match res {
                    Ok(frame) => frame,
                    Err(err) => {
                        let _ = tx.send(EngineEvent::Warning(format!("LIVE {site_query}: {err}")));
                        ctx_bg.request_repaint();
                        return;
                    }
                };
                if let Some(ref cuda_arc) = cuda {
                    let _ = cuda_arc.preload_frame(&frame);
                }
                let _ = tx.send(EngineEvent::PushFrame {
                    frame,
                    progress: None,
                    jump_to_new,
                    clear_ring_first: false,
                });
                ctx_bg.request_repaint();
            },
        );
    }
}

impl Drop for RadarEngine {
    fn drop(&mut self) {
        self.cancel_active_job();
        if let Some(flag) = self.bootstrap_cancel.take() {
            flag.store(true, Ordering::Release);
        }
        if let Some(worker) = self.bootstrap_worker.take() {
            let _ = worker.join();
        }
        if let Some(worker) = self.arwen_worker.take() {
            // Wait for the worker's RunCleanup guard, including a pending Stop.
            let _ = worker.join();
        }
    }
}

fn wrf_bounds(wrf: &WrfFullState3D, camera: MercatorCamera) -> Option<ViewportBounds> {
    let n = wrf.nx.checked_mul(wrf.ny)?;
    if n == 0 || wrf.lats.len() != n || wrf.lons.len() != n {
        return None;
    }
    let extent = |values: &[f32]| {
        values
            .iter()
            .fold((f32::NAN, f32::NAN), |(lo, hi), &x| (lo.min(x), hi.max(x)))
    };
    let (south, north) = extent(&wrf.lats);
    let (west, east) = extent(&wrf.lons);
    let (mx_min, my_min) = rs_core::lat_lon_to_merc_norm(north.into(), west.into());
    let (mx_max, my_max) = rs_core::lat_lon_to_merc_norm(south.into(), east.into());
    (mx_min < mx_max && my_min < my_max).then_some(ViewportBounds {
        mx_min,
        my_min,
        mx_max,
        my_max,
        world_px: camera.world_px(),
    })
}

fn fetch_barnes_grid(lat: f64, lon: f64) -> Result<BarnesAnalysis, String> {
    let raw = rs_ingest::surface_obs::fetch_live_surface_obs(
        (lat - 3.5).max(-90.0),
        (lon - 3.5).max(-180.0),
        (lat + 3.5).min(90.0),
        (lon + 3.5).min(180.0),
    )?;
    barnes_grid(raw, lat, lon)
}

fn barnes_grid(
    raw: Vec<rs_ingest::surface_obs::RawSurfaceOb>,
    lat: f64,
    lon: f64,
) -> Result<BarnesAnalysis, String> {
    let stations: Vec<_> = raw
        .into_iter()
        .map(|ob| SurfaceStationOb {
            station_id: ob.station_id,
            lat: ob.lat,
            lon: ob.lon,
            elev_m: ob.elev_m,
            temp_f: ob.temp_f,
            dewpoint_f: ob.dewpoint_f,
            mslp_hpa: ob.mslp_hpa,
            u10_mps: ob.u10_mps,
            v10_mps: ob.v10_mps,
            timestamp_utc: ob.timestamp_utc,
        })
        .collect();
    let valid = stations
        .iter()
        .map(|ob| ob.timestamp_utc)
        .max()
        .ok_or("No ASOS observations in view")?;
    let grid = run_barnes_surface_analysis(
        &stations,
        lat,
        lon,
        180,
        180,
        3500.0,
        BarnesConfig::default(),
    );
    if grid.stations_used == 0 {
        return Err("No usable ASOS observations in view".into());
    }
    let status = format!(
        "BARNES SFC: {} ASOS | {:.1}ms",
        grid.stations_used, grid.elapsed_ms
    );
    Ok((
        Arc::new(rs_arwen::meso_compute::meso_grid_from_barnes(&grid, valid)),
        status,
        stations,
    ))
}

fn pane_render_params(state: &UiState, product: Product, width: u32, height: u32) -> RenderParams {
    RenderParams {
        width,
        height,
        product,
        smooth_bilinear: state.smooth_bilinear,
        dealias: state.dealias_enabled
            && (product.is_velocity() || product == Product::AzimuthalShear),
        opacity: state.radar_opacity,
        storm_motion: state.storm_motion,
    }
}

fn render_pane_cpu(
    frame: &CompactFrame,
    sweep_idx: usize,
    camera: &MercatorCamera,
    params: &RenderParams,
    rgba: &mut Vec<u8>,
) -> f64 {
    if params.product.is_multi_tilt_derived() {
        rs_cpu::render_derived_mercator_cpu(frame, camera, params, rgba)
    } else {
        rs_cpu::render_sweep_cpu(frame, &frame.sweeps[sweep_idx], camera, params, rgba)
    }
}

// Freeze the view and retain just the selected scans while the UI keeps playing.
struct PaneExport {
    frames: Vec<(Arc<CompactFrame>, usize)>,
    camera: MercatorCamera,
    params: RenderParams,
    delay_ms: Option<u16>,
}

impl PaneExport {
    fn capture(engine: &RadarEngine, state: &UiState, animated: bool) -> Result<Self, String> {
        let product = state.active_product();
        let tilt = if product.is_multi_tilt_derived() {
            0.0
        } else {
            state.target_tilt_deg
        };
        let mut frames = Vec::new();
        if animated {
            let timeline = if state.comparing() && state.active_pane == 0 {
                &engine.obs_ring
            } else if engine.timeline(state).is_empty() {
                &engine.sim_ring
            } else {
                engine.timeline(state)
            };
            frames.extend(
                timeline
                    .frames()
                    .iter()
                    .rev()
                    .filter_map(|frame| {
                        Some((frame.clone(), frame.sweep_index_for(product, tilt)?))
                    })
                    .take(12),
            );
            frames.reverse();
        } else if let Some(frame) = engine.focused_frame(state)
            && let Some(idx) = frame.sweep_index_for(product, tilt)
        {
            frames.push((frame, idx));
        }
        if frames.is_empty() {
            return Err(format!(
                "No {} scan available to export",
                product.short_code()
            ));
        }
        let (w, h) = engine
            .pane_slot(state.active_pane)
            .map(|slot| (slot.cache_key.width, slot.cache_key.height))
            .unwrap_or((1280, 720));
        // Scale world pixels along with the raster to preserve the pane's extent.
        // Bound the 12 simultaneous animation buffers even on large displays.
        let scale = if animated {
            (1920.0 / f64::from(w.max(h))).min(1.0)
        } else {
            (3840.0 / f64::from(w.max(h))).min(2.0)
        };
        let dimension = |px| (f64::from(px) * scale).round().max(1.0) as u32;
        let mut camera = state.camera;
        camera.zoom += scale.log2();
        Ok(Self {
            frames,
            camera,
            params: pane_render_params(state, product, dimension(w), dimension(h)),
            delay_ms: animated.then(|| (1000.0 / state.clamped_fps()).round() as u16),
        })
    }

    fn caption(&self, index: usize) -> String {
        let (frame, sweep) = &self.frames[index];
        let mut site = frame.site_id.trim().to_ascii_uppercase();
        site.retain(|c| c.is_ascii_graphic());
        let product = self.params.product;
        let code = product.short_code();
        if self.delay_ms.is_some() {
            return format!(
                "VIBERADARIO | {site} | {code} | {} | F{:02}/{:02}",
                frame.timestamp_utc.format("%H:%MZ"),
                index + 1,
                self.frames.len()
            );
        }
        // Column products combine multiple sweeps and have no single elevation.
        let tilt = if product.is_multi_tilt_derived() {
            String::new()
        } else {
            format!(" {:.1} DEG", frame.sweeps[*sweep].elevation_deg)
        };
        format!(
            "VIBERADARIO | {site} | {code}{tilt} | {}",
            frame.timestamp_utc.format("%Y-%m-%d %H:%MZ")
        )
    }

    fn save(&self, directory: &Path) -> Result<(PathBuf, usize), String> {
        let stamp = Utc::now().format("%Y%m%d-%H%M%S-%fZ").to_string();
        let RenderParams { width, height, .. } = self.params;
        let render = |index: usize| {
            let (frame, sweep) = &self.frames[index];
            let mut rgba = Vec::new();
            render_pane_cpu(frame, *sweep, &self.camera, &self.params, &mut rgba);
            (rgba, self.caption(index))
        };
        if let Some(delay) = self.delay_ms {
            let path = directory.join(format!("Nowcast-{stamp}.apng"));
            let rendered: Vec<_> = (0..self.frames.len()).map(render).collect();
            let frames: Vec<_> = rendered
                .iter()
                .map(|(rgba, caption)| ExportFrame {
                    width,
                    height,
                    rgba,
                    label: caption,
                })
                .collect();
            let bytes = loop_export::write_nowcast_loop_apng(&path, &frames, delay)?;
            Ok((path, bytes))
        } else {
            let path = directory.join(format!("Snapshot-{stamp}.png"));
            // The snapshot owns its pixels, so stamp in place without copying the footer.
            let (mut rgba, caption) = render(0);
            loop_export::stamp_export_badge(&mut rgba, width, height, &caption);
            let bytes = loop_export::write_snapshot_png(&path, width, height, &rgba)?;
            Ok((path, bytes))
        }
    }
}

fn export_directory(cfg: &ArwenRunConfig) -> PathBuf {
    let dir = cfg.export_dir.trim().trim_matches('"');
    if dir.is_empty() {
        std::env::var_os("LOCALAPPDATA")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("VibeRadarIO")
            .join("exports")
    } else {
        PathBuf::from(dir)
    }
}

struct FlashDaJob {
    base: DateTime<Utc>,
    cycle_index: u32,
    scans: Vec<(u32, Arc<CompactFrame>)>,
}

impl FlashDaJob {
    fn scan_refs(&self) -> Vec<(u32, &CompactFrame)> {
        self.scans
            .iter()
            .map(|(slot, frame)| (*slot, frame.as_ref()))
            .collect()
    }

    fn new(
        ring: &FrameRing,
        latest: &CompactFrame,
        cfg: &rs_core::FlashDaConfig,
        cycle_index: u32,
    ) -> Self {
        let base = latest.timestamp_utc;
        let mut sites = HashSet::from([latest.site_id.as_str()]);
        let mut slots = HashSet::new();
        let mut scans = Vec::new();
        // The operator accepts four five-minute slots, oldest first. Keep
        // the newest volume per site/slot even for rapid-update radars.
        let window = chrono::Duration::minutes(cfg.da_window_minutes.min(15).into());
        for frame in ring.frames().iter().rev() {
            let age = base - frame.timestamp_utc;
            if age > window {
                break;
            }
            if age < chrono::Duration::zero() || frame.is_arwen_model() {
                continue;
            }
            let site = frame.site_id.as_str();
            if !sites.contains(site) && sites.len() >= cfg.max_radar_sites as usize {
                continue;
            }
            let slot = 3u32.saturating_sub(((age.num_seconds() + 150) / 300) as u32);
            if slots.insert((site, slot)) {
                sites.insert(site);
                scans.push((slot, frame.clone()));
            }
        }
        scans.reverse();
        Self {
            base,
            cycle_index,
            scans,
        }
    }
}

struct ArwenWorker {
    cancel: Arc<AtomicBool>,
    tx: Sender<EngineEvent>,
    background_tx: Sender<BackgroundResult>,
    ctx: egui::Context,
    cuda: Option<Arc<CudaEngine>>,
    export_dir: Option<PathBuf>,
}

// Only app-created directories get a guard. The supervised child is dropped
// first, including on cancellation, failed launches and errors in the poller.
struct RunCleanup<'a> {
    worker: &'a ArwenWorker,
    dir: &'a Path,
}

impl Drop for RunCleanup<'_> {
    fn drop(&mut self) {
        self.worker
            .record_reclaimed(purge_run_dir(self.dir).bytes_reclaimed);
    }
}

impl ArwenWorker {
    fn record_reclaimed(&self, bytes: u64) {
        // Stop disconnects the feed channel before the worker can finish.
        if bytes > 0
            && self
                .background_tx
                .send(BackgroundResult::Reclaimed(bytes))
                .is_ok()
        {
            self.ctx.request_repaint();
        }
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    fn send(&self, event: EngineEvent) {
        if self.tx.send(event).is_ok() {
            self.ctx.request_repaint();
        }
    }

    fn publish(
        &self,
        frame: Arc<CompactFrame>,
        analysis: Option<Analysis>,
        lead: f32,
        save_vrio: bool,
    ) {
        if self.cancelled() {
            return;
        }
        if let Some(cuda) = &self.cuda
            && let Err(err) = cuda.preload_frame(&frame)
        {
            self.send(EngineEvent::ArwenMessage(format!(
                "VRAM preload failed: {err}"
            )));
        }
        if self.cancelled() {
            return;
        }
        self.send(EngineEvent::ArwenScan {
            frame: frame.clone(),
            analysis,
            lead,
        });

        let mut exported = 0;
        if let Some(dir) = &self.export_dir {
            let mut record = |result: Result<PathBuf, String>| match result {
                Ok(_) => exported += 1,
                Err(err) => self.send(EngineEvent::ArwenMessage(format!("Export failed: {err}"))),
            };
            record(rs_arwen::write_cfradial_nc(&frame, dir));
            if save_vrio {
                record(rs_arwen::write_vrio_file(&frame, dir));
            }
        }
        if exported > 0 {
            self.send(EngineEvent::ArwenExported(exported));
        }
    }

    fn assimilate(
        &self,
        job: FlashDaJob,
        wrf: &WrfFullState3D,
        cfg: &rs_core::FlashDaConfig,
        standalone: bool,
    ) {
        if self.cancelled() {
            return;
        }
        let scans = job.scan_refs();
        let adapter = self.cuda.as_deref().map(CudaFlashDaAdapter);
        // The engine retains one 3D volume. The solver synthesizes ensemble
        // tendencies when no prior WRF trajectory is available.
        let output = run_flash_da_cycle(
            wrf,
            &[],
            &scans,
            cfg,
            job.cycle_index,
            adapter
                .as_ref()
                .map(|gpu| gpu as &dyn FlashDaGpuAccelerator),
            &mut |stage| self.send(EngineEvent::FlashDaStage(stage.into())),
        );
        if !self.cancelled() {
            self.send(EngineEvent::FlashDaComplete {
                output: Box::new(output),
                base: job.base,
                standalone,
                rapid: None,
            });
        }
    }

    fn run(
        &self,
        cfg: &ArwenRunConfig,
        first_wrf: Option<Sender<Arc<WrfFullState3D>>>,
    ) -> Result<(), String> {
        use ArwenLaunchMode::*;
        if cfg.launch_mode == WatchWrfoutDir {
            let dir = Path::new(cfg.arwen_python_or_dir.trim().trim_matches('"'));
            if !dir.is_dir() {
                return Err(format!(
                    "Select an existing model output folder: {}",
                    dir.display()
                ));
            }
            return self.watch(cfg, dir, None, None);
        }
        let env = rs_arwen::detect_arwen_environment(&cfg.arwen_python_or_dir);
        if self.cancelled() {
            return Ok(());
        }
        if !env.available && cfg.launch_mode != RadarDaLetkf {
            return Err(env.summary);
        }
        let dir = rs_ingest::default_cache_dir().join("arwen").join(format!(
            "run-{}-{}",
            std::process::id(),
            Utc::now().format("%Y%m%dT%H%M%S%f")
        ));
        let _cleanup = RunCleanup {
            worker: self,
            dir: &dir,
        };
        if let Some(cuda) = &self.cuda {
            cuda.clear_vram_ring();
            cuda.invalidate_3d();
        }
        let run = match cfg.launch_mode {
            RadarDaLetkf => rs_arwen::spawn_radar_da_run(&env, cfg, &dir)?,
            FlashDaNowcast => {
                let mut forecast = cfg.clone();
                forecast.launch_mode = Hrrr1kmLive;
                rs_arwen::spawn_hrrr_or_reanalysis_run(&env, &forecast, &dir)?
            }
            Hrrr1kmLive | HuntStorm | ReanalysisHistorical => {
                rs_arwen::spawn_hrrr_or_reanalysis_run(&env, cfg, &dir)?
            }
            WatchWrfoutDir => return Err("Invalid model launch mode".into()),
        };
        self.watch(cfg, &dir, Some(run), first_wrf)
    }

    fn watch(
        &self,
        cfg: &ArwenRunConfig,
        dir: &Path,
        mut run: Option<rs_arwen::ArwenSupervisedRun>,
        mut first_wrf: Option<Sender<Arc<WrfFullState3D>>>,
    ) -> Result<(), String> {
        self.send(EngineEvent::ArwenProgress(
            "Watching".into(),
            format!("Watching {}", dir.display()),
        ));
        let radar_da = cfg.launch_mode == ArwenLaunchMode::RadarDaLetkf;
        let mut hunt_pending = cfg.launch_mode == ArwenLaunchMode::HuntStorm;
        // Do not feed our own snapshots back into a watched folder.
        let export_to_watch = run.is_none()
            && self.export_dir.as_ref().is_some_and(|out| {
                out.canonicalize()
                    .is_ok_and(|p| dir.canonicalize().is_ok_and(|d| d == p))
            });
        let mut last_progress = None;
        let cadence = Duration::try_from_secs_f32(cfg.wall_cadence_sec.clamp(0.2, 5.0))
            .map_err(|_| "Invalid ArWen polling cadence")?;
        let mut seen = HashSet::new();
        let mut first_time = None;
        let mut last_event_msg: Option<String> = None;
        while !self.cancelled() {
            // Check exit before draining outputs so the final publication is never lost.
            let mut exit = None;
            let paths = if let Some(child) = &mut run {
                exit = child.try_wait().map_err(|e| e.to_string())?;
                for line in child.poll_events().map_err(|e| e.to_string())? {
                    let event = serde_json::from_str::<serde_json::Value>(&line).ok();
                    let stage = event
                        .as_ref()
                        .and_then(|v| v.get("stage")?.as_str())
                        .unwrap_or("");
                    if matches!(stage, "done" | "completed") {
                        hunt_pending = false;
                    }
                    let message = event
                        .as_ref()
                        .and_then(|v| v.get("message")?.as_str())
                        .unwrap_or(&line);
                    let clipped: String = message.chars().take(500).collect();
                    last_event_msg = Some(clipped.clone());
                    self.send(EngineEvent::ArwenProgress(stage.into(), clipped));
                }
                if radar_da {
                    if let Some(progress) = rs_arwen::parse_radar_da_status_dir(dir)
                        && last_progress.as_ref() != Some(&progress)
                    {
                        last_progress = Some(progress.clone());
                        self.send(EngineEvent::RadarDaProgress(progress));
                    }
                    rs_arwen::scan_radar_da_wrfouts(dir, &mut seen)
                } else {
                    child.poll_outputs()
                }
            } else {
                let mut paths = rs_arwen::scan_new_model_outputs(dir, &mut seen);
                // The model scanner covers grids. A watched directory may also receive snapshots.
                for item in dir.read_dir().map_err(|e| e.to_string())?.flatten() {
                    let path = item.path();
                    if has_extension(&path, "vrio") && path.is_file() && seen.insert(path.clone()) {
                        paths.push(path);
                    }
                }
                paths.sort();
                paths
            };
            let mut final_error = None;
            for path in paths {
                if self.cancelled() {
                    return Ok(());
                }
                // Ignore unrelated NetCDFs, including our own CfRadial exports.
                if !has_extension(&path, "arwgrid")
                    && !has_extension(&path, "vrio")
                    && !rs_arwen::is_wrfout_path(&path)
                {
                    continue;
                }
                match read_arwen_scan(&path, cfg) {
                    Ok((frame, analysis)) => {
                        // Watched directories belong to the user. Only generated
                        // history is disposable, after both decoders succeeded.
                        if run.is_some() && analysis.is_some() && rs_arwen::is_wrfout_path(&path) {
                            let keep_for_hunt = hunt_pending && exit.is_none();
                            self.record_reclaimed(prune_ingested_wrfout(&path, keep_for_hunt));
                        }
                        if let Some((_, wrf)) = &analysis
                            && let Some(tx) = first_wrf.take()
                        {
                            let _ = tx.send(wrf.clone());
                        }
                        let first = *first_time.get_or_insert(frame.timestamp_utc);
                        let lead = (frame.timestamp_utc - first).num_seconds() as f32 / 60.0;
                        self.publish(
                            Arc::new(frame),
                            analysis,
                            lead,
                            !has_extension(&path, "vrio") && !export_to_watch,
                        );
                    }
                    Err(err) => {
                        // A producer may still be writing to its final filename.
                        if exit.is_some() {
                            final_error = Some(err);
                            continue;
                        }
                        if !radar_da && let Some(child) = &mut run {
                            child.retry_output(&path);
                        } else {
                            seen.remove(&path);
                        }
                        self.send(EngineEvent::ArwenMessage(format!(
                            "Retrying model output: {err}"
                        )));
                    }
                }
            }
            if let (Some(status), Some(child)) = (exit, &run) {
                if status.success() {
                    return final_error.map_or(Ok(()), Err);
                }
                if let Some(detail) = last_event_msg {
                    return Err(detail);
                }
                return Err(format!(
                    "gpuwm exited with {status}. See {}",
                    child.stderr_log.display()
                ));
            }
            thread::park_timeout(cadence);
        }
        // ArwenSupervisedRun drops here, terminating and reaping the process tree.
        Ok(())
    }
}

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
}

fn read_arwen_scan(
    path: &Path,
    cfg: &ArwenRunConfig,
) -> Result<(CompactFrame, Option<Analysis>), String> {
    if has_extension(path, "vrio") {
        let mut frame = rs_arwen::read_vrio_file(path)?;
        // Snapshot IDs originated in another process and may alias resident CUDA data.
        frame.id = rs_core::frame::next_frame_id();
        return Ok((frame, None));
    }
    let (grid, analysis) = if has_extension(path, "arwgrid") {
        (rs_arwen::read_arwgrid_file(path)?, None)
    } else {
        let wrf = Arc::new(rs_arwen::read_wrfout_full_state(path, None)?);
        let meso = Arc::new(rs_arwen::compute_meso_grid(&wrf.as_thermo_view()));
        (wrf.to_radar_model_grid(), Some((meso, wrf)))
    };
    let source = match cfg.launch_mode {
        ArwenLaunchMode::RadarDaLetkf => "ArWen Radar DA".to_owned(),
        ArwenLaunchMode::HuntStorm => {
            format!(
                "ArWen Hunt {}",
                rs_arwen::storm_id(path).unwrap_or("Forecast")
            )
        }
        _ => "ArWen WRF".to_owned(),
    };
    let frame = rs_arwen::simulate_model_grid(
        &grid,
        &cfg.site_id,
        cfg.center_lat,
        cfg.center_lon,
        rs_ingest::find_site(&cfg.site_id).map_or(0.0, |site| site.elev_m),
        &source,
    );
    if frame.sweeps.is_empty() {
        return Err(format!("Invalid model grid in {}", path.display()));
    }
    Ok((frame, analysis))
}

/// Parse an archive modal UTC date (`YYYY-MM-DD`) and `[start_hhmm, end_hhmm]` window.
/// Automatically rolls `end` into the next UTC day when `end <= start` (cross-midnight storms).
pub fn parse_archive_window_utc(
    date_ymd: &str,
    start_hhmm: &str,
    end_hhmm: &str,
) -> Result<(DateTime<Utc>, DateTime<Utc>), String> {
    let date = parse_flexible_date(date_ymd)?;
    let start_t = parse_flexible_time(start_hhmm)?;
    let end_t = parse_flexible_time(end_hhmm)?;

    let start_utc = date.and_time(start_t).and_utc();
    let mut end_utc = date.and_time(end_t).and_utc();
    if end_utc <= start_utc {
        end_utc = end_utc
            .checked_add_signed(chrono::Duration::days(1))
            .ok_or("Invalid archive end date")?;
    }
    Ok((start_utc, end_utc))
}

fn parse_flexible_date(raw: &str) -> Result<NaiveDate, String> {
    let s = raw.trim();
    for fmt in ["%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"] {
        if let Ok(d) = NaiveDate::parse_from_str(s, fmt) {
            return Ok(d);
        }
    }
    Err(format!("invalid date '{s}' (expected YYYY-MM-DD)"))
}

fn parse_flexible_time(raw: &str) -> Result<NaiveTime, String> {
    let s = raw.trim().trim_end_matches(['Z', 'z']).trim();
    for fmt in ["%H:%M", "%H:%M:%S", "%H%M", "%H%M%S"] {
        if let Ok(t) = NaiveTime::parse_from_str(s, fmt) {
            return Ok(t);
        }
    }
    Err(format!("invalid UTC time '{raw}' (expected HH:MM)"))
}

#[cfg(test)]
#[path = "../../rs-arwen/tests/support/wrfout.rs"]
mod wrfout_fixture;

#[cfg(test)]
pub fn seed_test_scan(engine: &mut RadarEngine) {
    let grid = rs_arwen::ModelGrid3D {
        nx: 2,
        ny: 2,
        nz: 2,
        center_lat: DEFAULT_SITE_LAT,
        center_lon: DEFAULT_SITE_LON,
        dx_m: 1000.0,
        timestamp_utc: Utc::now(),
        refl_dbz: vec![45.0; 8],
        u_mps: vec![2.0; 8],
        v_mps: vec![1.0; 8],
        w_mps: vec![0.0; 8],
        z_levels_m: vec![0.0, 2000.0],
        zdr_db: None,
        cc: None,
    };
    let frame = rs_arwen::simulate_model_grid(
        &grid,
        DEFAULT_SITE_ID,
        grid.center_lat,
        grid.center_lon,
        0.0,
        "Test",
    );
    engine.ring.replace_all(vec![Arc::new(frame)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dualpol_caches_scan_and_freezing_level_across_replay() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        seed_test_scan(&mut engine);
        state.show_dualpol_badges = true;
        let first = engine.ring.get(0).unwrap().clone();
        engine.refresh_science_overlays(&mut state);
        assert_eq!(engine.dualpol.active, Some((first.id, 38)));
        assert_eq!(state.dualpol_report.freezing_level_km_agl, 3.8);
        state.dualpol_report.elapsed_ms = -1.0;
        state.active_sharp_analysis = Some(rs_core::SharpSoundingAnalysis {
            freezing_level_m: 3820.0,
            ..Default::default()
        });
        engine.refresh_science_overlays(&mut state);
        assert_eq!(state.dualpol_report.elapsed_ms, -1.0);
        state
            .active_sharp_analysis
            .as_mut()
            .unwrap()
            .freezing_level_m = 4100.0;
        engine.refresh_science_overlays(&mut state);
        assert_eq!(state.dualpol_report.freezing_level_km_agl, 4.1);
        let mut next = (*first).clone();
        next.timestamp_utc += chrono::Duration::minutes(5);
        next.id = rs_core::frame::next_frame_id();
        state.current_frame_idx = engine.ring.push_chronological(Arc::new(next));
        state
            .active_sharp_analysis
            .as_mut()
            .unwrap()
            .freezing_level_m = f32::NAN;
        engine.refresh_science_overlays(&mut state);
        assert_eq!(state.dualpol_report.freezing_level_km_agl, 3.8);
        assert!(state.dualpol_report.elapsed_ms >= 0.0);
        state.current_frame_idx = 0;
        engine.refresh_science_overlays(&mut state);
        assert_eq!(state.dualpol_report.elapsed_ms, -1.0);
        state.show_dualpol_badges = false;
        engine.refresh_science_overlays(&mut state);
        assert!(engine.dualpol.active.is_none());
        assert_eq!(state.dualpol_report.freezing_level_km_agl, 0.0);
    }

    fn test_wrf() -> Arc<WrfFullState3D> {
        let path = std::env::temp_dir().join(format!(
            "wrfout-test-{}-{}",
            std::process::id(),
            rs_core::frame::next_frame_id()
        ));
        std::fs::write(
            &path,
            wrfout_fixture::fixture(false, true, &["REFL_10CM", "T2", "U10", "V10"]),
        )
        .unwrap();
        let wrf = rs_arwen::read_wrfout_full_state(&path, None);
        std::fs::remove_file(path).unwrap();
        Arc::new(wrf.unwrap())
    }

    const TACTICAL_LAYERS: [TacticalRasterLayer; 8] = {
        use TacticalRasterLayer::*;
        [
            FlashDaDeltaDbz,
            FlashDaDeltaUpdraft,
            FlashDaSpreadDbz,
            ProbRefl45,
            ProbUh75,
            VortTilting,
            VortStretching,
            TornadogenesisIndex,
        ]
    };

    fn install_tactical_fixture(engine: &mut RadarEngine, state: &mut UiState) {
        engine.current_wrf_state = Some(test_wrf());
        state.last_da_increments = Some(rs_arwen::FlashDaIncrements2D {
            nx: 3,
            ny: 2,
            delta_dbz: vec![10.0; 6],
            delta_w_mps: vec![2.0; 6],
            spread_dbz: vec![4.0; 6],
            ..Default::default()
        });
    }

    #[test]
    fn tactical_raster_uploads_native_grid_and_tracks_layer_selection() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        install_tactical_fixture(&mut engine, &mut state);
        for layer in TACTICAL_LAYERS {
            state.active_tactical_layer = Some(layer);
            engine.ensure_tactical_raster(&ctx, &state);
            let (id, bounds) = engine.tactical_raster_overlay().unwrap();
            assert_eq!(
                engine.tactical_raster_texture.as_ref().unwrap().size(),
                [3, 2]
            );
            assert_eq!(
                (bounds.mx_min, bounds.my_min),
                rs_core::lat_lon_to_merc_norm(37.0, -101.0)
            );
            state.camera.zoom += 0.1;
            engine.ensure_tactical_raster(&ctx, &state);
            let (cached, zoomed) = engine.tactical_raster_overlay().unwrap();
            assert_eq!(id, cached);
            assert_eq!(zoomed.world_px, state.camera.world_px());
        }
        state.active_tactical_layer = None;
        engine.ensure_tactical_raster(&ctx, &state);
        assert!(engine.tactical_raster_overlay().is_none());
    }

    #[test]
    fn snapshot_stamps_the_selected_sweep_and_scan_time_in_the_lower_left() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        seed_test_scan(&mut engine);
        state.target_tilt_deg = 0.6;
        engine.ensure_pane_textures(&ctx, &state, &[(0, (240, 96))]);
        let mut snapshot = PaneExport::capture(&engine, &state, false).unwrap();
        let (frame, _) = &mut snapshot.frames[0];
        let frame = Arc::make_mut(frame);
        frame.site_id = "KOUN".into();
        frame.timestamp_utc = "2013-05-20T20:10:00Z".parse().unwrap();
        assert_branded_snapshot(
            &snapshot,
            "VIBERADARIO | KOUN | REF 0.5 DEG | 2013-05-20 20:10Z",
        );
    }

    fn assert_branded_snapshot(snapshot: &PaneExport, caption: &str) {
        use std::fs;

        let (frame, sweep) = &snapshot.frames[0];
        let mut expected = Vec::new();
        render_pane_cpu(
            frame,
            *sweep,
            &snapshot.camera,
            &snapshot.params,
            &mut expected,
        );

        let dir = std::env::temp_dir().join(format!(
            "radar-snapshot-{}-{}",
            std::process::id(),
            rs_core::frame::next_frame_id()
        ));
        fs::create_dir(&dir).unwrap();
        let (path, size) = snapshot.save(&dir).unwrap();
        let png = fs::read(&path);
        fs::remove_file(&path).unwrap();
        // Nonrecursive removal fails if the exporter left any other files behind.
        fs::remove_dir(&dir).unwrap();
        assert!(!dir.try_exists().unwrap());
        let png = png.unwrap();
        assert_eq!(png.len(), size);
        let image = eframe::icon_data::from_png_bytes(&png).unwrap();
        let footer = ((image.height - 15) * image.width * 4) as usize;
        assert!(image.rgba[..footer] == expected[..footer]);
        assert!(image.rgba[footer..] != expected[footer..]);
        loop_export::stamp_export_badge(&mut expected, image.width, image.height, caption);
        assert!(image.rgba == expected, "unexpected snapshot caption");
    }

    #[test]
    fn multi_cycle_interactive_stress_has_zero_leaks_and_bounded_caches() {
        use crate::crash_guard::RECOVERED_PANICS;
        use crate::state::CompareMode::{Off, SideBySide, Swipe};

        let ctx = egui::Context::default();
        let textures = ctx.tex_manager();
        let baseline = textures.read().num_allocated();
        let panics = RECOVERED_PANICS.get();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        state.renderer_user_selected = true;
        state.overlays.show_rotation_tracks = false;
        state.overlays.show_detections = false;
        let modes = [Off, Swipe, SideBySide, Off];
        let frame_count = modes.len() * (TACTICAL_LAYERS.len() + 1);
        let sizes = [(0, (240, 64)), (1, (96, 64))];
        let start: DateTime<Utc> = "2013-05-20T20:10:00Z".parse().unwrap();

        for code in ["KFDR", "KTLX", "KFDR"] {
            let site = rs_ingest::find_site(code).unwrap();
            let mut seed = flash_observation(start);
            seed.site_id = code.into();
            seed.site_lat = site.lat;
            seed.site_lon = site.lon;
            for (product, value) in [
                (Product::DifferentialReflectivity, 2.0),
                (Product::CorrelationCoefficient, 0.98),
            ] {
                seed.sweeps.push(rs_core::CompactSweep::from_f32_grid(
                    product,
                    0.5,
                    0.0,
                    0.0,
                    1000.0,
                    &[0.0, 90.0, 180.0, 270.0],
                    &[value; 4 * 120],
                    None,
                ));
            }
            let scans = |source: &str| {
                (0..frame_count)
                    .map(|i| {
                        Arc::new(CompactFrame {
                            id: rs_core::frame::next_frame_id(),
                            timestamp_utc: start + chrono::Duration::minutes(i as i64),
                            source_label: source.into(),
                            ..seed.clone()
                        })
                    })
                    .collect()
            };
            // Drive site focus through the normal ingest path without a live download.
            engine.sim_ring.replace_all(scans("ArWen"));
            engine
                .tx_events
                .send(EngineEvent::ReplaceFrames {
                    frames: scans("NEXRAD"),
                    status: String::new(),
                    focus_site: true,
                    jump_to_last: false,
                })
                .unwrap();
            engine.poll_events(&mut state);
            assert_eq!(state.current_site_id, code);
            let volumes: Vec<_> = engine
                .obs_ring
                .frames()
                .iter()
                .chain(engine.sim_ring.frames())
                .map(Arc::downgrade)
                .collect();
            install_tactical_fixture(&mut engine, &mut state);
            let wrf = engine.current_wrf_state.as_ref().unwrap();
            let grid = rs_arwen::compute_meso_grid(&wrf.as_thermo_view());
            state.rhi_line = Some(CrossSectionLine {
                start_lat: site.lat,
                start_lon: site.lon - 0.02,
                end_lat: site.lat,
                end_lon: site.lon + 0.02,
            });
            state.show_dualpol_badges = true;
            let mut index = 0;
            for mode in modes {
                if mode == Off && state.comparing() {
                    state.toggle_compare_mode();
                } else {
                    state.compare_mode = mode;
                }
                assert_eq!(state.compare_mode, mode);
                state.active_pane = usize::from(mode == SideBySide);
                state.rhi_open = true;
                for layer in TACTICAL_LAYERS.into_iter().map(Some).chain([None]) {
                    state.current_frame_idx = index;
                    let frame = engine.current_frame(&state).unwrap();
                    engine.remember_grid(
                        frame.id,
                        Arc::new(MesoGrid2D {
                            id: frame.id,
                            timestamp_utc: frame.timestamp_utc,
                            ..grid.clone()
                        }),
                    );
                    engine.refresh_science_overlays(&mut state);
                    let obs = engine.obs_ring.get(index).unwrap().id;
                    let sim = engine.sim_ring.get(index).unwrap().id;
                    let focused = if state.active_pane == 0 { obs } else { sim };
                    assert_eq!(engine.dualpol.active, Some((focused, 38)));
                    assert_eq!(state.dualpol_report.freezing_level_km_agl, 3.8);
                    // Visit 36 distinct keys per site to force eviction in each cache.
                    for len in [
                        engine.dualpol.recent.len(),
                        engine.storms.recent.len(),
                        engine.boundaries.recent.len(),
                    ] {
                        assert_eq!(len, index.min(32));
                    }
                    state.active_tactical_layer = layer;
                    engine.ensure_tactical_raster(&ctx, &state);
                    assert_eq!(engine.tactical_key.map(|key| key.0), layer);
                    assert_eq!(engine.tactical_raster_overlay().is_some(), layer.is_some());
                    engine.ensure_pane_textures(&ctx, &state, &sizes[..state.pane_count()]);
                    assert_eq!(engine.pane_slot(0).unwrap().cache_key.frame_id, obs);
                    if state.comparing() {
                        assert_eq!(engine.pane_slot(1).unwrap().cache_key.frame_id, sim);
                    }
                    engine.ensure_rhi_texture(&ctx, &state, (96, 48));
                    assert_eq!(engine.rhi_cache_key.unwrap().0, focused);
                    let (pixels, w, h) = engine.rhi_pixel_buffer().unwrap();
                    assert_eq!((w, h, pixels.len()), (96, 48, 96 * 48 * 4));
                    assert!(engine.rhi_texture_id().is_some());
                    // At most two panes, one slice and one tactical raster are resident.
                    assert!(
                        textures.read().num_allocated()
                            <= baseline + 3 + usize::from(layer.is_some())
                    );
                    // Consume pending uploads just as a painter would at the end of a frame.
                    drop(textures.write().take_delta());
                    index += 1;
                }
                state.close_rhi();
                engine.poll_events(&mut state);
                assert!(engine.rhi_cache_key.is_none());
                assert!(engine.rhi_texture_id().is_none());
                assert!(engine.rhi_pixel_buffer().is_none());
                assert_eq!(engine.last_rhi_dims, (0, 0));
                assert_eq!(engine.last_rhi_rgba.capacity(), 0);
                assert!(
                    engine.tactical_bounds.is_none() && engine.tactical_raster_texture.is_none()
                );
            }
            state.show_dualpol_badges = false;
            engine.poll_events(&mut state);
            assert!(engine.dualpol.active.is_none() && engine.dualpol.recent.is_empty());
            assert_eq!(state.dualpol_report.freezing_level_km_agl, 0.0);
            assert_branded_snapshot(
                &PaneExport::capture(&engine, &state, false).unwrap(),
                &format!("VIBERADARIO | {code} | REF 0.5 DEG | 2013-05-20 20:45Z"),
            );

            engine.switch_feed(&mut state);
            engine.ring.clear();
            engine.obs_ring.clear();
            engine.sim_ring.clear();
            engine.sim_grids.clear();
            engine.ensure_pane_textures(&ctx, &state, &sizes);
            assert!(engine.storms.recent.is_empty() && engine.boundaries.recent.is_empty());
            assert!(volumes.iter().all(|frame| frame.upgrade().is_none()));
            assert_eq!(textures.read().num_allocated(), baseline);
            assert_eq!(RECOVERED_PANICS.get(), panics);
        }
    }

    #[test]
    fn pane_export_writes_double_resolution_png_and_bounded_apng() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        seed_test_scan(&mut engine);
        engine.ensure_pane_textures(&ctx, &state, &[(0, (160, 96))]);
        let snapshot = PaneExport::capture(&engine, &state, false).unwrap();
        let screen = state.camera.viewport_bounds(160., 96.);
        let saved = snapshot.camera.viewport_bounds(320., 192.);
        assert!((saved.world_px / screen.world_px - 2.0).abs() < 1e-12);
        assert_eq!(
            saved,
            ViewportBounds {
                world_px: saved.world_px,
                ..screen
            }
        );
        let directory = std::env::temp_dir();
        let (path, size) = snapshot.save(&directory).unwrap();
        let png = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(size, png.len());
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[16..20], &320u32.to_be_bytes());
        assert_eq!(&png[20..24], &192u32.to_be_bytes());
        engine
            .background_tx
            .send(BackgroundResult::ImageSaved(Ok((path, size))))
            .unwrap();
        engine.poll_events(&mut state);
        assert!(
            engine
                .take_toast_events()
                .iter()
                .any(|(kind, title, detail)| {
                    *kind == ToastKind::Success
                        && title == "Snapshot Saved"
                        && detail.as_ref().unwrap().contains(".png")
                })
        );
        let first = engine.ring.get(0).unwrap().clone();
        for i in 1..14 {
            let mut next = (*first).clone();
            next.timestamp_utc += chrono::Duration::minutes(5 * i);
            next.id = rs_core::frame::next_frame_id();
            engine.ring.push_chronological(Arc::new(next));
        }
        let animation = PaneExport::capture(&engine, &state, true).unwrap();
        assert_eq!(animation.frames[0].0.id, engine.ring.get(2).unwrap().id);
        assert_eq!(
            animation.caption(2),
            format!(
                "VIBERADARIO | KTLX | REF | {} | F03/12",
                (first.timestamp_utc + chrono::Duration::minutes(20)).format("%H:%MZ")
            )
        );
        let (path, size) = animation.save(&directory).unwrap();
        let apng = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(size, apng.len());
        assert!(apng.windows(8).any(|w| w == b"acTL\x00\x00\x00\x0c"));
    }

    #[test]
    #[ignore = "requires the complete KTLX Moore Level II disk cache"]
    fn cached_startup_showcase_budget() {
        let started = Instant::now();
        let cache = ShowcaseCache::prefetch();
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        state.show_storm_cones = true;
        engine.start_startup_showcase(&mut state, &ctx, cache);
        assert_eq!(state.loading_progress.as_ref().map(|p| p.1), Some(24));
        let mut playback = None;
        while state.loading_progress.is_some() && started.elapsed() < Duration::from_secs(60) {
            engine.poll_events(&mut state);
            if state.playing && playback.is_none() {
                playback = Some(started.elapsed());
            }
            thread::sleep(Duration::from_millis(5));
        }
        eprintln!(
            "Playback {playback:?}, complete {:?}, {:.1} MiB in ring, {}",
            started.elapsed(),
            engine.ring.total_ram_bytes() as f64 / 1048576.,
            state.status_banner
        );
        assert!(state.playing && state.loading_progress.is_none());
        assert_eq!(engine.ring.len(), 24);
        assert_eq!(engine.ring.capacity_limit(), FRAME_RING_CAPACITY);
        for pass in ["initial", "replay"] {
            let mut durations = Vec::new();
            for index in 5..engine.ring.len() {
                state.current_frame_idx = index;
                let start = Instant::now();
                engine.refresh_science_overlays(&mut state);
                durations.push(start.elapsed());
            }
            durations.sort();
            eprintln!(
                "Six-frame tracker {pass} median {:?}",
                durations.get(durations.len() / 2)
            );
        }
    }

    #[test]
    fn flash_nowcast_runs_without_gpuwm_and_keeps_observations() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        engine.arwen_status.bootstrap = Default::default();
        state.arwen_config.launch_mode = ArwenLaunchMode::FlashDaNowcast;
        state.arwen_config.flash_da.instant_5min_nowcast = false;
        let obs = Arc::new(CompactFrame {
            id: rs_core::frame::next_frame_id(),
            site_id: DEFAULT_SITE_ID.into(),
            site_lat: DEFAULT_SITE_LAT,
            site_lon: DEFAULT_SITE_LON,
            site_elev_m: 370.0,
            timestamp_utc: Utc::now(),
            source_label: "NEXRAD".into(),
            vcp: Some(12),
            sweeps: vec![rs_core::CompactSweep::from_f32_grid(
                Product::Reflectivity,
                0.5,
                0.0,
                0.0,
                1000.0,
                &[0.0, 90.0, 180.0, 270.0],
                &[42.0; 4 * 230],
                None,
            )],
        });
        let mut model = (*obs).clone();
        model.source_label = "ArWen WRF".into();
        model.timestamp_utc += chrono::Duration::hours(3);
        engine.obs_ring.replace_all(vec![Arc::new(model)]);
        engine.execute_command(UiCommand::StartArwenSim, &mut state, &ctx);
        assert_eq!(engine.arwen_status.stage, "error");
        assert!(!engine.arwen_status.running);

        engine.obs_ring.push_chronological(obs.clone());
        let started = Instant::now();
        engine.execute_command(UiCommand::StartArwenSim, &mut state, &ctx);
        assert!(engine.arwen_status.running && engine.arwen_status.da.active);
        engine.arwen_worker.take().unwrap().join().unwrap();
        engine.poll_events(&mut state);
        let status = &engine.arwen_status;
        eprintln!(
            "Nowcast command to ring {:?}, generation {:.1} ms",
            started.elapsed(),
            status.da.total_da_ms
        );
        assert!(!status.running && !status.da.active);
        assert_eq!(status.stage, "done");
        assert_eq!(status.progress_fraction, Some(1.0));
        assert_eq!((status.frames_generated, status.expected_frames), (12, 12));
        assert_eq!(status.sim_lead_minutes, 60.0);
        assert_eq!(status.da.radar_sites_used, 1);
        assert!(status.da.total_da_ms > 0.0);
        assert_eq!(engine.sim_ring.len(), 12);
        for (i, frame) in engine.sim_ring.frames().iter().enumerate() {
            assert_eq!(
                frame.timestamp_utc - obs.timestamp_utc,
                chrono::Duration::minutes(5 * (i as i64 + 1))
            );
            assert!(frame.sweeps[0].gates.iter().any(|&g| g > 1));
        }
        state.toggle_compare_mode();
        let (observed, simulated, delta) = engine.compare_frame_pair(&state);
        assert_eq!(observed.unwrap().id, obs.id);
        assert_eq!(simulated.unwrap().id, engine.ring.get(11).unwrap().id);
        assert_eq!(delta, Some(60.0));
        engine.poll_events(&mut state);
        let report = state.verify_report.as_mut().unwrap();
        assert_eq!(
            (report.obs_frame_id, report.sim_frame_id),
            (obs.id, engine.ring.get(11).unwrap().id)
        );
        report.elapsed_ms = -1.0;
        state.compare_mode = crate::state::CompareMode::Swipe;
        engine.poll_events(&mut state);
        assert_eq!(state.verify_report.as_ref().unwrap().elapsed_ms, -1.0);
        engine.execute_command(UiCommand::JumpToFrame(0), &mut state, &ctx);
        assert_eq!(
            state.verify_report.as_ref().unwrap().sim_frame_id,
            engine.ring.get(0).unwrap().id
        );
        state.toggle_compare_mode();
        assert!(state.verify_report.is_none());
    }

    #[test]
    fn rapid_config_preserves_the_scan_clock_and_history() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        let last = Utc::now();
        let metrics = &mut engine.rapid_scheduler.metrics;
        metrics.completed_cycles = 1;
        metrics.last_cycle_utc = Some(last);
        metrics.bg_dbz_rms_history.push(4.0);
        metrics.an_dbz_rms_history.push(2.0);
        metrics.total_cycle_ms_history.push(12.0);
        let mut cfg = engine.rapid_scheduler.config;
        cfg.enabled = false;
        cfg.adaptive_core_localization = false;
        engine.set_rapid_cycle_config(cfg);
        engine.set_rapid_cycle_config(cfg);
        assert_eq!(engine.rapid_cycle_next_secs(), None);
        cfg.enabled = true;
        engine.set_rapid_cycle_config(cfg);
        assert_eq!(engine.rapid_scheduler.config, cfg);
        let metrics = &engine.rapid_scheduler.metrics;
        assert_eq!(metrics.completed_cycles, 1);
        assert_eq!(metrics.last_cycle_utc, Some(last));
        assert_eq!(metrics.bg_dbz_rms_history, [4.0]);
        assert_eq!(metrics.an_dbz_rms_history, [2.0]);
        assert_eq!(metrics.total_cycle_ms_history, [12.0]);
        engine.switch_feed(&mut state);
        assert_eq!(engine.rapid_scheduler.config, cfg);
        assert_eq!(engine.rapid_scheduler.metrics.last_cycle_utc, None);
    }

    #[test]
    fn rapid_countdown_uses_the_configured_interval_and_stops_at_zero() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        assert_eq!(engine.rapid_cycle_next_secs(), Some(0));
        let last = DateTime::UNIX_EPOCH;
        engine.rapid_scheduler.metrics.last_cycle_utc = Some(last);
        for (elapsed, expected) in [(0, 300), (123, 177), (299, 1), (300, 0), (301, 0)] {
            let now = last + chrono::Duration::seconds(elapsed);
            assert_eq!(engine.rapid_cycle_next_secs_at(now), Some(expected));
        }
        engine.set_rapid_cycle_config(rs_arwen::RapidCycleConfig {
            min_cycle_interval_secs: 90,
            ..Default::default()
        });
        assert_eq!(engine.rapid_cycle_next_secs_at(last), Some(90));
        assert_eq!(engine.rapid_cycle_next_secs(), Some(0));
    }

    fn wait_for_rapid_cycle(engine: &mut RadarEngine, state: &mut UiState) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while engine.rapid_pending {
            assert!(Instant::now() < deadline);
            engine.poll_events(state);
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn live_observation(time: DateTime<Utc>) -> EngineEvent {
        EngineEvent::PushFrame {
            frame: Arc::new(flash_observation(time)),
            progress: None,
            jump_to_new: true,
            clear_ring_first: false,
        }
    }

    #[test]
    fn auto_cycle_requires_a_live_scan_and_an_enabled_session() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        let wrf = test_wrf();
        let base = wrf.timestamp_utc;
        engine.current_wrf_state = Some(wrf);
        let check_skipped = |engine: &mut RadarEngine, state: &mut UiState, minutes| {
            let time = base + chrono::Duration::minutes(minutes);
            engine.tx_events.send(live_observation(time)).unwrap();
            engine.poll_events(state);
            assert!(!engine.rapid_pending);
            assert_eq!(state.rapid_cycle_metrics.completed_cycles, 0);
        };
        state.feed_mode = DataFeedMode::Live;
        check_skipped(&mut engine, &mut state, 0);
        state.da_hud_open = true;
        state.arwen_config.flash_da.enabled = false;
        check_skipped(&mut engine, &mut state, 5);
        state.arwen_config.flash_da.enabled = true;
        engine.set_rapid_cycle_config(rs_arwen::RapidCycleConfig {
            enabled: false,
            ..Default::default()
        });
        check_skipped(&mut engine, &mut state, 10);
        engine.set_rapid_cycle_config(Default::default());
        // Enabling cycling does not make a replayed scan fresh.
        check_skipped(&mut engine, &mut state, 10);
        state.feed_mode = DataFeedMode::Archive;
        check_skipped(&mut engine, &mut state, 15);
        state.feed_mode = DataFeedMode::ArwenSim;
        assert!(engine.should_poll_rapid_obs(&state));
        state.arwen_config.launch_mode = ArwenLaunchMode::ReanalysisHistorical;
        assert!(!engine.should_poll_rapid_obs(&state));
    }

    #[test]
    fn live_scans_auto_cycle_only_after_five_minutes_of_scan_time() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        let wrf = test_wrf();
        let base = wrf.timestamp_utc;
        engine.current_wrf_state = Some(wrf);
        state.feed_mode = DataFeedMode::Live;
        state.da_hud_open = true;
        state.arwen_config.flash_da.nowcast_lead_minutes = 10;
        let tx = engine.tx_events.clone();
        tx.send(EngineEvent::ReplaceFrames {
            frames: vec![Arc::new(flash_observation(base))],
            status: String::new(),
            focus_site: false,
            jump_to_last: true,
        })
        .unwrap();
        engine.poll_events(&mut state);
        assert!(engine.rapid_pending);
        // A settings change during the worker must survive completion.
        let mut cfg = engine.rapid_scheduler.config;
        cfg.blend_surface_barnes = false;
        engine.set_rapid_cycle_config(cfg);
        wait_for_rapid_cycle(&mut engine, &mut state);
        assert_eq!(engine.rapid_scheduler.config, cfg);
        assert_eq!(state.rapid_cycle_metrics.last_cycle_utc, Some(base));

        state.feed_mode = DataFeedMode::ArwenSim;
        state.da_hud_open = false;
        engine.arwen_status.running = true;
        engine.ring.replace_all(engine.sim_ring.frames().to_vec());
        let first_lead = engine.ring.get(0).unwrap().id;
        for seconds in [0, 299, 298, 300] {
            let time = base + chrono::Duration::seconds(seconds);
            tx.send(live_observation(time)).unwrap();
            engine.poll_events(&mut state);
            assert_eq!(engine.rapid_pending, seconds == 300);
            assert_eq!(engine.ring.get(0).unwrap().id, first_lead);
            assert_eq!(state.rapid_cycle_metrics.completed_cycles, 1);
        }
        wait_for_rapid_cycle(&mut engine, &mut state);
        assert!(!state.da_hud_open);
        assert_eq!(state.rapid_cycle_metrics.completed_cycles, 2);
        assert_eq!(
            state.rapid_cycle_metrics.last_cycle_utc,
            Some(base + chrono::Duration::minutes(5))
        );
        assert_ne!(engine.ring.get(0).unwrap().id, first_lead);
    }

    #[test]
    fn rapid_cycles_keep_history_blend_stations_and_reject_replayed_scans() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        let wrf = test_wrf();
        let base = wrf.timestamp_utc;
        engine.current_wrf_state = Some(wrf);
        state.arwen_config.flash_da.nowcast_lead_minutes = 10;
        engine.surface_obs.push(SurfaceStationOb {
            station_id: "TEST".into(),
            lat: 36.5,
            lon: -100.,
            elev_m: 400.,
            temp_f: Some(72.),
            dewpoint_f: Some(55.),
            mslp_hpa: None,
            u10_mps: None,
            v10_mps: None,
            timestamp_utc: base,
        });
        for cycle in 1..=2 {
            let time = base + chrono::Duration::minutes(5 * (cycle - 1) as i64);
            engine
                .obs_ring
                .push_chronological(Arc::new(flash_observation(time)));
            engine.execute_command(UiCommand::TriggerRapidDaCycle, &mut state, &ctx);
            wait_for_rapid_cycle(&mut engine, &mut state);
            assert_eq!(state.rapid_cycle_metrics.completed_cycles, cycle);
            assert_eq!(state.rapid_cycle_metrics.last_cycle_utc, Some(time));
            assert_eq!(state.rapid_cycle_metrics.surface_stations_blended, 1);
            assert!(state.da_hud_open && state.last_da_increments.is_some());
            assert!(
                engine
                    .take_toast_events()
                    .iter()
                    .any(|(kind, title, _)| *kind == ToastKind::Success
                        && title == "Rapid FlashDA Complete")
            );
            assert_eq!(engine.sim_ring.len(), 2);
            engine.execute_command(UiCommand::TriggerRapidDaCycle, &mut state, &ctx);
            assert!(!engine.rapid_pending);
        }
        assert_eq!(state.rapid_cycle_metrics.bg_dbz_rms_history.len(), 2);
    }

    fn flash_observation(base: DateTime<Utc>) -> CompactFrame {
        CompactFrame {
            id: rs_core::frame::next_frame_id(),
            site_id: DEFAULT_SITE_ID.into(),
            site_lat: 36.5,
            site_lon: -100.0,
            site_elev_m: 400.0,
            timestamp_utc: base,
            source_label: "NEXRAD".into(),
            vcp: Some(12),
            sweeps: vec![rs_core::CompactSweep::from_f32_grid(
                Product::Reflectivity,
                0.5,
                0.0,
                0.0,
                1000.0,
                &[0.0, 90.0, 180.0, 270.0],
                &[35.0; 4 * 120],
                None,
            )],
        }
    }

    #[test]
    fn flash_cycle_uses_cached_wrf_and_replaces_preview_leads() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        engine.arwen_status.bootstrap = Default::default();
        state.renderer_user_selected = true;
        state.arwen_config.flash_da.nowcast_lead_minutes = 10;
        let dir = std::env::temp_dir().join(format!("run-flash-test-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("wrfout_d01_test");
        let data = wrfout_fixture::fixture(false, true, &["REFL_10CM", "T2", "U10", "V10"]);
        std::fs::write(&path, &data).unwrap();
        let wrf = rs_arwen::read_wrfout_full_state(&path, None).unwrap();
        let base = wrf.timestamp_utc;
        let wrf = Arc::new(wrf);
        engine.current_wrf_state = Some(wrf.clone());
        let worker = ArwenWorker {
            cancel: Arc::new(AtomicBool::new(false)),
            tx: engine.tx_events.clone(),
            background_tx: engine.background_tx.clone(),
            ctx: ctx.clone(),
            cuda: None,
            export_dir: None,
        };
        {
            let _cleanup = RunCleanup {
                worker: &worker,
                dir: &dir,
            };
            assert_eq!(prune_ingested_wrfout(&path, true), 0);
            worker.record_reclaimed(prune_ingested_wrfout(&path, false));
            assert!(!path.exists());
            std::fs::write(dir.join("events.jsonl"), b"test").unwrap();
        }
        assert!(!dir.exists());
        let mut latest = flash_observation(base);
        for lag in [20, 10, 5, 0] {
            latest.id = rs_core::frame::next_frame_id();
            latest.timestamp_utc = base - chrono::Duration::minutes(lag);
            engine.obs_ring.push_chronological(Arc::new(latest.clone()));
        }
        let job = FlashDaJob::new(&engine.obs_ring, &latest, &state.arwen_config.flash_da, 1);
        assert_eq!(
            job.scans.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
            [1, 2, 3]
        );
        engine.execute_command(UiAction::LaunchFlashDaNowcast, &mut state, &ctx);
        engine.arwen_worker.take().unwrap().join().unwrap();
        engine.poll_events(&mut state);
        assert_eq!(state.disk_reclaimed_mb, (data.len() + 4) as f32 / 1048576.0);
        let da = &engine.arwen_status.da;
        assert!(!da.active && !da.used_cuda);
        assert_eq!(da.cycle_index, 1);
        assert!(
            da.superobs_count > 0 && da.stage2_4denvar_ms > 0.0,
            "{da:?}"
        );
        assert!(
            engine
                .take_toast_events()
                .iter()
                .any(|(kind, title, _)| *kind == ToastKind::Success
                    && title == "FlashDA + 4DEnVar Complete")
        );
        let inc = state.last_da_increments.as_ref().unwrap();
        assert_eq!((inc.nx, inc.ny), (3, 2));
        assert_eq!(engine.sim_ring.len(), 2);
        assert_eq!(engine.arwen_status.frames_generated, 2);
        await_cuda_init(&mut engine, &mut state);
        if engine.cuda.is_some() {
            state.render_mode = RenderMode::CudaPtx;
            engine.current_wrf_state = Some(wrf);
            let before = engine.telemetry(&state).ptx_kernel_launches;
            engine.execute_command(UiAction::LaunchFlashDaNowcast, &mut state, &ctx);
            engine.arwen_worker.take().unwrap().join().unwrap();
            engine.poll_events(&mut state);
            let da = &engine.arwen_status.da;
            assert_eq!(da.cycle_index, 2);
            assert!(da.used_cuda && da.peak_vram_mb > 0.0, "{da:?}");
            // Two corrections, twelve Jacobi sweeps and the gradient update.
            let launches = engine.telemetry(&state).ptx_kernel_launches - before;
            eprintln!("FlashDA used {launches} PTX launches");
            assert!(launches >= 15);
        }
        latest.timestamp_utc = base + chrono::Duration::minutes(5);
        latest.id = rs_core::frame::next_frame_id();
        latest.source_label = "ArWen WRF".into();
        engine
            .tx_events
            .send(EngineEvent::ArwenScan {
                frame: Arc::new(latest.clone()),
                analysis: None,
                lead: 5.0,
            })
            .unwrap();
        engine.poll_events(&mut state);
        assert_eq!(engine.sim_ring.len(), 2);
        assert_eq!(engine.sim_ring.get(0).unwrap().id, latest.id);
        assert_eq!(
            engine.sim_ring.get(1).unwrap().timestamp_utc,
            base + chrono::Duration::minutes(10)
        );
    }

    #[test]
    fn barnes_surface_installs_without_a_radar_volume() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        state.show_boundaries = true;
        engine.ring.clear();
        let reports = rs_ingest::surface_obs::parse_awc_metar_json(
            br#"[{"icaoId":"KOUN","lat":35,"lon":-97,"obsTime":1704067200,"temp":22,"dewp":14}]"#,
        )
        .unwrap();
        let result = barnes_grid(reports, 35.0, -97.0);
        engine
            .background_tx
            .send(BackgroundResult::Barnes(engine.barnes_generation, result))
            .unwrap();
        state.meso.fill_field = Some(MesoField::SbCape);
        engine.poll_events(&mut state);
        assert!(
            state
                .barnes_status
                .as_deref()
                .unwrap()
                .starts_with("BARNES SFC: 1 ASOS | ")
        );
        let grid = engine.grid_for_frame(&state).unwrap();
        assert_eq!((grid.nx, grid.ny, grid.dx_m), (180, 180, 3500.0));
        assert!(grid.td2_f.iter().any(|v| v.is_finite()));
        assert!(state.meso.enabled && state.meso_bar_open);
        assert_eq!(state.meso.fill_field, Some(MesoField::Dewpoint2m));
        assert!(!engine.analysis_matches_frame(&state));
        assert_eq!(engine.boundaries.active, Some(grid.id));
        let grid = grid.clone();
        assert!(engine.take_toast_events().iter().any(|(kind, title, _)|
            *kind == ToastKind::Success && title == "Barnes Surface OI"));
        let ctx = egui::Context::default();
        engine.execute_command(UiCommand::ComputeMeteogramAt(35.0, -97.0), &mut state, &ctx);
        assert!(state.meteogram_open);
        assert_eq!(state.active_meteogram.as_ref().unwrap().points.len(), 1);
        state.show_boundaries = false;
        engine.poll_events(&mut state);
        assert!(engine.boundaries.active.is_none() && state.detected_boundaries.is_empty());
        let mut earlier = (*grid).clone();
        earlier.timestamp_utc -= chrono::Duration::minutes(10);
        engine.barnes_active = false;
        engine.remember_grid(2, grid);
        engine.remember_grid(1, Arc::new(earlier));
        engine.execute_command(UiCommand::ComputeMeteogramAt(35.0, -97.0), &mut state, &ctx);
        let points = &state.active_meteogram.as_ref().unwrap().points;
        assert_eq!(
            points.iter().map(|p| p.lead_minutes).collect::<Vec<_>>(),
            [0.0, 10.0]
        );
        engine.execute_command(
            UiCommand::ComputeMeteogramAt(f64::NAN, 0.0),
            &mut state,
            &ctx,
        );
        assert!(!state.meteogram_open && state.active_meteogram.is_none());
    }

    #[test]
    fn background_toasts_and_sounding_generation() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        let tx = engine.background_tx.clone();
        let analysis = rs_core::SharpSoundingAnalysis {
            station_label: "OUN".into(),
            valid_utc: "12:00Z".into(),
            ..Default::default()
        };
        tx.send(BackgroundResult::SharpAnalysis(
            engine.sharp_generation,
            Ok(Box::new(analysis.clone())),
        ))
        .unwrap();
        engine.execute_command(UiCommand::ClearSounding, &mut state, &ctx);
        tx.send(BackgroundResult::Reclaimed(1048576)).unwrap();
        tx.send(BackgroundResult::Reclaimed(1572864)).unwrap();
        tx.send(BackgroundResult::Barnes(
            engine.barnes_generation,
            Err("offline".into()),
        ))
        .unwrap();
        engine.poll_events(&mut state);
        assert!(!state.sharppyrs_open && state.active_sharp_analysis.is_none());
        assert_eq!(
            engine.take_toast_events(),
            vec![
                (
                    ToastKind::Success,
                    "C: Cache Auto-Pruned".into(),
                    Some("1.5 MB reclaimed".into())
                ),
                (
                    ToastKind::Warn,
                    "Barnes Surface OI".into(),
                    Some("offline".into())
                ),
            ]
        );
        assert!(engine.take_toast_events().is_empty());
        tx.send(BackgroundResult::SharpAnalysis(
            engine.sharp_generation,
            Ok(Box::new(analysis)),
        ))
        .unwrap();
        engine.poll_events(&mut state);
        assert!(state.sharppyrs_open && state.active_sharp_analysis.is_some());
        assert!(
            engine
                .take_toast_events()
                .iter()
                .any(|(kind, title, _)| *kind == ToastKind::Success
                    && title == "SHARPpyRS RAOB Loaded")
        );
        state.sharppyrs_open = false;
        engine.execute_command(UiCommand::OpenSharpPyRs, &mut state, &ctx);
        assert!(state.sharppyrs_open);
        engine.execute_command(
            UiCommand::FetchRaobStation("invalid-station".into()),
            &mut state,
            &ctx,
        );
        assert!(state.status_banner.contains("Unknown RAOB"));
    }

    #[test]
    fn overlay_keys_follow_selection_toggles_and_empty_rings() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        seed_test_scan(&mut engine);
        state.show_storm_cones = true;
        let selection = |engine: &RadarEngine| {
            let window = engine.storms.active.as_ref()?;
            Some((window.count, window.ids.first().copied().flatten()?))
        };
        let first = engine.current_frame(&state).cloned().unwrap();
        let mut last = (*first).clone();
        last.timestamp_utc += chrono::Duration::minutes(5);
        last.id = rs_core::frame::next_frame_id();
        let last_id = last.id;
        engine.ring.push_chronological(Arc::new(last));
        engine.poll_events(&mut state);
        assert_eq!(selection(&engine), Some((2, first.id)));
        engine.execute_command(UiCommand::JumpToFrame(usize::MAX), &mut state, &ctx);
        assert_eq!(selection(&engine), Some((2, last_id)));
        assert_eq!(engine.storms.recent.len(), 1);
        engine.execute_command(UiCommand::JumpToFrame(0), &mut state, &ctx);
        assert_eq!(selection(&engine), Some((2, first.id)));
        engine.execute_command(UiCommand::JumpToFrame(1), &mut state, &ctx);
        engine.ensure_pane_textures(&ctx, &state, &[(usize::MAX, (0, 0))]);
        state.show_storm_cones = false;
        engine.poll_events(&mut state);
        assert!(engine.storms.active.is_none() && state.tracked_cells.is_empty());
        state.show_storm_cones = true;
        engine.poll_events(&mut state);
        assert_eq!(selection(&engine), Some((2, last_id)));
        engine.ring.clear();
        engine.poll_events(&mut state);
        assert!(engine.storms.active.is_none() && state.tracked_cells.is_empty());
        engine.ensure_pane_textures(&ctx, &state, &[(usize::MAX, (0, 0))]);
        engine.ensure_volume_3d_texture(&ctx, &state, (0, 0));
        engine.ensure_rhi_texture(&ctx, &state, (0, 0));
        assert!(engine.rhi_texture_id().is_none() && engine.vol3d_texture_id().is_none());
    }

    #[test]
    fn progress_follows_events_quiet_ticks_and_terminal_status() {
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, egui::Context::default());
        engine.progress_tracker.start(1.0, 5.0);
        engine.arwen_status.running = true;
        for (stage, line) in [("domain", "Resolving"), ("fetch", "Zarr 1/2")] {
            engine
                .tx_events
                .send(EngineEvent::ArwenProgress(stage.into(), line.into()))
                .unwrap();
        }
        engine.poll_events(&mut state);
        let status = &engine.arwen_status;
        assert_eq!(status.phase_step, 2);
        assert_eq!(status.phase, "FETCH");
        assert_eq!(status.expected_frames, 13);
        assert_eq!(status.recent_log, ["Resolving", "Zarr 1/2"]);
        let elapsed = status.elapsed_secs;
        thread::sleep(Duration::from_millis(5));
        engine.poll_events(&mut state);
        assert!(engine.arwen_status.elapsed_secs > elapsed);
        engine
            .tx_events
            .send(EngineEvent::ArwenStopped(Err("offline".into())))
            .unwrap();
        engine.poll_events(&mut state);
        assert_eq!(engine.arwen_status.stage, "error");
        assert!(engine.take_toast_events().iter().any(|(kind, _, detail)| {
            *kind == ToastKind::Error && detail.as_deref() == Some("offline")
        }));
        assert_eq!(engine.arwen_status.phase_step, 2);
        assert!(!engine.arwen_status.running);
    }

    #[test]
    fn matching_window_uses_the_run_or_configured_cycle_and_live_fallback() {
        let mut cfg = ArwenRunConfig {
            site_id: "KTLX".into(),
            reanalysis_cycle_utc: "latest".into(),
            duration_hours: 1.5,
            ..Default::default()
        };
        let ring = FrameRing::new(10);
        assert!(matches!(
            ObsWindow::for_sim(&ring, &cfg),
            Ok((_, ObsWindow::Live))
        ));
        cfg.reanalysis_cycle_utc = "2013-05-20 23:00Z".into();
        let (site, ObsWindow::Archive(start, end)) = ObsWindow::for_sim(&ring, &cfg).unwrap()
        else {
            panic!()
        };
        assert_eq!(site, "KTLX");
        assert_eq!(start.to_rfc3339(), "2013-05-20T23:00:00+00:00");
        assert_eq!(end.to_rfc3339(), "2013-05-21T00:30:00+00:00");
        cfg.reanalysis_cycle_utc.clear();
        assert!(ObsWindow::for_sim(&ring, &cfg).is_err());
    }

    #[test]
    fn compare_stream_preserves_the_run_and_pairs_nearest_utc_with_independent_textures() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        state.renderer_user_selected = true;
        state.overlays.show_rotation_tracks = false;
        state.overlays.show_detections = false;
        seed_test_scan(&mut engine);
        let base = engine.ring.get(0).unwrap().clone();
        engine.ring.clear();
        let scan = |seconds: i64, source: &str| {
            let mut f = (*base).clone();
            f.id = rs_core::frame::next_frame_id();
            f.timestamp_utc += chrono::Duration::seconds(seconds);
            f.source_label = source.into();
            Arc::new(f)
        };
        let first = scan(-600, "LIVE");
        engine
            .tx_events
            .send(EngineEvent::PushFrame {
                frame: first.clone(),
                progress: None,
                jump_to_new: true,
                clear_ring_first: true,
            })
            .unwrap();
        engine.poll_events(&mut state);
        let (obs, sim, delta) = engine.compare_frame_pair(&state);
        assert_eq!(obs.unwrap().id, first.id);
        assert!(sim.is_none() && delta.is_none());

        engine.switch_feed(&mut state);
        engine.ring.clear();
        state.feed_mode = DataFeedMode::ArwenSim;
        state.toggle_compare_mode();
        let run_cancel = Arc::new(AtomicBool::new(false));
        engine.arwen_cancel = Some(run_cancel.clone());
        engine.arwen_status.running = true;
        let early = scan(0, "ArWen");
        let late = scan(300, "ArWen");
        for frame in [early.clone(), late.clone()] {
            engine
                .tx_events
                .send(EngineEvent::ArwenScan {
                    frame,
                    analysis: None,
                    lead: 0.0,
                })
                .unwrap();
        }
        engine.poll_events(&mut state);
        assert_eq!(engine.obs_ring.len(), 1);
        assert_eq!(engine.sim_ring.len(), 2);
        state.arwen_config.site_id = "KOUN".into();
        let (site, ObsWindow::Archive(start, end)) =
            ObsWindow::for_sim(&engine.sim_ring, &state.arwen_config).unwrap()
        else {
            panic!()
        };
        assert_eq!(site, early.site_id);
        assert_eq!(start, early.timestamp_utc - chrono::Duration::minutes(15));
        assert_eq!(end, late.timestamp_utc + chrono::Duration::minutes(15));

        // Exercise the matching channel without a network dependency.
        let (tx, rx) = mpsc::channel();
        engine.obs_request = Some(ObsRequest {
            rx,
            cancel: Arc::new(AtomicBool::new(false)),
            received: false,
            live: false,
        });
        let after = scan(330, "AWS");
        let before = scan(-90, "AWS");
        for frame in [after.clone(), before.clone()] {
            tx.send(EngineEvent::ObsCompareFrame(frame)).unwrap();
        }
        tx.send(EngineEvent::ObsCompareDone(Ok("Matched".into())))
            .unwrap();
        engine.poll_events(&mut state);
        assert!(!run_cancel.load(Ordering::Acquire) && engine.arwen_status.running);
        assert_eq!(engine.obs_ring.len(), 2);
        assert_eq!(engine.ring.len(), 2);
        assert!(Arc::ptr_eq(engine.ring.get(1).unwrap(), &late));
        assert_eq!(state.current_frame_idx, 1);
        let (obs, sim, delta) = engine.compare_frame_pair(&state);
        assert_eq!(
            (obs.unwrap().id, sim.unwrap().id, delta),
            (after.id, late.id, Some(-0.5))
        );
        state.current_frame_idx = 0;
        let (obs, sim, delta) = engine.compare_frame_pair(&state);
        assert_eq!(
            (obs.unwrap().id, sim.unwrap().id, delta),
            (before.id, early.id, Some(1.5))
        );
        let sizes = [(0, (120, 90)), (1, (120, 90))];
        engine.ensure_pane_textures(&ctx, &state, &sizes);
        let left = engine.pane_slot(0).unwrap();
        let right = engine.pane_slot(1).unwrap();
        assert_ne!(left.texture.id(), right.texture.id());
        assert_eq!(
            (left.cache_key.frame_id, left.cache_key.product),
            (before.id, Product::Reflectivity)
        );
        assert_eq!(
            (right.cache_key.frame_id, right.cache_key.product),
            (early.id, Product::CompositeReflectivity)
        );
        engine.obs_ring.clear();
        state.current_frame_idx = usize::MAX;
        let (obs, sim, delta) = engine.compare_frame_pair(&state);
        assert!(obs.is_none() && delta.is_none());
        assert_eq!(sim.unwrap().id, late.id);
        engine.ensure_pane_textures(&ctx, &state, &sizes);
        assert!(engine.pane_slot(0).is_none());
        assert_eq!(engine.pane_slot(1).unwrap().cache_key.frame_id, late.id);
        engine
            .tx_events
            .send(EngineEvent::ReplaceFrames {
                frames: vec![first],
                status: String::new(),
                focus_site: false,
                jump_to_last: false,
            })
            .unwrap();
        engine.poll_events(&mut state);
        assert_eq!(engine.obs_ring.len(), 1);
        assert_eq!(engine.sim_ring.len(), 2);
        assert_eq!(engine.timeline(&state).len(), 2);
        state.toggle_compare_mode();
        assert_eq!(engine.timeline(&state).len(), 1);
    }

    #[test]
    fn parse_archive_window_same_day_and_cross_midnight() {
        let (s1, e1) =
            parse_archive_window_utc("2013-05-20", "19:45", "21:00").expect("same-day window");
        assert_eq!(s1.format("%Y-%m-%d %H:%M").to_string(), "2013-05-20 19:45");
        assert_eq!(e1.format("%Y-%m-%d %H:%M").to_string(), "2013-05-20 21:00");

        let (s2, e2) =
            parse_archive_window_utc("2021-12-10", "23:15", "02:30").expect("cross-midnight");
        assert_eq!(s2.format("%Y-%m-%d %H:%M").to_string(), "2021-12-10 23:15");
        assert_eq!(e2.format("%Y-%m-%d %H:%M").to_string(), "2021-12-11 02:30");

        let (s3, e3) = parse_archive_window_utc("20240521", "1800Z", "2230Z").expect("compact");
        assert_eq!(s3.format("%Y-%m-%d %H:%M").to_string(), "2024-05-21 18:00");
        assert_eq!(e3.format("%Y-%m-%d %H:%M").to_string(), "2024-05-21 22:30");

        assert!(parse_archive_window_utc("not-a-date", "12:00", "13:00").is_err());
        assert!(parse_archive_window_utc("2024-05-21", "99:99", "13:00").is_err());
    }

    fn await_cuda_init(engine: &mut RadarEngine, state: &mut UiState) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while engine.cuda.is_none() && engine.cuda_init_error.is_none() {
            assert!(Instant::now() < deadline, "CUDA initialization timed out");
            engine.poll_events(state);
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn startup_respects_cpu_selection_and_defers_tracks_and_doctor() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx);
        seed_test_scan(&mut engine);
        state.toggle_renderer();
        state.toggle_renderer();
        state.loading_progress = Some((1, 10, "loading".into()));
        state.overlays.show_rotation_tracks = true;
        await_cuda_init(&mut engine, &mut state);
        assert_eq!(state.render_mode, RenderMode::CpuRayon);
        assert!(engine.track_key.is_none());
        assert_eq!(engine.probe_generation, 0);
        assert!(!engine.arwen_status.bootstrap.probed);
        state.loading_progress = None;
        state.arwen_modal_open = true;
        engine.poll_events(&mut state);
        assert!(engine.track_key.is_some());
        engine.poll_events(&mut state);
        assert_eq!(engine.probe_generation, 1);
    }

    #[test]
    fn engine_startup_renders_cached_pane_and_switches_backends() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());

        assert!(engine.cuda.is_none());
        assert_eq!(state.render_mode, RenderMode::CpuRayon);
        assert_eq!(engine.ring.capacity_limit(), FRAME_RING_CAPACITY);
        if std::env::var_os(SEED_ENV_VAR).is_none() {
            assert!(engine.ring.is_empty());
            assert_eq!(state.feed_mode, DataFeedMode::Archive);
        }
        seed_test_scan(&mut engine);
        assert_eq!(state.current_frame_idx, 0);

        // Render pane 0 once -> populates cache slot.
        engine.ensure_pane_textures(&ctx, &state, &[(0, (320, 240))]);
        let slot0 = engine.pane_slot(0).expect("pane 0 texture rendered");
        let first_key = slot0.cache_key;
        assert!(slot0.sweep_tilt_deg.is_some());

        // Calling again with unchanged state is a zero-work cache hit.
        engine.ensure_pane_textures(&ctx, &state, &[(0, (320, 240))]);
        assert_eq!(engine.pane_slot(0).unwrap().cache_key, first_key);

        await_cuda_init(&mut engine, &mut state);
        if engine.is_cuda_available() {
            assert_eq!(state.render_mode, RenderMode::CudaPtx);
            assert!(engine.pane_slot(0).is_none());
            engine.ensure_pane_textures(&ctx, &state, &[(0, (320, 240))]);
            assert_eq!(
                engine.pane_slot(0).unwrap().cache_key.render_mode,
                RenderMode::CudaPtx
            );
        }

        // Switch explicitly to CPU Rayon -> re-renders & updates CPU telemetry.
        state.render_mode = RenderMode::CpuRayon;
        engine.ensure_pane_textures(&ctx, &state, &[(0, (320, 240))]);
        let cpu_tel = engine.telemetry(&state);
        assert!(cpu_tel.last_render_us > 0.0);
        assert_eq!(
            engine.pane_slot(0).unwrap().cache_key.render_mode,
            RenderMode::CpuRayon
        );

        // Verify JumpToFrame & ResetZoom commands execute cleanly.
        engine.execute_command(UiCommand::JumpToFrame(999), &mut state, &ctx);
        assert_eq!(state.current_frame_idx, 0);
        engine.execute_command(UiCommand::ResetZoom, &mut state, &ctx);
        assert!((state.camera.zoom - 7.5).abs() < 1e-6);
    }

    #[test]
    fn rhi_pixels_follow_the_focused_frame_and_clear_on_close() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        seed_test_scan(&mut engine);
        state.render_mode = RenderMode::CpuRayon;
        state.rhi_open = true;
        state.rhi_line = Some(CrossSectionLine {
            start_lat: DEFAULT_SITE_LAT,
            start_lon: DEFAULT_SITE_LON - 0.02,
            end_lat: DEFAULT_SITE_LAT,
            end_lon: DEFAULT_SITE_LON + 0.02,
        });
        assert!(engine.rhi_pixel_buffer().is_none());
        engine.ensure_rhi_texture(&ctx, &state, (160, 96));
        let (pixels, w, h) = engine.rhi_pixel_buffer().unwrap();
        assert_eq!((w, h, pixels.len()), (160, 96, 160 * 96 * 4));
        let original = pixels.to_vec();
        engine.ensure_pane_textures(&ctx, &state, &[(0, (128, 96))]);
        assert_eq!(engine.rhi_pixel_buffer(), Some((original.as_slice(), w, h)));

        let mut next = (**engine.ring.get(0).unwrap()).clone();
        next.id = rs_core::frame::next_frame_id();
        next.timestamp_utc += chrono::Duration::minutes(5);
        engine.ring.push_chronological(Arc::new(next));
        engine.execute_command(UiCommand::JumpToFrame(1), &mut state, &ctx);
        assert!(engine.rhi_pixel_buffer().is_none());
        engine.ensure_rhi_texture(&ctx, &state, (128, 64));
        assert_eq!(engine.rhi_pixel_buffer().unwrap().0.len(), 128 * 64 * 4);
        state.close_rhi();
        engine.poll_events(&mut state);
        assert!(engine.rhi_pixel_buffer().is_none());
        assert!(engine.rhi_texture_id().is_none());
        assert!(engine.last_rhi_rgba.is_empty());
        assert_eq!(engine.last_rhi_dims, (0, 0));
    }

    #[test]
    fn derived_volume_and_slice_caches_follow_render_inputs() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        seed_test_scan(&mut engine);
        await_cuda_init(&mut engine, &mut state);
        state.pane_products = [
            Product::CompositeReflectivity,
            Product::EchoTops,
            Product::Vil,
            Product::Mesh,
        ];
        state.rhi_open = true;
        state.rhi_line = Some(CrossSectionLine {
            start_lat: 35.3,
            start_lon: -97.8,
            end_lat: 35.5,
            end_lon: -97.1,
        });
        let sizes = [
            (0, (128, 96)),
            (1, (128, 96)),
            (2, (128, 96)),
            (3, (128, 96)),
        ];
        let size = (160, 96);
        for mode in [RenderMode::CpuRayon, RenderMode::CudaPtx] {
            state.render_mode = mode;
            engine.ensure_pane_textures(&ctx, &state, &sizes);
            for (i, product) in state.pane_products.iter().enumerate() {
                let slot = engine.pane_slot(i).unwrap();
                assert_eq!(slot.cache_key.product, *product);
                assert_eq!(slot.sweep_tilt_deg, None);
            }
            engine.ensure_volume_3d_texture(&ctx, &state, size);
            engine.ensure_rhi_texture(&ctx, &state, size);
            assert!(engine.vol3d_texture_id().is_some() && engine.rhi_texture_id().is_some());
            let cuda = engine.effective_render_mode(&state) == RenderMode::CudaPtx;
            assert_eq!((engine.last_vol3d_cuda, engine.last_rhi_cuda), (cuda, cuda));

            // A cache hit must leave timings untouched, even on the CPU backend.
            engine.last_vol3d_us = -1.0;
            engine.last_rhi_us = -1.0;
            engine.ensure_volume_3d_texture(&ctx, &state, size);
            engine.ensure_rhi_texture(&ctx, &state, size);
            assert_eq!((engine.last_vol3d_us, engine.last_rhi_us), (-1.0, -1.0));
            state.camera_3d.orbit(10.0, 0.0);
            state.rhi_line.as_mut().unwrap().end_lon += 0.1;
            engine.ensure_volume_3d_texture(&ctx, &state, size);
            engine.ensure_rhi_texture(&ctx, &state, size);
            assert!(engine.last_vol3d_us >= 0.0 && engine.last_rhi_us >= 0.0);
        }
        state.rhi_line = None;
        engine.ensure_rhi_texture(&ctx, &state, size);
        assert!(engine.rhi_texture_id().is_none());
        assert!(engine.rhi_pixel_buffer().is_none());
    }

    #[test]
    fn arwen_streams_exports_and_watches_scans_without_stale_ingest() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        let dir = std::env::temp_dir().join(format!(
            "rs-app-arwen-{}-{}",
            std::process::id(),
            Utc::now().format("%Y%m%d%H%M%S%f")
        ));
        state.arwen_config.export_dir = dir.to_string_lossy().into_owned();
        state.arwen_config.export_radar_files = true;
        let input = dir.join("input");
        std::fs::create_dir_all(&input).unwrap();
        let history = input.join("run/run-stamp/chain/run/wrfout");
        std::fs::create_dir_all(&history).unwrap();
        let path = history.join("wrfout_d01_2026-05-02_03_04_05");
        for ext in ["part", "tmp", "json"] {
            std::fs::write(path.with_extension(ext), b"sidecar").unwrap();
        }
        std::fs::write(
            &path,
            wrfout_fixture::fixture(false, true, &["REFL_10CM", "T2", "U10", "V10"]),
        )
        .unwrap();
        state.arwen_config.launch_mode = ArwenLaunchMode::WatchWrfoutDir;
        state.arwen_config.arwen_python_or_dir = input.to_string_lossy().into_owned();
        state.arwen_config.center_lat = 36.5;
        state.arwen_config.center_lon = -100.0;
        state.arwen_config.wall_cadence_sec = 0.2;
        let old_tx = engine.tx_events.clone();
        engine.execute_command(UiCommand::StartArwenSim, &mut state, &ctx);
        assert!(old_tx.send(EngineEvent::Error("stale".into())).is_err());
        assert_eq!(state.feed_mode, DataFeedMode::ArwenSim);
        assert!(engine.arwen_status.running);

        let wait_for = |engine: &mut RadarEngine,
                        state: &mut UiState,
                        done: fn(&RadarEngine, &UiState) -> bool| {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !done(engine, state) {
                assert!(
                    Instant::now() < deadline,
                    "{:?} {}",
                    engine.arwen_status,
                    state.status_banner
                );
                thread::sleep(Duration::from_millis(10));
                engine.poll_events(state);
            }
        };
        wait_for(&mut engine, &mut state, |e, _| {
            e.arwen_status.files_exported == 2
        });
        engine.execute_command(UiCommand::StopArwenSim, &mut state, &ctx);
        assert!(path.is_file(), "a watched input must survive Stop");
        assert!(!engine.arwen_status.running);
        assert_eq!(engine.arwen_status.sim_lead_minutes, 0.0);
        let original = engine.current_frame(&state).unwrap().clone();
        assert_eq!(engine.arwen_status.phase_step, 5);
        assert_eq!(
            engine.arwen_status.current_valid_utc,
            Some(original.timestamp_utc.format("%H:%MZ").to_string())
        );
        assert_eq!(original.available_tilts(Product::Reflectivity).len(), 14);
        assert!(engine.arwen_status.meso_ready && state.meso.enabled && state.meso_bar_open);
        let grid = engine.current_meso_grid.as_ref().unwrap();
        assert_eq!(grid.timestamp_utc, original.timestamp_utc);
        for &field in MesoField::ALL {
            assert_eq!(grid.field_slice(field).len(), 6);
        }
        state.meso.fill_field = Some(MesoField::Temp2m);
        state.meso.contour_field = Some(MesoField::Temp2m);
        for backend in [RenderMode::CpuRayon, RenderMode::CudaPtx] {
            state.render_mode = backend;
            engine.ensure_meso_layers(&ctx, &state, (320, 240));
            assert!(engine.meso_fill().is_some());
            assert!(!engine.meso_contours.is_empty());
            assert!(!engine.meso_barbs.is_empty());
            engine.last_meso_us = -1.0;
            engine.ensure_meso_layers(&ctx, &state, (320, 240));
            assert_eq!(engine.last_meso_us, -1.0);
            state.meso.opacity *= 0.9;
            engine.ensure_meso_layers(&ctx, &state, (320, 240));
            assert!(engine.last_meso_us >= 0.0);
        }
        engine.execute_command(UiCommand::ProbeSoundingAt(36.5, -100.0), &mut state, &ctx);
        assert!(!state.sounding_open, "avoid a duplicate legacy window");
        assert_eq!(state.active_sounding.as_ref().unwrap().levels.len(), 2);
        assert!(state.sharppyrs_open && state.active_sharp_analysis.is_some());
        state.active_sharp_analysis = None;
        state.sharppyrs_open = false;
        engine.execute_command(UiCommand::OpenSharpPyRs, &mut state, &ctx);
        assert!(state.sharppyrs_open && state.active_sharp_analysis.is_some());
        engine.execute_command(UiCommand::ClearSounding, &mut state, &ctx);
        assert!(!state.sounding_open && state.active_sounding.is_none());
        assert!(!state.sharppyrs_open && state.active_sharp_analysis.is_none());
        engine.execute_command(UiCommand::ProbeSoundingAt(0.0, 0.0), &mut state, &ctx);
        assert!(!state.sounding_open);

        // Switching the main feed releases the sounding volume. Comparison
        // can still scrub the SIM field even with OBS at the same valid time.
        let grid_id = engine.grid_for_frame(&state).unwrap().id;
        engine.switch_feed(&mut state);
        let mut obs = (*original).clone();
        obs.id = rs_core::frame::next_frame_id();
        obs.source_label = "LIVE".into();
        let obs = Arc::new(obs);
        engine.ring.replace_all(vec![obs.clone()]);
        engine.obs_ring.replace_all(vec![obs.clone()]);
        state.feed_mode = DataFeedMode::Live;
        assert!(engine.grid_for_frame(&state).is_none());
        state.toggle_compare_mode();
        assert_eq!(engine.grid_for_frame(&state).unwrap().id, grid_id);
        assert!(!engine.analysis_matches_frame(&state));
        state.meso.enabled = true;
        state.meso.plot_only = true;
        engine.ensure_meso_layers(&ctx, &state, (160, 120));
        engine.ensure_pane_textures(&ctx, &state, &[(0, (160, 120)), (1, (160, 120))]);
        assert_eq!(engine.pane_slot(0).unwrap().cache_key.frame_id, obs.id);
        assert!(engine.pane_slot(1).is_none());
        assert!(engine.meso_fill().is_some());
        state.toggle_compare_mode();
        state.meso.plot_only = false;

        state.arwen_config.arwen_python_or_dir = state.arwen_config.export_dir.clone();
        state.arwen_config.export_radar_files = false;
        engine.execute_command(UiCommand::StartArwenSim, &mut state, &ctx);
        wait_for(&mut engine, &mut state, |e, _| {
            e.arwen_status.frames_generated == 1
        });
        assert!(engine.current_meso_grid.is_none() && !engine.arwen_status.meso_ready);
        assert_eq!(engine.obs_ring.get(0).unwrap().id, obs.id);
        assert!(engine.grid_for_frame(&state).is_none());
        let restored = engine.current_frame(&state).unwrap();
        assert_eq!(restored.timestamp_utc, original.timestamp_utc);
        assert_ne!(restored.id, original.id);
        assert_eq!(engine.ring.len(), 1);
        assert_eq!(engine.sim_ring.len(), 1);
        assert_eq!(engine.arwen_status.da.radar_sites_used, 1);

        let grid = rs_arwen::ModelGrid3D {
            nx: 2,
            ny: 2,
            nz: 2,
            center_lat: original.site_lat,
            center_lon: original.site_lon,
            dx_m: 1000.0,
            timestamp_utc: original.timestamp_utc + chrono::Duration::minutes(1),
            refl_dbz: vec![45.0; 8],
            u_mps: vec![2.0; 8],
            v_mps: vec![1.0; 8],
            w_mps: vec![0.0; 8],
            z_levels_m: vec![0.0, 2000.0],
            zdr_db: None,
            cc: None,
        };
        rs_arwen::write_arwgrid_file(&dir.join("step.arwgrid"), &grid).unwrap();
        wait_for(&mut engine, &mut state, |e, _| {
            e.arwen_status.frames_generated == 2
        });
        engine.execute_command(UiCommand::StopArwenSim, &mut state, &ctx);
        assert_eq!(state.current_frame_idx, 1);
        assert_eq!(
            engine
                .current_frame(&state)
                .unwrap()
                .available_tilts(Product::Reflectivity)
                .len(),
            14
        );
        engine.execute_command(UiCommand::ExportCurrentFrameNc, &mut state, &ctx);
        wait_for(&mut engine, &mut state, |_, s| {
            s.status_banner.starts_with("Saved scan to ")
        });
        assert!(Path::new(state.status_banner.trim_start_matches("Saved scan to ")).is_file());
        drop(engine);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn bootstrap_jobs_survive_ingest_cancellation_and_reprobe_on_completion() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());
        // Cancel before run_install_task can start a subprocess. Exercise the same
        // background channel without modifying the user's Python installation.
        let cancel = Arc::new(AtomicBool::new(false));
        engine.bootstrap_cancel = Some(cancel.clone());
        engine.arwen_status.bootstrap.installing = true;
        let tx = engine.background_tx.clone();
        tx.send(BackgroundResult::InstallProgress("gpuwm setup".into(), 0.5))
            .unwrap();
        tx.send(BackgroundResult::InstallProgress(
            "preparing tables".into(),
            0.7,
        ))
        .unwrap();
        engine.execute_command(UiCommand::CancelLoading, &mut state, &ctx);
        engine.poll_events(&mut state);
        assert!(!cancel.load(Ordering::Acquire));
        let health = &engine.arwen_status.bootstrap;
        assert_eq!(health.install_stage, "gpuwm setup");
        assert_eq!(health.install_progress, 0.7);
        assert_eq!(health.install_log.len(), 2);
        engine.execute_command(UiCommand::CancelArwenBootstrap, &mut state, &ctx);
        assert!(cancel.load(Ordering::Acquire));
        let before = engine.probe_generation;
        tx.send(BackgroundResult::Installed(Err(
            "Installation cancelled".into()
        )))
        .unwrap();
        engine.poll_events(&mut state);
        assert!(!engine.arwen_status.bootstrap.installing);
        assert_eq!(engine.probe_generation, before + 1);
        engine.execute_command(UiCommand::ProbeArwenEnv, &mut state, &ctx);
        assert_eq!(engine.probe_generation, before + 2);
    }

    #[test]
    fn quad_pane_caching_and_error_handling() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());

        seed_test_scan(&mut engine);
        // Render all 4 quad panes (REF, VEL, CC, ZDR).
        let quad = [
            (0, (256, 192)),
            (1, (256, 192)),
            (2, (256, 192)),
            (3, (256, 192)),
        ];
        engine.ensure_pane_textures(&ctx, &state, &quad);
        for pane_idx in 0..4 {
            assert!(
                engine.pane_slot(pane_idx).is_some(),
                "quad pane {pane_idx} should be rendered"
            );
        }

        // Camera pan changes cache key; opacity change changes cache key.
        let key_before = engine.pane_slot(0).unwrap().cache_key;
        state.camera.pan_by_pixels(25.0, -15.0);
        engine.ensure_pane_textures(&ctx, &state, &[(0, (256, 192))]);
        assert_ne!(engine.pane_slot(0).unwrap().cache_key, key_before);

        let key_before = engine.pane_slot(0).unwrap().cache_key;
        state.radar_opacity = 0.5;
        engine.ensure_pane_textures(&ctx, &state, &[(0, (256, 192))]);
        assert_ne!(engine.pane_slot(0).unwrap().cache_key, key_before);

        // ClearVramCache & CancelLoading & bad local dir never panic.
        engine.execute_command(UiCommand::ClearVramCache, &mut state, &ctx);
        engine.execute_command(UiCommand::CancelLoading, &mut state, &ctx);
        engine.execute_command(
            UiCommand::LoadLocalDir(r"C:\nonexistent_recast_scope_path_xyz".to_owned()),
            &mut state,
            &ctx,
        );
        let err_deadline = Instant::now() + Duration::from_secs(3);
        while state.loading_progress.is_some() && Instant::now() < err_deadline {
            engine.poll_events(&mut state);
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            engine
                .take_toast_events()
                .iter()
                .any(|(kind, title, _)| *kind == ToastKind::Warn && title == "Radar Ingest")
        );
        assert!(
            state.status_banner.starts_with("Error:"),
            "expected error status banner, got: {}",
            state.status_banner
        );
    }
}
