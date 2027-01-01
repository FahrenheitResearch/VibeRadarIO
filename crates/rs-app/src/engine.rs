//! Core RecastScope Pro runtime engine coordinating the 6,000-frame polar ring,
//! live CUDA PTX / CPU Rayon backend switching, per-pane GPU texture caching,
//! async background data ingest, RTX VRAM preloading, and signature detection.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDate, NaiveTime, Utc};
use rs_core::{
    BackendTelemetry, CompactFrame, DetectionMarker, FrameRing, Product, RenderMode, RenderParams,
    ViewportBounds,
};
use rs_cuda::CudaEngine;
use rs_ingest::{IngestError, SiteNetwork};
use rs_map::{AlertManager, BasemapStyle, TileManager, VectorTileManager};

use crate::state::{DataFeedMode, UiCommand, UiState};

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
pub enum EngineEvent {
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
    Error(String),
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
    pub cuda: Option<Arc<CudaEngine>>,
    pub cuda_init_error: Option<String>,
    pub tile_manager: Arc<TileManager>,
    pub vector_tile_manager: Arc<VectorTileManager>,
    pub alert_manager: Arc<AlertManager>,
    pub basemap_style: BasemapStyle,
    pub pane_slots: [Option<PaneTextureSlot>; 4],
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

impl RadarEngine {
    /// Initialize CUDA PTX (falling back to CPU Rayon cleanly), basemap tile cache, NWS alerts,
    /// and immediately seed frame 0 with either the real Moore EF5 NEXRAD volume or a synthetic
    /// EF5 supercell so there is never a blank startup screen.
    pub fn new(state: &mut UiState, repaint_ctx: egui::Context) -> Self {
        let (cuda, cuda_init_error) = match CudaEngine::try_init() {
            Ok(engine) => (Some(Arc::new(engine)), None),
            Err(err) => (None, Some(err.to_string())),
        };

        state.render_mode = if cuda.is_some() {
            RenderMode::CudaPtx
        } else {
            RenderMode::CpuRayon
        };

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
        let env_seed = std::env::var(SEED_ENV_VAR).ok();
        let seed_frame = if let Some(ref p) = env_seed
            && Path::new(p).is_file()
            && let Ok(frame) = rs_ingest::load_local_file(Path::new(p))
        {
            state.current_site_id = frame.site_id.clone();
            state.feed_mode = DataFeedMode::Local;
            state
                .camera
                .focus_site(frame.site_lat, frame.site_lon, 7.8);
            state.status_banner = format!(
                "Loaded local seed ({} {}) — {}",
                frame.site_id,
                frame.timestamp_utc.format("%Y-%m-%d %H:%MZ"),
                if cuda.is_some() {
                    "CUDA PTX Ready"
                } else {
                    "CPU Rayon Ready"
                }
            );
            frame
        } else {
            let frame =
                rs_cpu::synthesize_demo_supercell(DEFAULT_SITE_ID, DEFAULT_SITE_LAT, DEFAULT_SITE_LON);
            state.current_site_id = DEFAULT_SITE_ID.to_owned();
            state.feed_mode = DataFeedMode::StressDemo;
            state
                .camera
                .focus_site(DEFAULT_SITE_LAT, DEFAULT_SITE_LON, 7.8);
            state.status_banner = format!(
                "VibeRadarIO Ready ({DEFAULT_SITE_ID}) — {}",
                if cuda.is_some() {
                    "CUDA PTX Active"
                } else {
                    "CPU Rayon Active"
                }
            );
            frame
        };

        // Preload the seed frame into RTX VRAM asynchronously so frame 0 scrubbing is instant.
        if let Some(cuda_arc) = cuda.as_ref().map(Arc::clone) {
            let seed_clone = Arc::clone(&seed_frame);
            let ctx_preload = repaint_ctx.clone();
            let _ = thread::Builder::new()
                .name("rs-vram-seed".to_owned())
                .spawn(move || {
                    let _ = cuda_arc.preload_frame(&seed_clone);
                    ctx_preload.request_repaint();
                });
        }

        ring.push_chronological(seed_frame);
        state.current_frame_idx = 0;

        let (tx_events, rx_events) = mpsc::channel();

        Self {
            ring,
            cuda,
            cuda_init_error,
            tile_manager,
            vector_tile_manager,
            alert_manager,
            basemap_style: BasemapStyle::OpenFreeMapVector,
            pane_slots: [None, None, None, None],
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
        }
    }

    /// Automatically stream ~160+ real NEXRAD Level II volumes from the Moore, OK EF5 Tornado
    /// Outbreak (`KTLX 2013-05-20 14:00Z..23:59Z`) across 32 concurrent AWS S3 streams straight
    /// into the frame ring and RTX 3080 VRAM on startup (cached locally for near-instant reloads).
    pub fn start_startup_showcase(&mut self, state: &mut UiState, ctx: &egui::Context) {
        let Ok((start_utc, end_utc)) = parse_archive_window_utc("2013-05-20", "14:00", "23:59")
        else {
            return;
        };

        self.cancel_active_job();
        state.current_site_id = "KTLX".to_owned();
        state.feed_mode = DataFeedMode::Archive;
        state.layout = crate::state::PaneLayout::Dual;
        state.playback_fps = 12.0;
        state.camera.focus_site(35.3331, -97.2778, 7.8);
        self.auto_play_armed = true;

        let max_frames = 180usize.min(self.ring.capacity_limit());
        state.loading_progress = Some((
            0,
            max_frames,
            "Auto-loading Moore EF5 Outbreak (KTLX 2013-05-20 · 32 AWS streams)…".to_owned(),
        ));
        state.status_banner =
            "Auto-streaming Moore EF5 Outbreak (KTLX 2013-05-20 14:00–23:59Z) into RTX VRAM…"
                .to_owned();

        let cancel = self.begin_job();
        let tx = self.tx_events.clone();
        let cuda = self.cuda.clone();
        let ctx_bg = ctx.clone();

        let _ = thread::Builder::new()
            .name("rs-startup-showcase".to_owned())
            .spawn(move || {
                let first_pushed = AtomicBool::new(false);
                let t0 = Instant::now();
                let res = rs_ingest::fetch_archive_window_parallel(
                    "KTLX",
                    start_utc,
                    end_utc,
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
                        let is_first = !first_pushed.swap(true, Ordering::AcqRel);
                        let _ = tx.send(EngineEvent::PushFrame {
                            frame,
                            progress: Some((
                                prog.completed,
                                prog.total,
                                format!("Moore EF5 S3 -> VRAM · {}", prog.status),
                            )),
                            jump_to_new: is_first,
                            clear_ring_first: is_first,
                        });
                        ctx_bg.request_repaint();
                    },
                );

                if !cancel.load(Ordering::Relaxed) {
                    match res {
                        Ok(frames) => {
                            let secs = t0.elapsed().as_secs_f64();
                            let total_sweeps: usize = frames.iter().map(|f| f.sweeps.len()).sum();
                            let _ = tx.send(EngineEvent::Finished {
                                status: format!(
                                    "Moore EF5 Outbreak: {} real NEXRAD volumes ({total_sweeps} sweeps) loaded in {secs:.1}s",
                                    frames.len(),
                                ),
                            });
                        }
                        Err(IngestError::Cancelled) => {}
                        Err(err) => {
                            let _ = tx.send(EngineEvent::Error(format!(
                                "Auto-load Moore EF5 (offline?): {err}"
                            )));
                        }
                    }
                }
                ctx_bg.request_repaint();
            });
    }

    /// Currently displayed radar frame, if the ring is non-empty.
    #[inline]
    pub fn current_frame(&self, state: &UiState) -> Option<&Arc<CompactFrame>> {
        self.ring.get(state.current_frame_idx)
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
        self.detections.clear();
        self.detection_cache_key = None;
    }

    /// Drain background worker events without blocking the UI thread and schedule quiet
    /// 20-second LIVE chunk refreshes when `DataFeedMode::Live` is active.
    pub fn poll_events(&mut self, state: &mut UiState) {
        while let Ok(event) = self.rx_events.try_recv() {
            match event {
                EngineEvent::ReplaceFrames {
                    frames,
                    status,
                    focus_site,
                    jump_to_last,
                } => {
                    self.ring.replace_all(frames);
                    self.detection_cache_key = None;
                    if self.ring.is_empty() {
                        state.current_frame_idx = 0;
                        self.invalidate_render_caches();
                    } else {
                        state.current_frame_idx = if jump_to_last {
                            self.ring.len() - 1
                        } else {
                            0
                        };
                        if focus_site
                            && let Some(frame) = self.ring.get(state.current_frame_idx)
                        {
                            if !frame.site_id.is_empty() {
                                state.current_site_id = frame.site_id.clone();
                            }
                            state
                                .camera
                                .focus_site(frame.site_lat, frame.site_lon, 7.5);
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
                    if clear_ring_first {
                        self.ring.clear();
                        self.invalidate_render_caches();
                        state.current_frame_idx = 0;
                    }
                    let was_empty = self.ring.is_empty();
                    let idx = self.ring.push_chronological(frame);
                    if jump_to_new || was_empty {
                        state.current_frame_idx = idx;
                    } else if idx <= state.current_frame_idx {
                        state.current_frame_idx =
                            (state.current_frame_idx + 1).min(self.ring.len().saturating_sub(1));
                    } else if state.current_frame_idx >= self.ring.len() {
                        state.current_frame_idx = self.ring.len().saturating_sub(1);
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
                EngineEvent::Error(err) => {
                    state.loading_progress = None;
                    state.status_banner = format!("Error: {err}");
                }
            }
        }

        if self.ring.is_empty() {
            state.current_frame_idx = 0;
        } else if state.current_frame_idx >= self.ring.len() {
            state.current_frame_idx = self.ring.len() - 1;
        }

        // Quietly poll LIVE chunks every 20 seconds when in Live mode and idle.
        if state.feed_mode == DataFeedMode::Live
            && state.loading_progress.is_none()
            && self.last_live_poll.elapsed() >= LIVE_POLL_INTERVAL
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
        match cmd {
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
                self.cancel_active_job();
                self.spawn_fetch_live(state, ctx, true);
            }

            UiCommand::FetchLiveNow => {
                let replace_existing = !self.is_live_ring_for_site(state, &state.current_site_id);
                state.feed_mode = DataFeedMode::Live;
                self.cancel_active_job();
                self.spawn_fetch_live(state, ctx, replace_existing);
            }

            UiCommand::FetchRecentLoop(requested) => {
                let max_frames = requested.clamp(1, self.ring.capacity_limit());
                self.cancel_active_job();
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

                let _ = thread::Builder::new()
                    .name("rs-fetch-recent".to_owned())
                    .spawn(move || {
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
                    });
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
                            return;
                        }
                    };

                let site_code = rs_ingest::find_site(&site_id)
                    .map(|s| s.code.clone())
                    .unwrap_or_else(|| site_id.trim().to_ascii_uppercase());
                if site_code.is_empty() {
                    state.status_banner = "Archive window error: radar site ID is empty".to_owned();
                    return;
                }

                self.cancel_active_job();
                state.current_site_id = site_code.clone();
                state.feed_mode = DataFeedMode::Archive;
                state.playing = false;

                if let Some(site) = rs_ingest::find_site(&site_code) {
                    state.camera.focus_site(site.lat, site.lon, 7.5);
                }

                let capped_frames = max_frames.clamp(1, self.ring.capacity_limit());
                self.ring.clear();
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

                let _ = thread::Builder::new()
                    .name("rs-fetch-archive".to_owned())
                    .spawn(move || {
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
                    });
            }

            UiCommand::LoadLocalDir(dir) => {
                let trimmed = dir.trim().to_owned();
                if trimmed.is_empty() {
                    state.status_banner = "Local path is empty".to_owned();
                    return;
                }

                self.cancel_active_job();
                state.feed_mode = DataFeedMode::Local;
                state.playing = false;
                state.loading_progress = Some((0, 1, format!("Scanning {trimmed}…")));
                state.status_banner = format!("Loading local radar data from {trimmed}…");

                let cancel = self.begin_job();
                let tx = self.tx_events.clone();
                let cuda = self.cuda.clone();
                let ctx_bg = ctx.clone();

                let _ = thread::Builder::new()
                    .name("rs-load-local".to_owned())
                    .spawn(move || {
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
                    });
            }

            UiCommand::LoadStressFrames(requested) => {
                let count = requested.clamp(1, self.ring.capacity_limit());
                self.cancel_active_job();

                let seed = self.ring.get(state.current_frame_idx).cloned();
                let (site_id, site_lat, site_lon) = if let Some(ref f) = seed {
                    (f.site_id.clone(), f.site_lat, f.site_lon)
                } else if let Some(site) = rs_ingest::find_site(&state.current_site_id) {
                    (site.code.clone(), site.lat, site.lon)
                } else {
                    (DEFAULT_SITE_ID.to_owned(), DEFAULT_SITE_LAT, DEFAULT_SITE_LON)
                };

                state.feed_mode = DataFeedMode::StressDemo;
                state.playback_fps = 30.0;
                state.playing = true;
                state.loading_progress = Some((
                    0,
                    count,
                    format!("Synthesizing {count} radar frames via Rayon…"),
                ));
                state.status_banner = format!("Generating {count}-frame CUDA stress loop…");

                let cancel = self.begin_job();
                let tx = self.tx_events.clone();
                let cuda = self.cuda.clone();
                let ctx_bg = ctx.clone();

                let _ = thread::Builder::new()
                    .name("rs-stress-synth".to_owned())
                    .spawn(move || {
                        let t0 = Instant::now();
                        let frames = rs_cpu::synthesize_stress_loop(
                            seed.as_deref(),
                            count,
                            &site_id,
                            site_lat,
                            site_lon,
                        );
                        let synth_secs = t0.elapsed().as_secs_f64();
                        if cancel.load(Ordering::Relaxed) {
                            return;
                        }

                        let actual_count = frames.len();
                        let ram_mb: f64 = frames
                            .iter()
                            .map(|f| f.byte_size())
                            .sum::<usize>() as f64
                            / (1024.0 * 1024.0);
                        let frames_for_vram = frames.clone();

                        let _ = tx.send(EngineEvent::ReplaceFrames {
                            frames,
                            status: format!(
                                "Stress loop: {actual_count} frames ({ram_mb:.0} MB RAM) in {synth_secs:.2}s — Playing 30 FPS"
                            ),
                            focus_site: false,
                            jump_to_last: false,
                        });
                        ctx_bg.request_repaint();

                        // Stream all generated frames straight into RTX VRAM in the background.
                        if let Some(cuda_arc) = cuda {
                            let t_vram = Instant::now();
                            let mut resident_sweeps = 0usize;
                            for (i, frame) in frames_for_vram.iter().enumerate() {
                                if cancel.load(Ordering::Relaxed) {
                                    return;
                                }
                                if let Ok(n) = cuda_arc.preload_frame(frame) {
                                    resident_sweeps += n;
                                }
                                let done = i + 1;
                                if done % 50 == 0 || done == actual_count {
                                    let _ = tx.send(EngineEvent::Progress(
                                        done,
                                        actual_count,
                                        format!(
                                            "VRAM preload: {done}/{actual_count} frames ({resident_sweeps} sweeps)"
                                        ),
                                    ));
                                    ctx_bg.request_repaint();
                                }
                            }
                            if !cancel.load(Ordering::Relaxed) {
                                let vram_secs = t_vram.elapsed().as_secs_f64();
                                let _ = tx.send(EngineEvent::Finished {
                                    status: format!(
                                        "Stress loop ready: {actual_count} frames ({synth_secs:.2}s synth, {resident_sweeps} sweeps preloaded to VRAM in {vram_secs:.2}s)"
                                    ),
                                });
                                ctx_bg.request_repaint();
                            }
                        }
                    });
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

                let _ = thread::Builder::new()
                    .name("rs-vram-preload".to_owned())
                    .spawn(move || {
                        let t0 = Instant::now();
                        let mut sweeps_loaded = 0usize;
                        let step = if total > 64 { 25 } else { 1 };
                        for (i, frame) in frames.iter().enumerate() {
                            if cancel.load(Ordering::Relaxed) {
                                return;
                            }
                            match cuda_arc.preload_frame(frame) {
                                Ok(n) => sweeps_loaded += n,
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
                    });
            }

            UiCommand::ClearVramCache => {
                if let Some(ref cuda) = self.cuda {
                    cuda.clear_vram_ring();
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
                if self.ring.is_empty() {
                    state.current_frame_idx = 0;
                } else {
                    state.current_frame_idx = idx.min(self.ring.len() - 1);
                }
            }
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
        let Some(frame) = self.ring.get(state.current_frame_idx).cloned() else {
            self.invalidate_render_caches();
            return;
        };

        let effective_mode = self.effective_render_mode(state);
        let opacity_u8 = (state.radar_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        let cam_lat_q = (state.camera.center_lat * 1_000_000.0).round() as i64;
        let cam_lon_q = (state.camera.center_lon * 1_000_000.0).round() as i64;
        let cam_zoom_q = (state.camera.zoom * 100_000.0).round() as i64;

        for &(pane_idx, (raw_w, raw_h)) in pane_sizes {
            if pane_idx >= self.pane_slots.len() {
                continue;
            }

            let width = raw_w.clamp(64, 2560);
            let height = raw_h.clamp(64, 1600);
            let product = state.pane_products[pane_idx];

            let Some(sweep_idx) = frame.sweep_index_for(product, state.target_tilt_deg) else {
                self.pane_slots[pane_idx] = None;
                continue;
            };

            let (storm_u_q, storm_v_q) = if product == Product::StormRelativeVelocity {
                let (u, v) = state.storm_motion.uv_mps();
                ((u * 100.0).round() as i32, (v * 100.0).round() as i32)
            } else {
                (0, 0)
            };

            let dealias_active = state.dealias_enabled
                && (product.is_velocity() || product == Product::AzimuthalShear);

            let cache_key = RenderCacheKey {
                frame_id: frame.id,
                sweep_idx,
                product,
                render_mode: effective_mode,
                smooth_bilinear: state.smooth_bilinear,
                dealias: dealias_active,
                opacity_u8,
                storm_u_q,
                storm_v_q,
                width,
                height,
                cam_lat_q,
                cam_lon_q,
                cam_zoom_q,
            };

            if let Some(slot) = &self.pane_slots[pane_idx]
                && slot.cache_key == cache_key
            {
                continue;
            }

            let params = RenderParams {
                width,
                height,
                product,
                smooth_bilinear: state.smooth_bilinear,
                dealias: dealias_active,
                opacity: state.radar_opacity,
                storm_motion: state.storm_motion,
            };

            let sweep = &frame.sweeps[sweep_idx];
            let rendered_with_cuda = if effective_mode == RenderMode::CudaPtx
                && let Some(ref cuda) = self.cuda
            {
                cuda.render_sweep(
                    &frame,
                    sweep_idx,
                    &state.camera,
                    &params,
                    &mut self.reusable_rgba,
                )
                .is_ok()
            } else {
                false
            };

            if !rendered_with_cuda {
                self.last_cpu_render_us = rs_cpu::render_sweep_cpu(
                    &frame,
                    sweep,
                    &state.camera,
                    &params,
                    &mut self.reusable_rgba,
                );
            }

            let expected_bytes = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            if self.reusable_rgba.len() != expected_bytes {
                self.reusable_rgba.resize(expected_bytes, 0);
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
            let sweep_tilt_deg = Some(sweep.elevation_deg);
            let sweep_nyquist_mps = if sweep.nyquist_mps > 0.0 {
                Some(sweep.nyquist_mps)
            } else {
                None
            };

            if let Some(slot) = &mut self.pane_slots[pane_idx] {
                slot.texture.set(color_image, tex_options);
                slot.bounds = bounds;
                slot.sweep_tilt_deg = sweep_tilt_deg;
                slot.sweep_nyquist_mps = sweep_nyquist_mps;
                slot.cache_key = cache_key;
            } else {
                let texture =
                    ctx.load_texture(format!("rs_radar_pane_{pane_idx}"), color_image, tex_options);
                self.pane_slots[pane_idx] = Some(PaneTextureSlot {
                    texture,
                    bounds,
                    sweep_tilt_deg,
                    sweep_nyquist_mps,
                    cache_key,
                });
            }
        }

        self.ensure_detections(&frame, state);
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

    fn cancel_active_job(&mut self) {
        if let Some(flag) = self.active_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        while self.rx_events.try_recv().is_ok() {}
    }

    fn begin_job(&mut self) -> Arc<AtomicBool> {
        self.cancel_active_job();
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));
        cancel
    }

    fn active_site_lat_lon(&self, state: &UiState) -> (f64, f64) {
        if let Some(frame) = self.ring.get(state.current_frame_idx) {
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

        let _ = thread::Builder::new()
            .name("rs-fetch-live".to_owned())
            .spawn(move || {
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
                        let _ = tx.send(EngineEvent::Error(format!(
                            "LIVE {display_code}: {err}"
                        )));
                    }
                }
                ctx_bg.request_repaint();
            });
    }

    fn spawn_quiet_live_poll(&self, state: &UiState) {
        let site_query = state.current_site_id.clone();
        let jump_to_new =
            !state.playing && (self.ring.is_empty() || state.current_frame_idx + 1 >= self.ring.len());
        let tx = self.tx_events.clone();
        let cuda = self.cuda.clone();
        let ctx_bg = self.repaint_ctx.clone();
        let guard_flag = Arc::clone(&self.live_poll_in_flight);

        let spawned = thread::Builder::new()
            .name("rs-live-poll".to_owned())
            .spawn(move || {
                let _guard = AtomicFlagGuard(guard_flag);
                let res = if let Some(site) = rs_ingest::find_site(&site_query) {
                    rs_ingest::fetch_live_site(site, None)
                } else {
                    rs_ingest::fetch_live_us_latest(&site_query, None)
                };

                if let Ok(frame) = res {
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
                }
            });

        if spawned.is_err() {
            self.live_poll_in_flight.store(false, Ordering::Release);
        }
    }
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
        end_utc += chrono::Duration::days(1);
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
mod tests {
    use super::*;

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

    #[test]
    fn engine_startup_renders_cached_pane_and_switches_backends() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());

        assert_eq!(engine.ring.capacity_limit(), FRAME_RING_CAPACITY);
        assert_eq!(engine.ring.len(), 1);
        assert_eq!(state.current_frame_idx, 0);

        // Render pane 0 once -> populates cache slot.
        engine.ensure_pane_textures(&ctx, &state, &[(0, (320, 240))]);
        let slot0 = engine.pane_slot(0).expect("pane 0 texture rendered");
        let first_key = slot0.cache_key;
        assert!(slot0.sweep_tilt_deg.is_some());

        // Calling again with unchanged state is a zero-work cache hit.
        engine.ensure_pane_textures(&ctx, &state, &[(0, (320, 240))]);
        assert_eq!(engine.pane_slot(0).unwrap().cache_key, first_key);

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
    fn quad_pane_caching_stress_loop_and_error_handling() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, ctx.clone());

        // Render all 4 quad panes (REF, VEL, CC, ZDR).
        let quad = [(0, (256, 192)), (1, (256, 192)), (2, (256, 192)), (3, (256, 192))];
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

        // Stress loop command populates ring asynchronously and auto-plays at 30 FPS.
        engine.execute_command(UiCommand::LoadStressFrames(16), &mut state, &ctx);
        assert!(state.playing);
        assert!((state.playback_fps - 30.0).abs() < 1e-6);

        let deadline = Instant::now() + Duration::from_secs(10);
        while engine.ring.len() < 16 && Instant::now() < deadline {
            engine.poll_events(&mut state);
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(engine.ring.len(), 16);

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
            state.status_banner.starts_with("Error:"),
            "expected error status banner, got: {}",
            state.status_banner
        );
    }
}
