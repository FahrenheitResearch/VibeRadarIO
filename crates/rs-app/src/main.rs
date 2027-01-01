#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod chrome;
mod colorbar;
mod engine;
mod modals;
mod overlays;
mod state;
mod theme;
mod viewport;

use std::time::{Duration, Instant};

use eframe::egui;
use rs_core::RenderMode;

use crate::chrome::{ChromeContext, draw_bottom_transport, draw_right_drawer, draw_top_bar};
use crate::engine::RadarEngine;
use crate::modals::{draw_alert_inspector_modal, draw_archive_modal, draw_site_picker_modal};
use crate::state::{PaneLayout, UiCommand, UiState};
use crate::viewport::{
    PaneRenderInput, PaneViewData, TileTextureCache, draw_multi_pane_viewport,
};

struct RecastScopeApp {
    state: UiState,
    engine: RadarEngine,
    tile_cache: TileTextureCache,
    last_pane_sizes: Vec<(usize, (u32, u32))>,
    last_step_at: Instant,
    commands: Vec<UiCommand>,
}

impl RecastScopeApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply_radarscope_theme(&cc.egui_ctx);
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, cc.egui_ctx.clone());
        engine.start_startup_showcase(&mut state, &cc.egui_ctx);
        Self {
            state,
            engine,
            tile_cache: TileTextureCache::new(),
            last_pane_sizes: vec![(0, (800, 720)), (1, (800, 720))],
            last_step_at: Instant::now(),
            commands: Vec::with_capacity(16),
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let typing = ctx.egui_wants_keyboard_input();

        // Ctrl+K works anywhere to jump to any of the 467 global radar sites.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::K)) {
            self.state.site_picker.open = !self.state.site_picker.open;
            return;
        }

        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            if self.state.site_picker.open {
                self.state.site_picker.open = false;
            } else if self.state.archive_modal.open {
                self.state.archive_modal.open = false;
            } else if self.state.selected_alert_id.is_some() {
                self.state.selected_alert_id = None;
            } else if self.state.ruler.active {
                self.state.ruler.active = false;
                self.state.ruler.clear();
            }
            return;
        }

        if typing || self.state.site_picker.open || self.state.archive_modal.open {
            return;
        }

        let frame_count = self.engine.ring.len();
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) && frame_count > 1 {
                self.state.playing = !self.state.playing;
                self.last_step_at = Instant::now();
            }
            if i.key_pressed(egui::Key::ArrowLeft) {
                self.state.playing = false;
                self.state.step_prev(frame_count);
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                self.state.playing = false;
                self.state.step_next(frame_count);
            }
            if i.key_pressed(egui::Key::ArrowUp) {
                self.step_tilt(1);
            }
            if i.key_pressed(egui::Key::ArrowDown) {
                self.step_tilt(-1);
            }
            if i.key_pressed(egui::Key::Num1) {
                self.state.layout = PaneLayout::Single;
            }
            if i.key_pressed(egui::Key::Num2) {
                self.state.layout = PaneLayout::Dual;
            }
            if i.key_pressed(egui::Key::Num4) {
                self.state.layout = PaneLayout::Quad;
            }
            if i.key_pressed(egui::Key::G) && self.engine.is_cuda_available() {
                self.state.render_mode = match self.state.render_mode {
                    RenderMode::CudaPtx => RenderMode::CpuRayon,
                    RenderMode::CpuRayon => RenderMode::CudaPtx,
                };
            }
            if i.key_pressed(egui::Key::R) {
                self.state.ruler.active = !self.state.ruler.active;
                if !self.state.ruler.active {
                    self.state.ruler.clear();
                }
            }
            if i.key_pressed(egui::Key::C) {
                self.commands.push(UiCommand::RecenterOnSite);
            }
            if i.key_pressed(egui::Key::Home) {
                self.commands.push(UiCommand::ResetZoom);
            }
        });
    }

    fn step_tilt(&mut self, delta: isize) {
        let Some(frame) = self.engine.current_frame(&self.state) else {
            return;
        };
        let product = self.state.active_product();
        let tilts = frame.available_tilts(product);
        if tilts.len() <= 1 {
            return;
        }
        let cur_idx = tilts
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (*a - self.state.target_tilt_deg)
                    .abs()
                    .total_cmp(&(*b - self.state.target_tilt_deg).abs())
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let next_idx = (cur_idx as isize + delta).clamp(0, tilts.len() as isize - 1) as usize;
        self.state.target_tilt_deg = tilts[next_idx];
    }

    fn tick_playback(&mut self, ctx: &egui::Context) {
        let frame_count = self.engine.ring.len();
        if !self.state.playing || frame_count <= 1 {
            return;
        }
        let fps = self.state.clamped_fps() as f64;
        let interval = Duration::from_secs_f64(1.0 / fps);
        let elapsed = self.last_step_at.elapsed();
        if elapsed >= interval {
            // Advance at most 1 frame per UI tick so scrubbing feels ultra-smooth even at 120 FPS.
            self.state.step_playback(frame_count);
            self.last_step_at = Instant::now();
            ctx.request_repaint_after(interval);
        } else {
            ctx.request_repaint_after(interval - elapsed);
        }
    }
}

impl eframe::App for RecastScopeApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        self.commands.clear();

        // 1. Poll background ingest / live / archive / stress threads + keyboard shortcuts + playback.
        self.engine.poll_events(&mut self.state);
        self.handle_shortcuts(&ctx);
        self.tick_playback(&ctx);

        // 2. Render radar sweep textures (CUDA PTX or CPU Rayon) for currently visible panes.
        let desired_sizes = if self.last_pane_sizes.is_empty() {
            vec![(0, (1280, 720))]
        } else {
            self.last_pane_sizes.clone()
        };
        self.engine
            .ensure_pane_textures(&ctx, &self.state, &desired_sizes);

        // 3. Snapshot shared state for chrome & overlays.
        let telemetry = self.engine.telemetry(&self.state);
        let alerts = self.engine.alert_manager.alerts();
        let alerts_updating = self.engine.alert_manager.is_refreshing();
        let current_frame_arc = self.engine.current_frame(&self.state).cloned();
        let frame_count = self.engine.ring.len();
        let ram_bytes = self.engine.ring.total_ram_bytes();
        let detection_count = self.engine.detections.len();

        // 4. RadarScope chrome: top bar, bottom playback transport, collapsible right drawer.
        {
            let mut cctx = ChromeContext {
                frame: current_frame_arc.as_deref(),
                frame_count,
                ram_bytes,
                telemetry: &telemetry,
                basemap_style: &mut self.engine.basemap_style,
                alert_count: alerts.len(),
                detection_count,
                alerts_updating,
            };
            draw_top_bar(&ctx, &mut self.state, &mut cctx, &mut self.commands);
            draw_bottom_transport(&ctx, &mut self.state, &cctx, &mut self.commands);
            draw_right_drawer(&ctx, &mut self.state, &mut cctx, &mut self.commands);
        }

        // 5. Central synchronized 1 / 2 / 4-pane slippy-map viewport + GIS overlays.
        let pane_count = self.state.layout.pane_count();
        let mut panes_data = Vec::with_capacity(pane_count);
        for idx in 0..pane_count {
            let product = self.state.pane_products[idx];
            let slot = self.engine.pane_slot(idx);
            panes_data.push(PaneViewData {
                pane_index: idx,
                product,
                radar_texture: slot.map(|s| s.texture.id()),
                radar_rect_bounds: slot.map(|s| s.bounds),
                sweep_tilt_deg: slot.and_then(|s| s.sweep_tilt_deg),
                sweep_nyquist_mps: slot.and_then(|s| s.sweep_nyquist_mps),
            });
        }

        let site_lat_lon = current_frame_arc
            .as_deref()
            .map(|f| (f.site_lat, f.site_lon))
            .or_else(|| {
                rs_ingest::find_site(&self.state.current_site_id).map(|s| (s.lat, s.lon))
            })
            .unwrap_or((35.3331, -97.2778));

        let panel_frame = egui::Frame::NONE.fill(theme::BG_CANVAS);
        egui::CentralPanel::default()
            .frame(panel_frame)
            .show_inside(ui, |ui| {
                let render_input = PaneRenderInput {
                    panes: &panes_data,
                    basemap_style: self.engine.basemap_style,
                    tile_manager: &self.engine.tile_manager,
                    vector_tile_manager: &self.engine.vector_tile_manager,
                    alerts: &alerts,
                    detections: &self.engine.detections,
                    current_frame: current_frame_arc.as_deref(),
                    site_lat_lon,
                };
                let new_sizes = draw_multi_pane_viewport(
                    ui,
                    &mut self.state,
                    &mut self.tile_cache,
                    &render_input,
                    &mut self.commands,
                );
                if !new_sizes.is_empty() && new_sizes != self.last_pane_sizes {
                    self.last_pane_sizes = new_sizes;
                    ctx.request_repaint();
                }
            });

        // 6. Modals (Ctrl+K Global Site Picker, Historical Archive Bulk Loader, NWS Alert Bulletin).
        draw_site_picker_modal(&ctx, &mut self.state, &mut self.commands);
        draw_archive_modal(&ctx, &mut self.state, &mut self.commands);
        draw_alert_inspector_modal(&ctx, &mut self.state, &alerts);

        // 7. Execute any queued commands asynchronously.
        let cmds: Vec<UiCommand> = self.commands.drain(..).collect();
        for cmd in cmds {
            self.engine.execute_command(cmd, &mut self.state, &ctx);
        }

        // Keep UI smooth while tiles or frames are streaming in.
        if self.state.loading_progress.is_some()
            || self.engine.tile_manager.pending_count() > 0
            || self.engine.vector_tile_manager.pending_count() > 0
        {
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VibeRadarIO — Real-Time Radar & CUDA PTX Workstation")
            .with_inner_size([1600.0, 960.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "VibeRadarIO",
        options,
        Box::new(|cc| Ok(Box::new(RecastScopeApp::new(cc)))),
    )
}
