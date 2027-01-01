#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod arwen_modal;
mod chrome;
mod colorbar;
mod engine;
mod meso_overlay;
mod meso_panel;
mod modals;
mod overlays;
mod rhi_panel;
mod sim_progress;
mod state;
mod theme;
mod view3d;
mod viewport;

use std::time::{Duration, Instant};

use eframe::egui;

use crate::arwen_modal::ArwenStudioAction;
use crate::chrome::{ChromeContext, draw_bottom_transport, draw_right_drawer, draw_top_bar};
use crate::engine::RadarEngine;
use crate::modals::{draw_alert_inspector_modal, draw_archive_modal, draw_site_picker_modal};
use crate::state::{PaneLayout, UiAction, UiCommand, UiState, ViewMode};
use crate::viewport::{PaneRenderInput, PaneViewData, TileTextureCache, draw_multi_pane_viewport};

struct RecastScopeApp {
    state: UiState,
    engine: RadarEngine,
    tile_cache: TileTextureCache,
    last_step_at: Instant,
    sim_log_expanded: bool,
    commands: Vec<UiCommand>,
}

impl RecastScopeApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        cache: std::thread::JoinHandle<engine::ShowcaseCache>,
    ) -> Self {
        theme::apply_radarscope_theme(&cc.egui_ctx);
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, cc.egui_ctx.clone());
        engine.start_startup_showcase(&mut state, &cc.egui_ctx, cache);
        Self {
            state,
            engine,
            tile_cache: TileTextureCache::new(),
            last_step_at: Instant::now(),
            sim_log_expanded: false,
            commands: Vec::with_capacity(16),
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let typing = ctx.egui_wants_keyboard_input();
        if self.state.arwen_modal_open {
            if !typing && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::A)) {
                self.state.arwen_modal_open = false;
            }
            return;
        }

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
            } else if self.state.sounding_open {
                self.commands.push(UiCommand::ClearSounding);
            } else if self.state.meso.sounding_click_mode {
                self.state.set_sounding_mode(false);
            } else if self.state.rhi_drawing {
                self.state.rhi_drawing = false;
            } else if self.state.ruler.active {
                self.state.ruler.active = false;
                self.state.ruler.clear();
            }
            return;
        }

        if typing || self.state.site_picker.open || self.state.archive_modal.open {
            return;
        }

        let pressed = |key| ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, key));
        // egui queues focus traversal before the app can consume navigation keys.
        if ctx.input(|i| {
            [
                egui::Key::Tab,
                egui::Key::ArrowLeft,
                egui::Key::ArrowRight,
                egui::Key::ArrowUp,
                egui::Key::ArrowDown,
            ]
            .iter()
            .any(|&key| i.key_pressed(key))
        }) {
            ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
        }
        if pressed(egui::Key::Tab) {
            self.state.show_right_drawer = !self.state.show_right_drawer;
        }
        if pressed(egui::Key::A) {
            self.state.arwen_modal_open = true;
            return;
        }
        if self.state.selected_alert_id.is_none()
            && !self.state.sounding_open
            && pressed(egui::Key::F)
        {
            let cfg = &mut self.state.arwen_config;
            if cfg.launch_mode != rs_core::ArwenLaunchMode::FlashDaNowcast {
                // Preserve Studio's per-mode inputs when bypassing its tab buttons.
                let id = egui::Id::new("arwen_inputs");
                ctx.data_mut(|data| {
                    data.insert_temp(id.with("forecast_dx"), cfg.dx_m);
                    data.insert_temp(
                        id.with(cfg.launch_mode.label()),
                        (
                            cfg.site_id.clone(),
                            cfg.init_source,
                            cfg.reanalysis_cycle_utc.clone(),
                        ),
                    );
                    if cfg.launch_mode == rs_core::ArwenLaunchMode::WatchWrfoutDir {
                        std::mem::swap(
                            &mut cfg.arwen_python_or_dir,
                            data.get_temp_mut_or_default(id.with("path")),
                        );
                    }
                });
                cfg.launch_mode = rs_core::ArwenLaunchMode::FlashDaNowcast;
            }
            self.state.arwen_modal_open = true;
            return;
        }
        if pressed(egui::Key::M) {
            self.state
                .toggle_meso(self.engine.grid_for_frame(&self.state).is_some());
        }
        // consume_key allows extra Shift/Alt. Only a fresh, bare B should fetch observations.
        if ctx.input_mut(|i| {
            let mut refresh = false;
            i.events.retain(|event| {
                if let egui::Event::Key {
                    key: egui::Key::B,
                    pressed: true,
                    repeat: false,
                    modifiers,
                    ..
                } = event
                    && modifiers.is_none()
                {
                    refresh = true;
                    return false;
                }
                true
            });
            refresh
        }) {
            self.commands.push(UiAction::RefreshBarnesSurface);
        }
        if pressed(egui::Key::S) {
            self.state
                .set_sounding_mode(!self.state.meso.sounding_click_mode);
        }
        if pressed(egui::Key::X) {
            self.state.begin_rhi_line();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::C)) {
            self.commands.push(UiCommand::RecenterOnSite);
        } else if pressed(egui::Key::C) {
            self.state.toggle_compare_mode();
        }
        let frame_count = self.engine.timeline(&self.state).len();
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
                self.state.set_layout(PaneLayout::Single);
            }
            if i.key_pressed(egui::Key::Num2) {
                self.state.set_layout(PaneLayout::Dual);
            }
            if i.key_pressed(egui::Key::Num3) {
                self.state.set_layout(self.state.layout);
                self.state.view_mode = match self.state.view_mode {
                    ViewMode::Map2D => ViewMode::Split2D3D,
                    ViewMode::Split2D3D => ViewMode::Volume3D,
                    ViewMode::Volume3D => ViewMode::Map2D,
                };
            }
            if i.key_pressed(egui::Key::Num4) {
                self.state.set_layout(PaneLayout::Quad);
            }
            if i.key_pressed(egui::Key::G) && self.engine.is_cuda_available() {
                self.state.toggle_renderer();
            }
            if i.key_pressed(egui::Key::R) {
                self.state.toggle_ruler();
            }
            if i.key_pressed(egui::Key::Home) {
                self.commands.push(UiCommand::ResetZoom);
            }
        });
    }

    fn step_tilt(&mut self, delta: isize) {
        let Some(frame) = self.engine.focused_frame(&self.state) else {
            return;
        };
        let product = self.state.active_product();
        if product.is_multi_tilt_derived() {
            return;
        }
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
        let frame_count = self.engine.timeline(&self.state).len();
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

        // 1. Poll background ingest / live / archive / ArWen threads + keyboard shortcuts + playback.
        self.engine.poll_events(&mut self.state);
        self.handle_shortcuts(&ctx);
        self.tick_playback(&ctx);

        // 2. Snapshot shared state for chrome & overlays.
        let telemetry = self.engine.telemetry(&self.state);
        let alerts = self.engine.alert_manager.alerts();
        let alerts_updating = self.engine.alert_manager.is_refreshing();
        // 3. RadarScope chrome: top bar, bottom playback transport, collapsible right drawer.
        {
            let mut style = self.engine.basemap_style;
            let mut cctx = ChromeContext {
                frame: self.engine.current_frame(&self.state).map(AsRef::as_ref),
                frame_count: self.engine.timeline(&self.state).len(),
                ram_bytes: self.engine.timeline(&self.state).total_ram_bytes(),
                telemetry: &telemetry,
                basemap_style: &mut style,
                alert_count: alerts.len(),
                detection_count: self.engine.detections.len(),
                alerts_updating,
                arwen_running: self.engine.arwen_status.running,
                meso_ready: self.engine.grid_for_frame(&self.state).is_some(),
                mping: &self.engine.mping_manager,
            };
            draw_top_bar(ui, &mut self.state, &cctx, &mut self.commands);
            let progress = sim_progress::SimProgressView::from((
                &self.engine.arwen_status,
                self.state.arwen_config.duration_hours,
            ));
            let action =
                sim_progress::draw_sim_progress_strip(ui, &progress, &mut self.sim_log_expanded);
            if action.open_studio {
                self.state.arwen_modal_open = true;
            }
            if action.stop_sim {
                self.commands.push(UiCommand::StopArwenSim);
            }
            let timeline = self.engine.timeline(&self.state);
            self.state.current_frame_idx = self
                .state
                .current_frame_idx
                .min(timeline.len().saturating_sub(1));
            cctx.frame_count = timeline.len();
            cctx.frame = self.engine.current_frame(&self.state).map(AsRef::as_ref);
            let grid = self.engine.grid_for_frame(&self.state).map(AsRef::as_ref);
            cctx.meso_ready = grid.is_some();
            if self.state.meso_bar_open || cctx.meso_ready {
                let has_analysis = grid.is_some();
                let sounding = self.state.meso.sounding_click_mode;
                let action = meso_panel::draw_meso_toolbar(
                    ui,
                    &mut self.state.meso,
                    grid,
                    self.state.active_sounding.is_some(),
                    self.state.barnes_status.as_deref(),
                );
                if sounding != self.state.meso.sounding_click_mode {
                    self.state.set_sounding_mode(!sounding);
                }
                if action.changed && has_analysis {
                    self.state.meso_bar_open = self.state.meso.enabled;
                }
                if action.open_arwen_studio {
                    self.state.arwen_modal_open = true;
                }
                if action.clear_sounding {
                    self.commands.push(UiCommand::ClearSounding);
                }
                if action.refresh_barnes_surface {
                    self.commands.push(UiAction::RefreshBarnesSurface);
                }
            }
            draw_bottom_transport(ui, &mut self.state, &cctx, &mut self.commands);
            let focused = self.engine.focused_frame(&self.state);
            cctx.frame = focused.as_deref();
            if self.state.show_right_drawer {
                ctx.data_mut(|data| {
                    data.insert_temp(
                        egui::Id::new("flash_da_telemetry"),
                        self.engine.arwen_status.da.clone(),
                    );
                });
            }
            draw_right_drawer(ui, &mut self.state, &mut cctx, &mut self.commands);
            self.engine.basemap_style = style;
        }

        let current_frame_arc = self.engine.current_frame(&self.state).cloned();

        // 4. Reserve the RHI dock before sizing map textures.
        let rhi = self.state.rhi_open.then(|| {
            let action = rhi_panel::draw_rhi_dock(
                ui,
                self.state.rhi_line,
                &mut self.state.rhi_params,
                self.engine.rhi_texture_id(),
                self.engine.last_rhi_us,
                self.engine.last_rhi_cuda,
            );
            if action.close_requested {
                self.state.close_rhi();
            } else if action.redraw_line_requested {
                self.state.begin_rhi_line();
            }
            action
        });

        // 5. Lay out the map and volume in independent, clipped viewports.
        let site_lat_lon = current_frame_arc
            .as_deref()
            .map(|f| (f.site_lat, f.site_lon))
            .or_else(|| rs_ingest::find_site(&self.state.current_site_id).map(|s| (s.lat, s.lon)))
            .unwrap_or((35.3331, -97.2778));

        let panel_frame = egui::Frame::NONE.fill(theme::BG_CANVAS);
        egui::CentralPanel::default()
            .frame(panel_frame)
            .show_inside(ui, |ui| {
                let mut draw_map = |ui: &mut egui::Ui, state: &mut UiState| {
                    // Size both sources from this pass, including the first pass after
                    // changing layout or opening the drawer.
                    let sizes = viewport::pane_sizes(ui.available_rect_before_wrap(), state);
                    self.engine.ensure_pane_textures(&ctx, state, &sizes);
                    let show_meso =
                        state.meso.enabled && self.engine.grid_for_frame(state).is_some();
                    if show_meso {
                        let idx = usize::from(state.comparing());
                        self.engine.ensure_meso_layers(&ctx, state, sizes[idx].1);
                    }
                    let panes_data: Vec<_> = (0..state.pane_count())
                        .map(|idx| {
                            let slot = self.engine.pane_slot(idx);
                            PaneViewData {
                                pane_index: idx,
                                product: state.pane_product(idx),
                                radar_texture: slot.map(|s| s.texture.id()),
                                radar_rect_bounds: slot.map(|s| s.bounds),
                                sweep_tilt_deg: slot.and_then(|s| s.sweep_tilt_deg),
                                sweep_nyquist_mps: slot.and_then(|s| s.sweep_nyquist_mps),
                            }
                        })
                        .collect();
                    let (obs, sim, compare_delta_min) = if state.comparing() {
                        self.engine.compare_frame_pair(state)
                    } else {
                        (None, None, None)
                    };
                    let reports = self.engine.mping_manager.reports();
                    let render_input = PaneRenderInput {
                        panes: &panes_data,
                        obs_frame: obs.as_deref(),
                        sim_frame: sim.as_deref(),
                        compare_delta_min,
                        obs_count: self.engine.obs_ring.len(),
                        sim_count: self.engine.sim_ring.len(),
                        meso_fill: if show_meso {
                            self.engine.meso_fill()
                        } else {
                            None
                        },
                        meso_contours: &self.engine.meso_contours,
                        meso_contour_field: if show_meso {
                            state.meso.contour_field
                        } else {
                            None
                        },
                        meso_barbs: if show_meso {
                            &self.engine.meso_barbs
                        } else {
                            &[]
                        },
                        basemap_style: self.engine.basemap_style,
                        tile_manager: &self.engine.tile_manager,
                        vector_tile_manager: &self.engine.vector_tile_manager,
                        alerts: &alerts,
                        detections: &self.engine.detections,
                        rotation_tracks: &self.engine.rotation_tracks,
                        mping_reports: &reports,
                        current_frame: current_frame_arc.as_deref(),
                        site_lat_lon,
                    };
                    draw_multi_pane_viewport(
                        ui,
                        state,
                        &mut self.tile_cache,
                        &render_input,
                        &mut self.commands,
                    );
                };
                let rect = ui.available_rect_before_wrap();
                let mut volume_rect = rect;
                match self.state.view_mode {
                    ViewMode::Map2D => return draw_map(ui, &mut self.state),
                    ViewMode::Volume3D => self.state.hover_lat_lon = None,
                    ViewMode::Split2D3D => {
                        let split = rect.left() + rect.width() * 0.52;
                        let mut left = rect;
                        left.max.x = split;
                        volume_rect.min.x = split;
                        let mut map =
                            ui.new_child(egui::UiBuilder::new().id_salt("map").max_rect(left));
                        map.shrink_clip_rect(left);
                        draw_map(&mut map, &mut self.state);
                    }
                }
                let mut volume = ui.new_child(
                    egui::UiBuilder::new()
                        .id_salt("volume")
                        .max_rect(volume_rect),
                );
                volume.shrink_clip_rect(volume_rect);
                let label = current_frame_arc.as_ref().map_or_else(
                    || "No scan loaded".into(),
                    |f| format!("{} · {}", f.site_id, f.timestamp_utc.format("%H:%M:%S UTC")),
                );
                let texture = self.engine.vol3d_texture_id();
                let out = view3d::draw_volume_3d_panel(
                    &mut volume,
                    &mut self.state.camera_3d,
                    &mut self.state.volume_3d_params,
                    texture,
                    self.engine.last_vol3d_us,
                    self.engine.last_vol3d_cuda,
                    &label,
                );
                self.engine
                    .ensure_volume_3d_texture(&ctx, &self.state, out.desired_size);
                if texture != self.engine.vol3d_texture_id()
                    || out.camera_changed
                    || out.params_changed
                {
                    ctx.request_repaint();
                }
            });

        // The map may have updated the baseline this frame. Update the dock's
        // existing texture before egui submits the paint commands.
        if let Some(action) = rhi
            && self.state.rhi_open
        {
            let texture = self.engine.rhi_texture_id();
            self.engine
                .ensure_rhi_texture(&ctx, &self.state, action.desired_size);
            if texture != self.engine.rhi_texture_id() || action.params_changed {
                ctx.request_repaint();
            }
        }

        // 6. Modals (Ctrl+K Global Site Picker, Historical Archive Bulk Loader, NWS Alert Bulletin).
        draw_site_picker_modal(&ctx, &mut self.state, &mut self.commands);
        draw_archive_modal(&ctx, &mut self.state, &mut self.commands);
        draw_alert_inspector_modal(&ctx, &mut self.state, &alerts);

        if self.state.sounding_open
            && let Some(profile) = &self.state.active_sounding
        {
            meso_overlay::draw_sounding_window(&ctx, &mut self.state.sounding_open, profile);
            if !self.state.sounding_open {
                self.commands.push(UiCommand::ClearSounding);
            }
        }

        if let Some(action) = arwen_modal::draw_arwen_studio_modal_v2(
            &ctx,
            &mut self.state.arwen_modal_open,
            &mut self.state.arwen_config,
            &self.engine.arwen_status,
            telemetry.vram_total_mb as f32 / 1024.0,
        ) {
            self.commands.push(match action {
                ArwenStudioAction::InstallFullStack => UiCommand::InstallArwenFullStack,
                ArwenStudioAction::InstallArwenGpuwm => UiCommand::InstallArwenGpuwm,
                ArwenStudioAction::RunArwenSetup => UiCommand::RunArwenSetup,
                ArwenStudioAction::DownloadWpsGeog => UiCommand::DownloadWpsGeog,
                ArwenStudioAction::CancelBootstrap => UiCommand::CancelArwenBootstrap,
                ArwenStudioAction::StartSim => {
                    self.state.arwen_modal_open = false;
                    if self.state.arwen_config.launch_mode
                        == rs_core::ArwenLaunchMode::FlashDaNowcast
                    {
                        UiAction::LaunchFlashDaNowcast
                    } else {
                        UiCommand::StartArwenSim
                    }
                }
                ArwenStudioAction::StopSim => UiCommand::StopArwenSim,
                ArwenStudioAction::SwitchToLiveRadar => {
                    self.state.arwen_modal_open = false;
                    UiCommand::FetchLiveNow
                }
                ArwenStudioAction::ProbeExternalArwen => UiCommand::ProbeArwenEnv,
                ArwenStudioAction::CopyTilesToml(text) => UiCommand::CopyText(text),
            });
        }

        // 7. Execute any queued commands asynchronously.
        let cmds: Vec<UiCommand> = self.commands.drain(..).collect();
        for cmd in cmds {
            self.engine.execute_command(cmd, &mut self.state, &ctx);
        }

        // Keep UI smooth while tiles or frames are streaming in.
        if self.engine.arwen_status.running {
            ctx.request_repaint_after(Duration::from_secs(1));
        }
        if self.state.loading_progress.is_some()
            || self.engine.tile_manager.pending_count() > 0
            || self.engine.vector_tile_manager.pending_count() > 0
        {
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }
}

fn main() -> eframe::Result<()> {
    // On Windows avoid probing all WGPU adapters before the first paint.
    #[cfg(windows)]
    if std::env::var_os("WGPU_BACKEND").is_none() {
        match launch(eframe::Renderer::Glow) {
            Err(
                eframe::Error::Glutin(_)
                | eframe::Error::NoGlutinConfigs(..)
                | eframe::Error::OpenGL(_),
            ) => {}
            result => return result,
        }
    }
    launch(eframe::Renderer::Wgpu)
}

fn launch(renderer: eframe::Renderer) -> eframe::Result<()> {
    let cache = engine::ShowcaseCache::prefetch();
    let options = eframe::NativeOptions {
        renderer,
        viewport: egui::ViewportBuilder::default()
            .with_title("VibeRadarIO — Real-Time Radar & CUDA PTX Workstation")
            .with_inner_size([1600.0, 960.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "VibeRadarIO",
        options,
        Box::new(move |cc| Ok(Box::new(RecastScopeApp::new(cc, cache)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::App;
    use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};

    fn test_app(ctx: &egui::Context) -> RecastScopeApp {
        theme::apply_radarscope_theme(ctx);
        let mut state = UiState::default();
        let engine = RadarEngine::new(&mut state, ctx.clone());
        state.overlays.show_basemap = false;
        state.show_right_drawer = false;
        RecastScopeApp {
            engine,
            state,
            tile_cache: TileTextureCache::new(),
            last_step_at: Instant::now(),
            sim_log_expanded: false,
            commands: Vec::new(),
        }
    }

    #[test]
    fn barnes_shortcut_requires_unmodified_b_outside_text_input() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let mut press = |modifiers, typing| {
            let input = egui::RawInput {
                events: [true, false]
                    .map(|pressed| Event::Key {
                        key: Key::B,
                        physical_key: None,
                        pressed,
                        repeat: false,
                        modifiers,
                    })
                    .into(),
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |ui| {
                if typing {
                    ui.text_edit_singleline(&mut String::new()).request_focus();
                }
                app.handle_shortcuts(&ctx);
            });
            std::mem::take(&mut app.commands)
        };
        for modifiers in [
            Modifiers::SHIFT,
            Modifiers::ALT,
            Modifiers::CTRL,
            Modifiers::COMMAND,
        ] {
            assert!(press(modifiers, false).is_empty());
        }
        assert_eq!(
            press(Modifiers::NONE, false),
            [UiAction::RefreshBarnesSurface]
        );
        assert!(press(Modifiers::NONE, true).is_empty());
    }

    #[test]
    fn shortcuts_switch_views_and_rhi_drag_uses_the_second_pane() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        engine::seed_test_scan(&mut app.engine);
        app.state.layout = PaneLayout::Dual;
        let mut frame = eframe::Frame::_new_kittest();
        let mut tick = |app: &mut RecastScopeApp, events| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960.0, 700.0))),
                events,
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |ui| app.ui(ui, &mut frame));
        };
        let key = |key, pressed| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        tick(&mut app, vec![]);
        let products = app.state.pane_products;
        tick(&mut app, vec![key(Key::C, true), key(Key::C, false)]);
        assert_eq!(app.state.compare_mode, state::CompareMode::SideBySide);
        app.state.compare_mode = state::CompareMode::Swipe;
        tick(&mut app, vec![key(Key::C, true), key(Key::C, false)]);
        assert_eq!(app.state.compare_mode, state::CompareMode::Off);
        assert_eq!(app.state.layout, PaneLayout::Dual);
        assert_eq!(app.state.pane_products, products);
        for key_name in [Key::M, Key::S, Key::Tab, Key::A] {
            tick(&mut app, vec![key(key_name, true), key(key_name, false)]);
        }
        assert!(app.state.meso_bar_open && app.state.meso.sounding_click_mode);
        assert!(app.state.show_right_drawer);
        assert!(app.state.arwen_modal_open);
        for key_name in [Key::A, Key::Tab, Key::S, Key::M] {
            tick(&mut app, vec![key(key_name, true), key(key_name, false)]);
        }
        assert!(!app.state.show_right_drawer && !app.state.arwen_modal_open);
        assert!(!app.state.meso_bar_open && !app.state.meso.sounding_click_mode);
        for expected in [ViewMode::Split2D3D, ViewMode::Volume3D, ViewMode::Map2D] {
            tick(&mut app, vec![key(Key::Num3, true), key(Key::Num3, false)]);
            assert_eq!(app.state.view_mode, expected);
            assert!(app.engine.vol3d_texture_id().is_some());
        }
        tick(&mut app, vec![key(Key::X, true), key(Key::X, false)]);
        assert!(app.state.rhi_open && app.state.rhi_drawing);
        let camera = app.state.camera;
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let (a, b) = (pos2(600.0, 160.0), pos2(810.0, 250.0));
        tick(&mut app, vec![Event::PointerMoved(a), button(a, true)]);
        tick(&mut app, vec![Event::PointerMoved(b)]);
        tick(&mut app, vec![button(b, false)]);
        assert_eq!(app.state.active_pane, 1);
        assert_eq!(app.state.camera, camera);
        assert!(app.state.rhi_open && !app.state.rhi_drawing);
        let line = app.state.rhi_line.unwrap();
        assert!(line.start_lon < line.end_lon && line.start_lat > line.end_lat);
        assert!(app.engine.rhi_texture_id().is_some());

        // Map clicks in sounding mode take precedence over site pins and alerts.
        app.state.close_rhi();
        tick(&mut app, vec![key(Key::S, true), key(Key::S, false)]);
        tick(&mut app, vec![]);
        for (pane, pos) in [pos2(230.0, 310.0), pos2(710.0, 310.0)]
            .into_iter()
            .enumerate()
        {
            app.state.status_banner.clear();
            tick(&mut app, vec![Event::PointerMoved(pos), button(pos, true)]);
            tick(&mut app, vec![button(pos, false)]);
            assert_eq!(app.state.active_pane, pane);
            assert_eq!(app.state.status_banner, "No WRF sounding for this scan");
        }
        app.state.arwen_config.launch_mode = rs_core::ArwenLaunchMode::WatchWrfoutDir;
        app.state.arwen_config.arwen_python_or_dir = "watched directory".into();
        app.state.archive_modal.open = true;
        tick(&mut app, vec![key(Key::F, true), key(Key::F, false)]);
        assert!(!app.state.arwen_modal_open);
        app.state.archive_modal.open = false;
        tick(&mut app, vec![]);
        tick(&mut app, vec![key(Key::F, true), key(Key::F, false)]);
        assert!(app.state.arwen_modal_open);
        assert!(app.state.arwen_config.arwen_python_or_dir.is_empty());
        assert_eq!(
            app.state.arwen_config.launch_mode,
            rs_core::ArwenLaunchMode::FlashDaNowcast
        );
    }
}
