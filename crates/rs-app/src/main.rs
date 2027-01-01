#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod arwen_modal;
mod chrome;
mod colorbar;
mod command_palette;
mod crash_guard;
mod cursor_probe;
mod da_hud;
mod dualpol_hud;
mod engine;
mod layout_engine;
mod loop_export;
mod meso_overlay;
mod meso_panel;
mod meteogram;
mod modals;
mod onboarding;
mod overlays;
mod prefs;
mod rhi_panel;
mod sharppyrs_ui;
mod sim_progress;
mod state;
mod tactical_overlays;
mod theme;
mod threats_banner;
mod toasts;
mod ui_kit;
mod view3d;
mod viewport;
#[cfg(test)]
mod visual_qa;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use rs_arwen::{RapidCycleConfig, TacticalRasterLayer};
use rs_core::RenderMode;

use crate::arwen_modal::ArwenStudioAction;
use crate::chrome::ChromeContext;
use crate::command_palette::{CommandPaletteState, PaletteAction, PaletteSelection};
use crate::engine::RadarEngine;
use crate::onboarding::HintShortcutAction;
use crate::prefs::UserPrefs;
use crate::sharppyrs_ui::SharpUiAction;
use crate::state::{PaneLayout, UiAction, UiCommand, UiState, ViewMode};
use crate::threats_banner::ThreatBannerAction;
use crate::viewport::{PaneRenderInput, PaneViewData, TileTextureCache, draw_multi_pane_viewport};

const RENDER_HISTORY_LEN: usize = 60;
// The session key used by arwen_modal::rapid_cycle_config.
const RAPID_SETTINGS: &str = "arwen_rapid_cycle";

fn visible_area(memory: &egui::Memory, layer: egui::LayerId) -> Option<egui::Rect> {
    let rect = memory
        .area_rect(layer.id)
        .filter(|_| memory.areas().is_visible(&layer))?;
    Some(memory.to_global.get(&layer).map_or(rect, |t| *t * rect))
}

// The inspector measures its own scroll area against the whole window. Fit
// both its paint and its hit targets above the stack, keeping the top right
// fixed through the drawer's entrance. Layer transforms persist across frames.
fn fit_inspector_above_toasts(ctx: &egui::Context, slot: egui::Rect, has_toasts: bool) {
    let layer = egui::LayerId::new(egui::Order::Middle, egui::Id::new("hud_inspector"));
    let mut transform = egui::emath::TSTransform::IDENTITY;
    if has_toasts
        && let Some(rect) = ctx.memory(|m| m.area_rect(layer.id))
        && rect.height() > slot.height()
    {
        transform.scaling = slot.height() / rect.height();
        transform.translation = rect.right_top().to_vec2() * (1.0 - transform.scaling);
    }
    ctx.set_transform_layer(layer, transform);
}

// Compact labels clip to the typeset advance, but a glyph's side bearing
// can extend beyond it. Allow the ink inside the panel without exposing
// truncated labels or rows that have scrolled out of view.
fn allow_hud_glyph_bearings(ctx: &egui::Context) {
    use egui::Order::{Foreground, Middle};
    let layers = [
        (Middle, "hud_top_left"),
        (Middle, "hud_top_right"),
        (Middle, "hud_transport"),
        (Middle, "hud_inspector"),
        (Foreground, "flash_da_telemetry_card"),
        (Foreground, "sim_progress_island"),
    ];
    let half_pixel = 0.5 / ctx.pixels_per_point();
    let panels = ctx.memory(|m| {
        layers.map(|(order, name)| {
            let layer = egui::LayerId::new(order, egui::Id::new(name));
            let scaled = m.to_global.get(&layer).is_some_and(|t| t.scaling != 1.0);
            m.area_rect(layer.id).map(|rect| (layer, rect, scaled))
        })
    });
    ctx.graphics_mut(|graphics| {
        for (layer, panel, scaled) in panels.into_iter().flatten() {
            let Some(list) = graphics.get_mut(layer) else {
                continue;
            };
            for index in 0..list.next_idx().0 {
                list.mutate_shape(egui::layers::ShapeIdx(index), |entry| {
                    if let egui::Shape::Text(text) = &entry.shape
                        && !text.galley.elided
                    {
                        let ink = text.visual_bounding_rect();
                        if panel.contains_rect(ink)
                            && entry
                                .clip_rect
                                .expand2(egui::vec2(2.0, 0.0))
                                .contains_rect(ink)
                        {
                            // egui scales clip edges and glyph vertices separately.
                            // Allow for rounding without opening the vertical scroll clip.
                            let ink = if scaled {
                                ink.expand2(egui::vec2(half_pixel, 0.0)).intersect(panel)
                            } else {
                                ink
                            };
                            entry.clip_rect = entry.clip_rect.union(ink);
                        }
                    }
                });
            }
        }
    });
}

fn threat_banner_slot(
    ctx: &egui::Context,
    slots: &layout_engine::HudSlotRects,
) -> Option<egui::Rect> {
    // Match the banner's single row and minimum interactive width.
    const HEIGHT: f32 = 32.0;
    const MIN_WIDTH: f32 = 180.0;
    const GAP: f32 = 10.0;

    // Chrome can translate the simulation island after layout. Reserve the
    // actual screen-space bounds of floating panels as well as their slots.
    let (meso, sim, da, inspector, ribbon) = ctx.memory(|m| {
        let area = |order, name| visible_area(m, egui::LayerId::new(order, egui::Id::new(name)));
        use egui::Order::{Foreground, Middle};
        (
            area(Foreground, "meso_analysis_dock"),
            area(Foreground, "sim_progress_island"),
            area(Foreground, "flash_da_telemetry_card"),
            area(Middle, "hud_inspector"),
            area(Middle, "onboarding_hint_ribbon"),
        )
    });
    let left = [Some(slots.product_rail), slots.meso_dock, meso]
        .into_iter()
        .flatten()
        .map(|r| r.right())
        .fold(slots.top_left_command.left(), f32::max)
        + GAP;
    let mut top = slots
        .top_left_command
        .bottom()
        .max(slots.top_right_dock.bottom())
        + GAP;
    let bottom = slots
        .bottom_timeline
        .top()
        .min(slots.scale_bar_rect().top())
        - GAP;
    let obstacles = [
        slots.top_center_sim,
        sim,
        slots.verify_strip,
        slots.right_inspector,
        inspector,
        ribbon,
        da,
        Some(slots.toast_region()),
    ];
    // Prefer a shorter row beside the center stack, then try below it.
    while top + HEIGHT <= bottom {
        let mut right = slots.top_right_dock.right();
        let mut next = bottom;
        for rect in obstacles.into_iter().flatten() {
            let rect = rect.expand(GAP);
            if rect.right() > left && rect.bottom() > top && rect.top() < top + HEIGHT {
                right = right.min(rect.left());
                next = next.min(rect.bottom());
            }
        }
        if right - left >= MIN_WIDTH {
            return Some(egui::Rect::from_min_max(
                egui::pos2(left, top),
                egui::pos2(right, top + HEIGHT),
            ));
        }
        top = next;
    }
    None
}

fn publish_overlay<T: Clone + Send + Sync + 'static>(
    ctx: &egui::Context,
    id: egui::Id,
    overlay: Option<T>,
) {
    ctx.data_mut(|data| {
        // egui keys by both ID and type. Keep the optional snapshot and the
        // viewport's direct get_temp::<T> lookup in sync when a layer disappears.
        if let Some(value) = &overlay {
            data.insert_temp(id, value.clone());
        } else {
            data.remove::<T>(id);
        }
        data.insert_temp(id, overlay);
    });
}

struct RecastScopeApp {
    state: UiState,
    last_saved_prefs: UserPrefs,
    engine: RadarEngine,
    tile_cache: TileTextureCache,
    render_latency_ms: VecDeque<f32>,
    last_step_at: Instant,
    sim_log_expanded: bool,
    startup_cleanup_pending: bool,
    toasts: toasts::ToastManager,
    commands: Vec<UiCommand>,
}

// egui's consume_key accepts extra Shift/Alt and repeated key-down events.
fn consume_press(
    ctx: &egui::Context,
    key: egui::Key,
    matches: impl Fn(egui::Modifiers) -> bool,
) -> bool {
    ctx.input_mut(|input| {
        let mut pressed = false;
        input.events.retain(|event| {
            if let egui::Event::Key {
                key: event_key,
                pressed: true,
                modifiers,
                repeat,
                ..
            } = event
                && *event_key == key
                && matches(*modifiers)
            {
                pressed |= !repeat;
                return false;
            }
            true
        });
        pressed
    })
}

impl RecastScopeApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        cache: std::thread::JoinHandle<engine::ShowcaseCache>,
    ) -> Self {
        theme::apply_radarscope_theme(&cc.egui_ctx);
        let mut state = UiState::default();
        let mut engine = RadarEngine::new(&mut state, cc.egui_ctx.clone());
        let last_saved_prefs = if cfg!(test) {
            UserPrefs::default()
        } else {
            prefs::load_prefs()
        };
        Self::apply_prefs(&mut state, &last_saved_prefs);
        engine.start_startup_showcase(&mut state, &cc.egui_ctx, cache);
        Self {
            state,
            last_saved_prefs,
            engine,
            tile_cache: TileTextureCache::new(),
            render_latency_ms: VecDeque::with_capacity(RENDER_HISTORY_LEN),
            last_step_at: Instant::now(),
            sim_log_expanded: false,
            startup_cleanup_pending: true,
            toasts: toasts::ToastManager::default(),
            commands: Vec::with_capacity(16),
        }
    }

    fn apply_prefs(state: &mut UiState, prefs: &UserPrefs) {
        state.onboarding.hint_dismissed = prefs.onboarding_dismissed;
        state.cursor_probe_enabled = prefs.show_cursor_probe;
        state.show_storm_cones = prefs.show_storm_cones;
        state.show_boundaries = prefs.show_boundaries;
        state.show_dualpol_badges = prefs.show_dualpol_badges;
        // The engine starts on CPU and otherwise switches when CUDA finishes initializing.
        state.renderer_user_selected = !prefs.use_cuda;
        state.render_mode = if prefs.use_cuda {
            RenderMode::CudaPtx
        } else {
            RenderMode::CpuRayon
        };
    }

    fn save_changed_prefs(&mut self) {
        let current = UserPrefs {
            // The startup showcase selects its own radar independently of the user.
            last_site_id: self.last_saved_prefs.last_site_id.clone(),
            onboarding_dismissed: self.state.onboarding.hint_dismissed,
            show_cursor_probe: self.state.cursor_probe_enabled,
            show_storm_cones: self.state.show_storm_cones,
            show_boundaries: self.state.show_boundaries,
            show_dualpol_badges: self.state.show_dualpol_badges,
            use_cuda: self.state.render_mode == RenderMode::CudaPtx,
        };
        if current != self.last_saved_prefs {
            if !cfg!(test) {
                let _ = prefs::save_prefs(&current);
            }
            self.last_saved_prefs = current;
        }
    }

    fn publish_render_latency(&mut self, ctx: &egui::Context, render_us: f64) {
        // A discarded layout pass can run the UI again within the same frame.
        if ctx.current_pass_index() != 0 {
            return;
        }
        let ms = (render_us / 1000.0) as f32;
        if ms.is_finite() && ms > 0.0 {
            if self.render_latency_ms.len() == RENDER_HISTORY_LEN {
                self.render_latency_ms.pop_front();
            }
            self.render_latency_ms.push_back(ms);
        }
        let history = Arc::new(self.render_latency_ms.iter().copied().collect::<Vec<f32>>());
        ctx.data_mut(|data| data.insert_temp(egui::Id::new("render_latency_history_ms"), history));
    }

    fn da_snapshot(&self, rapid_cfg: RapidCycleConfig) -> da_hud::DaHudSnapshot {
        let metrics = &self.state.rapid_cycle_metrics;
        da_hud::DaHudSnapshot {
            telemetry: self.engine.arwen_status.da.clone(),
            bg_dbz_history: metrics.bg_dbz_rms_history.clone(),
            an_dbz_history: metrics.an_dbz_rms_history.clone(),
            surface_stations_blended: metrics.surface_stations_blended,
            effective_loc_km: metrics.effective_loc_km,
            next_cycle_secs: self.engine.rapid_cycle_next_secs(),
            auto_cycle_enabled: rapid_cfg.enabled,
            adaptive_loc_enabled: rapid_cfg.adaptive_core_localization,
            barnes_blend_enabled: rapid_cfg.blend_surface_barnes,
            // The card uses display labels for these two layer buttons.
            active_layer_code: self.state.active_tactical_layer.map(|layer| match layer {
                TacticalRasterLayer::FlashDaDeltaDbz => "dBZ INC".into(),
                TacticalRasterLayer::ProbRefl45 => "P(45)".into(),
                other => other.code().into(),
            }),
        }
    }

    fn dispatch_da_action(&mut self, ctx: &egui::Context, action: da_hud::DaHudAction) {
        if action.toggle_auto_cycle {
            let da = &mut self.state.arwen_config.flash_da;
            let mut rapid_cfg = arwen_modal::rapid_cycle_config(ctx, da);
            // The studio gates its session setting on FlashDA. Update both so
            // the next frame keeps the mode requested on the card.
            rapid_cfg.enabled = !rapid_cfg.enabled;
            da.enabled = rapid_cfg.enabled;
            ctx.data_mut(|data| data.insert_temp(egui::Id::new(RAPID_SETTINGS), rapid_cfg));
            self.engine.set_rapid_cycle_config(rapid_cfg);
        }
        let layer = if action.toggle_delta_dbz_overlay {
            Some(TacticalRasterLayer::FlashDaDeltaDbz)
        } else if action.toggle_prob_overlay {
            Some(TacticalRasterLayer::ProbRefl45)
        } else {
            None
        };
        if let Some(layer) = layer {
            let active = &mut self.state.active_tactical_layer;
            *active = (*active != Some(layer)).then_some(layer);
        }
        if action.trigger_cycle_now {
            self.commands.push(UiCommand::TriggerRapidDaCycle);
        }
        if action.close {
            self.state.da_hud_open = false;
        }
    }

    fn dispatch_hint(&mut self, action: HintShortcutAction) {
        self.state.onboarding.hint_dismissed = true;
        match action {
            HintShortcutAction::OpenPalette => {
                self.state.command_palette = CommandPaletteState {
                    open: true,
                    focus_requested: true,
                    ..Default::default()
                };
            }
            HintShortcutAction::OpenSharpPyRs => self.commands.push(UiCommand::OpenSharpPyRs),
            HintShortcutAction::RefreshBarnes => {
                self.commands.push(UiCommand::RefreshBarnesSurface)
            }
            HintShortcutAction::LaunchFlashDa => {
                self.commands.push(UiCommand::LaunchFlashDaNowcast)
            }
            HintShortcutAction::ToggleCompare => self.state.toggle_compare_mode(),
            HintShortcutAction::Dismiss => {}
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Consume here so the palette won't toggle twice or leak keys to the map.
        if consume_press(ctx, egui::Key::K, |m| {
            (m.command || m.ctrl) && !m.shift && !m.alt
        }) {
            if self.state.command_palette.open {
                self.state.command_palette = CommandPaletteState::default();
                self.state.onboarding.hint_dismissed = true;
            } else {
                self.dispatch_hint(HintShortcutAction::OpenPalette);
            }
            return;
        }

        let pressed = |key| consume_press(ctx, key, |m| m.is_none());
        if self.state.command_palette.open {
            if pressed(egui::Key::Escape) {
                self.state.command_palette.open = false;
            }
            return;
        }
        // The help modal handles F1 and Escape itself.
        if ctx.memory(|m| {
            m.top_modal_layer()
                .is_some_and(|layer| layer.id == egui::Id::new("viberadario_about"))
        }) {
            return;
        }
        if pressed(egui::Key::Escape) {
            if self.state.arwen_modal_open {
                self.state.arwen_modal_open = false;
            } else if self.state.site_picker.open {
                self.state.site_picker.open = false;
            } else if self.state.archive_modal.open {
                self.state.archive_modal.open = false;
            } else if self.state.selected_alert_id.is_some() {
                self.state.selected_alert_id = None;
            } else if self.state.sharppyrs_open
                && (!self.state.meteogram_open
                    || ctx
                        .top_layer_id()
                        .is_some_and(|layer| layer.id == egui::Id::new("sharppyrs_workstation")))
            {
                self.state.sharppyrs_open = false;
            } else if self.state.meteogram_open {
                self.state.meteogram_open = false;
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

        if ctx.egui_wants_keyboard_input()
            || self.state.site_picker.open
            || self.state.archive_modal.open
        {
            return;
        }
        if self.state.arwen_modal_open {
            if pressed(egui::Key::A) {
                self.state.arwen_modal_open = false;
            }
            return;
        }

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
        if pressed(egui::Key::D) {
            self.state.da_hud_open = !self.state.da_hud_open;
        }
        if consume_press(ctx, egui::Key::P, |m| m.ctrl && !m.shift && !m.alt) {
            self.commands.push(UiCommand::ExportSnapshotPng);
        }
        if pressed(egui::Key::A) {
            self.state.arwen_modal_open = true;
            return;
        }
        if self.state.selected_alert_id.is_none()
            && !self.state.sounding_open
            && pressed(egui::Key::F)
        {
            self.state.onboarding.hint_dismissed = true;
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
        if pressed(egui::Key::B) {
            self.dispatch_hint(HintShortcutAction::RefreshBarnes);
        }
        if pressed(egui::Key::S) {
            self.dispatch_hint(HintShortcutAction::OpenSharpPyRs);
        }
        if pressed(egui::Key::I) {
            self.state.cursor_probe_enabled = !self.state.cursor_probe_enabled;
        }
        if pressed(egui::Key::T) {
            self.state.show_storm_cones = !self.state.show_storm_cones;
            self.state.show_boundaries = !self.state.show_boundaries;
        }
        if pressed(egui::Key::X) {
            self.state.begin_rhi_line();
        }
        if consume_press(ctx, egui::Key::C, |m| m.shift_only()) {
            self.commands.push(UiCommand::RecenterOnSite);
        } else if pressed(egui::Key::C) {
            self.dispatch_hint(HintShortcutAction::ToggleCompare);
        }
        if pressed(egui::Key::Num3) {
            self.cycle_view();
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

    fn cycle_view(&mut self) {
        self.state.set_layout(self.state.layout);
        self.state.view_mode = match self.state.view_mode {
            ViewMode::Map2D => ViewMode::Split2D3D,
            ViewMode::Split2D3D => ViewMode::Volume3D,
            ViewMode::Volume3D => ViewMode::Map2D,
        };
    }

    fn dispatch_palette(&mut self, selection: PaletteSelection) {
        use PaletteAction::*;
        match selection {
            PaletteSelection::SelectSite(site) => self.commands.push(UiCommand::SelectSite(site)),
            PaletteSelection::SelectMesoField(field) => {
                self.state.meso.fill_field = Some(field);
                self.state.meso.enabled = true;
                self.state.meso_bar_open = true;
            }
            PaletteSelection::ApplyMesoPreset(preset) => {
                preset.apply(&mut self.state.meso);
                self.state.meso_bar_open = self.state.meso.enabled;
            }
            PaletteSelection::FetchRaobStation(id) => {
                self.commands.push(UiCommand::FetchRaobStation(id))
            }
            PaletteSelection::Action(action) => match action {
                LaunchFlashDa => self.commands.push(UiCommand::LaunchFlashDaNowcast),
                OpenArwenStudio => self.state.arwen_modal_open = true,
                RefreshBarnesSurface => self.commands.push(UiCommand::RefreshBarnesSurface),
                ToggleCompare => self.state.toggle_compare_mode(),
                OpenSharpPyRs => self.commands.push(UiCommand::OpenSharpPyRs),
                Toggle3D => self.cycle_view(),
                StartRhi => self.state.begin_rhi_line(),
                SwitchLive => self.commands.push(UiCommand::FetchLiveNow),
                LoadMooreOutbreak => {
                    let Some(preset) = rs_ingest::HISTORIC_STORM_PRESETS
                        .iter()
                        .find(|p| p.site_id == "KTLX" && p.date_ymd == "2013-05-20")
                    else {
                        self.toasts.push_warn("Moore archive preset unavailable");
                        return;
                    };
                    self.commands.push(UiCommand::FetchArchiveWindow {
                        site_id: preset.site_id.to_owned(),
                        date_ymd: preset.date_ymd.to_owned(),
                        start_hhmm: preset.start_utc.to_owned(),
                        end_hhmm: preset.end_utc.to_owned(),
                        max_frames: self.state.archive_modal.max_frames,
                    });
                }
                PurgeDiskCache => self.commands.push(UiCommand::PurgeArwenDiskCache),
                ToggleCursorProbe => {
                    self.state.cursor_probe_enabled = !self.state.cursor_probe_enabled
                }
                ExportSnapshotPng => self.commands.push(UiCommand::ExportSnapshotPng),
                ExportNowcastLoopApng => self.commands.push(UiCommand::ExportNowcastLoopApng),
                ToggleDaHud => self.state.da_hud_open = !self.state.da_hud_open,
                TriggerRapidDaCycle => self.commands.push(UiCommand::TriggerRapidDaCycle),
                ToggleDualPolBadges => {
                    self.state.show_dualpol_badges = !self.state.show_dualpol_badges
                }
                SelectTacticalLayer(layer) => self.state.active_tactical_layer = layer,
            },
        }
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

        crash_guard::set_ui_breadcrumb("poll_events");
        // Incoming scans can trigger a cycle even when the card is closed.
        let rapid_cfg = arwen_modal::rapid_cycle_config(&ctx, &self.state.arwen_config.flash_da);
        self.engine.set_rapid_cycle_config(rapid_cfg);
        self.engine.poll_events(&mut self.state);
        for notice in crash_guard::drain_runtime_notices() {
            self.toasts.push_warn(notice);
        }
        // The startup sweep reports asynchronously, sometimes after the first paint.
        let reclaimed = self.state.disk_reclaimed_mb;
        let startup_cleanup = self.startup_cleanup_pending && reclaimed > 0.0;
        if startup_cleanup {
            self.startup_cleanup_pending = false;
            let amount = if reclaimed < 0.1 {
                "<0.1 MB".to_owned()
            } else {
                format!("{reclaimed:.1} MB")
            };
            self.toasts.push(
                toasts::ToastKind::Success,
                "Crash protection active",
                Some(format!("Auto-cleanup reclaimed {amount}")),
            );
        }
        for (kind, title, detail) in self.engine.take_toast_events() {
            if startup_cleanup && title == "C: Cache Auto-Pruned" {
                continue;
            }
            self.toasts.push(kind, title, detail);
        }
        self.handle_shortcuts(&ctx);
        self.tick_playback(&ctx);
        self.state.current_frame_idx = self
            .state
            .current_frame_idx
            .min(self.engine.timeline(&self.state).len().saturating_sub(1));

        crash_guard::set_ui_breadcrumb("viewport");
        let alerts = self.engine.alert_manager.alerts();
        let current_frame_arc = self.engine.current_frame(&self.state).cloned();
        let probe_grid = self.engine.grid_for_frame(&self.state).cloned();
        let meso_ready = probe_grid.is_some();
        publish_overlay(&ctx, egui::Id::new("active_meso_grid_probe"), probe_grid);
        self.engine.ensure_tactical_raster(&ctx, &self.state);
        publish_overlay(
            &ctx,
            egui::Id::new("active_tactical_raster"),
            self.engine.tactical_raster_overlay(),
        );

        // Keep the workspace fixed while the RHI dock reserves part of it.
        let screen = ctx.content_rect();
        let workspace = ui.available_rect_before_wrap();
        ui.expand_to_include_rect(workspace);
        let mut canvas_rect = workspace;
        let rhi = self.state.rhi_open.then(|| {
            // Adding the baseline readout changes the toolbar's widget order.
            // Scope each layout separately so buttons cannot inherit stale IDs.
            let mut dock = ui.new_child(
                egui::UiBuilder::new().id_salt(("rhi_dock", self.state.rhi_line.is_some())),
            );
            let action = rhi_panel::draw_rhi_dock_with_context(
                &mut dock,
                self.state.rhi_line,
                &mut self.state.rhi_params,
                self.engine.rhi_texture_id(),
                self.engine.last_rhi_us,
                self.engine.last_rhi_cuda,
                rhi_panel::RhiLiveContext {
                    freezing_level_km: self
                        .state
                        .active_sharp_analysis
                        .as_ref()
                        .map(|a| a.freezing_level_m / 1000.0)
                        .filter(|h| h.is_finite() && *h > 0.2),
                    rgba_pixels: self.engine.rhi_pixel_buffer(),
                },
            );
            canvas_rect = dock.available_rect_before_wrap();
            if action.close_requested {
                self.state.close_rhi();
            } else if action.redraw_line_requested {
                self.state.begin_rhi_line();
            }
            action
        });
        let rhi_dock_height = workspace.height() - canvas_rect.height();
        if !screen.is_finite() || !screen.is_positive() || rhi_dock_height >= screen.height() {
            return;
        }
        let status = &self.engine.arwen_status;
        let slots = layout_engine::solve_hud_layout(layout_engine::HudLayoutInput {
            screen,
            sim_island_active: status.running || status.da.active || status.stage == "error",
            meso_dock_open: self.state.meso_bar_open || meso_ready,
            right_inspector_open: self.state.show_right_drawer,
            compare_verify_active: self.state.comparing() && self.state.verify_report.is_some(),
            rhi_dock_height,
            toasts_count: self.toasts.len(),
        });
        ctx.data_mut(|data| data.insert_temp(egui::Id::new("hud_slot_rects"), slots));

        // Keep canvas widget IDs independent of the optional dock and leave
        // the parent's cursor in place for floating controls.
        let mut canvas = ui.new_child(
            egui::UiBuilder::new()
                .id(egui::Id::new("radar_canvas"))
                .max_rect(canvas_rect),
        );
        let site_lat_lon = current_frame_arc
            .as_deref()
            .map(|f| (f.site_lat, f.site_lon))
            .or_else(|| rs_ingest::find_site(&self.state.current_site_id).map(|s| (s.lat, s.lon)))
            .unwrap_or((35.3331, -97.2778));

        let panel_frame = egui::Frame::NONE.fill(theme::BG_CANVAS);
        egui::CentralPanel::default()
            .frame(panel_frame)
            .show_inside(&mut canvas, |ui| {
                let mut draw_map = |ui: &mut egui::Ui, state: &mut UiState| {
                    let sizes = viewport::pane_sizes(ui.available_rect_before_wrap(), state);
                    self.engine.ensure_pane_textures(&ctx, state, &sizes);
                    let show_meso = state.meso.enabled && meso_ready;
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
                    // Use the pane's own unprojection, including split and swipe layouts.
                    // Secondary clicks still clear the ruler while it is active.
                    if meso_ready
                        && !state.ruler.active
                        && !state.rhi_drawing
                        && let Some((lat, lon)) = state.hover_lat_lon
                        && ui.input(|i| i.pointer.secondary_clicked())
                    {
                        self.commands.push(UiCommand::ComputeMeteogramAt(lat, lon));
                    }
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
                        // Split and full-width volumes arrange their controls differently.
                        .id_salt(("volume", self.state.view_mode == ViewMode::Split2D3D))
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

        crash_guard::set_ui_breadcrumb("chrome");
        let telemetry = self.engine.telemetry(&self.state);
        let render_us = match self.state.view_mode {
            ViewMode::Volume3D => self.engine.last_vol3d_us,
            ViewMode::Map2D | ViewMode::Split2D3D => telemetry.last_render_us,
        };
        self.publish_render_latency(&ctx, render_us);
        let alerts_updating = self.engine.alert_manager.is_refreshing();
        // HUD panels share the parent layout, independent of the canvas below.
        crash_guard::guard_ui_pass("chrome", || {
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
                meso_ready,
                mping: &self.engine.mping_manager,
            };
            chrome::draw_top_bar(ui, &mut self.state, &cctx, &mut self.commands);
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
                let action = meso_panel::draw_meso_toolbar_with_tracking(
                    ui,
                    &mut self.state.meso,
                    grid,
                    self.state.active_sounding.is_some(),
                    self.state.barnes_status.as_deref(),
                    &mut self.state.show_storm_cones,
                );
                if action.show_storm_cones.is_some() {
                    ctx.request_repaint();
                }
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
            // Use actual scan times for the filmstrip, reusing the same snapshot
            // while playback advances through an unchanged timeline.
            ctx.data_mut(|data| {
                let times: &mut Arc<Vec<chrono::DateTime<chrono::Utc>>> =
                    data.get_temp_mut_or_default(egui::Id::new("hud_frame_times"));
                let scans = timeline.frames().iter().map(|frame| frame.timestamp_utc);
                if times.len() != timeline.len() || times.iter().copied().ne(scans.clone()) {
                    let times = Arc::make_mut(times);
                    times.clear();
                    times.extend(scans);
                }
            });
            chrome::draw_bottom_transport(ui, &mut self.state, &cctx, &mut self.commands);
            if self.state.show_right_drawer {
                let focused = self.engine.focused_frame(&self.state);
                cctx.frame = focused.as_deref();
                ctx.data_mut(|data| {
                    data.insert_temp(egui::Id::new("hud_alerts"), Arc::clone(&alerts));
                    data.insert_temp(
                        egui::Id::new("flash_da_telemetry"),
                        self.engine.arwen_status.da.clone(),
                    );
                });
                chrome::draw_right_drawer(ui, &mut self.state, &mut cctx, &mut self.commands);
                if let Some(slot) = slots.right_inspector {
                    fit_inspector_above_toasts(&ctx, slot, !self.toasts.is_empty());
                }
            }
            self.engine.basemap_style = style;
        });

        if self.state.da_hud_open {
            let action = crash_guard::guard_ui_pass("da_hud", || {
                let snapshot = self.da_snapshot(rapid_cfg);
                let anchor = slots.right_inspector.map_or_else(
                    || slots.top_right_dock.right_bottom() + egui::vec2(0.0, 10.0),
                    |inspector| inspector.left_top() - egui::vec2(10.0, 0.0),
                );
                da_hud::draw_da_telemetry_card(&ctx, &mut self.state.da_hud_open, &snapshot, anchor)
            });
            if let Some(action) = action {
                if action != da_hud::DaHudAction::default() {
                    self.dispatch_da_action(&ctx, action);
                    ctx.request_repaint();
                }
            } else {
                self.state.da_hud_open = false;
            }
        }
        match crash_guard::guard_ui_pass("onboarding", || {
            onboarding::draw_hint_ribbon(&ctx, &mut self.state.onboarding)
        }) {
            Some(Some(action)) => {
                self.dispatch_hint(action);
                ctx.request_repaint();
            }
            Some(None) => {}
            None => self.state.onboarding.hint_dismissed = true,
        }

        crash_guard::guard_ui_pass("threats_banner", || {
            let threats = threats_banner::collect_active_threats(
                &self.state.dualpol_report,
                &self.state.tracked_cells,
                self.state.active_sharp_analysis.as_ref(),
            );
            if threats.is_empty() {
                return;
            }
            let Some(slot) = threat_banner_slot(&ctx, &slots) else {
                return;
            };
            match threats_banner::draw_active_threats_banner(&ctx, &threats, slot.min, slot.width())
            {
                Some(ThreatBannerAction::FocusLatLon { lat, lon, label }) => {
                    viewport::request_camera_fly_to(
                        &ctx,
                        lat,
                        lon,
                        self.state.camera.zoom.max(9.2),
                    );
                    self.toasts
                        .push(toasts::ToastKind::Info, "Focused Threat", Some(label));
                }
                Some(ThreatBannerAction::OpenSharpPyRs) => self.state.sharppyrs_open = true,
                None => {}
            }
        });

        crash_guard::set_ui_breadcrumb("modals");
        if crash_guard::guard_ui_pass("site_picker", || {
            modals::draw_site_picker_modal(&ctx, &mut self.state, &mut self.commands);
        })
        .is_none()
        {
            self.state.site_picker.open = false;
        }
        if crash_guard::guard_ui_pass("archive", || {
            modals::draw_archive_modal(&ctx, &mut self.state, &mut self.commands);
        })
        .is_none()
        {
            self.state.archive_modal.open = false;
        }
        if crash_guard::guard_ui_pass("alert_inspector", || {
            modals::draw_alert_inspector_modal(&ctx, &mut self.state, &alerts);
        })
        .is_none()
        {
            self.state.selected_alert_id = None;
        }

        if self.state.sounding_open
            && let Some(profile) = &self.state.active_sounding
        {
            let drawn = crash_guard::guard_ui_pass("sounding", || {
                meso_overlay::draw_sounding_window(&ctx, &mut self.state.sounding_open, profile);
            });
            if drawn.is_none() || !self.state.sounding_open {
                self.commands.push(UiCommand::ClearSounding);
            }
        }

        let studio = crash_guard::guard_ui_pass("arwen_modal", || {
            arwen_modal::draw_arwen_studio_modal_v2(
                &ctx,
                &mut self.state.arwen_modal_open,
                &mut self.state.arwen_config,
                &self.engine.arwen_status,
                telemetry.vram_total_mb as f32 / 1024.0,
            )
        });
        if studio.is_none() {
            self.state.arwen_modal_open = false;
        }
        if let Some(action) = studio.flatten() {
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

        crash_guard::set_ui_breadcrumb("sharppyrs");
        if self.state.sharppyrs_open
            && let Some(analysis) = &self.state.active_sharp_analysis
        {
            match crash_guard::guard_ui_pass("sharppyrs", || {
                sharppyrs_ui::draw_sharppyrs_window(
                    &ctx,
                    &mut self.state.sharppyrs_open,
                    analysis,
                    &mut self.state.sharp_ui_state,
                )
            }) {
                Some(SharpUiAction::FetchNearestRaob) => {
                    self.commands.push(UiCommand::FetchNearestRaob)
                }
                Some(SharpUiAction::Close) | None => self.state.sharppyrs_open = false,
                Some(SharpUiAction::None) => {}
            }
        }

        if self.state.meteogram_open
            && let Some(mg) = &self.state.active_meteogram
        {
            match crash_guard::guard_ui_pass("meteogram", || {
                meteogram::draw_meteogram_window(
                    &ctx,
                    &mut self.state.meteogram_open,
                    mg,
                    Some(self.state.current_frame_idx),
                )
            }) {
                Some(Some(step)) => {
                    self.state.playing = false;
                    self.commands.push(UiCommand::JumpToFrame(step));
                }
                Some(None) => {}
                None => self.state.meteogram_open = false,
            }
        }

        crash_guard::set_ui_breadcrumb("command_palette");
        match crash_guard::guard_ui_pass("command_palette", || {
            command_palette::draw_command_palette(&ctx, &mut self.state.command_palette)
        }) {
            Some(Some(selection)) => {
                self.dispatch_palette(selection);
                ctx.request_repaint();
            }
            Some(None) => {}
            None => self.state.command_palette = CommandPaletteState::default(),
        }
        // A newly created egui Area can spend its first pass sizing invisible
        // widgets. Finish that pass now so the search box can take focus.
        if self.state.command_palette.open && !ctx.text_edit_focused() {
            ctx.request_discard("Focus command palette search");
        }

        crash_guard::guard_ui_pass("toasts", || {
            toasts::draw_toasts(&ctx, &mut self.toasts, slots.toast_anchor);
        });

        allow_hud_glyph_bearings(&ctx);
        crash_guard::set_ui_breadcrumb("commands");
        if !self.commands.is_empty() {
            // The canvas has already been painted with the previous state.
            ctx.request_repaint();
        }
        for cmd in self.commands.drain(..) {
            // These jobs report reclaimed space through the same counter as startup.
            if matches!(
                cmd,
                UiCommand::PurgeArwenDiskCache
                    | UiCommand::StartArwenSim
                    | UiCommand::LaunchFlashDaNowcast
            ) {
                self.startup_cleanup_pending = false;
            }
            self.engine.execute_command(cmd, &mut self.state, &ctx);
        }
        self.save_changed_prefs();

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
    let _crash_log = crash_guard::install_crash_hook();
    #[cfg(windows)]
    {
        let (preferred, fallback) = renderer_order(
            std::env::var("VIBERADAR_RENDERER").ok().as_deref(),
            std::env::var_os("WGPU_BACKEND").is_some(),
        );
        match launch(preferred) {
            Err(
                err @ (eframe::Error::Glutin(_)
                | eframe::Error::NoGlutinConfigs(..)
                | eframe::Error::OpenGL(_)
                | eframe::Error::Wgpu(_)),
            ) => {
                crash_guard::push_runtime_notice(format!(
                    "{preferred:?} failed, switching to {fallback:?}. {err}"
                ));
                launch(fallback)
            }
            result => result,
        }
    }
    #[cfg(not(windows))]
    launch(eframe::Renderer::Wgpu)
}

#[cfg(windows)]
fn renderer_order(
    renderer: Option<&str>,
    backend_set: bool,
) -> (eframe::Renderer, eframe::Renderer) {
    use eframe::Renderer::{Glow, Wgpu};
    // Avoid probing all WGPU adapters on Windows unless explicitly requested.
    if backend_set || renderer.is_some_and(|s| s.trim().eq_ignore_ascii_case("wgpu")) {
        (Wgpu, Glow)
    } else {
        (Glow, Wgpu)
    }
}

fn launch(renderer: eframe::Renderer) -> eframe::Result<()> {
    let cache = engine::ShowcaseCache::prefetch();
    let options = eframe::NativeOptions {
        renderer,
        viewport: egui::ViewportBuilder::default()
            .with_title("VibeRadarIO — Next-Gen CUDA PTX Weather Workstation")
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
        let last_saved_prefs = UserPrefs::default();
        RecastScopeApp::apply_prefs(&mut state, &last_saved_prefs);
        state.overlays.show_basemap = false;
        state.show_right_drawer = false;
        RecastScopeApp {
            engine,
            state,
            last_saved_prefs,
            tile_cache: TileTextureCache::new(),
            render_latency_ms: VecDeque::with_capacity(RENDER_HISTORY_LEN),
            last_step_at: Instant::now(),
            sim_log_expanded: false,
            startup_cleanup_pending: true,
            toasts: toasts::ToastManager::default(),
            commands: Vec::new(),
        }
    }

    #[test]
    fn preferences_round_trip_without_changing_the_showcase_site() {
        let mut app = test_app(&egui::Context::default());
        let saved = UserPrefs {
            last_site_id: "KFWS".into(),
            onboarding_dismissed: true,
            show_cursor_probe: false,
            show_storm_cones: false,
            show_boundaries: false,
            show_dualpol_badges: false,
            use_cuda: false,
        };
        let site = app.state.current_site_id.clone();
        RecastScopeApp::apply_prefs(&mut app.state, &saved);
        assert_eq!(app.state.current_site_id, site);
        assert!(app.state.renderer_user_selected);
        app.last_saved_prefs
            .last_site_id
            .clone_from(&saved.last_site_id);
        app.save_changed_prefs();
        assert_eq!(app.last_saved_prefs, saved);
        app.state.toggle_renderer();
        app.state.show_storm_cones = true;
        app.save_changed_prefs();
        assert_eq!(
            app.last_saved_prefs,
            UserPrefs {
                use_cuda: true,
                show_storm_cones: true,
                ..saved
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn renderer_preference_always_keeps_the_other_backend_as_fallback() {
        use eframe::Renderer::{Glow, Wgpu};
        assert_eq!(renderer_order(None, false), (Glow, Wgpu));
        assert_eq!(renderer_order(Some(" WGPU "), false), (Wgpu, Glow));
        assert_eq!(renderer_order(None, true), (Wgpu, Glow));
    }

    fn keystroke(key: Key, modifiers: Modifiers) -> Vec<Event> {
        [true, false]
            .map(|pressed| Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            })
            .into()
    }

    #[test]
    fn data_shortcuts_require_exact_modifiers_outside_text_input() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let mut press = |key, modifiers, typing| {
            let input = egui::RawInput {
                events: keystroke(key, modifiers),
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |ui| {
                if typing {
                    ui.text_edit_singleline(&mut String::new()).request_focus();
                }
                app.handle_shortcuts(&ctx);
                assert!(!app.state.da_hud_open);
            });
            std::mem::take(&mut app.commands)
        };
        for modifiers in [
            Modifiers::SHIFT,
            Modifiers::ALT,
            Modifiers::CTRL,
            Modifiers::COMMAND,
        ] {
            assert!(press(Key::B, modifiers, false).is_empty());
            assert!(press(Key::S, modifiers, false).is_empty());
            assert!(press(Key::D, modifiers, false).is_empty());
        }
        assert!(press(Key::P, Modifiers::NONE, false).is_empty());
        assert!(press(Key::P, Modifiers::CTRL | Modifiers::SHIFT, false).is_empty());
        assert_eq!(
            press(Key::P, Modifiers::CTRL, false),
            [UiCommand::ExportSnapshotPng]
        );
        assert_eq!(
            press(Key::B, Modifiers::NONE, false),
            [UiAction::RefreshBarnesSurface]
        );
        assert_eq!(
            press(Key::S, Modifiers::NONE, false),
            [UiCommand::OpenSharpPyRs]
        );
        assert!(press(Key::B, Modifiers::NONE, true).is_empty());
        assert!(press(Key::S, Modifiers::NONE, true).is_empty());
        assert!(press(Key::D, Modifiers::NONE, true).is_empty());
    }

    #[test]
    fn major_shortcuts_dismiss_the_ribbon() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        for key in [Key::S, Key::B, Key::C, Key::F, Key::K] {
            app.state.onboarding.hint_dismissed = false;
            let modifiers = if key == Key::K {
                Modifiers::CTRL
            } else {
                Modifiers::NONE
            };
            let input = egui::RawInput {
                events: keystroke(key, modifiers),
                ..Default::default()
            };
            let _ = ctx.run_ui(input, |_| app.handle_shortcuts(&ctx));
            assert!(app.state.onboarding.hint_dismissed, "{key:?}");
        }
    }

    #[test]
    fn da_card_tracks_cycles_and_toggles_one_layer_at_a_time() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let id = egui::Id::new("active_tactical_raster");
        let bounds = app.state.camera.viewport_bounds(960.0, 700.0);
        publish_overlay(&ctx, id, Some((egui::TextureId::User(1), bounds)));
        tick(&ctx, &mut app, keystroke(Key::D, Modifiers::NONE));
        assert!(app.state.da_hud_open);
        assert!(
            ctx.data(|data| data.get_temp::<(egui::TextureId, rs_core::ViewportBounds)>(id))
                .is_none()
        );
        app.engine.arwen_status.da.cycle_index = 1;
        let metrics = &mut app.state.rapid_cycle_metrics;
        metrics.bg_dbz_rms_history.push(12.0);
        metrics.an_dbz_rms_history.push(4.0);
        metrics.surface_stations_blended = 7;
        metrics.effective_loc_km = 18.0;
        let rapid_cfg = arwen_modal::rapid_cycle_config(&ctx, &app.state.arwen_config.flash_da);
        app.dispatch_da_action(
            &ctx,
            da_hud::DaHudAction {
                toggle_delta_dbz_overlay: true,
                ..Default::default()
            },
        );
        let snapshot = app.da_snapshot(rapid_cfg);
        assert_eq!(snapshot.telemetry.cycle_index, 1);
        assert_eq!(snapshot.bg_dbz_history, [12.0]);
        assert_eq!(snapshot.an_dbz_history, [4.0]);
        assert_eq!(snapshot.surface_stations_blended, 7);
        assert_eq!(snapshot.effective_loc_km, 18.0);
        assert_eq!(snapshot.active_layer_code.as_deref(), Some("dBZ INC"));
        let probability = da_hud::DaHudAction {
            toggle_prob_overlay: true,
            ..Default::default()
        };
        app.dispatch_da_action(&ctx, probability);
        assert_eq!(
            app.da_snapshot(rapid_cfg).active_layer_code.as_deref(),
            Some("P(45)")
        );
        app.dispatch_da_action(&ctx, probability);
        assert_eq!(app.state.active_tactical_layer, None);
        app.dispatch_da_action(
            &ctx,
            da_hud::DaHudAction {
                trigger_cycle_now: true,
                close: true,
                ..Default::default()
            },
        );
        assert_eq!(app.commands, [UiCommand::TriggerRapidDaCycle]);
        assert!(!app.state.da_hud_open);
    }

    #[test]
    fn rapid_cycle_settings_sync_with_the_card_open_or_closed() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let preferences = RapidCycleConfig {
            enabled: false,
            adaptive_core_localization: false,
            blend_surface_barnes: true,
            min_cycle_interval_secs: 600,
            ..Default::default()
        };
        ctx.data_mut(|data| data.insert_temp(egui::Id::new(RAPID_SETTINGS), preferences));
        app.state.arwen_config.flash_da.enabled = true;
        tick(&ctx, &mut app, vec![]);
        assert!(!app.state.da_hud_open);
        assert_eq!(app.engine.rapid_cycle_next_secs(), None);

        app.state.da_hud_open = true;
        let toggle = da_hud::DaHudAction {
            toggle_auto_cycle: true,
            ..Default::default()
        };
        for enabled in [true, false, true] {
            app.dispatch_da_action(&ctx, toggle);
            assert_eq!(app.engine.rapid_cycle_next_secs(), enabled.then_some(0));
            tick(&ctx, &mut app, vec![]);
            let da = &app.state.arwen_config.flash_da;
            assert_eq!(da.enabled, enabled);
            let cfg = arwen_modal::rapid_cycle_config(&ctx, da);
            assert_eq!(
                cfg,
                RapidCycleConfig {
                    enabled,
                    ..preferences
                }
            );
            let snapshot = app.da_snapshot(cfg);
            assert_eq!(snapshot.next_cycle_secs, enabled.then_some(0));
            assert_eq!(snapshot.auto_cycle_enabled, enabled);
            assert!(!snapshot.adaptive_loc_enabled);
            assert!(snapshot.barnes_blend_enabled);
        }
    }

    fn render_at(
        ctx: &egui::Context,
        app: &mut RecastScopeApp,
        input: egui::RawInput,
    ) -> egui::FullOutput {
        let mut frame = eframe::Frame::_new_kittest();
        ctx.run_ui(input, |ui| app.ui(ui, &mut frame))
    }

    fn tick(ctx: &egui::Context, app: &mut RecastScopeApp, events: Vec<Event>) {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960.0, 700.0))),
            events,
            ..Default::default()
        };
        let _ = render_at(ctx, app, input);
    }

    #[test]
    fn threat_clicks_move_the_map_and_open_the_active_sounding() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        engine::seed_test_scan(&mut app.engine);
        app.state.active_sharp_analysis = Some(rs_core::SharpSoundingAnalysis {
            hazard: rs_core::SharpHazardType::Tor,
            ..Default::default()
        });
        // Let the engine select the scan before supplying a radar signature.
        tick(&ctx, &mut app, vec![]);
        let camera = app.state.camera;
        app.state
            .dualpol_report
            .zdr_columns
            .push(rs_arwen::ZdrColumnSignature {
                lat: camera.center_lat + 0.1,
                lon: camera.center_lon,
                max_height_above_0c_km: 1.5,
                peak_zdr_db: 3.0,
                area_km2: 10.0,
                tilts_detected: 3,
            });
        let click = |app: &mut RecastScopeApp, label: &str| {
            tick(&ctx, app, vec![]);
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960.0, 700.0))),
                ..Default::default()
            };
            let output = render_at(&ctx, app, input);
            let pos = output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    egui::Shape::Text(t) if t.galley.text() == label => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                })
                .expect("visible threat");
            let button = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            tick(&ctx, app, vec![Event::PointerMoved(pos), button(true)]);
            tick(&ctx, app, vec![button(false)]);
        };
        click(&mut app, "ZDR +3.0dB");
        assert_eq!(app.toasts.len(), 1);
        tick(&ctx, &mut app, vec![]);
        assert!(app.state.camera.center_lat > camera.center_lat);
        assert!(app.state.camera.zoom > camera.zoom);
        click(&mut app, "TOR ENV");
        assert!(app.state.sharppyrs_open);
    }

    #[test]
    fn full_app_passes_visual_qa_and_zero_hud_overlaps() {
        let uhd = vec2(3840.0, 2160.0);
        // Keep the inspector's warning rows stable across passes and resolutions.
        let alerts = Arc::new(rs_map::AlertManager::from_alerts(vec![
            rs_map::WeatherAlert {
                id: "qa-warning".into(),
                kind: rs_map::AlertKind::SevereThunderstormWarning,
                event: "Severe Thunderstorm Warning".into(),
                headline: "Severe Thunderstorm Warning".into(),
                area_desc: "Cleveland County".into(),
                description: String::new(),
                expires_utc: None,
                polygons: vec![],
                bbox: (0.0, 0.0, 0.0, 0.0),
            },
        ]));
        for (size, scale) in [
            (vec2(1280.0, 720.0), 1.0),
            (vec2(1920.0, 1080.0), 1.0),
            (vec2(2560.0, 1440.0), 1.0),
            // Exercise both a 4K logical canvas and a scaled 4K display.
            (uhd, 1.5),
            (uhd, 2.0),
            (uhd / 1.5, 1.5),
            (uhd / 2.0, 2.0),
        ] {
            let ctx = egui::Context::default();
            let mut app = test_app(&ctx);
            app.engine.alert_manager = Arc::clone(&alerts);
            let screen = Rect::from_min_size(Pos2::ZERO, size);
            let mut input = egui::RawInput {
                screen_rect: Some(screen),
                // Let the HUD entrance animations settle between passes.
                predicted_dt: 0.25,
                ..Default::default()
            };
            input
                .viewports
                .get_mut(&egui::ViewportId::ROOT)
                .unwrap()
                .native_pixels_per_point = Some(scale);
            // Hold geographic bounds constant as the 16:9 viewport grows.
            // Otherwise different map labels enter at the screen edges.
            app.state.camera.zoom += (f64::from(size.x) / 1280.0).log2();
            app.state.active_sharp_analysis = Some(rs_core::SharpSoundingAnalysis {
                hazard: rs_core::SharpHazardType::Tor,
                ..Default::default()
            });
            for (da_open, stress, compare) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, size.y >= 1080.0, true),
            ] {
                // At 720p the inspector scrolls through partially visible rows.
                if stress && size.y < 1080.0 {
                    continue;
                }
                if da_open && !app.state.da_hud_open {
                    engine::seed_test_scan(&mut app.engine);
                }
                app.state.da_hud_open = da_open;
                app.state.meso_bar_open = stress;
                app.state.show_right_drawer = stress;
                let layer = stress.then_some(TacticalRasterLayer::FlashDaDeltaDbz);
                app.state.active_tactical_layer = layer;
                if compare {
                    let scan = app.engine.current_frame(&app.state).unwrap().clone();
                    app.engine.obs_ring.replace_all(vec![scan.clone()]);
                    app.engine.sim_ring.replace_all(vec![scan]);
                    app.state.toggle_compare_mode();
                    app.engine.arwen_status.running = true;
                    // Build the verification report and both pane textures
                    // before starting the notifications' wall-clock timers.
                    let _ = render_at(&ctx, &mut app, input.clone());
                    for i in 0..4 {
                        app.toasts.push(
                            toasts::ToastKind::Warn,
                            format!("Storm update {i}"),
                            Some("Cleveland County".into()),
                        );
                    }
                }
                // Floating areas measure themselves invisibly on their first pass.
                let _ = render_at(&ctx, &mut app, input.clone());
                let output = render_at(&ctx, &mut app, input.clone());
                let report = visual_qa::audit_egui_output(&output, screen);
                let case = format!(
                    "{size:?} at {scale}x, DA open = {da_open}, stress = {stress}, compare = {compare}"
                );
                assert_eq!(output.pixels_per_point, scale, "{case}");
                assert_eq!(app.state.da_hud_open, da_open, "{case}");
                assert_eq!(app.state.active_tactical_layer, layer, "{case}");
                assert!(!app.state.onboarding.hint_dismissed, "{case}");
                assert!(report.text_shapes_checked > 0, "{case}");
                assert_eq!(report.non_finite_geometry_count, 0, "{case}");
                assert_eq!(report.negative_size_count, 0, "{case}: {report:?}");
                assert!(report.local_clip_overhangs.is_empty(), "{case}: {report:?}");
                assert!(
                    report.non_ascii_emoji_found.is_empty(),
                    "{case}: {report:?}"
                );
                assert!(
                    report.clipped_or_offscreen_texts.is_empty(),
                    "{case}: {report:?}"
                );
                let slots: layout_engine::HudSlotRects = ctx
                    .data(|data| data.get_temp(egui::Id::new("hud_slot_rects")))
                    .expect("app should publish HUD slots before drawing the viewport");
                let overlaps = layout_engine::assert_zero_hud_overlaps(&slots);
                assert!(overlaps.is_ok(), "{case}: {overlaps:?}");
                assert_eq!(slots.right_inspector.is_some(), stress, "{case}");
                assert_eq!(slots.meso_dock.is_some(), stress, "{case}");
                assert_eq!(app.state.comparing(), compare, "{case}");
                assert_eq!(slots.verify_strip.is_some(), compare, "{case}");
                use egui::Order::{Foreground, Middle};
                let area = |order, id| {
                    ctx.memory(|m| visible_area(m, egui::LayerId::new(order, id)))
                        .unwrap_or_else(|| panic!("{case}: missing area {id:?}"))
                };
                let banner = area(Foreground, egui::Id::new("active_storm_threats"));
                for slot in [
                    Some(slots.top_left_command),
                    slots.top_center_sim,
                    Some(slots.top_right_dock),
                    Some(slots.product_rail),
                    slots.meso_dock,
                    slots.verify_strip,
                    slots.right_inspector,
                    Some(slots.bottom_timeline),
                    Some(slots.scale_bar_rect()),
                    Some(slots.zoom_pill_rect()),
                    Some(slots.toast_region()),
                ]
                .into_iter()
                .flatten()
                {
                    assert!(
                        !banner.intersects(slot),
                        "{case}: {banner:?} overlaps {slot:?}"
                    );
                }
                // Check what egui actually placed, including any layer transforms.
                let mut panels = vec![
                    ("banner", banner),
                    ("scale", slots.scale_bar_rect()),
                    ("zoom", slots.zoom_pill_rect()),
                ];
                for name in [
                    "hud_top_left",
                    "hud_top_right",
                    "hud_product_rail",
                    "hud_transport",
                    "onboarding_hint_ribbon",
                ] {
                    panels.push((name, area(Middle, egui::Id::new(name))));
                }
                if da_open {
                    let card = area(Foreground, egui::Id::new("flash_da_telemetry_card"));
                    for slot in [
                        slots.top_right_dock,
                        slots.bottom_timeline,
                        slots.toast_region(),
                    ] {
                        assert!(!card.intersects(slot), "{case}: {card:?} overlaps {slot:?}");
                    }
                    panels.push(("DA", card));
                }
                if stress {
                    panels.push((
                        "meso",
                        area(Foreground, egui::Id::new("meso_analysis_dock")),
                    ));
                    panels.push(("inspector", area(Middle, egui::Id::new("hud_inspector"))));
                }
                if compare {
                    panels.push((
                        "simulation",
                        area(Foreground, egui::Id::new("sim_progress_island")),
                    ));
                    panels.push(("verification", slots.verify_strip.unwrap()));
                    assert_eq!(app.toasts.len(), 4, "{case}");
                    let painted = |label: &str| {
                        output.shapes.iter().any(|s| {
                            matches!(&s.shape,
                            egui::Shape::Text(text) if text.galley.text().contains(label))
                        })
                    };
                    assert!(painted("CSI35") && painted("TOR ENV"), "{case}");
                    let mut stack = Rect::NOTHING;
                    for index in 0..app.toasts.len() {
                        assert!(painted(&format!("Storm update {index}")), "{case}");
                        let rect = area(Foreground, egui::Id::new(("system_toast", index)));
                        // During entrance, each card slides in from the right.
                        let resting =
                            rect.translate(vec2(slots.toast_anchor.x - rect.right(), 0.0));
                        stack = stack.union(resting);
                        panels.push(("toast", rect.union(resting)));
                    }
                    assert_eq!(stack, slots.toast_region(), "{case}");
                }
                for (i, &(name, rect)) in panels.iter().enumerate() {
                    assert!(
                        rect.is_positive() && screen.contains_rect(rect),
                        "{case}: {name} {rect:?}"
                    );
                    for &(other_name, other) in &panels[..i] {
                        assert!(
                            !rect.intersects(other),
                            "{case}: {name} {rect:?} overlaps {other_name} {other:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn interactive_60_frame_stress_zero_panics_and_budget() {
        use rs_core::MesoField;
        use state::CompareMode;

        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let mut frame = eframe::Frame::_new_kittest();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 900.0));
        app.state.feed_mode = state::DataFeedMode::Live;
        engine::seed_test_scan(&mut app.engine);
        let scan = app.engine.current_frame(&app.state).unwrap().clone();
        app.engine.obs_ring.replace_all(vec![scan.clone()]);
        app.engine.sim_ring.replace_all(vec![scan]);

        // Populate both sounding plots and give the threat banner a stable signal.
        let levels = (0..=16)
            .map(|i| {
                let km = i as f32;
                rs_core::SoundingLevel {
                    z_agl_m: 1000.0 * km,
                    p_hpa: 1000.0 * (-km / 8.0).exp(),
                    t_c: 28.0 - 6.5 * km,
                    td_c: 22.0 - 7.0 * km,
                    u_mps: 2.0 * km,
                    v_mps: 10.0 - km,
                }
            })
            .collect::<Vec<_>>();
        let mut sounding = rs_arwen::analyze_sounding_from_levels(
            &levels, "KTLX", "Test", "12Z", 35.33, -97.28, 370.0,
        );
        sounding.hazard = rs_core::SharpHazardType::Tor;

        let press = |key| keystroke(key, Modifiers::NONE);
        let pointer = |pos, pressed| {
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]
        };
        let label = |output: &egui::FullOutput, needle: &str| {
            output.shapes.iter().find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text().contains(needle) => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
        };

        let mut latencies = Vec::with_capacity(60);
        let slots_id = egui::Id::new("hud_slot_rects");
        // The app catches some panics. Count recoveries even during discarded egui passes.
        let recoveries = crash_guard::RECOVERED_PANICS.get();
        let mut run = |app: &mut RecastScopeApp, events| {
            let number = latencies.len() + 1;
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            ctx.data_mut(|d| d.remove::<layout_engine::HudSlotRects>(slots_id));
            let start = Instant::now();
            let output = ctx.run_ui(input, |ui| app.ui(ui, &mut frame));
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);

            assert_eq!(
                crash_guard::RECOVERED_PANICS.get(),
                recoveries,
                "frame {number}"
            );
            let report = visual_qa::audit_egui_output(&output, screen);
            assert!(report.text_shapes_checked > 0, "frame {number}");
            assert_eq!(report.non_finite_geometry_count, 0, "frame {number}");
            assert!(
                report.non_ascii_emoji_found.is_empty(),
                "frame {number}: {report:?}"
            );
            let slots = ctx
                .data(|d| d.get_temp::<layout_engine::HudSlotRects>(slots_id))
                .unwrap_or_else(|| panic!("frame {number}: missing HUD slots"));
            layout_engine::assert_zero_hud_overlaps(&slots)
                .unwrap_or_else(|err| panic!("frame {number}: {err}"));
            assert_eq!(slots.meso_dock.is_some(), app.state.meso_bar_open);
            assert_eq!(slots.right_inspector.is_some(), app.state.show_right_drawer);
            output
        };

        // Warm every view once, then time the same sequence on the same app.
        for _ in 0..2 {
            run(&mut app, vec![]);
            assert_eq!(app.state.view_mode, ViewMode::Map2D);
            assert!(app.engine.pane_slot(0).is_some());

            for field in [MesoField::Ecape, MesoField::Srh05, MesoField::StpEff] {
                app.dispatch_palette(PaletteSelection::SelectMesoField(field));
                run(&mut app, vec![]);
                assert!(app.state.meso_bar_open && app.state.meso.enabled);
                assert_eq!(app.state.meso.fill_field, Some(field));
            }

            run(&mut app, press(Key::Tab));
            let inspector = run(&mut app, vec![]);
            let button = label(&inspector, "Stretch").expect("inspector raster button");
            run(&mut app, pointer(button, true));
            run(&mut app, pointer(button, false));
            assert_eq!(
                app.state.active_tactical_layer,
                Some(TacticalRasterLayer::VortStretching)
            );

            app.state.arwen_config.flash_da.enabled = true;
            app.engine.arwen_status.da.cycle_index = 3;
            app.state.rapid_cycle_metrics.bg_dbz_rms_history = vec![14.0, 12.0, 10.0];
            app.state.rapid_cycle_metrics.an_dbz_rms_history = vec![9.0, 7.0, 5.0];
            run(&mut app, press(Key::D));
            let card = run(&mut app, vec![]);
            assert!(app.state.da_hud_open && label(&card, "CYCLE #3").is_some());
            assert_eq!(app.engine.rapid_cycle_next_secs(), Some(0));
            assert!(label(&card, "READY").is_some());

            app.state.active_sharp_analysis = Some(sounding.clone());
            run(&mut app, press(Key::C));
            assert_eq!(app.state.compare_mode, CompareMode::SideBySide);
            app.toasts.push_warn("Storm update");
            app.toasts.push_info("Comparison ready");
            app.state.compare_swipe_pos = 0.3;
            for mode in [CompareMode::SideBySide, CompareMode::Swipe] {
                app.state.compare_mode = mode;
                let output = run(&mut app, vec![]);
                assert_eq!(app.state.compare_mode, mode);
                assert!(app.state.verify_report.is_some() && !app.toasts.is_empty());
                assert!(label(&output, "TOR ENV").is_some());
            }
            app.state.compare_swipe_pos = 0.7;
            let swipe = run(&mut app, vec![]);
            assert!(label(&swipe, "Storm update").is_some());

            app.toasts = Default::default();
            app.state.active_tactical_layer = None;
            let close = [Key::C, Key::M, Key::Tab, Key::D]
                .into_iter()
                .flat_map(press)
                .collect();
            run(&mut app, close);
            assert!(!app.state.comparing() && !app.state.meso_bar_open);
            assert!(!app.state.show_right_drawer && !app.state.da_hud_open);

            run(&mut app, keystroke(Key::K, Modifiers::CTRL));
            run(&mut app, vec![Event::Text("ecape".into())]);
            assert!(app.state.command_palette.open);
            assert_eq!(app.state.command_palette.query, "ecape");
            run(&mut app, press(Key::Escape));
            assert!(!app.state.command_palette.open);

            run(&mut app, press(Key::S));
            run(&mut app, vec![]);
            let studio = run(&mut app, vec![]);
            assert!(app.state.sharppyrs_open && label(&studio, "HODOGRAPH").is_some());
            run(&mut app, press(Key::Escape));
            assert!(!app.state.sharppyrs_open);
            app.state.active_sharp_analysis = None;

            run(&mut app, press(Key::X));
            run(&mut app, pointer(pos2(650.0, 310.0), true));
            let end = pos2(940.0, 390.0);
            run(&mut app, vec![Event::PointerMoved(end)]);
            run(&mut app, pointer(end, false));
            assert!(app.state.rhi_open && !app.state.rhi_drawing);
            assert!(app.engine.rhi_texture_id().is_some());
            app.state.close_rhi();
            run(&mut app, press(Key::Num3));
            assert!(!app.state.rhi_open);
            assert_eq!(app.state.view_mode, ViewMode::Split2D3D);
            run(&mut app, press(Key::Num3));
            run(&mut app, vec![]);
            assert_eq!(app.state.view_mode, ViewMode::Volume3D);
            assert!(app.engine.vol3d_texture_id().is_some());
            run(&mut app, press(Key::Num3));
            assert_eq!(app.state.view_mode, ViewMode::Map2D);
        }

        assert_eq!(latencies.len(), 60);
        let steady = &mut latencies[30..];
        steady.sort_unstable_by(f64::total_cmp);
        let mid = steady.len() / 2;
        let median_ms = (steady[mid - 1] + steady[mid]) / 2.0;
        println!("Steady-state median UI pass latency (30 frames): {median_ms:.3} ms");
    }

    #[test]
    fn startup_toast_waits_for_reclaimed_space_and_appears_once() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        tick(&ctx, &mut app, vec![]);
        assert!(app.toasts.is_empty());
        app.state.disk_reclaimed_mb = 0.25;
        tick(&ctx, &mut app, vec![]);
        assert_eq!(app.toasts.len(), 1);
        app.toasts = Default::default();
        app.state.disk_reclaimed_mb += 2.0;
        tick(&ctx, &mut app, vec![]);
        assert!(app.toasts.is_empty());
    }

    #[test]
    fn probe_shares_the_grid_and_clears_it_on_an_unmatched_scan() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let surface = rs_arwen::run_barnes_surface_analysis(
            &[],
            35.0,
            -97.0,
            3,
            3,
            1000.0,
            Default::default(),
        );
        let grid = Arc::new(rs_arwen::meso_grid_from_barnes(
            &surface,
            chrono::Utc::now(),
        ));
        let id = egui::Id::new("active_meso_grid_probe");
        publish_overlay(&ctx, id, Some(grid.clone()));
        let read = || ctx.data(|data| data.get_temp::<Arc<rs_core::MesoGrid2D>>(id));
        assert!(Arc::ptr_eq(&read().unwrap(), &grid));
        // An available grid for a different scan must not leak into this one.
        app.engine.current_meso_grid = Some(grid);
        engine::seed_test_scan(&mut app.engine);
        tick(&ctx, &mut app, vec![]);
        assert!(read().is_none());
        assert!(ctx.data(|data| matches!(
            data.get_temp::<Option<Arc<rs_core::MesoGrid2D>>>(id),
            Some(None)
        )));
    }

    #[test]
    fn latency_history_keeps_the_latest_60_valid_frames_in_milliseconds() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        let mut sample = |us| {
            let _ = ctx.run_ui(Default::default(), |ui| {
                app.publish_render_latency(ui.ctx(), us);
                if ui.ctx().current_pass_index() == 0 {
                    ui.ctx().request_discard("Exercise a second layout pass");
                }
            });
        };
        for ms in 1..=62 {
            sample(f64::from(ms) * 1000.0);
        }
        for us in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            sample(us);
        }
        let history: Arc<Vec<f32>> = ctx
            .data(|data| data.get_temp(egui::Id::new("render_latency_history_ms")))
            .unwrap();
        assert_eq!(history.len(), 60);
        assert!(history.iter().copied().eq((3..=62).map(|ms| ms as f32)));
    }

    #[test]
    fn palette_takes_focus_and_escape_closes_one_window_at_a_time() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        tick(&ctx, &mut app, vec![]);
        let probe = app.state.cursor_probe_enabled;
        let cones = app.state.show_storm_cones;
        let boundaries = app.state.show_boundaries;
        tick(&ctx, &mut app, keystroke(Key::K, Modifiers::CTRL));
        assert!(app.state.command_palette.open && !app.state.site_picker.open);
        assert!(ctx.text_edit_focused());
        let mut events = keystroke(Key::I, Modifiers::NONE);
        events.push(Event::Text("i".into()));
        tick(&ctx, &mut app, events);
        assert_eq!(app.state.command_palette.query, "i");
        assert_eq!(app.state.cursor_probe_enabled, probe);
        tick(&ctx, &mut app, keystroke(Key::K, Modifiers::CTRL));
        assert!(!app.state.command_palette.open);
        tick(&ctx, &mut app, keystroke(Key::I, Modifiers::NONE));
        tick(&ctx, &mut app, keystroke(Key::T, Modifiers::NONE));
        assert_eq!(app.state.cursor_probe_enabled, !probe);
        assert_eq!(app.state.show_storm_cones, !cones);
        assert_eq!(app.state.show_boundaries, !boundaries);

        app.state.active_sharp_analysis = Some(Default::default());
        app.state.active_meteogram = Some(Default::default());
        app.state.sharppyrs_open = true;
        app.state.meteogram_open = true;
        tick(&ctx, &mut app, vec![]);
        tick(&ctx, &mut app, keystroke(Key::K, Modifiers::COMMAND));
        assert!(app.state.command_palette.open);
        tick(&ctx, &mut app, keystroke(Key::Escape, Modifiers::NONE));
        assert!(!app.state.command_palette.open);
        assert!(app.state.sharppyrs_open && app.state.meteogram_open);
        tick(&ctx, &mut app, keystroke(Key::Escape, Modifiers::NONE));
        assert_ne!(app.state.sharppyrs_open, app.state.meteogram_open);
        tick(&ctx, &mut app, keystroke(Key::Escape, Modifiers::NONE));
        assert!(!app.state.sharppyrs_open && !app.state.meteogram_open);
    }

    #[test]
    fn help_and_palette_keep_shortcuts_out_of_the_canvas() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        tick(&ctx, &mut app, keystroke(Key::R, Modifiers::NONE));
        assert!(app.state.ruler.active);
        tick(&ctx, &mut app, keystroke(Key::F1, Modifiers::NONE));
        assert!(ctx.memory(|m| m.top_modal_layer().is_some()));
        tick(&ctx, &mut app, keystroke(Key::Escape, Modifiers::NONE));
        assert!(app.state.ruler.active);
        assert!(ctx.memory(|m| m.top_modal_layer().is_none()));

        tick(&ctx, &mut app, keystroke(Key::K, Modifiers::CTRL));
        let mut events = vec![Event::Text("ecape".into())];
        events.extend(keystroke(Key::Enter, Modifiers::NONE));
        tick(&ctx, &mut app, events);
        assert!(!app.state.command_palette.open);
        assert_eq!(app.state.meso.fill_field, Some(rs_core::MesoField::Ecape));
    }

    #[test]
    fn palette_routes_data_requests_and_updates_meso_layers() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        app.dispatch_palette(PaletteSelection::SelectSite("KTLX".into()));
        app.dispatch_palette(PaletteSelection::FetchRaobStation("OUN".into()));
        app.dispatch_palette(PaletteSelection::Action(PaletteAction::OpenSharpPyRs));
        assert_eq!(
            app.commands,
            [
                UiCommand::SelectSite("KTLX".into()),
                UiCommand::FetchRaobStation("OUN".into()),
                UiCommand::OpenSharpPyRs,
            ]
        );
        app.dispatch_palette(PaletteSelection::SelectMesoField(rs_core::MesoField::Rh2m));
        assert!(app.state.meso_bar_open && app.state.meso.enabled);
        assert_eq!(app.state.meso.fill_field, Some(rs_core::MesoField::Rh2m));
        app.dispatch_palette(PaletteSelection::ApplyMesoPreset(
            rs_core::MesoPreset::RadarOnly,
        ));
        assert!(!app.state.meso.enabled);
    }

    #[test]
    fn palette_routes_exports_and_rapid_cycle_and_controls_overlays() {
        use PaletteAction::*;
        let mut app = test_app(&egui::Context::default());
        let badges = app.state.show_dualpol_badges;
        let layer = Some(TacticalRasterLayer::FlashDaDeltaDbz);
        for action in [
            ExportSnapshotPng,
            ExportNowcastLoopApng,
            TriggerRapidDaCycle,
            ToggleDaHud,
            ToggleDualPolBadges,
            SelectTacticalLayer(layer),
        ] {
            app.dispatch_palette(PaletteSelection::Action(action));
        }
        assert!(app.state.da_hud_open);
        assert_ne!(app.state.show_dualpol_badges, badges);
        assert_eq!(app.state.active_tactical_layer, layer);
        for action in [ToggleDaHud, ToggleDualPolBadges, SelectTacticalLayer(None)] {
            app.dispatch_palette(PaletteSelection::Action(action));
        }
        assert!(!app.state.da_hud_open);
        assert_eq!(app.state.show_dualpol_badges, badges);
        assert_eq!(app.state.active_tactical_layer, None);
        assert_eq!(
            app.commands,
            [
                UiCommand::ExportSnapshotPng,
                UiCommand::ExportNowcastLoopApng,
                UiCommand::TriggerRapidDaCycle,
            ]
        );
    }

    #[test]
    fn hud_does_not_reduce_the_map_texture_but_rhi_does() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        engine::seed_test_scan(&mut app.engine);
        let size = |app: &mut RecastScopeApp| {
            tick(&ctx, app, vec![]);
            app.engine.pane_slot(0).unwrap().texture.size()
        };
        assert_eq!(size(&mut app), [960, 700]);
        app.state.show_right_drawer = true;
        app.state.meso_bar_open = true;
        assert_eq!(size(&mut app), [960, 700]);
        app.state.begin_rhi_line();
        let [width, height] = size(&mut app);
        assert_eq!(width, 960);
        assert!(height < 700);
        let slots: layout_engine::HudSlotRects = ctx
            .data(|data| data.get_temp(egui::Id::new("hud_slot_rects")))
            .unwrap();
        assert!(slots.right_inspector.is_some() && slots.meso_dock.is_some());
        assert!((slots.bottom_timeline.bottom() + 12.0 - height as f32).abs() <= 1.0);
    }

    #[test]
    fn shortcuts_switch_views_and_rhi_drag_uses_the_second_pane() {
        let ctx = egui::Context::default();
        let mut app = test_app(&ctx);
        engine::seed_test_scan(&mut app.engine);
        app.state.layout = PaneLayout::Dual;
        tick(&ctx, &mut app, vec![]);
        let products = app.state.pane_products;
        tick(&ctx, &mut app, keystroke(Key::C, Modifiers::NONE));
        assert_eq!(app.state.compare_mode, state::CompareMode::SideBySide);
        app.state.compare_mode = state::CompareMode::Swipe;
        tick(&ctx, &mut app, keystroke(Key::C, Modifiers::NONE));
        assert_eq!(app.state.compare_mode, state::CompareMode::Off);
        assert_eq!(app.state.layout, PaneLayout::Dual);
        assert_eq!(app.state.pane_products, products);
        for key_name in [Key::M, Key::Tab, Key::A] {
            tick(&ctx, &mut app, keystroke(key_name, Modifiers::NONE));
        }
        assert!(app.state.meso_bar_open);
        assert!(app.state.show_right_drawer);
        assert!(app.state.arwen_modal_open);
        for key_name in [Key::A, Key::Tab, Key::M] {
            tick(&ctx, &mut app, keystroke(key_name, Modifiers::NONE));
        }
        assert!(!app.state.show_right_drawer && !app.state.arwen_modal_open);
        assert!(!app.state.meso_bar_open && !app.state.meso.sounding_click_mode);
        for expected in [ViewMode::Split2D3D, ViewMode::Volume3D, ViewMode::Map2D] {
            tick(&ctx, &mut app, keystroke(Key::Num3, Modifiers::NONE));
            assert_eq!(app.state.view_mode, expected);
            assert!(app.engine.vol3d_texture_id().is_some());
        }
        tick(&ctx, &mut app, keystroke(Key::X, Modifiers::NONE));
        assert!(app.state.rhi_open && app.state.rhi_drawing);
        let camera = app.state.camera;
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let (a, b) = (pos2(600.0, 160.0), pos2(810.0, 250.0));
        tick(
            &ctx,
            &mut app,
            vec![Event::PointerMoved(a), button(a, true)],
        );
        tick(&ctx, &mut app, vec![Event::PointerMoved(b)]);
        tick(&ctx, &mut app, vec![button(b, false)]);
        assert_eq!(app.state.active_pane, 1);
        assert_eq!(app.state.camera, camera);
        assert!(app.state.rhi_open && !app.state.rhi_drawing);
        let line = app.state.rhi_line.unwrap();
        assert!(line.start_lon < line.end_lon && line.start_lat > line.end_lat);
        assert!(app.engine.rhi_texture_id().is_some());

        // Map clicks in sounding mode take precedence over site pins and alerts.
        app.state.close_rhi();
        app.state.set_sounding_mode(true);
        tick(&ctx, &mut app, vec![]);
        for (pane, pos) in [pos2(230.0, 310.0), pos2(710.0, 310.0)]
            .into_iter()
            .enumerate()
        {
            app.state.status_banner.clear();
            tick(
                &ctx,
                &mut app,
                vec![Event::PointerMoved(pos), button(pos, true)],
            );
            tick(&ctx, &mut app, vec![button(pos, false)]);
            assert_eq!(app.state.active_pane, pane);
            assert_eq!(app.state.status_banner, "No WRF sounding for this scan");
        }
        app.state.arwen_config.launch_mode = rs_core::ArwenLaunchMode::WatchWrfoutDir;
        app.state.arwen_config.arwen_python_or_dir = "watched directory".into();
        app.state.archive_modal.open = true;
        tick(&ctx, &mut app, keystroke(Key::F, Modifiers::NONE));
        assert!(!app.state.arwen_modal_open);
        app.state.archive_modal.open = false;
        tick(&ctx, &mut app, vec![]);
        tick(&ctx, &mut app, keystroke(Key::F, Modifiers::NONE));
        assert!(app.state.arwen_modal_open);
        assert!(app.state.arwen_config.arwen_python_or_dir.is_empty());
        assert_eq!(
            app.state.arwen_config.launch_mode,
            rs_core::ArwenLaunchMode::FlashDaNowcast
        );
    }
}
