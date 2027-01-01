//! Floating radar controls. All geometry belongs to areas, leaving the parent map untouched.

use std::sync::Arc;

use chrono::{DateTime, Utc};
use egui::emath::GuiRounding;
use egui::{
    Align, Align2, Area, Color32, FontId, Id, Layout, Margin, Rect, Response, RichText, ScrollArea,
    Sense, Shape, Stroke, StrokeKind, Ui, WidgetInfo, WidgetType, pos2, vec2,
};
use rs_arwen::TacticalRasterLayer;
use rs_core::{BackendTelemetry, CompactFrame, Product, RenderMode};
use rs_ingest::find_site;
use rs_map::{AlertKind, BasemapStyle, WeatherAlert};

use crate::state::{CompareMode, DataFeedMode, LoopMode, PaneLayout, UiCommand, UiState, ViewMode};
use crate::theme::*;
use crate::ui_kit::{
    badge_pill, glass_frame, paint_glass_panel, paint_sparkline, pill_button, section_eyebrow,
    segmented_control, telemetry_chip,
};

/// Live engine snapshot. The host can also publish shared snapshots in egui temp data:
/// "hud_alerts" (Arc<Vec<WeatherAlert>>), "hud_frame_times" (Arc<Vec<DateTime<Utc>>>)
/// and "render_latency_history_ms" (Arc<Vec<f32>>).
pub struct ChromeContext<'a> {
    pub frame: Option<&'a CompactFrame>,
    pub frame_count: usize,
    pub ram_bytes: usize,
    pub telemetry: &'a BackendTelemetry,
    pub basemap_style: &'a mut BasemapStyle,
    pub alert_count: usize,
    pub detection_count: usize,
    pub alerts_updating: bool,
    pub arwen_running: bool,
    pub meso_ready: bool,
    pub mping: &'a rs_map::MpingManager,
}

const SKY: Color32 = ACCENT_PRIMARY;
const FPS_PRESETS: [f32; 4] = [4.0, 8.0, 12.0, 24.0];

fn open_search(state: &mut UiState) {
    state.command_palette.open = true;
    state.command_palette.focus_requested = true;
}

fn hover_text(response: Response, text: impl FnOnce() -> String) -> Response {
    response.on_hover_ui(|ui| {
        ui.set_max_width(ui.spacing().tooltip_width);
        ui.label(text());
    })
}

fn clipped_line(ui: &Ui, rect: Rect, label: impl Into<String>, font: FontId, color: Color32) {
    let mut job = egui::text::LayoutJob::simple_singleline(label.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width());
    let p = ui.painter().with_clip_rect(rect);
    let galley = p.layout_job(job);
    p.galley(
        rect.left_center() - vec2(0.0, galley.size().y * 0.5),
        galley,
        color,
    );
}

fn mode_beacon(ui: &Ui, center: egui::Pos2, accent: Color32, streaming: bool) {
    let p = ui.painter();
    if streaming {
        // Feather the halo outwards while keeping the core sharp and stationary.
        let phase = ui.input(|i| (i.time * std::f64::consts::PI).sin() as f32);
        let radius = 10.0 + 1.5 * phase;
        for step in 0..8 {
            let t = step as f32 / 8.0;
            p.circle_filled(
                center,
                egui::lerp(radius..=3.6, t),
                accent.gamma_multiply((0.10 + 0.035 * phase) * (t + 0.15)),
            );
        }
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(33));
    }
    p.circle_filled(center, 3.6, accent);
    p.circle_filled(center, 1.8, accent.lerp_to_gamma(Color32::WHITE, 0.6));
}

fn command_island(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
    compact: bool,
) {
    let (mode_label, accent, streaming) = match state.feed_mode {
        DataFeedMode::Live => (state.feed_mode.label(), ACCENT_EMERALD, true),
        DataFeedMode::ArwenSim => match TimelineSource::for_frame(state, cctx.frame) {
            TimelineSource::Nowcast => ("FLASHDA", ACCENT_AMBER, cctx.arwen_running),
            _ => (state.feed_mode.label(), ACCENT_CYAN, cctx.arwen_running),
        },
        DataFeedMode::Archive => (state.feed_mode.label(), ACCENT_VIOLET, false),
        DataFeedMode::Local => (state.feed_mode.label(), SKY, false),
    };
    let code = &state.current_site_id;
    let city = if code.eq_ignore_ascii_case("KTLX") {
        "Oklahoma City"
    } else {
        find_site(code).map_or("", |s| s.name.as_str())
    };
    let (site, trigger) = ui.allocate_exact_size(
        vec2(if compact { 74.0 } else { 142.0 }, 32.0),
        Sense::click(),
    );
    trigger.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, code));
    let p = ui.painter();
    p.rect(
        site,
        9.0,
        if trigger.hovered() {
            BG_HOVER
        } else {
            GLASS_PILL
        },
        Stroke::new(1.0, accent.gamma_multiply(0.32)),
        StrokeKind::Inside,
    );
    mode_beacon(
        ui,
        site.left_center() + vec2(13.0, 0.0),
        accent,
        streaming || state.playing,
    );
    let mut line = site.shrink2(vec2(5.0, 0.0));
    line.min.x += 19.0;
    clipped_line(
        ui,
        line.translate(vec2(0.0, -6.0)),
        code,
        FontId::monospace(14.0),
        TEXT_PRIMARY,
    );
    let badge = if compact || city.is_empty() {
        mode_label
    } else {
        city
    };
    clipped_line(
        ui,
        line.translate(vec2(0.0, 7.0)),
        badge,
        FontId::proportional(10.0),
        accent,
    );
    if hover_text(trigger, || {
        format!("{code}  {city} · Change radar site (Ctrl+K)")
    })
    .clicked()
    {
        open_search(state);
    }

    for (mode, hint) in [
        (DataFeedMode::Live, "Fetch the latest radar scan"),
        (DataFeedMode::Archive, "Browse archived radar scans"),
        (
            DataFeedMode::ArwenSim,
            "Open ArWen Studio (A) or FlashDA Nowcast (F)",
        ),
    ] {
        let active = state.feed_mode == mode;
        let label = if active { mode_label } else { mode.label() };
        let button = pill_button(ui, label, active, accent).on_hover_text(hint);
        if button.clicked() {
            match mode {
                DataFeedMode::Live => commands.push(UiCommand::FetchLiveNow),
                DataFeedMode::Archive => state.archive_modal.open = true,
                DataFeedMode::ArwenSim => state.arwen_modal_open = true,
                DataFeedMode::Local => unreachable!(),
            }
        }
    }

    // Stack the shortcut like the site readout to leave room for both dock badges.
    let size = if compact {
        vec2(64.0, 32.0)
    } else {
        vec2(134.0, 26.0)
    };
    let (search, response) = ui.allocate_exact_size(size, Sense::click());
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, "Search"));
    let p = ui.painter();
    p.rect(
        search,
        13.0,
        BG_CANVAS,
        Stroke::new(1.0, if response.hovered() { SKY } else { GLASS_RIM }),
        StrokeKind::Inside,
    );
    let (label, align, key) = if compact {
        (
            search.center() - vec2(0.0, 6.0),
            Align2::CENTER_CENTER,
            search.center() + vec2(0.0, 7.0),
        )
    } else {
        let key = search.right_center() - vec2(24.0, 0.0);
        p.rect_filled(
            Rect::from_center_size(key, vec2(40.0, 17.0)),
            7.0,
            BG_ELEVATED,
        );
        (
            search.left_center() + vec2(9.0, 0.0),
            Align2::LEFT_CENTER,
            key,
        )
    };
    p.text(
        label,
        align,
        "Search...",
        FontId::proportional(11.5),
        TEXT_MUTED,
    );
    p.text(
        key,
        Align2::CENTER_CENTER,
        "Ctrl+K",
        FontId::monospace(10.0),
        TEXT_SECONDARY,
    );
    if response
        .on_hover_text("Open command palette (Ctrl+K)")
        .clicked()
    {
        open_search(state);
    }
}

fn tool_dock(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    if pill_button(ui, "Meso", state.meso_bar_open, ACCENT_CYAN)
        .on_hover_text("Mesoanalysis (M)")
        .clicked()
    {
        state.toggle_meso(cctx.meso_ready);
    }
    if pill_button(ui, "SHARPpy", state.sharppyrs_open, ACCENT_EMERALD)
        .on_hover_text("Open SHARPpy sounding analysis (S)")
        .clicked()
    {
        commands.push(UiCommand::OpenSharpPyRs);
    }
    if pill_button(
        ui,
        "ArWen",
        cctx.arwen_running || state.arwen_modal_open,
        ACCENT_AMBER,
    )
    .on_hover_text("Open ArWen Studio (A) or FlashDA Nowcast (F)")
    .clicked()
    {
        state.arwen_modal_open = true;
    }
    // The engine publishes increments on completion, even with the inspector closed.
    if (state.da_hud_open
        || state.rapid_cycle_metrics.completed_cycles > 0
        || state.last_da_increments.is_some())
        && pill_button(ui, "DA", true, ACCENT_EMERALD)
            .on_hover_text("Toggle FlashDA telemetry (D)")
            .clicked()
    {
        state.da_hud_open = !state.da_hud_open;
    }
    if pill_button(ui, "Compare", state.comparing(), SKY)
        .on_hover_text("Compare observed and simulated radar (C)")
        .clicked()
    {
        state.toggle_compare_mode();
    }
    if pill_button(ui, "SFC OI", false, SKY)
        .on_hover_text("Refresh Barnes surface analysis (B)")
        .clicked()
    {
        commands.push(UiCommand::RefreshBarnesSurface);
    }
    if pill_button(ui, "3D", state.view_mode != ViewMode::Map2D, SKY)
        .on_hover_text("Toggle volume view · Cycle 2D, split and 3D (3)")
        .clicked()
    {
        state.view_mode = if state.view_mode == ViewMode::Map2D {
            state.set_layout(state.layout);
            ViewMode::Volume3D
        } else {
            ViewMode::Map2D
        };
    }
    if pill_button(ui, "RHI", state.rhi_open, SKY)
        .on_hover_text("Draw a vertical cross-section (X)")
        .clicked()
    {
        if state.rhi_open {
            state.close_rhi();
        } else if state.rhi_line.is_none() {
            state.begin_rhi_line();
        } else {
            state.rhi_open = true;
        }
    }
    let mut toggle = pill_button(ui, "Inspector", state.show_right_drawer, SKY)
        .on_hover_text("Toggle Inspector (Tab)\nCursor probe (I)\nStorm cones and boundaries (T)")
        .clicked();
    if cctx.alert_count > 0 {
        let (rect, badge) = ui.allocate_exact_size(vec2(30.0, 20.0), Sense::click());
        let n = if cctx.alert_count > 99 {
            "99+".into()
        } else {
            cctx.alert_count.to_string()
        };
        ui.painter().rect_filled(rect, 10.0, ACCENT_CRIMSON);
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            n,
            FontId::monospace(11.0),
            TEXT_PRIMARY,
        );
        toggle |= hover_text(badge, || format!("{} active alerts", cctx.alert_count)).clicked();
    }
    if toggle {
        state.show_right_drawer = !state.show_right_drawer;
    }
}

fn island_row(ui: &mut Ui, compact: bool, contents: impl FnOnce(&mut Ui)) {
    // Reset the content limit when the previous frame used a shorter set of labels.
    ui.set_max_width(640.0);
    ui.spacing_mut().item_spacing.x = if compact { 3.0 } else { 6.0 };
    ui.spacing_mut().interact_size.y = 32.0;
    glass_frame(11.0, true)
        .inner_margin(Margin::symmetric(if compact { 5 } else { 7 }, 5))
        .show(ui, |ui| {
            ui.horizontal(contents);
        });
}

/// The two islands and rail never allocate space in the host's central UI.
pub fn draw_top_bar(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    let ctx = ui.ctx();
    let width = ctx.content_rect().width();
    let compact = width < 1130.0;
    Area::new(Id::new("hud_top_left"))
        .fixed_pos(pos2(14.0, 12.0))
        .show(ctx, |ui| {
            island_row(ui, compact, |ui| {
                command_island(ui, state, cctx, commands, compact)
            })
        });
    let right = Area::new(Id::new("hud_top_right"))
        .anchor(Align2::RIGHT_TOP, vec2(-14.0, 12.0))
        .show(ctx, |ui| {
            island_row(ui, compact, |ui| tool_dock(ui, state, cctx, commands))
        });
    // The host skips draw_right_drawer while closed. Prime the next entrance here.
    if !state.show_right_drawer {
        ctx.animate_bool_with_time(Id::new("right_inspector_slide"), false, 0.0);
    }
    // Optional badges and compact spacing can change the previous pass's anchor.
    if (right.response.rect.right() - (ctx.content_rect().right() - 14.0)).abs() > 1.0 {
        ctx.request_discard("Align radar tools");
    }
    Area::new(Id::new("hud_product_rail"))
        .anchor(Align2::LEFT_CENTER, vec2(14.0, 0.0))
        .show(ctx, |ui| product_rail(ui, state, cctx.frame));
}

fn product_rail(ui: &mut Ui, state: &mut UiState, frame: Option<&CompactFrame>) {
    let height = ((ui.ctx().content_rect().height() - 260.0) / 8.0).clamp(21.0, 32.0);
    ui.set_width(58.0);
    ui.spacing_mut().item_spacing.y = 4.0;
    glass_frame(14.0, true)
        .inner_margin(Margin::symmetric(5, 7))
        .show(ui, |ui| {
            for product in [
                Some(Product::Reflectivity),
                Some(Product::Velocity),
                Some(Product::StormRelativeVelocity),
                Some(Product::CorrelationCoefficient),
                Some(Product::DifferentialReflectivity),
                None, // KDP is unavailable. PHI has different units.
                Some(Product::Vil),
                Some(Product::EchoTops),
            ] {
                let label = product.map_or("KDP", Product::short_code);
                let selected = product == Some(state.active_product());
                let sense = if product.is_some() {
                    Sense::click()
                } else {
                    Sense::hover()
                };
                let (rect, response) = ui.allocate_exact_size(vec2(46.0, height), sense);
                response.widget_info(|| {
                    WidgetInfo::selected(WidgetType::Button, product.is_some(), selected, label)
                });
                let p = ui.painter();
                let ink = if selected {
                    p.rect_stroke(
                        rect,
                        9.0,
                        Stroke::new(3.0, SKY.gamma_multiply(0.13)),
                        StrokeKind::Outside,
                    );
                    p.rect(
                        rect,
                        9.0,
                        SKY.gamma_multiply(0.17),
                        Stroke::new(1.0, SKY),
                        StrokeKind::Inside,
                    );
                    SKY
                } else if product.is_none() {
                    TEXT_MUTED
                } else if response.hovered() {
                    p.rect_filled(rect, 9.0, BG_HOVER);
                    TEXT_PRIMARY
                } else {
                    TEXT_SECONDARY
                };
                p.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::monospace(13.0),
                    ink,
                );
                if let Some(product) = product {
                    if response.on_hover_text(product.display_name()).clicked() {
                        state.set_active_product(product);
                    }
                } else {
                    response.on_hover_text(
                        "KDP is unavailable. Differential phase (PHI) is in the inspector.",
                    );
                }
            }
            ui.separator();
            let product = state.active_product();
            let all = product.is_multi_tilt_derived();
            let (lower, current, higher) = frame
                .filter(|_| !all)
                .and_then(|f| rail_tilts(ui, f, product, state.target_tilt_deg))
                .unwrap_or((None, state.target_tilt_deg, None));
            if tilt_arrow(ui, true, higher.is_some())
                && let Some(tilt) = higher
            {
                state.target_tilt_deg = tilt;
            }
            let (rect, _) = ui.allocate_exact_size(vec2(46.0, 16.0), Sense::hover());
            let label = ui.painter().layout_no_wrap(
                if all {
                    "ALL".into()
                } else {
                    format!("{current:.1}°")
                },
                FontId::monospace(12.0),
                SKY,
            );
            ui.painter()
                .galley(rect.center() - label.size() * 0.5, label, SKY);
            if tilt_arrow(ui, false, lower.is_some())
                && let Some(tilt) = lower
            {
                state.target_tilt_deg = tilt;
            }
        });
}

// A frame's sweeps are immutable. Keep just the current product's sorted,
// deduplicated list and borrow it in place, even while stepping through tilts.
fn rail_tilts(
    ui: &Ui,
    frame: &CompactFrame,
    product: Product,
    target: f32,
) -> Option<(Option<f32>, f32, Option<f32>)> {
    let id = ui.id().with("rail_tilts");
    ui.data_mut(|data| {
        let key = (frame.id, product.source_product());
        let cache = data.get_temp_mut_or_insert_with(id, || (key, frame.available_tilts(product)));
        if cache.0 != key {
            *cache = (key, frame.available_tilts(product));
        }
        let tilts = &cache.1;
        let (i, &current) = tilts
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (**a - target).abs().total_cmp(&(**b - target).abs()))?;
        Some((
            i.checked_sub(1).map(|j| tilts[j]),
            current,
            tilts.get(i + 1).copied(),
        ))
    })
}

fn tilt_arrow(ui: &mut Ui, up: bool, enabled: bool) -> bool {
    let (rect, response) = ui.allocate_exact_size(
        vec2(46.0, 21.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let name = if up { "Higher tilt" } else { "Lower tilt" };
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, name));
    let ink = if !enabled {
        TEXT_MUTED.gamma_multiply(0.45)
    } else if response.hovered() {
        SKY
    } else {
        TEXT_SECONDARY
    };
    let c = rect.center();
    let dy = if up { 3.0 } else { -3.0 };
    ui.painter().add(Shape::convex_polygon(
        vec![c + vec2(-5.0, dy), c - vec2(0.0, dy), c + vec2(5.0, dy)],
        ink,
        Stroke::NONE,
    ));
    response.on_hover_text(name).clicked()
}

// Vector glyphs keep the transport independent of platform icon fonts.
#[derive(Clone, Copy)]
enum Transport {
    Previous,
    Play,
    Pause,
    Next,
}

fn transport_button(ui: &mut Ui, action: Transport, enabled: bool) -> bool {
    let (label, central) = match action {
        Transport::Previous => ("Previous frame (Left)", false),
        Transport::Next => ("Next frame (Right)", false),
        Transport::Play => ("Play (Space)", true),
        Transport::Pause => ("Pause (Space)", true),
    };
    let (rect, response) = ui.allocate_exact_size(
        vec2(if central { 32.0 } else { 24.0 }, 30.0),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, label));
    let p = ui.painter();
    let c = rect.center();
    let hover = response.hovered() && enabled;
    let mut ink = if enabled { TEXT_PRIMARY } else { TEXT_MUTED };
    if central {
        p.circle_filled(c, 17.0, SKY.gamma_multiply(if hover { 0.32 } else { 0.12 }));
        p.circle_filled(c, 14.0, if enabled { SKY } else { BG_HOVER });
        if enabled {
            ink = BG_CANVAS;
        }
    } else if hover {
        p.circle_filled(c, 12.0, BG_HOVER);
        ink = SKY;
    }
    if matches!(action, Transport::Pause) {
        for dx in [-3.0, 3.0] {
            p.rect_filled(
                Rect::from_center_size(c + vec2(dx, 0.0), vec2(3.0, 11.0)),
                1.0,
                ink,
            );
        }
    } else {
        let dir = if matches!(action, Transport::Previous) {
            -1.0
        } else {
            1.0
        };
        let tip = if central { 6.0 } else { 3.0 };
        p.add(Shape::convex_polygon(
            vec![
                c + vec2(-4.0 * dir, -5.5),
                c + vec2(tip * dir, 0.0),
                c + vec2(-4.0 * dir, 5.5),
            ],
            ink,
            Stroke::NONE,
        ));
        if !central {
            p.vline(
                c.x + dir * 5.0,
                c.y - 5.5..=c.y + 5.5,
                Stroke::new(2.0, ink),
            );
        }
    }
    response.on_hover_text(label).clicked()
}

fn seek(state: &mut UiState, idx: usize, commands: &mut Vec<UiCommand>) {
    state.playing = false;
    state.current_frame_idx = idx;
    commands.push(UiCommand::JumpToFrame(idx));
}

#[derive(Clone, Copy)]
enum TimelineSource {
    Observed,
    Forecast,
    Nowcast,
}

impl TimelineSource {
    fn for_frame(state: &UiState, frame: Option<&CompactFrame>) -> Self {
        // Forecasts can replace FlashDA leads one at a time. Compare also
        // follows the simulation clock whenever a simulation is available.
        if let Some(frame) = frame {
            if frame.source_label.starts_with("ArWen Nowcast")
                || frame.source_label.starts_with("FlashDA")
                || frame.source_label.starts_with("FLASHDA")
            {
                return Self::Nowcast;
            }
            if frame.is_arwen_model() || frame.source_label.starts_with("ARWEN") {
                return Self::Forecast;
            }
            if state.comparing() || frame.source_label == "LIVE" {
                return Self::Observed;
            }
        }
        if state.feed_mode != DataFeedMode::ArwenSim {
            Self::Observed
        } else if state.arwen_config.launch_mode == rs_core::ArwenLaunchMode::FlashDaNowcast {
            Self::Nowcast
        } else {
            Self::Forecast
        }
    }

    fn accent(self) -> Color32 {
        match self {
            Self::Observed => SKY,
            Self::Forecast => ACCENT_AMBER,
            Self::Nowcast => ACCENT_EMERALD,
        }
    }

    fn tick_color(self) -> Color32 {
        match self {
            Self::Observed => ACCENT_EMERALD,
            Self::Nowcast => ACCENT_AMBER,
            Self::Forecast => ACCENT_CYAN,
        }
    }
}

const MAX_TICKS: usize = 48;

// The host publishes all valid times but only the displayed frame's source.
// Remember sampled leads as they play, including individual WRF replacements.
#[derive(Clone)]
struct TickSources {
    times: std::sync::Weak<Vec<DateTime<Utc>>>,
    samples: [Option<(usize, TimelineSource)>; MAX_TICKS],
}

fn paint_keyframes(
    ui: &Ui,
    track: Rect,
    count: usize,
    current: usize,
    source: TimelineSource,
    x_at: impl Fn(usize) -> f32,
) {
    let p = ui.painter();
    let scale = p.pixels_per_point();
    let ticks = count
        .min(MAX_TICKS)
        .min(1 + (track.width() * scale / 4.0) as usize);
    let intervals = (ticks - 1).max(1);
    // Sample actual frame indices, including both endpoints, without walking the ring.
    let frame_at = |slot: usize| (slot * (count - 1) + intervals / 2) / intervals;
    let colors = ui.data_mut(|data| {
        let mut colors = [source; MAX_TICKS];
        let Some(times) = data
            .get_temp::<Arc<Vec<DateTime<Utc>>>>(Id::new("hud_frame_times"))
            .filter(|times| times.len() == count)
        else {
            return colors;
        };
        let times = Arc::downgrade(&times);
        let cache = data.get_temp_mut_or_insert_with(Id::new("hud_tick_sources"), || TickSources {
            times: times.clone(),
            samples: [None; MAX_TICKS],
        });
        if !cache.times.ptr_eq(&times) {
            cache.times = times;
            cache.samples.fill(None);
        }
        for (slot, color) in colors[..ticks].iter_mut().enumerate() {
            let idx = frame_at(slot);
            if idx == current {
                cache.samples[slot] = Some((idx, source));
            } else if let Some((saved, known)) = cache.samples[slot]
                && saved == idx
            {
                *color = known;
            }
        }
        colors
    });
    let y = track.center().y;
    for (slot, source) in colors[..ticks].iter().enumerate() {
        let major = slot.is_multiple_of(5) || slot == ticks - 1;
        let h = if major { 5.0 } else { 3.0 };
        let ink = source
            .tick_color()
            .gamma_multiply(if major { 0.72 } else { 0.48 });
        p.vline(
            x_at(frame_at(slot)).round_to_pixel_center(scale),
            (y - h).round_to_pixels(scale)..=(y + h).round_to_pixels(scale),
            Stroke::new(scale.recip(), ink),
        );
    }
}

fn preview_time(
    ui: &Ui,
    cctx: &ChromeContext<'_>,
    current: usize,
    hovered: usize,
) -> Option<DateTime<Utc>> {
    if hovered == current {
        return cctx.frame.map(|f| f.timestamp_utc);
    }
    // Cadence varies across scans. Never infer valid time from playback FPS.
    let times = ui.data(|d| d.get_temp::<Arc<Vec<DateTime<Utc>>>>(Id::new("hud_frame_times")))?;
    if times.len() != cctx.frame_count
        || times.get(current).copied() != cctx.frame.map(|f| f.timestamp_utc)
    {
        return None;
    }
    times.get(hovered).copied()
}

fn paint_frame_preview(
    ui: &Ui,
    cctx: &ChromeContext<'_>,
    current: usize,
    hovered: usize,
    anchor: egui::Pos2,
    accent: Color32,
) {
    let time = preview_time(ui, cctx, current, hovered);
    let offset = if let (Some(time), Some(frame)) = (time, cctx.frame) {
        // Nowcast labels carry the actual lead at the displayed valid time.
        let lead = frame
            .source_label
            .strip_prefix("ArWen Nowcast +")
            .and_then(|s| s.strip_suffix('m'))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or_default();
        let delta = (time - frame.timestamp_utc).num_seconds() + i64::from(lead) * 60;
        if delta % 60 == 0 {
            format!("{:+}m", delta / 60)
        } else {
            let sign = if delta < 0 { '-' } else { '+' };
            let seconds = delta.unsigned_abs();
            format!(
                "{sign}{:02}:{:02}:{:02}",
                seconds / 3600,
                seconds / 60 % 60,
                seconds % 60
            )
        }
    } else {
        let delta = hovered as i64 - current as i64;
        let unit = if delta.abs() == 1 { "frame" } else { "frames" };
        format!("{delta:+} {unit}")
    };
    // A paint-only layer follows the pointer immediately, even while dragging.
    let p = ui.ctx().layer_painter(egui::LayerId::new(
        egui::Order::Tooltip,
        ui.id().with("frame_preview"),
    ));
    let mut labels = [
        Some(p.layout_no_wrap(
            format!("Frame {} / {}", hovered + 1, cctx.frame_count),
            FontId::monospace(11.5),
            TEXT_PRIMARY,
        )),
        time.map(|time| {
            p.layout_no_wrap(
                time.format("%H:%M:%SZ").to_string(),
                FontId::monospace(11.5),
                TEXT_SECONDARY,
            )
        }),
        Some(p.layout_no_wrap(offset, FontId::monospace(11.5), accent)),
    ];
    let bounds = transport_bounds(ui.ctx()).shrink(6.0);
    let mut width = labels
        .iter()
        .flatten()
        .map(|g| g.size().x + 12.0)
        .sum::<f32>()
        + 12.0;
    if width > bounds.width()
        && time.is_some()
        && let Some(label) = labels[0].take()
    {
        width -= label.size().x + 12.0;
    }
    let size = vec2(width, 30.0);
    if bounds.width() < width || bounds.height() < size.y {
        return;
    }
    let center = bounds
        .shrink2(size * 0.5)
        .clamp(anchor - vec2(0.0, size.y * 0.5));
    let pill = Rect::from_center_size(center, size);
    paint_glass_panel(&p, pill, 15.0, true);
    p.rect_stroke(
        pill,
        15.0,
        Stroke::new(1.0, accent.gamma_multiply(0.45)),
        StrokeKind::Inside,
    );
    let mut x = pill.left() + 12.0;
    for label in labels.into_iter().flatten() {
        let size = label.size();
        p.galley(pos2(x, pill.center().y - size.y * 0.5), label, TEXT_PRIMARY);
        x += size.x + 12.0;
    }
}

fn scrubber(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    let last = cctx.frame_count.saturating_sub(1);
    let current = state.current_frame_idx.min(last);
    let sense = if last > 0 {
        Sense::click_and_drag()
    } else {
        Sense::hover()
    };
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width().max(20.0), 30.0), sense);
    response.widget_info(|| WidgetInfo::slider(last > 0, current as f64, "Radar frame"));
    let track = rect.shrink2(vec2(7.0, 12.0));
    let source = TimelineSource::for_frame(state, cctx.frame);
    let accent = source.accent();
    let y = track.center().y;
    let x_at = |i: usize| egui::lerp(track.x_range(), i as f32 / last.max(1) as f32);
    if cctx.frame_count > 0
        && (response.hovered()
            || response.dragged()
            || response.drag_stopped()
            || response.clicked())
        && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
    {
        let idx =
            (egui::remap_clamp(pos.x, track.x_range(), 0.0..=1.0) * last as f32).round() as usize;
        if last > 0
            && (response.clicked()
                || response.dragged()
                || response.drag_stopped()
                || response.is_pointer_button_down_on())
        {
            state.playing = false;
            if idx != current {
                seek(state, idx, commands);
            }
        }
        let x = track.x_range().clamp(pos.x);
        ui.painter()
            .vline(x, y - 10.0..=y + 10.0, Stroke::new(1.0, accent));
        let gap = if state.loading_progress.is_some() {
            44.0
        } else {
            16.0
        };
        paint_frame_preview(ui, cctx, current, idx, pos2(x, rect.top() - gap), accent);
    }
    let p = ui.painter();
    p.rect(
        track.expand(1.0),
        4.0,
        BG_CANVAS,
        Stroke::new(1.0, GLASS_RIM),
        StrokeKind::Inside,
    );
    if cctx.frame_count == 0 {
        return;
    }
    let x = x_at(state.current_frame_idx.min(last));
    for (width, alpha) in [(9.0, 0.11), (5.0, 0.27), (2.5, 1.0)] {
        p.hline(
            track.left()..=x,
            y,
            Stroke::new(width, accent.gamma_multiply(alpha)),
        );
    }
    paint_keyframes(ui, track, cctx.frame_count, current, source, x_at);
    let thumb = pos2(x, y);
    p.circle_filled(thumb, 9.0, accent.gamma_multiply(0.17));
    p.circle_filled(thumb, if response.dragged() { 7.0 } else { 5.5 }, accent);
    p.circle_filled(thumb, 3.5, TEXT_PRIMARY);
}

fn compact_gpu_name(raw: &str) -> &str {
    let name = raw.trim();
    let name = name
        .strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .unwrap_or(name);
    if name.is_empty() || name.len() > 15 {
        "CUDA"
    } else {
        name
    }
}

fn transport_readouts(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
    stacked: bool,
) {
    let t = cctx.telemetry;
    let gpu = t.cuda_available && state.render_mode == RenderMode::CudaPtx;
    let n = cctx.frame_count;
    let width = n.max(1).ilog10() as usize + 1;
    let current = state.current_frame_idx.saturating_add(1).min(n);
    let count = format!("{current:>width$} / {n}");
    // A right-to-left allocation leaves exactly the residual space for the track.
    if !stacked && ui.available_width() > 460.0 {
        if gpu {
            telemetry_chip(
                ui,
                compact_gpu_name(&t.cuda_device_name),
                &format!("{:.1}ms", t.last_render_us / 1000.0),
                ACCENT_EMERALD,
            );
        } else {
            telemetry_chip(ui, "", "CPU", SKY);
        }
    }
    if !stacked && state.disk_reclaimed_mb > 0.5 && ui.available_width() > 365.0 {
        let mb = state.disk_reclaimed_mb;
        let label = if mb >= 1024.0 {
            format!("C: -{:.1} GB", mb / 1024.0)
        } else {
            format!("C: -{mb:.0} MB")
        };
        if pill_button(ui, &label, true, ACCENT_EMERALD)
            .on_hover_text("Auto-pruned cache · Click to stop any active ArWen run and purge the remaining disk cache")
            .clicked() {
            commands.push(UiCommand::PurgeArwenDiskCache);
        }
    }
    let fps = state.clamped_fps();
    if pill_button(ui, &format!("{fps:.0} fps"), false, SKY)
        .on_hover_text("Cycle 4, 8, 12 and 24 fps")
        .clicked()
    {
        state.playback_fps = FPS_PRESETS
            .into_iter()
            .find(|v| *v > fps)
            .unwrap_or(FPS_PRESETS[0]);
    }
    if stacked && state.comparing() {
        // A toast can leave only 260 points for the second row.
        ui.label(
            RichText::new(count)
                .font(FontId::monospace(11.0))
                .color(SKY),
        );
    } else {
        telemetry_chip(ui, "", &count, SKY);
    }
    if state.comparing() {
        let source = TimelineSource::for_frame(state, cctx.frame);
        let label = match source {
            TimelineSource::Observed => "OBS",
            TimelineSource::Forecast | TimelineSource::Nowcast => "SIM",
        };
        let (rect, response) = ui.allocate_exact_size(vec2(37.0, 18.0), Sense::hover());
        badge_pill(ui.painter(), rect.left_center(), label, source.accent());
        response.on_hover_text("Source of the timeline's UTC clock");
    }
    let utc = cctx.frame.map_or_else(
        || "--:--:--Z".into(),
        |f| f.timestamp_utc.format("%H:%M:%SZ").to_string(),
    );
    let clock = ui.label(
        RichText::new(utc)
            .font(FontId::monospace(13.0))
            .color(TEXT_PRIMARY),
    );
    if let Some(f) = cctx.frame {
        hover_text(clock, || {
            format!(
                "{} · {}",
                f.timestamp_utc.format("%Y-%m-%d %H:%M:%SZ"),
                f.source_label
            )
        });
    }
}

const MIN_TRANSPORT_WIDTH: f32 = 280.0;

fn visible_toasts(memory: &egui::Memory) -> Option<Rect> {
    (0..4usize)
        .filter_map(|slot| {
            let layer =
                egui::LayerId::new(egui::Order::Foreground, Id::new(("system_toast", slot)));
            memory
                .area_rect(layer.id)
                .filter(|_| memory.areas().is_visible(&layer))
        })
        .reduce(Rect::union)
}

fn transport_bounds(ctx: &egui::Context) -> Rect {
    let mut bounds = ctx.content_rect();
    let Some(rect) = ctx.memory(visible_toasts) else {
        return bounds;
    };
    // Every slot shares the same resting edge. The previous area may still
    // be sliding in by up to eight points, or belong to a wider viewport.
    let slots =
        ctx.data(|d| d.get_temp::<crate::layout_engine::HudSlotRects>(Id::new("hud_slot_rects")));
    let right = slots.map_or(rect.left() - 8.0, |s| s.toast_region().left()) - 8.0;
    if right - bounds.left() >= MIN_TRANSPORT_WIDTH {
        bounds.max.x = right;
    } else {
        // At high zoom the controls fit only above the stack.
        bounds.max.y = rect.top();
    }
    bounds
}

// Toast areas are drawn after the transport. A previously dismissed slot can
// reappear without egui's initial invisible sizing pass.
#[derive(Default)]
struct ToastClearance;

impl egui::plugin::Plugin for ToastClearance {
    fn debug_name(&self) -> &'static str {
        "Timeline toast clearance"
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        if ui.ctx().memory(|m| {
            let layer = egui::LayerId::new(egui::Order::Middle, Id::new("hud_transport"));
            m.areas().is_visible(&layer)
                && m.area_rect(layer.id)
                    .zip(visible_toasts(m))
                    .is_some_and(|(bar, cards)| bar.expand(6.0).intersects(cards))
        }) {
            ui.ctx().request_discard("Make room for an incoming toast");
        }
    }
}

/// The host paints the simulation and meso areas between the top HUD and the
/// transport. Move the progress layer and its hit targets together if the
/// centered panel would cover tools at this viewport width.
fn place_sim_progress(ctx: &egui::Context, inspector: bool) {
    let layer = |key| egui::LayerId::new(egui::Order::Foreground, Id::new(key));
    let progress = layer("sim_progress_island");
    let (Some(panel), meso, left, right) = ctx.memory(|m| {
        let visible = |id: egui::LayerId| m.area_rect(id.id).filter(|_| m.areas().is_visible(&id));
        (
            visible(progress),
            visible(layer("meso_analysis_dock")),
            m.area_rect(Id::new("hud_top_left")),
            m.area_rect(Id::new("hud_top_right")),
        )
    }) else {
        return;
    };
    let screen = ctx.content_rect();
    let limit = screen.right() - if inspector { 340.0 } else { 14.0 };
    let mut origin = panel.min;
    if [left, right, meso]
        .into_iter()
        .flatten()
        .any(|r| r.expand(8.0).intersects(panel))
        || panel.right() > limit
    {
        origin.y = screen.top() + 66.0;
        origin.x = origin.x.min(limit - panel.width());
        if let Some(dock) = meso
            && dock
                .expand(8.0)
                .intersects(Rect::from_min_size(origin, panel.size()))
        {
            if dock.right() + 10.0 + panel.width() <= limit {
                origin.x = dock.right() + 10.0;
            } else {
                origin.y = dock.bottom() + 10.0;
            }
        }
    }
    ctx.set_transform_layer(
        progress,
        egui::emath::TSTransform::from_translation(origin - panel.min),
    );
}

/// Bottom-center filmstrip. Playback and seeks use the same state as keyboard navigation.
pub fn draw_bottom_transport(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    place_sim_progress(ui.ctx(), state.show_right_drawer);
    ui.ctx().plugin_or_default::<ToastClearance>();
    let screen = ui.ctx().content_rect();
    let bounds = transport_bounds(ui.ctx());
    let width = (screen.width() - 280.0)
        .min(2.0 * (bounds.right() - screen.center().x))
        .clamp(MIN_TRANSPORT_WIDTH, 740.0);
    let center = screen.center().x.min(bounds.right() - width * 0.5);
    let stacked = width < 460.0;
    let frame = glass_frame(12.0, true).inner_margin(Margin::symmetric(9, 7));
    // Anchor using this pass's rows. Area::anchor uses the previous height,
    // which can put the second row below the viewport when a toast arrives.
    let extra_rows = usize::from(stacked) + usize::from(state.loading_progress.is_some());
    let height = frame.total_margin().sum().y + 30.0 + extra_rows as f32 * (24.0 + 3.0);
    if bounds.height() < height + 14.0 {
        return;
    }
    Area::new(Id::new("hud_transport"))
        .fixed_pos(pos2(center - width * 0.5, bounds.bottom() - 14.0 - height))
        .constrain(false)
        .show(ui.ctx(), |ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing = vec2(5.0, 3.0);
            ui.spacing_mut().interact_size.y = 24.0;
            frame.show(ui, |ui| {
                if let Some((done, total, status)) = &state.loading_progress {
                    ui.horizontal(|ui| {
                        let fraction = *done as f32 / (*total).max(1) as f32;
                        let (rect, _) = ui.allocate_exact_size(
                            vec2(ui.available_width() - 72.0, 18.0),
                            Sense::hover(),
                        );
                        ui.painter().rect_filled(rect, 6.0, BG_CANVAS);
                        let mut filled = rect;
                        filled.max.x = egui::lerp(rect.x_range(), fraction.clamp(0.0, 1.0));
                        ui.painter()
                            .rect_filled(filled, 6.0, SKY.gamma_multiply(0.25));
                        clipped_line(
                            ui,
                            rect.shrink2(vec2(6.0, 0.0)),
                            status,
                            FontId::monospace(11.0),
                            TEXT_PRIMARY,
                        );
                        if pill_button(ui, "Cancel", false, ACCENT_CRIMSON).clicked() {
                            commands.push(UiCommand::CancelLoading);
                        }
                    });
                }
                ui.horizontal(|ui| {
                    let enabled = cctx.frame_count > 1;
                    if transport_button(ui, Transport::Previous, enabled) {
                        state.step_prev(cctx.frame_count);
                        seek(state, state.current_frame_idx, commands);
                    }
                    if transport_button(
                        ui,
                        if state.playing {
                            Transport::Pause
                        } else {
                            Transport::Play
                        },
                        enabled,
                    ) {
                        state.playing = !state.playing;
                    }
                    if transport_button(ui, Transport::Next, enabled) {
                        state.step_next(cctx.frame_count);
                        seek(state, state.current_frame_idx, commands);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if !stacked {
                            transport_readouts(ui, state, cctx, commands, false);
                        }
                        scrubber(ui, state, cctx, commands);
                    });
                });
                if stacked {
                    ui.horizontal(|ui| transport_readouts(ui, state, cctx, commands, true));
                }
            });
        });
}

fn toggle(ui: &mut Ui, label: &str, value: &mut bool) -> Response {
    let response = pill_button(ui, label, *value, SKY);
    if response.clicked() {
        *value = !*value;
    }
    response
}

fn basemap_name(style: BasemapStyle) -> &'static str {
    match style {
        BasemapStyle::OpenFreeMapVector => "Dark Vector",
        BasemapStyle::EsriDarkGray => "Dark Raster",
        BasemapStyle::EsriImagery => "Satellite",
        BasemapStyle::OpenStreetMapDark => "OSM Dark",
        BasemapStyle::VectorOnly => "Offline Vector",
    }
}

fn display_settings(
    ui: &mut Ui,
    state: &mut UiState,
    style: &mut BasemapStyle,
    commands: &mut Vec<UiCommand>,
) {
    section_eyebrow(ui, "Display & layout");
    let mut layout = (!state.comparing()).then_some(state.layout);
    let mut layouts = [(None, "Compare"); PaneLayout::ALL.len() + 1];
    for (slot, &pane) in layouts.iter_mut().zip(PaneLayout::ALL) {
        *slot = (Some(pane), pane.label());
    }
    if segmented_control(ui, "layout", &layouts, &mut layout, SKY) {
        if let Some(layout) = layout {
            state.set_layout(layout);
        } else {
            state.toggle_compare_mode();
        }
    }
    if state.comparing() {
        ui.horizontal(|ui| {
            segmented_control(
                ui,
                "compare_mode",
                &[
                    (CompareMode::SideBySide, "Split"),
                    (CompareMode::Swipe, "Swipe"),
                ],
                &mut state.compare_mode,
                SKY,
            );
            if pill_button(ui, "Match NEXRAD", false, SKY)
                .on_hover_text("Load observations for this simulation window")
                .clicked()
            {
                commands.push(UiCommand::FetchMatchingObsForSim);
            }
        });
    }
    if state.pane_count() > 1 {
        let panes = [(0, "P1"), (1, "P2"), (2, "P3"), (3, "P4")];
        let choices = if state.comparing() {
            &[(0, "OBS"), (1, "SIM")][..]
        } else {
            &panes[..state.pane_count()]
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new("Focus").small().color(TEXT_MUTED));
            segmented_control(ui, "active_pane", choices, &mut state.active_pane, SKY);
        });
    }
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("basemap")
            .width(156.0)
            .selected_text(basemap_name(*style))
            .show_ui(ui, |ui| {
                for &candidate in BasemapStyle::all() {
                    if ui
                        .selectable_value(style, candidate, basemap_name(candidate))
                        .clicked()
                    {
                        state.overlays.show_basemap = true;
                    }
                }
                ui.add_enabled(false, egui::Button::selectable(false, "Light"))
                    .on_disabled_hover_text("No light tile layer is installed");
            });
        toggle(ui, "Smoothing", &mut state.smooth_bilinear);
    });
}

fn overlay_settings(ui: &mut Ui, state: &mut UiState) {
    section_eyebrow(ui, "Tactical overlays");
    let overlays = &mut state.overlays;
    for ((left, a), (right, b)) in [
        (
            ("Storm Cones (T)", &mut state.show_storm_cones),
            ("Boundaries", &mut state.show_boundaries),
        ),
        (
            ("Cursor Probe (I)", &mut state.cursor_probe_enabled),
            ("NWS Warnings", &mut overlays.show_warnings),
        ),
        (
            ("MDA/TDS", &mut overlays.show_detections),
            ("mPING", &mut overlays.show_mping),
        ),
        (
            ("Dual-Pol ZDR/TDS", &mut state.show_dualpol_badges),
            ("DA Telemetry (D)", &mut state.da_hud_open),
        ),
        (
            ("Cities & Roads", &mut overlays.show_cities),
            ("Range Rings", &mut overlays.show_range_rings),
        ),
    ] {
        ui.columns(2, |columns| {
            toggle(&mut columns[0], left, a);
            toggle(&mut columns[1], right, b);
        });
    }

    section_eyebrow(ui, "Tactical raster");
    use TacticalRasterLayer::*;
    for row in [
        &[
            (None, "Off"),
            (Some(FlashDaDeltaDbz), "ΔdBZ"),
            (Some(FlashDaDeltaUpdraft), "Δw"),
            (Some(FlashDaSpreadDbz), "Spread"),
            (Some(ProbRefl45), "P(45)"),
        ][..],
        &[
            (Some(ProbUh75), "P(UH75)"),
            (Some(VortTilting), "Tilt"),
            (Some(VortStretching), "Stretch"),
            (Some(TornadogenesisIndex), "TPI"),
        ],
    ] {
        ui.horizontal(|ui| {
            let gap = 4.0;
            ui.spacing_mut().item_spacing.x = gap;
            ui.spacing_mut().button_padding = vec2(3.0, 2.0);
            ui.visuals_mut().widgets.inactive.weak_bg_fill = GLASS_PILL;
            let width = (ui.available_width() + gap) / row.len() as f32 - gap;
            for &(layer, label) in row {
                let selected = state.active_tactical_layer == layer;
                let pill = egui::Button::new(RichText::new(label).size(11.5))
                    .selected(selected)
                    .corner_radius(11.0);
                let response = ui.add_sized([width, 22.0], pill).on_hover_ui(|ui| {
                    match layer {
                        None => ui.label("Hide the tactical raster"),
                        Some(layer) if layer.unit().is_empty() => ui.label(layer.label()),
                        Some(layer) => ui.label(format!("{} ({})", layer.label(), layer.unit())),
                    };
                });
                if response.clicked() {
                    state.active_tactical_layer = layer;
                }
            }
        });
    }
}

fn export_controls(ui: &mut Ui, commands: &mut Vec<UiCommand>) {
    section_eyebrow(ui, "Export & capture");
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.spacing_mut().button_padding = vec2(5.0, 4.0);
        ui.visuals_mut().widgets.inactive.weak_bg_fill = GLASS_PILL;
        for (label, command) in [
            ("Snapshot PNG (Ctrl+P)", UiCommand::ExportSnapshotPng),
            ("5m APNG Loop", UiCommand::ExportNowcastLoopApng),
            ("Run DA Cycle", UiCommand::TriggerRapidDaCycle),
        ] {
            let pill = egui::Button::new(RichText::new(label).size(11.0)).corner_radius(12.0);
            if ui.add(pill).clicked() {
                commands.push(command);
            }
        }
    });
}

fn median_latency(samples: &[f32]) -> Option<f32> {
    // The host's rolling window fits on the stack. Preserve longer histories
    // from other publishers and keep the original plot in chronological order.
    let mut window = [0.0; crate::RENDER_HISTORY_LEN];
    let mut overflow;
    let scratch = if samples.len() <= window.len() {
        &mut window[..]
    } else {
        overflow = vec![0.0; samples.len()];
        &mut overflow[..]
    };
    let mut n = 0;
    for &ms in samples {
        if ms.is_finite() && ms >= 0.0 {
            scratch[n] = ms;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let (lower, &mut middle, _) = scratch[..n].select_nth_unstable_by(n / 2, f32::total_cmp);
    if n.is_multiple_of(2) {
        Some(middle.midpoint(lower.iter().copied().fold(0.0, f32::max)))
    } else {
        Some(middle)
    }
}

fn render_latency(ui: &mut Ui, state: &mut UiState, t: &BackendTelemetry) {
    let history: Option<Arc<Vec<f32>>> = ui
        .ctx()
        .data(|d| d.get_temp(Id::new("render_latency_history_ms")));
    let samples = history.as_deref().map_or(&[][..], Vec::as_slice);
    let median = median_latency(samples);
    let latest = samples
        .iter()
        .rev()
        .copied()
        .find(|ms| ms.is_finite() && *ms >= 0.0)
        .unwrap_or((t.last_render_us / 1000.0) as f32);
    let accent = match median.unwrap_or(latest) {
        ms if ms < 4.0 => ACCENT_EMERALD,
        ms if ms <= 16.0 => ACCENT_AMBER,
        _ => ACCENT_CRIMSON,
    };
    let gpu = t.cuda_available && state.render_mode == RenderMode::CudaPtx;
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), 26.0),
        Layout::right_to_left(Align::Center),
        |ui| {
            if t.cuda_available
                && hover_text(
                    pill_button(ui, if gpu { "Use CPU" } else { "Use GPU" }, false, SKY),
                    || format!("Switch renderer (G)\n{}", t.cuda_device_name),
                )
                .clicked()
            {
                state.toggle_renderer();
            }
            let (label, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
            clipped_line(
                ui,
                label,
                if gpu {
                    format!(
                        "{} PTX · {latest:.2} ms",
                        compact_gpu_name(&t.cuda_device_name)
                    )
                } else {
                    format!("CPU Rayon · {latest:.2} ms")
                },
                FontId::monospace(12.0),
                accent,
            );
        },
    );
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 42.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    p.rect(
        rect,
        7.0,
        BG_CANVAS,
        Stroke::new(1.0, GLASS_RIM),
        StrokeKind::Inside,
    );
    if let Some(ms) = median {
        paint_sparkline(p, rect, samples, accent, 62);
        hover_text(response, || {
            format!("Median render time · {ms:.2} ms\n{} samples", samples.len())
        });
    } else {
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Waiting for render history",
            FontId::proportional(11.5),
            TEXT_MUTED,
        );
    }
}

fn engine_telemetry(ui: &mut Ui, state: &mut UiState, cctx: &ChromeContext<'_>) {
    section_eyebrow(ui, "Engine telemetry");
    let t = cctx.telemetry;
    render_latency(ui, state, t);
    if t.cuda_available {
        let used = t.vram_total_mb.saturating_sub(t.vram_free_mb) as f64 / 1024.0;
        let total = t.vram_total_mb as f64 / 1024.0;
        kv_row(
            ui,
            "VRAM",
            &format!("{used:.1} / {total:.1} GB"),
            ACCENT_EMERALD,
        );
    }
    kv_row(
        ui,
        "Frame RAM",
        &format!("{:.1} MB", cctx.ram_bytes as f64 / 1048576.0),
        TEXT_SECONDARY,
    );
    if let Some(da) =
        ui.data(|d| d.get_temp::<rs_core::FlashDaTelemetry>(Id::new("flash_da_telemetry")))
        && (da.active || da.total_da_ms > 0.0)
    {
        telemetry_chip(
            ui,
            "FlashDA RMS",
            &format!("{:.1} → {:.1} dBZ", da.bg_refl_rms_dbz, da.an_refl_rms_dbz),
            if da.active {
                ACCENT_AMBER
            } else {
                ACCENT_EMERALD
            },
        );
    }
    if let Some(status) = &state.barnes_status {
        ui.add(egui::Label::new(mono_readout(status, ACCENT_EMERALD)).truncate())
            .on_hover_text(status);
    }
    if let Some(error) = &t.last_error {
        ui.add(egui::Label::new(RichText::new(error).small().color(ACCENT_CRIMSON)).truncate())
            .on_hover_text(error);
    }
}

fn warning_card(ui: &mut Ui, alert: &WeatherAlert, state: &mut UiState) {
    let (title, accent) = match alert.kind {
        AlertKind::TornadoWarning => ("Tornado Warning", ACCENT_WARN_TOR),
        AlertKind::SevereThunderstormWarning => ("Severe Thunderstorm Warning", ACCENT_WARN_SVR),
        _ => return,
    };
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::click());
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, title));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        paint_glass_panel(p, rect, RADIUS_CHIP, response.hovered());
        p.rect_filled(
            Rect::from_min_size(rect.min + vec2(5.0, 7.0), vec2(3.0, 34.0)),
            1.5,
            accent,
        );
        let line = rect.shrink2(vec2(14.0, 0.0));
        clipped_line(
            ui,
            line.translate(vec2(0.0, -9.0)),
            title,
            FontId::proportional(13.0),
            accent,
        );
        let area = if alert.area_desc.is_empty() {
            &alert.headline
        } else {
            &alert.area_desc
        };
        clipped_line(
            ui,
            line.translate(vec2(0.0, 9.0)),
            area,
            FontId::proportional(11.5),
            TEXT_SECONDARY,
        );
    }
    if response.on_hover_text(&alert.headline).clicked() {
        state.selected_alert_id = Some(alert.id.clone());
    }
}

fn alerts_section(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    section_eyebrow(ui, "Active alerts & detections");
    ui.horizontal(|ui| {
        telemetry_chip(
            ui,
            "NWS",
            &cctx.alert_count.to_string(),
            if cctx.alert_count > 0 {
                ACCENT_CRIMSON
            } else {
                SKY
            },
        );
        telemetry_chip(
            ui,
            "Detections",
            &cctx.detection_count.to_string(),
            ACCENT_AMBER,
        );
        if ui
            .add_enabled_ui(!cctx.alerts_updating, |ui| {
                pill_button(ui, "Refresh", false, SKY)
            })
            .inner
            .clicked()
        {
            commands.push(UiCommand::RefreshWarnings);
        }
    });
    if cctx.alert_count == 0 {
        ui.label(
            RichText::new(if cctx.alerts_updating {
                "Refreshing warnings…"
            } else {
                "No active warnings"
            })
            .small()
            .color(TEXT_MUTED),
        );
        return;
    }
    let alerts = ui.data(|d| d.get_temp::<Arc<Vec<WeatherAlert>>>(Id::new("hud_alerts")));
    let Some(alerts) = alerts.filter(|alerts| alerts.len() == cctx.alert_count) else {
        if pill_button(ui, "Show warnings on map", false, ACCENT_AMBER)
            .on_hover_text("Select a warning polygon on the map to inspect it")
            .clicked()
        {
            state.overlays.show_warnings = true;
        }
        return;
    };
    let count = alerts
        .iter()
        .filter(|a| {
            matches!(
                a.kind,
                AlertKind::TornadoWarning | AlertKind::SevereThunderstormWarning
            )
        })
        .count();
    if count == 0 {
        ui.label(
            RichText::new("No tornado or severe thunderstorm warnings")
                .small()
                .color(TEXT_MUTED),
        );
    } else {
        ScrollArea::vertical()
            .id_salt("warning_cards")
            .max_height(160.0)
            .show_rows(ui, 48.0, count, |ui, rows| {
                // Only two severities are displayed. Visit each in source order
                // and stop at the last visible card instead of sorting every pass.
                let warnings = [
                    AlertKind::TornadoWarning,
                    AlertKind::SevereThunderstormWarning,
                ]
                .into_iter()
                .flat_map(|kind| alerts.iter().filter(move |alert| alert.kind == kind));
                for alert in warnings.skip(rows.start).take(rows.len()) {
                    warning_card(ui, alert, state);
                }
            });
    }
}

// Keep less frequently used processing, data and loop controls reachable without
// turning the default inspector into a wall of switches.
fn advanced_settings(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    ui.collapsing("Radar & map settings", |ui| {
        egui::ComboBox::from_id_salt("products")
            .width(224.0)
            .selected_text(state.active_product().display_name())
            .show_ui(ui, |ui| {
                for &product in Product::ALL {
                    if ui
                        .selectable_label(state.active_product() == product, product.display_name())
                        .clicked()
                    {
                        state.set_active_product(product);
                    }
                }
            });
        ui.horizontal_wrapped(|ui| {
            toggle(ui, "Dealias VEL / SRV", &mut state.dealias_enabled);
            if pill_button(ui, "Ruler", state.ruler.active, SKY).clicked() {
                state.toggle_ruler();
            }
            let o = &mut state.overlays;
            toggle(ui, "States", &mut o.show_us_states);
            toggle(ui, "Radar Sites", &mut o.show_sites);
            toggle(ui, "Colorbar", &mut o.show_colorbar);
            toggle(ui, "Map Tiles", &mut o.show_basemap);
            toggle(ui, "Rotation Tracks", &mut o.show_rotation_tracks);
            toggle(ui, "Cursor HUD", &mut o.show_inspector);
        });
        ui.add(egui::Slider::new(&mut state.radar_opacity, 0.25..=1.0).text("Opacity"));
        ui.horizontal(|ui| {
            ui.small("Storm motion");
            ui.add(
                egui::DragValue::new(&mut state.storm_motion.heading_deg)
                    .range(0.0..=359.0)
                    .suffix("°"),
            );
            ui.add(
                egui::DragValue::new(&mut state.storm_motion.speed_mps)
                    .speed(0.25)
                    .range(0.0..=60.0)
                    .suffix(" m/s"),
            );
        });
        let mut mode = state.view_mode;
        if segmented_control(
            ui,
            "view_mode",
            &[
                (ViewMode::Map2D, "2D"),
                (ViewMode::Split2D3D, "Split"),
                (ViewMode::Volume3D, "3D"),
            ],
            &mut mode,
            SKY,
        ) {
            if mode != ViewMode::Map2D {
                state.set_layout(state.layout);
            }
            state.view_mode = mode;
        }
    });
    ui.collapsing("Playback & data", |ui| {
        ui.horizontal(|ui| {
            segmented_control(
                ui,
                "loop_mode",
                &[(LoopMode::Forward, "Loop"), (LoopMode::Rock, "Rock")],
                &mut state.loop_mode,
                SKY,
            );
            ui.add(
                egui::DragValue::new(&mut state.playback_fps)
                    .range(1.0..=120.0)
                    .suffix(" fps"),
            );
        });
        ui.add_enabled_ui(cctx.frame_count > 0, |ui| {
            ui.horizontal(|ui| {
                if pill_button(ui, "First", false, SKY).clicked() {
                    seek(state, 0, commands);
                }
                if pill_button(ui, "Last", false, SKY).clicked() {
                    seek(state, cctx.frame_count.saturating_sub(1), commands);
                }
                if pill_button(ui, "Export .nc", false, SKY).clicked() {
                    commands.push(UiCommand::ExportCurrentFrameNc);
                }
            });
        });
        ui.horizontal(|ui| {
            if pill_button(ui, "Latest 12", false, SKY).clicked() {
                commands.push(UiCommand::FetchRecentLoop(12));
            }
            let refresh = ui
                .add_enabled_ui(!cctx.mping.is_refreshing(), |ui| {
                    pill_button(ui, "Refresh mPING", false, SKY)
                })
                .inner;
            if hover_text(refresh, || {
                cctx.mping
                    .last_error()
                    .unwrap_or_else(|| format!("{} reports", cctx.mping.reports().len()))
            })
            .clicked()
            {
                commands.push(UiCommand::RefreshMping);
            }
        });
        if cctx.telemetry.cuda_available {
            ui.horizontal(|ui| {
                if pill_button(ui, "Preload VRAM", false, SKY).clicked() {
                    commands.push(UiCommand::PreloadAllToVram);
                }
                if pill_button(ui, "Clear VRAM", false, SKY).clicked() {
                    commands.push(UiCommand::ClearVramCache);
                }
            });
        }
        let edit = ui.add(
            egui::TextEdit::singleline(&mut state.local_path_input)
                .hint_text("NEXRAD Level II folder")
                .desired_width(f32::INFINITY),
        );
        let path = state.local_path_input.trim();
        let load = ui
            .add_enabled_ui(!path.is_empty(), |ui| {
                pill_button(ui, "Load folder", false, SKY)
            })
            .inner;
        if !path.is_empty()
            && (load.clicked()
                || (edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))))
        {
            state.feed_mode = DataFeedMode::Local;
            commands.push(UiCommand::LoadLocalDir(path.to_owned()));
        }
        ui.add(egui::Label::new(RichText::new(&state.status_banner).small()).wrap());
    });
}

/// Scroll the contents within the glass sheet, never the map underneath.
pub fn draw_right_drawer(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &mut ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    let ctx = ui.ctx();
    let slide = ctx.animate_bool_with_time(
        Id::new("right_inspector_slide"),
        state.show_right_drawer,
        0.15,
    );
    if !state.show_right_drawer {
        return;
    }
    let bottom_gap = if state.loading_progress.is_some() {
        166.0
    } else {
        150.0
    };
    let height = (ctx.content_rect().height() - bottom_gap).max(90.0);
    let offset = 32.0 * (1.0 - slide).powi(3);
    Area::new(Id::new("hud_inspector"))
        .anchor(Align2::RIGHT_TOP, vec2(-14.0 + offset, 66.0))
        .constrain(false)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.multiply_opacity(slide);
            ui.set_width(316.0);
            ui.set_max_height(height);
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.spacing_mut().interact_size.y = 22.0;
            let frame = glass_frame(12.0, true);
            let inner = height - frame.total_margin().sum().y;
            frame.show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("inspector_body")
                    .max_height(inner)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        display_settings(ui, state, cctx.basemap_style, commands);
                        ui.separator();
                        overlay_settings(ui, state);
                        export_controls(ui, commands);
                        ui.separator();
                        engine_telemetry(ui, state, cctx);
                        ui.separator();
                        alerts_section(ui, state, cctx, commands);
                        ui.separator();
                        advanced_settings(ui, state, cctx, commands);
                    });
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, Pos2, RawInput};

    struct Hud {
        ctx: Context,
        screen: Rect,
        state: UiState,
        commands: Vec<UiCommand>,
        style: BasemapStyle,
        frame: CompactFrame,
        count: usize,
        telemetry: BackendTelemetry,
        mping: rs_map::MpingManager,
        toasts: crate::toasts::ToastManager,
        sim: bool,
    }

    impl Hud {
        fn new(width: f32) -> Self {
            let ctx = Context::default();
            apply_radarscope_theme(&ctx);
            let sweep = |deg| {
                rs_core::CompactSweep::from_f32_grid(
                    Product::Reflectivity,
                    deg,
                    28.5,
                    2125.0,
                    250.0,
                    &[0.0, 90.0, 180.0, 270.0],
                    &[35.0; 16],
                    None,
                )
            };
            Self {
                ctx,
                screen: Rect::from_min_size(
                    Pos2::ZERO,
                    vec2(width, if width > 1000.0 { 900.0 } else { 620.0 }),
                ),
                state: UiState {
                    feed_mode: DataFeedMode::Live,
                    playback_fps: 12.0,
                    disk_reclaimed_mb: 8294.4,
                    barnes_status: Some("Barnes SFC ready".into()),
                    ..Default::default()
                },
                commands: vec![],
                style: BasemapStyle::VectorOnly,
                frame: CompactFrame {
                    id: 42,
                    site_id: "KTLX".into(),
                    site_lat: 35.33,
                    site_lon: -97.28,
                    site_elev_m: 370.0,
                    timestamp_utc: "2026-05-01T20:16:42Z".parse().unwrap(),
                    source_label: "LIVE".into(),
                    vcp: Some(212),
                    sweeps: vec![sweep(0.5), sweep(1.4)],
                },
                count: 24,
                telemetry: BackendTelemetry {
                    cuda_available: true,
                    cuda_device_name: "NVIDIA GeForce RTX 3080".into(),
                    vram_total_mb: 10240,
                    vram_free_mb: 8900,
                    last_render_us: 200.0,
                    ..Default::default()
                },
                mping: rs_map::MpingManager::new(),
                toasts: Default::default(),
                sim: false,
            }
        }

        fn render(&mut self, events: Vec<Event>) -> FullOutput {
            self.ctx.run_ui(
                RawInput {
                    screen_rect: Some(self.screen),
                    events,
                    ..Default::default()
                },
                |ui| {
                    let mut cctx = ChromeContext {
                        frame: (self.count > 0).then_some(&self.frame),
                        frame_count: self.count,
                        ram_bytes: 128 << 20,
                        telemetry: &self.telemetry,
                        basemap_style: &mut self.style,
                        alert_count: 1,
                        detection_count: 2,
                        alerts_updating: false,
                        arwen_running: true,
                        meso_ready: true,
                        mping: &self.mping,
                    };
                    let map = ui.available_rect_before_wrap();
                    let slots = crate::layout_engine::solve_hud_layout(
                        crate::layout_engine::HudLayoutInput {
                            screen: self.screen,
                            sim_island_active: self.sim,
                            meso_dock_open: self.state.meso_bar_open,
                            right_inspector_open: self.state.show_right_drawer,
                            compare_verify_active: self.state.comparing()
                                && self.state.verify_report.is_some(),
                            rhi_dock_height: 0.0,
                            toasts_count: self.toasts.len(),
                        },
                    );
                    ui.data_mut(|d| d.insert_temp(Id::new("hud_slot_rects"), slots));
                    draw_top_bar(ui, &mut self.state, &cctx, &mut self.commands);
                    if self.sim {
                        let view = crate::sim_progress::SimProgressView {
                            running: true,
                            ..Default::default()
                        };
                        let action =
                            crate::sim_progress::draw_sim_progress_strip(ui, &view, &mut false);
                        self.state.arwen_modal_open |= action.open_studio;
                    }
                    draw_bottom_transport(ui, &mut self.state, &cctx, &mut self.commands);
                    if self.state.show_right_drawer {
                        draw_right_drawer(ui, &mut self.state, &mut cctx, &mut self.commands);
                    }
                    assert_eq!(map, ui.available_rect_before_wrap());
                    crate::toasts::draw_toasts(ui.ctx(), &mut self.toasts, slots.toast_anchor);
                },
            )
        }

        fn settle(&mut self) -> FullOutput {
            // Area measures its contents in an invisible pass before anchoring.
            self.render(vec![]);
            self.render(vec![]);
            self.render(vec![])
        }

        fn area(&self, name: &str) -> Rect {
            self.ctx.memory(|m| m.area_rect(Id::new(name))).unwrap()
        }

        fn assert_toast_clearance(&self) {
            let bar = self.area("hud_transport");
            let slots = self
                .ctx
                .data(|d| {
                    d.get_temp::<crate::layout_engine::HudSlotRects>(Id::new("hud_slot_rects"))
                })
                .unwrap();
            assert!(self.screen.contains_rect(bar), "{bar:?}");
            assert!(!self.toasts.is_empty());
            for slot in 0..self.toasts.len() {
                let card = self
                    .ctx
                    .memory(|m| m.area_rect(Id::new(("system_toast", slot))))
                    .unwrap();
                // Check both the moving card and its final position independently of the clock.
                let resting = card.translate(vec2(slots.toast_anchor.x - card.right(), 0.0));
                assert!(
                    !bar.expand(7.0).intersects(card.union(resting)),
                    "{bar:?} {card:?} {resting:?}"
                );
            }
        }

        fn click_at(&mut self, pos: Pos2) {
            let button = |pressed| Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            self.render(vec![Event::PointerMoved(pos), button(true), button(false)]);
        }

        fn click(&mut self, label: &str) {
            let output = self.settle();
            self.click_at(text_rect(&output, label).center());
        }
    }

    fn text_rect(output: &FullOutput, label: &str) -> Rect {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text().trim() == label => {
                    assert!(!t.galley.elided, "truncated {label}");
                    Some(t.visual_bounding_rect())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {label}"))
    }

    #[test]
    fn islands_fit_and_preserve_the_full_map() {
        for width in [960.0, 1280.0, 1600.0, 2560.0] {
            let mut hud = Hud::new(width);
            hud.state.show_right_drawer = true;
            hud.state.loading_progress = Some((12, 24, "Loading radar data ".repeat(30)));
            hud.count = 6000;
            let out = hud.settle();
            let [left, right, rail, transport, sheet] = [
                "hud_top_left",
                "hud_top_right",
                "hud_product_rail",
                "hud_transport",
                "hud_inspector",
            ]
            .map(|id| hud.area(id));
            let areas = [left, right, rail, transport, sheet];
            for (i, rect) in areas.iter().enumerate() {
                assert!(hud.screen.contains_rect(*rect), "{areas:?}");
                for other in &areas[i + 1..] {
                    assert!(!rect.intersects(*other), "{areas:?}");
                }
            }
            assert_eq!(left.min, pos2(14.0, 12.0));
            assert!(left.right() + 8.0 <= right.left(), "{left:?} {right:?}");
            assert!(right.right_top().distance(pos2(width - 14.0, 12.0)) <= 0.5);
            assert_eq!(rail.width(), 58.0);
            assert_eq!(transport.width(), (width - 280.0).min(740.0));
            assert_eq!(
                transport.center_bottom(),
                hud.screen.center_bottom() - vec2(0.0, 14.0)
            );
            assert_eq!(sheet.width(), 316.0);
            assert_eq!(sheet.right_top(), pos2(width - 14.0, 66.0));
            assert!(sheet.height() <= hud.screen.height() - 150.0);
            for label in [
                "KTLX",
                "Search...",
                "Ctrl+K",
                "Meso",
                "SHARPpy",
                "ArWen",
                "Compare",
                "SFC OI",
                "3D",
                "RHI",
                "Inspector",
                "REF",
                "VEL",
                "SRV",
                "CC",
                "ZDR",
                "KDP",
                "VIL",
                "ET",
                "0.5°",
                "20:16:42Z",
                "1 / 6000",
                "12 fps",
                "C: -8.1 GB",
                "RTX 3080",
                "Cancel",
                "DISPLAY & LAYOUT",
                "Storm Cones (T)",
                "Range Rings",
                "Dual-Pol ZDR/TDS",
                "DA Telemetry (D)",
                "TACTICAL RASTER",
                "P(UH75)",
                "EXPORT & CAPTURE",
                "Snapshot PNG (Ctrl+P)",
                "5m APNG Loop",
                "Run DA Cycle",
            ] {
                let text = text_rect(&out, label);
                assert!(
                    areas.iter().any(|a| a.contains_rect(text)),
                    "{label} at {text:?} outside {areas:?}"
                );
            }
            hud.telemetry = Default::default();
            hud.count = 0;
            hud.state.loading_progress = None;
            let empty = hud.settle();
            for label in ["CPU", "0 / 0", "--:--:--Z"] {
                assert!(
                    hud.area("hud_transport")
                        .contains_rect(text_rect(&empty, label))
                );
            }
        }
    }

    #[test]
    fn da_indicator_tracks_hud_and_completed_cycles_without_crowding_the_dock() {
        for width in [960.0, 1280.0, 1600.0, 2560.0] {
            let mut hud = Hud::new(width);
            let initial = hud.settle();
            assert!(
                !initial
                    .shapes
                    .iter()
                    .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == "DA"))
            );
            assert!(!text_rect(&initial, "Search...").intersects(text_rect(&initial, "Ctrl+K")));
            hud.state.da_hud_open = true;
            hud.click("DA");
            assert!(!hud.state.da_hud_open);
            hud.state.rapid_cycle_metrics.completed_cycles = 1;
            let output = hud.settle();
            let left = hud.area("hud_top_left");
            let right = hud.area("hud_top_right");
            assert!(left.right() + 8.0 <= right.left(), "{left:?} {right:?}");
            assert!(right.contains_rect(text_rect(&output, "DA")));
            assert!(right.contains_rect(text_rect(&output, "Inspector")));
            hud.click("DA");
            assert!(hud.state.da_hud_open);
            hud.state.da_hud_open = false;
            hud.state.rapid_cycle_metrics.completed_cycles = 0;
            hud.state.last_da_increments = Some(Default::default());
            hud.click("DA");
            assert!(hud.state.da_hud_open);
        }
    }

    #[test]
    fn mode_beacon_tracks_source_and_playback_without_crowding_the_dock() {
        let mut hud = Hud::new(960.0);
        hud.ctx.global_style_mut(|style| style.animation_time = 0.0);
        hud.state.da_hud_open = true;
        for (mode, source, label, accent, playing, pulse) in [
            (
                DataFeedMode::Live,
                "LIVE",
                "LIVE",
                ACCENT_EMERALD,
                false,
                true,
            ),
            (
                DataFeedMode::ArwenSim,
                "ArWen Nowcast +5m",
                "FLASHDA",
                ACCENT_AMBER,
                false,
                true,
            ),
            (
                DataFeedMode::ArwenSim,
                "ArWen WRF",
                "ARWEN",
                ACCENT_CYAN,
                false,
                true,
            ),
            (
                DataFeedMode::Archive,
                "OBS",
                "ARCHIVE",
                ACCENT_VIOLET,
                false,
                false,
            ),
            (
                DataFeedMode::Archive,
                "OBS",
                "ARCHIVE",
                ACCENT_VIOLET,
                true,
                true,
            ),
        ] {
            hud.state.feed_mode = mode;
            hud.frame.source_label = source.into();
            hud.state.playing = playing;
            let out = hud.settle();
            let left = hud.area("hud_top_left");
            let right = hud.area("hud_top_right");
            assert!(
                left.right() + 8.0 <= right.left(),
                "{label} {left:?} {right:?}"
            );
            assert!(left.contains_rect(text_rect(&out, label)));
            let core = out
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Circle(c) if left.contains(c.center) && c.fill == accent => Some(c),
                    _ => None,
                })
                .unwrap();
            let halo = out.shapes.iter().any(|s| {
                matches!(&s.shape,
                Shape::Circle(c) if c.center == core.center && c.radius > core.radius)
            });
            assert_eq!(halo, pulse, "{label}");
        }
    }

    #[test]
    fn inspector_glides_into_place_and_accepts_clicks_during_entry() {
        let mut hud = Hud::new(960.0);
        hud.settle();
        let anchor = pos2(hud.screen.right() - 14.0, 66.0);
        for _ in 0..2 {
            hud.state.show_right_drawer = true;
            let out = hud.settle();
            let entering = hud.area("hud_inspector");
            assert!(entering.right() > anchor.x);
            hud.click_at(text_rect(&out, "Stretch").center());
            assert_eq!(
                hud.state.active_tactical_layer,
                Some(TacticalRasterLayer::VortStretching)
            );
            for _ in 0..6 {
                hud.render(vec![]);
            }
            assert_eq!(hud.area("hud_inspector").right_top(), anchor);
            hud.state.active_tactical_layer = None;
            hud.state.show_right_drawer = false;
            hud.render(vec![]);
        }
    }

    #[test]
    fn inspector_selects_all_eight_tactical_layers_and_off() {
        for width in [960.0, 1280.0, 1600.0, 2560.0] {
            let mut hud = Hud::new(width);
            hud.state.show_right_drawer = true;
            let out = hud.settle();
            let sheet = hud.area("hud_inspector");
            let first = text_rect(&out, "Off");
            let second = text_rect(&out, "P(UH75)");
            assert!(first.bottom() < second.top());
            for (label, expected) in [
                ("ΔdBZ", Some(TacticalRasterLayer::FlashDaDeltaDbz)),
                ("Δw", Some(TacticalRasterLayer::FlashDaDeltaUpdraft)),
                ("Spread", Some(TacticalRasterLayer::FlashDaSpreadDbz)),
                ("P(45)", Some(TacticalRasterLayer::ProbRefl45)),
                ("P(UH75)", Some(TacticalRasterLayer::ProbUh75)),
                ("Tilt", Some(TacticalRasterLayer::VortTilting)),
                ("Stretch", Some(TacticalRasterLayer::VortStretching)),
                ("TPI", Some(TacticalRasterLayer::TornadogenesisIndex)),
                ("Off", None),
            ] {
                let rect = text_rect(&out, label);
                assert!(sheet.contains_rect(rect), "{label} at {width}");
                hud.click_at(rect.center());
                assert_eq!(
                    hud.state.active_tactical_layer, expected,
                    "{label} at {width}"
                );
            }
        }
    }

    #[test]
    fn inspector_toggles_overlays_and_dispatches_capture_actions() {
        let mut hud = Hud::new(960.0);
        hud.state.show_right_drawer = true;
        let badges = hud.state.show_dualpol_badges;
        hud.click("Dual-Pol ZDR/TDS");
        assert_ne!(hud.state.show_dualpol_badges, badges);
        hud.click("DA Telemetry (D)");
        assert!(hud.state.da_hud_open);
        hud.click("Snapshot PNG (Ctrl+P)");
        hud.click("5m APNG Loop");
        hud.click("Run DA Cycle");
        assert_eq!(
            hud.commands,
            [
                UiCommand::ExportSnapshotPng,
                UiCommand::ExportNowcastLoopApng,
                UiCommand::TriggerRapidDaCycle,
            ]
        );
    }

    #[test]
    fn controls_update_state_and_dispatch_commands() {
        let mut hud = Hud::new(960.0);
        hud.click("KTLX");
        assert!(hud.state.command_palette.open && hud.state.command_palette.focus_requested);
        hud.state.command_palette = Default::default();
        hud.click("Search...");
        assert!(hud.state.command_palette.open && hud.state.command_palette.focus_requested);
        hud.click("Meso");
        assert!(hud.state.meso_bar_open && hud.state.meso.enabled);
        hud.click("SHARPpy");
        hud.click("SFC OI");
        hud.click("C: -8.1 GB");
        hud.click("ArWen");
        assert!(hud.state.arwen_modal_open);
        hud.click("Compare");
        assert!(hud.state.comparing());
        hud.click("Inspector");
        assert!(hud.state.show_right_drawer);
        hud.click("Swipe");
        assert_eq!(hud.state.compare_mode, CompareMode::Swipe);
        hud.click("Match NEXRAD");
        hud.click("Quad");
        assert_eq!(hud.state.layout, PaneLayout::Quad);
        assert!(!hud.state.comparing());
        hud.click("P2");
        hud.click("ZDR");
        assert_eq!(
            hud.state.pane_products[1],
            Product::DifferentialReflectivity
        );
        hud.click("Storm Cones (T)");
        assert!(!hud.state.show_storm_cones);
        hud.click("12 fps");
        hud.click("24 fps");
        hud.click("4 fps");
        hud.click("8 fps");
        assert_eq!(hud.state.playback_fps, 12.0);
        assert_eq!(
            hud.commands,
            [
                UiCommand::OpenSharpPyRs,
                UiCommand::RefreshBarnesSurface,
                UiCommand::PurgeArwenDiskCache,
                UiCommand::FetchMatchingObsForSim
            ]
        );
    }

    #[test]
    fn active_simulation_keeps_controls_clear_and_clickable() {
        let mut hud = Hud::new(960.0);
        hud.state.show_right_drawer = true;
        hud.sim = true;
        let output = hud.settle();
        let layer = egui::LayerId::new(egui::Order::Foreground, Id::new("sim_progress_island"));
        let panel = hud.ctx.layer_transform_to_global(layer).unwrap_or_default()
            * hud.area("sim_progress_island");
        for id in [
            "hud_top_left",
            "hud_top_right",
            "hud_product_rail",
            "hud_inspector",
        ] {
            assert!(!panel.intersects(hud.area(id)), "{panel:?} overlaps {id}");
        }
        let studio = text_rect(&output, "Studio").center();
        assert!(panel.contains(studio));
        hud.click_at(studio);
        assert!(hud.state.arwen_modal_open);
    }

    #[test]
    fn rail_refreshes_when_frame_or_source_product_changes() {
        let mut hud = Hud::new(1600.0);
        hud.state.target_tilt_deg = 1.3;
        text_rect(&hud.settle(), "1.4°");
        hud.frame.id += 1;
        hud.frame.sweeps.pop();
        text_rect(&hud.settle(), "0.5°");
        hud.state.set_active_product(Product::Velocity);
        text_rect(&hud.settle(), "1.3°");
    }

    #[test]
    fn product_steps_follow_real_sweeps_and_views_toggle() {
        let mut hud = Hud::new(1600.0);
        let output = hud.settle();
        let tilt = text_rect(&output, "0.5°").center();
        hud.click_at(tilt - vec2(0.0, 22.0));
        assert_eq!(hud.state.target_tilt_deg, 1.4);
        let tilt = text_rect(&hud.settle(), "1.4°").center();
        hud.click_at(tilt + vec2(0.0, 22.0));
        assert_eq!(hud.state.target_tilt_deg, 0.5);
        hud.click("VIL");
        text_rect(&hud.settle(), "ALL");
        hud.click("3D");
        assert_eq!(hud.state.view_mode, ViewMode::Volume3D);
        hud.click("3D");
        assert_eq!(hud.state.view_mode, ViewMode::Map2D);
        hud.click("RHI");
        assert!(hud.state.rhi_open && hud.state.rhi_drawing);
        hud.click("RHI");
        assert!(!hud.state.rhi_open && !hud.state.rhi_drawing);
        hud.click("ARCHIVE");
        assert!(hud.state.archive_modal.open);
        hud.click("LIVE");
        assert_eq!(hud.commands, [UiCommand::FetchLiveNow]);
    }

    #[test]
    fn timeline_matches_the_displayed_source_in_compare() {
        let mut hud = Hud::new(960.0);
        // Inspect full-opacity colors independently of the area fade-in.
        hud.ctx.global_style_mut(|style| style.animation_time = 0.0);
        hud.state.toggle_compare_mode();
        hud.state.current_frame_idx = 12;
        for (source, badge, accent) in [
            ("LIVE", "OBS", SKY),
            ("ArWen Nowcast +15m", "SIM", ACCENT_EMERALD),
            ("ArWen WRF", "SIM", ACCENT_AMBER),
        ] {
            hud.frame.source_label = source.into();
            let out = hud.settle();
            let clock = text_rect(&out, "20:16:42Z");
            let tag = text_rect(&out, badge);
            assert!(hud.area("hud_transport").contains_rect(tag));
            assert!(tag.left() > clock.right() && tag.left() - clock.right() < 22.0);
            assert!(out.shapes.iter().any(|s| matches!(&s.shape,
                Shape::Circle(c) if c.radius == 5.5 && c.fill == accent)));
            assert!(out.shapes.iter().any(|s| matches!(&s.shape,
                Shape::LineSegment { stroke, .. } if stroke.width == 2.5 && stroke.color == accent)));
        }
        hud.count = 6000;
        hud.state.current_frame_idx = 5999;
        hud.toasts.push_info("Frames ready");
        let out = hud.settle();
        let transport = hud.area("hud_transport");
        hud.assert_toast_clearance();
        for label in ["6000 / 6000", "SIM", "20:16:42Z", "12 fps"] {
            assert!(transport.contains_rect(text_rect(&out, label)), "{label}");
        }
    }

    #[test]
    fn latency_median_skips_invalid_values_and_includes_long_histories() {
        assert_eq!(median_latency(&[f32::NAN, -1.0, f32::INFINITY]), None);
        assert_eq!(
            median_latency(&[9.0, 2.0, -1.0, 4.0, 0.0, f32::NAN]),
            Some(3.0)
        );
        let history: Vec<_> = (0..=crate::RENDER_HISTORY_LEN)
            .rev()
            .map(|i| i as f32)
            .collect();
        assert_eq!(
            median_latency(&history),
            Some(crate::RENDER_HISTORY_LEN as f32 * 0.5)
        );
    }

    #[test]
    fn inspector_plots_history_in_order_and_colors_by_median() {
        let mut hud = Hud::new(1280.0);
        hud.ctx.global_style_mut(|style| style.animation_time = 0.0);
        hud.state.show_right_drawer = true;
        text_rect(&hud.settle(), "Waiting for render history");
        for (samples, accent) in [
            (vec![20.0_f32, 1.0, 0.21], ACCENT_EMERALD),
            (vec![5.0, 3.0], ACCENT_AMBER),
            (vec![16.0, 20.0, 0.21], ACCENT_AMBER),
            (vec![17.0, 20.0, 0.21], ACCENT_CRIMSON),
        ] {
            let latest = *samples.last().unwrap();
            hud.ctx.data_mut(|d| {
                d.insert_temp(Id::new("render_latency_history_ms"), Arc::new(samples))
            });
            let out = hud.settle();
            let label = text_rect(&out, &format!("RTX 3080 PTX · {latest:.2} ms"));
            let plot = out
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Rect(r) if r.rect.height() == 42.0 && r.fill == BG_CANVAS => {
                        Some(r.rect)
                    }
                    _ => None,
                })
                .unwrap();
            assert!(hud.area("hud_inspector").contains_rect(plot));
            assert!(plot.top() > label.bottom());
            assert!(out.shapes.iter().any(|s| matches!(&s.shape,
                Shape::Circle(c) if c.fill == accent && c.center.distance(plot.shrink(3.5).right_bottom()) < 0.5)));
        }
        hud.click("Use CPU");
        text_rect(&hud.settle(), "CPU Rayon · 0.21 ms");
        assert_eq!(hud.state.render_mode, RenderMode::CpuRayon);
    }

    fn scrub_track(output: &FullOutput) -> Rect {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Rect(r) if r.rect.height() == 8.0 && r.rect.width() > 100.0 => {
                    Some(r.rect.shrink(1.0))
                }
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn timeline_ticks_follow_mixed_sources_and_bound_large_loops() {
        let mut hud = Hud::new(1600.0);
        hud.ctx.global_style_mut(|style| style.animation_time = 0.0);
        let ticks = |out: &FullOutput| {
            let track = scrub_track(out);
            out.shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::LineSegment {
                        points: [a, b],
                        stroke,
                    } if a.x == b.x
                        && a.y < track.center().y
                        && b.y > track.center().y
                        && stroke.width == out.pixels_per_point.recip() =>
                    {
                        Some((a.x, stroke.color))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        hud.count = 3;
        let start = hud.frame.timestamp_utc;
        let times = Arc::new(vec![
            start,
            start + chrono::Duration::minutes(5),
            start + chrono::Duration::minutes(10),
        ]);
        hud.ctx
            .data_mut(|d| d.insert_temp(Id::new("hud_frame_times"), times.clone()));
        for (i, label) in ["LIVE", "ArWen Nowcast +5m", "ArWen WRF"]
            .into_iter()
            .enumerate()
        {
            hud.state.current_frame_idx = i;
            hud.frame.source_label = label.into();
            hud.frame.timestamp_utc = times[i];
            hud.settle();
        }
        let mixed = ticks(&hud.render(vec![]));
        assert_eq!(mixed.len(), 3);
        assert_eq!(mixed[0].1, ACCENT_EMERALD.gamma_multiply(0.72));
        assert_eq!(mixed[1].1, ACCENT_AMBER.gamma_multiply(0.48));
        assert_eq!(mixed[2].1, ACCENT_CYAN.gamma_multiply(0.72));
        for count in [1, 48, 49, 6000] {
            hud.count = count;
            let out = hud.settle();
            let track = scrub_track(&out);
            let marks = ticks(&out);
            assert_eq!(marks.len(), count.min(48));
            assert!(marks.windows(2).all(|pair| pair[1].0 > pair[0].0));
            assert!((marks[0].0 - track.left()).abs() <= 0.5);
            if count > 1 {
                assert!((marks.last().unwrap().0 - track.right()).abs() <= 0.5);
            }
        }
    }

    #[test]
    fn timeline_preview_clamps_at_the_right_edge_and_keeps_the_nowcast_lead() {
        let mut hud = Hud::new(360.0);
        hud.screen = hud.screen.translate(vec2(25.0, 11.0));
        hud.count = 2;
        hud.frame.source_label = "ArWen Nowcast +5m".into();
        let start = hud.frame.timestamp_utc;
        hud.ctx.data_mut(|d| {
            d.insert_temp(
                Id::new("hud_frame_times"),
                Arc::new(vec![start, start + chrono::Duration::minutes(10)]),
            )
        });
        let track = scrub_track(&hud.settle());
        hud.render(vec![Event::PointerMoved(track.right_center())]);
        let preview = hud.render(vec![]);
        for label in ["Frame 2 / 2", "20:26:42Z", "+15m"] {
            assert!(
                hud.screen
                    .shrink(12.0)
                    .contains_rect(text_rect(&preview, label))
            );
        }
    }

    #[test]
    fn timeline_clears_returning_toasts_and_stacked_details_on_resize() {
        let mut hud = Hud::new(1280.0);
        hud.settle();
        hud.toasts.push_info("Ready");
        hud.settle();
        hud.toasts = Default::default();
        hud.settle();
        hud.state.loading_progress = Some((1, 2, "Loading".into()));
        for i in 0..4 {
            hud.toasts.push(
                crate::toasts::ToastKind::Warn,
                format!("Warning {i}"),
                Some("Detail".into()),
            );
        }
        for width in [960.0, 1280.0, 800.0, 480.0, 1600.0] {
            hud.screen.max.x = width;
            hud.render(vec![]);
            hud.assert_toast_clearance();
        }
    }

    #[test]
    fn timeline_seeks_pauses_and_avoids_visible_toasts() {
        let mut hud = Hud::new(960.0);
        hud.count = 3;
        let start = hud.frame.timestamp_utc;
        hud.ctx.data_mut(|d| {
            d.insert_temp(
                Id::new("hud_frame_times"),
                Arc::new(vec![
                    start,
                    start + chrono::Duration::seconds(83),
                    start + chrono::Duration::seconds(337),
                ]),
            )
        });
        let output = hud.settle();
        let start_pos = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Circle(c) if c.radius == 5.5 => Some(c.center),
                _ => None,
            })
            .unwrap();
        let end_pos = scrub_track(&output).right_center();
        assert!(end_pos.x - start_pos.x > 100.0);
        let middle = start_pos.lerp(end_pos, 0.5);
        hud.render(vec![Event::PointerMoved(middle)]);
        let preview = hud.render(vec![]);
        let index = text_rect(&preview, "Frame 2 / 3");
        let offset = text_rect(&preview, "+00:01:23");
        assert!(index.union(offset).bottom() < hud.area("hud_transport").top());
        assert!((index.union(offset).center().x - middle.x).abs() < 2.0);
        text_rect(&preview, "20:18:05Z");
        hud.state.playing = true;
        hud.click_at(middle);
        assert_eq!(hud.state.current_frame_idx, 1);
        assert!(!hud.state.playing);
        assert_eq!(hud.commands, [UiCommand::JumpToFrame(1)]);
        let press = |pos, pressed| Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        hud.render(vec![press(middle, true)]);
        let beyond = end_pos + vec2(32.0, 0.0);
        hud.render(vec![Event::PointerMoved(beyond)]);
        hud.render(vec![press(beyond, false)]);
        assert_eq!(hud.state.current_frame_idx, 2);
        assert_eq!(
            hud.commands,
            [UiCommand::JumpToFrame(1), UiCommand::JumpToFrame(2)]
        );
        hud.toasts.push_info("Frames ready");
        hud.render(vec![]);
        hud.render(vec![]);
        let transport = hud.area("hud_transport");
        hud.assert_toast_clearance();
        assert_eq!(transport.center().x, hud.screen.center().x);
    }

    #[test]
    fn warning_card_opens_matching_alert_and_da_shows_real_rms() {
        let mut hud = Hud::new(1600.0);
        hud.state.show_right_drawer = true;
        let warning = WeatherAlert {
            id: "warn-7".into(),
            kind: AlertKind::TornadoWarning,
            event: "Tornado Warning".into(),
            headline: "Tornado Warning".into(),
            area_desc: "Cleveland County".into(),
            description: String::new(),
            expires_utc: None,
            polygons: vec![],
            bbox: (0.0, 0.0, 0.0, 0.0),
        };
        hud.ctx.data_mut(|d| {
            d.insert_temp(Id::new("hud_alerts"), Arc::new(vec![warning]));
            d.insert_temp(
                Id::new("flash_da_telemetry"),
                rs_core::FlashDaTelemetry {
                    active: true,
                    total_da_ms: 4800.0,
                    bg_refl_rms_dbz: 12.3,
                    an_refl_rms_dbz: 6.7,
                    ..Default::default()
                },
            );
        });
        let output = hud.settle();
        text_rect(&output, "12.3 → 6.7 dBZ");
        hud.click("Cleveland County");
        assert_eq!(hud.state.selected_alert_id.as_deref(), Some("warn-7"));
    }
}
