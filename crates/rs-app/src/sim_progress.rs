//! Floating ArWen and FlashDA telemetry, anchored below the top toolbar.

use egui::{
    Align, Align2, Area, Color32, FontId, Id, Layout, Order, Rect, Sense, Stroke, StrokeKind, Ui,
    pos2, vec2,
};

use crate::theme::{
    ACCENT_AMBER as AMBER, ACCENT_CRIMSON as CRIMSON, ACCENT_CYAN as SKY,
    ACCENT_EMERALD as EMERALD, GLASS_SPECULAR, TEXT_MUTED as SLATE, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_kit::{
    glass_frame, paint_glass_panel, paint_meter_bar, paint_pulse_dot, pill_button,
};

const MAX_WIDTH: f32 = 520.0;
const RADIUS: f32 = 11.0;
const STEPS: [&str; 5] = ["DOM", "FETCH", "PREP", "DA", "WRF"];
const LOG_LINES: usize = 6;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SimProgressAction {
    pub open_studio: bool,
    pub stop_sim: bool,
    pub toggle_log: bool,
}

/// A frame borrows the messages and log directly from the engine snapshot.
#[derive(Debug, Default)]
pub struct SimProgressView<'a> {
    pub running: bool,
    pub stage: &'a str,
    pub phase: &'a str,
    pub phase_step: u8,
    pub progress_fraction: Option<f32>,
    pub frames_generated: usize,
    pub expected_frames: usize,
    pub sim_lead_minutes: f32,
    pub duration_minutes: f32,
    pub elapsed_secs: f32,
    pub eta_secs: Option<f32>,
    pub current_valid_utc: Option<&'a str>,
    pub tile_streaming: bool,
    pub estimated_vram_gb: f32,
    pub da_active: bool,
    pub da_summary: String,
    pub last_message: &'a str,
    pub recent_log: &'a [String],
}

impl<'a> From<(&'a rs_core::ArwenStatus, f32)> for SimProgressView<'a> {
    fn from((status, duration_hours): (&'a rs_core::ArwenStatus, f32)) -> Self {
        let da = &status.da;
        let bg = da.bg_refl_rms_dbz;
        let analysis = da.an_refl_rms_dbz;
        let seconds = da.total_da_ms / 1000.0;
        let has_rms = bg.is_finite() && bg > 0.0 && analysis.is_finite();
        let da_summary = match (has_rms, seconds.is_finite() && seconds > 0.0) {
            (true, true) => format!("DA: {bg:.1} -> {analysis:.1} dBZ | {seconds:.1}s"),
            (true, false) => format!("DA: {bg:.1} -> {analysis:.1} dBZ"),
            (false, true) => format!("DA: {seconds:.1}s"),
            _ if !da.stage_label.is_empty() => format!("DA: {}", da.stage_label),
            _ if da.active => "DA: active".into(),
            _ => String::new(),
        };
        Self {
            running: status.running,
            stage: &status.stage,
            phase: &status.phase,
            phase_step: status.phase_step,
            progress_fraction: status.progress_fraction,
            frames_generated: status.frames_generated,
            expected_frames: status.expected_frames,
            sim_lead_minutes: status.sim_lead_minutes,
            duration_minutes: duration_hours * 60.0,
            elapsed_secs: status.elapsed_secs,
            eta_secs: status.eta_secs,
            current_valid_utc: status.current_valid_utc.as_deref(),
            tile_streaming: status.tile_streaming_active,
            estimated_vram_gb: status.estimated_vram_gb,
            da_active: da.active,
            da_summary,
            last_message: &status.last_message,
            recent_log: &status.recent_log,
        }
    }
}

pub fn format_duration_clock(secs: f32) -> String {
    if !secs.is_finite() {
        return "--:--".into();
    }
    let seconds = secs as u64;
    let minutes = seconds / 60;
    if minutes >= 60 {
        format!("{}h {:02}m", minutes / 60, minutes % 60)
    } else {
        format!("{minutes:02}:{:02}", seconds % 60)
    }
}

/// Log updates the caller's flag here. The action reports the change to the host.
pub fn draw_sim_progress_strip(
    ui: &mut Ui,
    view: &SimProgressView<'_>,
    log_expanded: &mut bool,
) -> SimProgressAction {
    if !(view.running || view.da_active || view.stage == "error") {
        return SimProgressAction::default();
    }

    let bounds = ui.available_rect_before_wrap();
    let width = (bounds.width() - 16.0).clamp(0.0, MAX_WIDTH);
    Area::new(Id::new("sim_progress_island"))
        .order(Order::Foreground)
        .constrain_to(bounds)
        .anchor(Align2::CENTER_TOP, vec2(0.0, 12.0))
        .default_width(width)
        .show(ui.ctx(), |ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing = vec2(6.0, 5.0);
            let island = glass_frame(RADIUS, true).show(ui, |ui| {
                let action = draw_header(ui, view, log_expanded);
                draw_readouts(ui, view);
                draw_status(ui, view);
                action
            });
            let rect = island.response.rect;
            ui.painter().hline(
                rect.left() + RADIUS..=rect.right() - RADIUS,
                rect.top() + 0.5,
                Stroke::new(1.0, GLASS_SPECULAR),
            );

            let open = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with("log_drawer"),
                *log_expanded,
                0.18,
                egui::emath::easing::cubic_in_out,
            );
            if open > 0.0 {
                draw_log(ui, view.recent_log, open);
            }
            island.inner
        })
        .inner
}

fn draw_header(
    ui: &mut Ui,
    view: &SimProgressView<'_>,
    log_expanded: &mut bool,
) -> SimProgressAction {
    let mut action = SimProgressAction::default();
    let mut wrap = false;
    // Measure the actual pills first so the tracker can move to its own row.
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), 24.0),
        Layout::right_to_left(Align::Center),
        |ui| {
            if view.running {
                action.stop_sim = pill_button(ui, "Stop", true, CRIMSON)
                    .on_hover_text("Stop simulation")
                    .clicked();
            }
            action.open_studio = pill_button(ui, "Studio", false, SKY)
                .on_hover_text("Open ArWen Studio")
                .clicked();
            action.toggle_log = pill_button(ui, "Log", *log_expanded, SKY)
                .on_hover_text("Toggle live log")
                .clicked();
            if action.toggle_log {
                *log_expanded = !*log_expanded;
            }

            let mut space = ui.available_rect_before_wrap();
            let pulse = if view.stage == "error" {
                CRIMSON
            } else if view.da_active || view.phase_step == 5 {
                EMERALD
            } else {
                AMBER
            };
            paint_pulse_dot(
                ui.painter(),
                space.left_center() + vec2(10.0, 0.0),
                3.5,
                pulse,
                ui.input(|i| i.time),
            );
            space.min.x += 24.0;
            space.max.x -= 3.0;
            wrap = space.width() < 218.0;
            if wrap {
                let title = if view.stage == "error" {
                    "Error"
                } else if view.da_active {
                    "FlashDA"
                } else {
                    "ArWen"
                };
                let text = single_line(ui, title, 11.5, pulse, space.width());
                ui.painter().galley(
                    space.left_center() - vec2(0.0, text.size().y / 2.0),
                    text,
                    pulse,
                );
            } else {
                draw_pipeline(ui, view, space);
            }
        },
    );
    if wrap {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
        draw_pipeline(ui, view, rect);
    }
    action
}

fn draw_pipeline(ui: &Ui, view: &SimProgressView<'_>, rect: Rect) {
    let step = if view.da_active && !view.running && view.stage != "error" {
        4
    } else {
        view.phase_step.clamp(1, 5)
    };
    let pitch = (rect.width() + 4.0) / STEPS.len() as f32;
    let painter = ui.painter();
    for (i, name) in STEPS.iter().enumerate() {
        let index = i as u8 + 1;
        let active = index == step;
        let color = match index.cmp(&step) {
            std::cmp::Ordering::Less => EMERALD,
            std::cmp::Ordering::Equal if view.stage == "error" => CRIMSON,
            std::cmp::Ordering::Equal => SKY,
            std::cmp::Ordering::Greater => SLATE,
        };
        let x = rect.left() + (i as f32 + 0.5) * pitch - 2.0;
        let pill = Rect::from_center_size(pos2(x, rect.center().y), vec2(pitch - 4.0, 19.0));
        if active {
            painter.rect_filled(pill.expand(2.0), 12, color.gamma_multiply_u8(30));
        }
        painter.rect(
            pill,
            10,
            color.gamma_multiply_u8(if active { 42 } else { 22 }),
            Stroke::new(1.0, color.gamma_multiply_u8(if active { 190 } else { 48 })),
            StrokeKind::Inside,
        );
        let text = single_line(ui, name, 11.0, color, pill.width() - 2.0);
        painter.galley(pill.center() - text.size() * 0.5, text, color);
    }
}

fn draw_readouts(ui: &mut Ui, view: &SimProgressView<'_>) {
    let fraction = view
        .progress_fraction
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0));
    let percent = fraction.map_or_else(|| "--%".into(), |f| format!("{:.0}%", f * 100.0));
    let eta = view
        .eta_secs
        .map_or_else(|| "--:--".into(), format_duration_clock);
    let accent = if view.stage == "error" { CRIMSON } else { SKY };
    let (mut rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), 17.0), Sense::hover());
    let small = rect.width() < 340.0;
    let size = if small { 10.5 } else { 11.5 };
    let gap = if small { 7.0 } else { 13.0 };
    for (value, color) in [
        (format!("ETA {eta}"), TEXT_SECONDARY),
        (format!("+{:.0}m", view.sim_lead_minutes), TEXT_PRIMARY),
        (
            format!("{}/{}", view.frames_generated, view.expected_frames),
            TEXT_PRIMARY,
        ),
        (percent, accent),
    ] {
        let text = single_line(ui, &value, size, color, rect.width());
        let pos = rect.right_center() - vec2(text.size().x, text.size().y * 0.5);
        ui.painter().galley(pos, text, color);
        rect.max.x = pos.x - gap;
    }
    if rect.width() > 4.0 {
        draw_meter(
            ui,
            Rect::from_center_size(rect.center(), vec2(rect.width(), 8.0)),
            fraction,
            accent,
        );
    }
    response.on_hover_ui(|ui| {
        ui.label(view.phase);
        ui.monospace(format!(
            "Elapsed {}   Horizon {:.0}m",
            format_duration_clock(view.elapsed_secs),
            view.duration_minutes
        ));
        if let Some(utc) = view.current_valid_utc.filter(|s| !s.is_empty()) {
            ui.monospace(format!("Valid {utc}"));
        }
        ui.monospace(format!("VRAM {:.1} GB", view.estimated_vram_gb));
        if view.tile_streaming {
            ui.monospace("Tile streaming");
        }
    });
}

fn draw_meter(ui: &Ui, rect: Rect, fraction: Option<f32>, accent: Color32) {
    let painter = ui.painter();
    paint_meter_bar(painter, rect, fraction.unwrap_or_default(), accent, "", "");
    // Bridge the kit's segment dividers with a continuous luminous core.
    let mut fill = rect.shrink(painter.pixels_per_point().recip());
    if let Some(fraction) = fraction {
        fill.set_width(fill.width() * fraction);
    } else if accent != CRIMSON {
        let phase = ui.input(|i| (i.time * 3.0).cos() as f32);
        let width = fill.width();
        fill.min.x += width * 0.4 * (1.0 - phase);
        fill.set_width(width * 0.2);
    } else {
        return;
    }
    if fill.is_positive() {
        painter.rect_filled(fill, 4, accent);
        if fill.width() > 2.0 && fill.height() > 4.0 {
            painter.rect_filled(
                fill.shrink2(vec2(1.0, 2.0)),
                2,
                Color32::from_white_alpha(68),
            );
        }
    }
}

fn draw_status(ui: &mut Ui, view: &SimProgressView<'_>) {
    let message = match (view.last_message, view.phase, view.stage) {
        ("", _, "error") => "Simulation error",
        ("", phase, _) => phase,
        (message, _, _) => message,
    };
    if message.is_empty() && view.da_summary.is_empty() {
        return;
    }
    let (mut row, _) = ui.allocate_exact_size(vec2(ui.available_width(), 19.0), Sense::hover());
    if !view.da_summary.is_empty() {
        let width = if message.is_empty() {
            row.width()
        } else {
            row.width() - 82.0
        };
        let text = single_line(ui, &view.da_summary, 10.5, EMERALD, width - 14.0);
        let mut badge = row;
        badge.min.x = badge.right() - text.size().x - 14.0;
        ui.painter().rect(
            badge,
            10,
            EMERALD.gamma_multiply_u8(26),
            Stroke::new(1.0, EMERALD.gamma_multiply_u8(95)),
            StrokeKind::Inside,
        );
        ui.painter()
            .galley(badge.center() - text.size() * 0.5, text, EMERALD);
        ui.interact(badge, ui.id().with("da"), Sense::hover())
            .on_hover_text(&view.da_summary);
        row.max.x = badge.left() - 8.0;
    }
    if !message.is_empty() && row.is_positive() {
        let color = if view.stage == "error" {
            CRIMSON
        } else {
            TEXT_SECONDARY
        };
        let text = single_line(ui, message, 11.0, color, row.width());
        if text.elided {
            ui.interact(row, ui.id().with("message"), Sense::hover())
                .on_hover_text(message);
        }
        ui.painter().galley(
            row.left_center() - vec2(0.0, text.size().y * 0.5),
            text,
            color,
        );
    }
}

fn single_line(
    ui: &Ui,
    value: &str,
    size: f32,
    color: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job =
        egui::text::LayoutJob::simple_singleline(value.into(), FontId::monospace(size), color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(0.0));
    ui.painter().layout_job(job)
}

fn draw_log(ui: &mut Ui, lines: &[String], open: f32) {
    const ROW: f32 = 15.0;
    let height = (LOG_LINES as f32 * ROW + 14.0) * open;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    paint_glass_panel(ui.painter(), rect, RADIUS, false);
    let clip = rect.shrink2(vec2(11.0, 7.0));
    if !clip.is_positive() {
        return;
    }
    let painter = ui.painter().with_clip_rect(clip);
    let tail = &lines[lines.len().saturating_sub(LOG_LINES)..];
    for (index, line) in tail.iter().enumerate() {
        let y = clip.top() + index as f32 * ROW;
        if y >= clip.bottom() {
            break;
        }
        let row = Rect::from_min_size(pos2(clip.left(), y), vec2(clip.width(), ROW));
        let color = if index + 1 == tail.len() {
            EMERALD
        } else {
            TEXT_SECONDARY
        };
        let text = single_line(ui, line, 11.0, color, row.width());
        if text.elided {
            ui.interact(row.intersect(clip), ui.id().with(index), Sense::hover())
                .on_hover_text(line);
        }
        painter.galley(
            row.left_center() - vec2(0.0, text.size().y * 0.5),
            text,
            color,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Shape};

    fn running() -> rs_core::ArwenStatus {
        rs_core::ArwenStatus {
            running: true,
            stage: "running".into(),
            phase: "FlashDA".into(),
            phase_step: 4,
            progress_fraction: Some(0.42),
            frames_generated: 15,
            expected_frames: 36,
            sim_lead_minutes: 75.0,
            elapsed_secs: 74.0,
            eta_secs: Some(102.0),
            current_valid_utc: Some("2027-01-01T19:15:00Z".into()),
            last_message: "gpuwm updating volume".into(),
            recent_log: (1..=8).map(|n| format!("message {n}")).collect(),
            da: rs_core::FlashDaTelemetry {
                active: true,
                total_da_ms: 4800.0,
                bg_refl_rms_dbz: 14.2,
                an_refl_rms_dbz: 3.1,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[derive(Default)]
    struct Hud {
        ctx: Context,
        expanded: bool,
    }

    impl Hud {
        fn frame(
            &mut self,
            view: &SimProgressView<'_>,
            width: f32,
            events: Vec<Event>,
        ) -> (FullOutput, SimProgressAction) {
            crate::theme::apply_radarscope_theme(&self.ctx);
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 620.0))),
                events,
                ..Default::default()
            };
            let mut action = SimProgressAction::default();
            let output = self.ctx.run_ui(input, |ui| {
                let before = ui.available_rect_before_wrap();
                action = draw_sim_progress_strip(ui, view, &mut self.expanded);
                assert_eq!(ui.available_rect_before_wrap(), before);
            });
            (output, action)
        }

        fn render(&mut self, view: &SimProgressView<'_>, width: f32) -> FullOutput {
            // egui sizes a new Area invisibly before placing it at the anchor.
            self.frame(view, width, vec![]);
            self.frame(view, width, vec![]).0
        }

        fn click(&mut self, view: &SimProgressView<'_>, label: &str) -> SimProgressAction {
            let output = self.render(view, 960.0);
            let pos = text(&output, label).visual_bounding_rect().center();
            let button = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            self.frame(
                view,
                960.0,
                vec![Event::PointerMoved(pos), button(true), button(false)],
            )
            .1
        }
    }

    fn labels(output: &FullOutput) -> impl Iterator<Item = &egui::epaint::TextShape> {
        output.shapes.iter().filter_map(|s| match &s.shape {
            Shape::Text(t) => Some(t),
            _ => None,
        })
    }

    fn text<'a>(output: &'a FullOutput, label: &str) -> &'a egui::epaint::TextShape {
        labels(output)
            .find(|t| t.galley.text() == label)
            .unwrap_or_else(|| panic!("missing {label}"))
    }

    fn area_rect(hud: &Hud) -> Rect {
        hud.ctx
            .memory(|m| m.area_rect(Id::new("sim_progress_island")).unwrap())
    }

    fn assert_pulse(output: &FullOutput, color: Color32) {
        assert!(
            output.shapes.iter().any(
                |s| matches!(&s.shape, Shape::Circle(c) if c.fill == color && c.radius == 3.5)
            )
        );
    }

    #[test]
    fn idle_and_done_hide_even_an_open_drawer() {
        let mut hud = Hud {
            expanded: true,
            ..Default::default()
        };
        let mut status = running();
        hud.render(&SimProgressView::from((&status, 3.0)), 960.0);
        status.running = false;
        status.da.active = false;
        for stage in ["idle", "done", "stopped"] {
            status.stage = stage.into();
            let (output, action) = hud.frame(&SimProgressView::from((&status, 3.0)), 960.0, vec![]);
            assert_eq!(action, SimProgressAction::default());
            assert_eq!(labels(&output).count(), 0);
        }
    }

    #[test]
    fn flash_da_alone_and_failures_are_visible() {
        let mut hud = Hud::default();
        let mut view = SimProgressView {
            da_active: true,
            ..Default::default()
        };
        // Wait for the Area's fade-in before checking the core's exact color.
        for _ in 0..12 {
            hud.frame(&view, 960.0, vec![]);
        }
        let output = hud.render(&view, 960.0);
        assert_eq!(text(&output, "DA").galley.job.sections[0].format.color, SKY);
        assert_pulse(&output, EMERALD);
        view.da_active = false;
        view.running = true;
        view.phase_step = 2;
        assert_pulse(&hud.render(&view, 960.0), AMBER);
        view.running = false;
        view.stage = "error";
        let output = hud.render(&view, 960.0);
        assert_pulse(&output, CRIMSON);
        assert_eq!(
            text(&output, "FETCH").galley.job.sections[0].format.color,
            CRIMSON
        );
        text(&output, "Simulation error");
        assert!(!labels(&output).any(|t| t.galley.text() == "Stop"));
    }

    #[test]
    fn completed_flash_da_metrics_remain_visible_during_integration() {
        let mut status = running();
        status.phase_step = 5;
        status.phase = "Integration".into();
        status.da.active = false;
        status.da.bg_refl_rms_dbz = 40.8;
        status.da.an_refl_rms_dbz = 1.9;
        status.da.total_da_ms = 300.0;
        let output = Hud::default().render(&SimProgressView::from((&status, 3.0)), 960.0);
        text(&output, "DA: 40.8 -> 1.9 dBZ | 0.3s");
        assert_eq!(
            text(&output, "DA").galley.job.sections[0].format.color,
            EMERALD
        );
        assert_eq!(
            text(&output, "WRF").galley.job.sections[0].format.color,
            SKY
        );
    }

    #[test]
    fn centered_island_fits_pipeline_and_live_telemetry() {
        let status = running();
        let view = SimProgressView::from((&status, 3.0));
        let mut hud = Hud::default();
        for width in [320.0, 480.0, 960.0, 1600.0] {
            let output = hud.render(&view, width);
            let rect = area_rect(&hud);
            assert_eq!(rect.width(), MAX_WIDTH.min(width - 16.0));
            assert_eq!(rect.center().x, width * 0.5);
            assert_eq!(rect.top(), 12.0);
            for (name, color) in STEPS.iter().zip([EMERALD, EMERALD, EMERALD, SKY, SLATE]) {
                let step = text(&output, name);
                assert_eq!(step.galley.job.sections[0].format.color, color);
                assert!(!step.galley.elided);
            }
            for label in [
                "42%",
                "15/36",
                "+75m",
                "ETA 01:42",
                "DA: 14.2 -> 3.1 dBZ | 4.8s",
                "Log",
                "Studio",
                "Stop",
            ] {
                assert!(
                    !text(&output, label).galley.elided,
                    "{label} elided at {width}"
                );
            }
            let mut occupied = Vec::new();
            for label in labels(&output) {
                let bounds = label.visual_bounding_rect();
                assert!(
                    rect.contains_rect(bounds),
                    "{} outside {rect:?}",
                    label.galley.text()
                );
                assert!(
                    !occupied.iter().any(|r| bounds.intersects(*r)),
                    "{} overlaps at {width}",
                    label.galley.text()
                );
                occupied.push(bounds);
            }
        }
    }

    #[test]
    fn controls_return_only_the_requested_action() {
        let status = running();
        let view = SimProgressView::from((&status, 3.0));
        let mut hud = Hud::default();
        let toggle = SimProgressAction {
            toggle_log: true,
            ..Default::default()
        };
        assert_eq!(hud.click(&view, "Log"), toggle);
        assert!(hud.expanded);
        assert_eq!(
            hud.click(&view, "Studio"),
            SimProgressAction {
                open_studio: true,
                ..Default::default()
            }
        );
        assert_eq!(
            hud.click(&view, "Stop"),
            SimProgressAction {
                stop_sim: true,
                ..Default::default()
            }
        );
        assert_eq!(hud.click(&view, "Log"), toggle);
        assert!(!hud.expanded);
    }

    #[test]
    fn drawer_animates_and_tracks_the_six_latest_lines() {
        let mut status = running();
        let mut hud = Hud::default();
        let view = SimProgressView::from((&status, 3.0));
        hud.render(&view, 960.0);
        let closed = area_rect(&hud);
        hud.click(&view, "Log");
        for _ in 0..4 {
            hud.frame(&view, 960.0, vec![]);
        }
        let opening = area_rect(&hud);
        for _ in 0..12 {
            hud.frame(&view, 960.0, vec![]);
        }
        let open = area_rect(&hud);
        assert!(closed.height() < opening.height() && opening.height() < open.height());
        assert_eq!(closed.center_top(), open.center_top());
        for n in [9, 10] {
            status.recent_log.push(format!("message {n}"));
            let output = hud.render(&SimProgressView::from((&status, 3.0)), 960.0);
            let lines: Vec<_> = labels(&output)
                .map(|t| t.galley.text())
                .filter(|s| s.starts_with("message "))
                .collect();
            assert_eq!(lines, &status.recent_log[n - LOG_LINES..]);
            assert!(text(&output, lines[0]).visual_bounding_rect().top() > closed.bottom());
        }
        let view = SimProgressView::from((&status, 3.0));
        hud.click(&view, "Log");
        for _ in 0..14 {
            hud.frame(&view, 960.0, vec![]);
        }
        assert_eq!(area_rect(&hud), closed);
    }

    #[test]
    fn long_messages_and_nonfinite_progress_preserve_controls() {
        let mut status = running();
        status.progress_fraction = Some(f32::NAN);
        status.last_message = "FlashDA radar assimilation\n".repeat(50);
        let view = SimProgressView::from((&status, 3.0));
        let output = Hud::default().render(&view, 960.0);
        text(&output, "--%");
        let ticker = text(&output, &status.last_message);
        assert!(ticker.galley.elided);
        assert_eq!(ticker.galley.rows.len(), 1);
        assert!(
            ticker.visual_bounding_rect().right()
                < text(&output, &view.da_summary)
                    .visual_bounding_rect()
                    .left()
        );
        text(&output, "Stop");
    }

    #[test]
    fn meter_has_one_continuous_fill_and_sweeps_when_indeterminate() {
        let ctx = Context::default();
        let fill = |fraction, time| {
            let input = RawInput {
                time: Some(time),
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                let rect = Rect::from_min_size(pos2(1.0, 1.0), vec2(202.0, 8.0));
                draw_meter(ui, rect, fraction, SKY);
            });
            output
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Rect(r) if r.fill == SKY => Some(r.rect),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert!(fill(Some(0.0), 0.0).is_empty());
        let half = fill(Some(0.5), 0.1);
        assert_eq!(half.len(), 1);
        assert_eq!(half[0].width(), 100.0);
        assert_eq!(fill(Some(1.0), 0.2)[0].width(), 200.0);
        let first = fill(None, 0.3);
        let next = fill(None, 0.5);
        assert!(next[0].left() > first[0].left());
    }

    #[test]
    fn clock_handles_hour_rollover_and_invalid_samples() {
        assert_eq!(format_duration_clock(-5.0), "00:00");
        assert_eq!(format_duration_clock(3599.9), "59:59");
        assert_eq!(format_duration_clock(3600.0), "1h 00m");
        assert_eq!(format_duration_clock(7380.0), "2h 03m");
        assert_eq!(format_duration_clock(f32::NAN), "--:--");
    }
}
