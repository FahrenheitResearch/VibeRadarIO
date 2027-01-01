//! Live ArWen telemetry. Draw immediately after the top toolbar, before the map.

use egui::emath::GuiRounding;
use egui::{
    Align, Button, Color32, FontId, Frame, Layout, Margin, Panel, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui, pos2, vec2,
};

use crate::theme::{
    ACCENT_AMBER as AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR as GREEN, BG_CANVAS, BG_PANEL, BG_SURFACE,
    TEXT_MUTED, TEXT_PRIMARY, draw_bevel_rect,
};

const RED: Color32 = Color32::from_rgb(0xff, 0x3b, 0x30);
const SLATE: Color32 = Color32::from_rgb(0x76, 0x89, 0xa4);
const STEPS: [&str; 5] = ["1:DOM", "2:FETCH", "3:PREP", "4:DA", "5:WRF"];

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
        let mut da_summary = if da.total_da_ms > 0.0 {
            format!("DA {:.1}s", da.total_da_ms / 1000.0)
        } else if !da.stage_label.is_empty() {
            format!("DA {}", da.stage_label)
        } else if da.active || da.bg_refl_rms_dbz > 0.0 {
            "DA".to_owned()
        } else {
            String::new()
        };
        if da.bg_refl_rms_dbz > 0.0 && da.an_refl_rms_dbz.is_finite() {
            da_summary.push_str(&format!(
                " · dBZ {:.1}→{:.1}",
                da.bg_refl_rms_dbz, da.an_refl_rms_dbz
            ));
        }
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

/// LOG updates the caller's flag here. The action reports the change to the host.
pub fn draw_sim_progress_strip(
    ui: &mut Ui,
    view: &SimProgressView<'_>,
    log_expanded: &mut bool,
) -> SimProgressAction {
    let mut action = SimProgressAction::default();
    if !(view.running || view.stage == "error" || (view.stage == "done" && *log_expanded)) {
        return action;
    }

    Panel::top("sim_progress_strip")
        .exact_size(28.0)
        .frame(
            Frame::new()
                .fill(BG_PANEL)
                .inner_margin(Margin::symmetric(6, 0)),
        )
        .show_inside(ui, |ui| {
            let compact = ui.available_width() < 1120.0;
            let size = if compact { 10.0 } else { 11.5 };
            ui.spacing_mut().item_spacing.x = if compact { 2.0 } else { 6.0 };
            ui.spacing_mut().button_padding = vec2(if compact { 4.0 } else { 6.0 }, 2.0);
            ui.spacing_mut().interact_size.y = 20.0;

            // Reserve the controls first, even for a very long runtime message.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let mut button = |label: &str, color: Color32, tip: &str| {
                    ui.add(
                        Button::new(
                            RichText::new(label)
                                .font(FontId::monospace(size))
                                .color(color),
                        )
                        .corner_radius(0)
                        .stroke(Stroke::new(1.0, color.gamma_multiply(0.7))),
                    )
                    .on_hover_text(tip)
                    .clicked()
                };
                if view.running {
                    action.stop_sim = button("STOP", RED, "Stop simulation");
                }
                action.open_studio = button("STUDIO", ACCENT_CYAN, "Open ArWen Studio");
                action.toggle_log = button(
                    "LOG",
                    if *log_expanded { GREEN } else { TEXT_PRIMARY },
                    "Toggle live log",
                );
                if action.toggle_log {
                    *log_expanded = !*log_expanded;
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.shrink_clip_rect(ui.max_rect());
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    draw_readouts(ui, view, size);
                });
            });
        });

    if *log_expanded {
        draw_log(ui, view.recent_log);
    }
    action
}

fn draw_pipeline(ui: &mut Ui, view: &SimProgressView<'_>, size: f32) {
    let step = match view.stage {
        "error" => view.phase_step.clamp(1, 5),
        "done" => 6,
        _ => view.phase_step,
    };
    for (i, name) in STEPS.iter().enumerate() {
        let index = i as u8 + 1;
        let color = match index.cmp(&step) {
            std::cmp::Ordering::Less => GREEN,
            std::cmp::Ordering::Equal if view.stage == "error" => RED,
            std::cmp::Ordering::Equal => AMBER,
            std::cmp::Ordering::Greater => SLATE,
        };
        let text = ui
            .painter()
            .layout_no_wrap((*name).into(), FontId::monospace(size), color);
        let padding = ui.spacing().button_padding.x + 2.0;
        let (rect, response) =
            ui.allocate_exact_size(vec2(text.size().x + padding, 20.0), Sense::hover());
        let p = ui.painter();
        draw_bevel_rect(p, rect, BG_SURFACE, false);
        if step == index {
            p.rect_stroke(rect, 0, Stroke::new(1.0, color), StrokeKind::Inside);
            response.on_hover_text(view.phase);
        }
        p.galley(rect.center() - text.size() * 0.5, text, color);
    }
}

fn draw_readouts(ui: &mut Ui, view: &SimProgressView<'_>, size: f32) {
    draw_pipeline(ui, view, size);
    let fraction = view
        .progress_fraction
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0));
    draw_meter(ui, fraction, view);
    let label = |ui: &mut Ui, text: String, color| {
        ui.label(
            RichText::new(text)
                .font(FontId::monospace(size))
                .color(color),
        );
    };
    label(
        ui,
        fraction.map_or_else(|| "---".into(), |v| format!("{:.0}%", v * 100.0)),
        ACCENT_CYAN,
    );
    label(
        ui,
        format!("{}/{} FRM", view.frames_generated, view.expected_frames),
        TEXT_PRIMARY,
    );
    label(
        ui,
        format!(
            "f+{:.0}m/{:.0}m",
            view.sim_lead_minutes, view.duration_minutes
        ),
        TEXT_PRIMARY,
    );
    if let Some(utc) = view.current_valid_utc.filter(|s| !s.is_empty()) {
        // Accept a clock or a UTC date-time with optional seconds.
        let clock = utc.rsplit(['T', ' ']).next().unwrap_or(utc);
        let time = match clock.get(..5) {
            Some(hm) if hm.as_bytes()[2] == b':' => format!("{hm}Z"),
            _ => utc.to_owned(),
        };
        label(ui, time, ACCENT_CYAN);
    }
    label(
        ui,
        format!("ELAP {}", format_duration_clock(view.elapsed_secs)),
        TEXT_MUTED,
    );
    let eta = view
        .eta_secs
        .map_or_else(|| "--:--".into(), format_duration_clock);
    label(ui, format!("ETA {eta}"), TEXT_PRIMARY);

    if !view.da_summary.is_empty() {
        // Keep room for the badge padding and at least a few ticker characters.
        let width = (ui.available_width() - 46.0).max(12.0);
        let text = single_line(ui, &view.da_summary, size, GREEN, width);
        let (rect, response) =
            ui.allocate_exact_size(vec2(text.size().x + 12.0, 19.0), Sense::hover());
        let border = if view.da_active {
            GREEN
        } else {
            GREEN.gamma_multiply(0.45)
        };
        ui.painter().rect(
            rect,
            9,
            Color32::from_rgb(6, 41, 27),
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        ui.painter()
            .galley(rect.center() - text.size() * 0.5, text, GREEN);
        response.on_hover_text(&view.da_summary);
    }
    let message = if view.last_message.is_empty() {
        view.phase
    } else {
        view.last_message
    };
    if ui.available_width() > 8.0 {
        let color = if view.stage == "error" {
            RED
        } else {
            TEXT_MUTED
        };
        let text = single_line(ui, message, size, color, ui.available_width() - 3.0);
        ui.add(egui::Label::new(text).show_tooltip_when_elided(false))
            .on_hover_text(message);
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
    job.wrap = egui::text::TextWrapping::truncate_at_width(width);
    ui.painter().layout_job(job)
}

fn draw_meter(ui: &mut Ui, fraction: Option<f32>, view: &SimProgressView<'_>) {
    const SEGMENTS: usize = 24;
    let (rect, response) = ui.allocate_exact_size(vec2(140.0, 12.0), Sense::hover());
    let p = ui.painter();
    let scale = p.pixels_per_point();
    let rect = rect.round_to_pixels(scale);
    draw_bevel_rect(p, rect, BG_CANVAS, true);
    let scan = fraction.is_none() && view.running && view.stage != "error";
    let head = if scan {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(60));
        ui.input(|i| (i.time * 15.0) as usize % SEGMENTS)
    } else {
        0
    };
    let pitch = (rect.width() - 1.0) / SEGMENTS as f32;
    for i in 0..SEGMENTS {
        let x = rect.left() + i as f32 * pitch;
        let mut bar = Rect::from_min_max(
            pos2(x + 1.0, rect.top() + 1.0),
            pos2(x + pitch, rect.bottom() - 1.0),
        )
        .round_to_pixels(scale);
        p.rect_filled(bar, 0, BG_SURFACE);
        if let Some(value) = fraction {
            let fill = (value * SEGMENTS as f32 - i as f32).clamp(0.0, 1.0);
            if fill > 0.0 {
                bar.set_width((bar.width() * fill).round_to_pixels(scale).max(1.0 / scale));
                p.rect_filled(bar, 0, if fill == 1.0 { GREEN } else { ACCENT_CYAN });
            }
        } else if scan {
            let trail = (head + SEGMENTS - i) % SEGMENTS;
            if trail < 5 {
                p.rect_filled(bar, 0, ACCENT_CYAN.gamma_multiply(1.0 - trail as f32 * 0.2));
            }
        }
    }
    response.on_hover_ui(|ui| {
        ui.label(view.phase);
        ui.monospace(format!("VRAM {:.1} GB", view.estimated_vram_gb));
        if view.tile_streaming {
            ui.monospace("TILE STREAMING");
        }
    });
}

fn draw_log(ui: &mut Ui, lines: &[String]) {
    Panel::top("sim_progress_log")
        .exact_size(90.0)
        .frame(
            Frame::new()
                .fill(BG_CANVAS)
                .inner_margin(Margin::symmetric(8, 3)),
        )
        .show_inside(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            for line in &lines[lines.len().saturating_sub(6)..] {
                let (rect, response) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 14.0), Sense::hover());
                let text = single_line(ui, line, 11.0, GREEN, rect.width());
                let pos = rect.left_center() - vec2(0.0, text.size().y * 0.5);
                if text.elided {
                    response.on_hover_text(line);
                }
                ui.painter().galley(pos, text, GREEN);
            }
        });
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
        height: f32,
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
                let top = ui.cursor().top();
                action = draw_sim_progress_strip(ui, view, &mut self.expanded);
                self.height = ui.cursor().top() - top;
            });
            (output, action)
        }

        fn click(&mut self, view: &SimProgressView<'_>, label: &str) -> SimProgressAction {
            let output = self.frame(view, 960.0, vec![]).0;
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

    #[test]
    fn hidden_idle_and_collapsed_done_but_visible_on_error() {
        let mut hud = Hud::default();
        for stage in ["idle", "done"] {
            let view = SimProgressView {
                stage,
                ..Default::default()
            };
            let (output, action) = hud.frame(&view, 960.0, vec![]);
            assert_eq!(action, SimProgressAction::default());
            assert_eq!(hud.height, 0.0);
            assert_eq!(labels(&output).count(), 0);
        }
        let mut view = SimProgressView {
            stage: "error",
            phase_step: 2,
            ..Default::default()
        };
        let output = hud.frame(&view, 960.0, vec![]).0;
        assert_eq!(
            text(&output, "2:FETCH").galley.job.sections[0].format.color,
            RED
        );
        assert!(!labels(&output).any(|t| t.galley.text() == "STOP"));
        view.stage = "done";
        hud.expanded = true;
        let output = hud.frame(&view, 960.0, vec![]).0;
        assert_eq!(
            text(&output, "5:WRF").galley.job.sections[0].format.color,
            GREEN
        );
        assert_eq!(hud.height, 118.0);
    }

    #[test]
    fn pipeline_and_telemetry_fit_a_single_row() {
        let status = running();
        let view = SimProgressView::from((&status, 3.0));
        let mut hud = Hud::default();
        for width in [960.0, 1132.0, 1600.0] {
            let output = hud.frame(&view, width, vec![]).0;
            assert_eq!(hud.height, 28.0);
            for (name, color) in STEPS.iter().zip([GREEN, GREEN, GREEN, AMBER, SLATE]) {
                assert_eq!(
                    text(&output, name).galley.job.sections[0].format.color,
                    color
                );
            }
            for label in [
                "42%",
                "15/36 FRM",
                "f+75m/180m",
                "19:15Z",
                "ELAP 01:14",
                "ETA 01:42",
                "DA 4.8s · dBZ 14.2→3.1",
                "LOG",
                "STUDIO",
                "STOP",
            ] {
                assert!(
                    !text(&output, label).galley.elided,
                    "{label} elided at {width}"
                );
            }
            text(&output, &status.last_message);
            for shape in &output.shapes {
                if let Shape::Text(t) = &shape.shape {
                    assert!(
                        shape.clip_rect.contains_rect(t.visual_bounding_rect()),
                        "{} clipped at {width}",
                        t.galley.text()
                    );
                }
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
        assert_eq!(hud.click(&view, "LOG"), toggle);
        assert!(hud.expanded);
        assert_eq!(
            hud.click(&view, "STUDIO"),
            SimProgressAction {
                open_studio: true,
                ..Default::default()
            }
        );
        assert_eq!(
            hud.click(&view, "STOP"),
            SimProgressAction {
                stop_sim: true,
                ..Default::default()
            }
        );
        assert_eq!(hud.click(&view, "LOG"), toggle);
        assert!(!hud.expanded);
    }

    #[test]
    fn log_tracks_the_six_latest_lines_in_order() {
        let mut status = running();
        let mut hud = Hud::default();
        hud.click(&SimProgressView::from((&status, 3.0)), "LOG");
        for n in [9, 10] {
            status.recent_log.push(format!("message {n}"));
            let output = hud
                .frame(&SimProgressView::from((&status, 3.0)), 1600.0, vec![])
                .0;
            assert_eq!(hud.height, 118.0);
            let lines: Vec<_> = labels(&output)
                .map(|t| t.galley.text())
                .filter(|s| s.starts_with("message "))
                .collect();
            assert_eq!(lines, &status.recent_log[n - 6..]);
        }
    }

    #[test]
    fn unknown_progress_and_long_ticker_preserve_the_controls() {
        let mut status = running();
        status.progress_fraction = None;
        status.last_message = "FlashDA radar assimilation\n".repeat(50);
        let view = SimProgressView::from((&status, 3.0));
        let mut hud = Hud::default();
        let output = hud.frame(&view, 960.0, vec![]).0;
        text(&output, "---");
        let ticker = text(&output, &status.last_message);
        assert!(ticker.galley.elided);
        assert_eq!(ticker.galley.rows.len(), 1);
        assert!(
            ticker.visual_bounding_rect().right()
                < text(&output, "LOG").visual_bounding_rect().left()
        );
    }

    #[test]
    fn meter_fills_24_segments_and_sweeps_while_fetching() {
        let ctx = Context::default();
        let view = SimProgressView {
            running: true,
            phase_step: 2,
            ..Default::default()
        };
        let segments = |fraction, time| {
            let input = RawInput {
                time: Some(time),
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| draw_meter(ui, fraction, &view));
            output
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Rect(r) if r.fill == GREEN || r.fill == ACCENT_CYAN => Some(r.rect),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert!(segments(Some(0.0), 0.0).is_empty());
        assert_eq!(segments(Some(0.5), 0.1).len(), 12);
        assert_eq!(segments(Some(1.0), 0.2).len(), 24);
        let first = segments(None, 0.3);
        let next = segments(None, 0.5);
        assert_eq!(first.len(), 1);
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
