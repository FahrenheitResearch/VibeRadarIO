//! Floating ArWen and FlashDA telemetry, anchored below the top toolbar.

use egui::{
    Align, Align2, Area, Color32, FontId, Id, Layout, Margin, Order, Rect, Sense, Stroke,
    StrokeKind, Ui, emath::GuiRounding, pos2, vec2,
};

use crate::theme::{
    ACCENT_CRIMSON as CRIMSON, ACCENT_CYAN as SKY, ACCENT_EMERALD as EMERALD, BG_CANVAS,
    GLASS_SPECULAR, TEXT_MUTED as SLATE, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_kit::{
    glass_frame, paint_glass_panel, paint_meter_bar, paint_pulse_dot, pill_button,
};

const MAX_WIDTH: f32 = 520.0;
const RADIUS: f32 = 11.0;
const STEPS: [&str; 4] = ["INIT", "ASSIM", "SOLVE", "STREAM"];
const MARKER_WIDTH: f32 = 19.0;
const LOG_LINES: usize = 6;
const LOG_ROW: f32 = 15.0;
const LOG_HEIGHT: f32 = LOG_LINES as f32 * LOG_ROW + 14.0;
// Chrome may translate the island below the toolbar after this pass.
const BELOW_TOOLBAR: f32 = 66.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Init,
    Assim,
    Solve,
    Stream,
}

impl SimProgressView<'_> {
    fn pipeline_stage(&self) -> Stage {
        // Rapid cycles can run independently of a previous forecast's counters.
        if self.da_active && !self.running && self.stage != "error" {
            return Stage::Assim;
        }
        match self.phase_step {
            // Integration and frame delivery share step 5. Tiling only describes
            // the model's memory plan, even when no scans have been published.
            5 if self.frames_generated == 0 => Stage::Solve,
            5.. => Stage::Stream,
            4 => Stage::Assim,
            _ if self.da_active && self.stage != "error" => Stage::Assim,
            _ => Stage::Init,
        }
    }

    fn accent(&self) -> Color32 {
        if self.stage == "error" {
            CRIMSON
        } else if matches!(self.pipeline_stage(), Stage::Assim | Stage::Stream) {
            EMERALD
        } else {
            SKY
        }
    }
}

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
        let has_rms = bg.is_finite() && bg > 0.0 && analysis.is_finite() && analysis >= 0.0;
        let da_summary = match (has_rms, seconds.is_finite() && seconds > 0.0) {
            _ if !status.running && !da.active && status.stage != "error" => String::new(),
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
            // Standalone DA has no model allocation. Only use a CUDA sample
            // there, never the tile plan left behind by a previous run.
            estimated_vram_gb: if status.running
                && (da.used_cuda || (!da.active && status.phase_step != 4))
                && status.estimated_vram_gb.is_finite()
                && status.estimated_vram_gb > 0.0
            {
                status.estimated_vram_gb
            } else if da.used_cuda && da.peak_vram_mb.is_finite() && da.peak_vram_mb > 0.0 {
                da.peak_vram_mb / 1024.0
            } else {
                0.0
            },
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
    if !bounds.is_finite() || !bounds.is_positive() {
        return SimProgressAction::default();
    }
    let width = (bounds.width() - 16.0).clamp(0.0, MAX_WIDTH);
    Area::new(Id::new("sim_progress_island"))
        .order(Order::Foreground)
        .constrain_to(bounds)
        .anchor(Align2::CENTER_TOP, vec2(0.0, 12.0))
        .default_width(width)
        .show(ui.ctx(), |ui| {
            ui.set_width(width);
            // Keep the body above the map center even at 960x540 with 2x scaling.
            let compact = bounds.height() < 320.0;
            ui.spacing_mut().item_spacing = vec2(5.0, if compact { 1.0 } else { 3.0 });
            let scale = ui.painter().pixels_per_point();
            let px = scale.recip();
            let mut frame = glass_frame(RADIUS, true)
                .inner_margin(Margin::symmetric(10, if compact { 2 } else { 5 }));
            frame.stroke.width = px;
            let island = frame.show(ui, |ui| {
                let action = draw_header(ui, view, log_expanded);
                draw_readouts(ui, view);
                draw_status(ui, view);
                action
            });
            let rect = island.response.rect.round_to_pixels(scale);
            ui.painter().hline(
                rect.left() + RADIUS..=rect.right() - RADIUS,
                rect.top() + 0.5 * px,
                Stroke::new(px, GLASS_SPECULAR),
            );

            let open = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with("log_drawer"),
                *log_expanded,
                0.18,
                egui::emath::easing::cubic_in_out,
            );
            if open > 0.0 {
                // On short displays tuck the drawer under the left half of
                // the island. Size it for the whole animation to avoid reflow.
                let bottom =
                    BELOW_TOOLBAR + rect.height() + ui.spacing().item_spacing.y + LOG_HEIGHT;
                let log_width = if bottom + 12.0 > bounds.height() * 0.5 {
                    width * 0.5 - 24.0
                } else {
                    width
                };
                draw_log(ui, view.recent_log, open, log_width);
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
    let active = view.pipeline_stage() as usize;
    let accent = view.accent();
    let steps = std::array::from_fn::<_, { STEPS.len() }, _>(|i| {
        let color = match i.cmp(&active) {
            std::cmp::Ordering::Less => EMERALD,
            std::cmp::Ordering::Equal => accent,
            std::cmp::Ordering::Greater => SLATE,
        };
        ui.painter()
            .layout_no_wrap(STEPS[i].into(), FontId::monospace(11.5), color)
    });
    let content_width = steps.iter().map(|s| s.size().x + MARKER_WIDTH).sum::<f32>();
    let pipeline = |ui: &Ui, rect| draw_pipeline(ui, rect, &steps, content_width, active, accent);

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
            space.max.x -= 6.0;
            wrap = space.width() < content_width + (steps.len() - 1) as f32 * 12.0;
            if wrap {
                let title = if view.stage == "error" {
                    "Error"
                } else if view.da_active {
                    "FlashDA"
                } else {
                    "ArWen"
                };
                let text = single_line(ui, title, FontId::monospace(11.5), accent, space.width());
                ui.painter().galley(
                    space.left_center() - vec2(0.0, text.size().y / 2.0),
                    text,
                    accent,
                );
            } else {
                pipeline(ui, space);
            }
        },
    );
    if wrap {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
        pipeline(ui, rect);
    }
    action
}

fn draw_pipeline(
    ui: &Ui,
    rect: Rect,
    steps: &[std::sync::Arc<egui::Galley>; STEPS.len()],
    content_width: f32,
    active: usize,
    accent: Color32,
) {
    let painter = ui.painter();
    let px = painter.pixels_per_point().recip();
    let gap = (rect.width() - content_width) / (steps.len() - 1) as f32;
    let y = rect.center().y;
    let mut x = rect.left();
    for (i, label) in steps.iter().enumerate() {
        let dot = pos2(x + 7.0, y);
        if i < active {
            painter.circle_filled(dot, 5.5, EMERALD);
            let joint = dot + vec2(-0.8, 2.0);
            let stroke = Stroke::new(1.5, BG_CANVAS);
            painter.line_segment([dot + vec2(-2.8, 0.0), joint], stroke);
            painter.line_segment([joint, dot + vec2(2.9, -2.1)], stroke);
        } else if i == active {
            paint_pulse_dot(painter, dot, 3.5, accent, ui.input(|i| i.time));
        } else {
            painter.circle_stroke(dot, 3.5, Stroke::new(px, SLATE));
        }
        x += MARKER_WIDTH;
        painter.galley(
            pos2(x, y - label.size().y / 2.0),
            label.clone(),
            TEXT_PRIMARY,
        );
        x += label.size().x;
        if i + 1 < steps.len() {
            let color = if i < active {
                EMERALD
            } else {
                SLATE.gamma_multiply_u8(145)
            };
            let mid = pos2(x + gap * 0.5, y);
            let tip = mid + vec2(1.5, 0.0);
            let stroke = Stroke::new(1.2, color);
            painter.line_segment([mid + vec2(-1.5, -3.0), tip], stroke);
            painter.line_segment([tip, mid + vec2(-1.5, 3.0)], stroke);
            x += gap;
        }
    }
}

fn draw_readouts(ui: &mut Ui, view: &SimProgressView<'_>) {
    let lead = |minutes: f32| {
        if minutes.is_finite() && minutes >= 0.0 {
            format!("+{minutes:.0}m")
        } else {
            "--".into()
        }
    };
    let horizon = if view.duration_minutes > 0.0 {
        lead(view.duration_minutes)
    } else {
        "--".into()
    };
    let expected = if view.expected_frames > 0 {
        view.expected_frames.to_string()
    } else {
        "--".to_owned()
    };
    let vram = view.estimated_vram_gb;
    let gpu = vram.is_finite() && vram > 0.0;
    // Reserve the counter's final digit count so the columns don't move as
    // the lead and delivered frame count cross powers of ten.
    let value_size = if ui.available_width() < 460.0 {
        11.0
    } else {
        12.0
    };
    let digit = ui.fonts_mut(|fonts| fonts.glyph_width(&FontId::monospace(value_size), '0'));
    let cell = |label: &str, value, color, chars: usize| {
        let badge = label == "VRAM";
        let label = ui.painter().layout_no_wrap(
            label.into(),
            FontId::monospace(10.0),
            if badge { EMERALD } else { SLATE },
        );
        let value = ui
            .painter()
            .layout_no_wrap(value, FontId::monospace(value_size), color);
        let slot = value.size().x.max(digit * chars as f32);
        let width = label.size().x + 5.0 + slot + if badge { 14.0 } else { 0.0 };
        (label, value, width, badge)
    };
    let cells = [
        Some(cell(
            "ELAPSED",
            format_duration_clock(view.elapsed_secs),
            TEXT_PRIMARY,
            6,
        )),
        Some(cell(
            "LEAD",
            format!("{} / {horizon}", lead(view.sim_lead_minutes)),
            SKY,
            2 * horizon.len() + 3,
        )),
        Some(cell(
            "FRAMES",
            format!("{}/{expected}", view.frames_generated),
            TEXT_PRIMARY,
            2 * expected.len() + 1,
        )),
        gpu.then(|| cell("VRAM", format!("~{vram:.1} GB"), EMERALD, 0)),
    ];
    let needed = cells.iter().flatten().map(|c| c.2 + 10.0).sum::<f32>() - 10.0;
    let columns = if needed <= ui.available_width() {
        cells.len()
    } else {
        2
    };
    for row in cells.chunks(columns) {
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
        let used = row.iter().flatten().map(|c| c.2).sum::<f32>();
        let gaps = row.iter().flatten().count().saturating_sub(1);
        let gap = (rect.width() - used) / gaps.max(1) as f32;
        let mut x = rect.left();
        let painter = ui.painter();
        for (label, value, width, badge) in row.iter().flatten() {
            if *badge {
                let badge = Rect::from_min_size(pos2(x, rect.top()), vec2(*width, rect.height()));
                paint_badge(ui, badge);
            }
            let pad = if *badge { 7.0 } else { 0.0 };
            for (g, start) in [(label, x + pad), (value, x + width - pad - value.size().x)] {
                painter.galley(
                    pos2(start, rect.center().y - g.size().y * 0.5),
                    g.clone(),
                    TEXT_PRIMARY,
                );
            }
            x += width + gap;
        }
        response.on_hover_ui(|ui| {
            if !view.phase.is_empty() {
                ui.label(view.phase);
            }
            if let Some(utc) = view.current_valid_utc.filter(|s| !s.is_empty()) {
                ui.monospace(format!("Valid {utc}"));
            }
            if gpu {
                ui.monospace(format!("Estimated GPU memory {vram:.2} GB"));
            }
            if view.tile_streaming {
                ui.monospace("Tile streaming");
            }
        });
    }
}

fn paint_badge(ui: &Ui, rect: Rect) {
    let painter = ui.painter();
    painter.rect(
        rect.round_to_pixels(painter.pixels_per_point()),
        9,
        EMERALD.gamma_multiply_u8(26),
        Stroke::new(
            painter.pixels_per_point().recip(),
            EMERALD.gamma_multiply_u8(95),
        ),
        StrokeKind::Inside,
    );
}

fn draw_meter(ui: &Ui, rect: Rect, fraction: Option<f32>, accent: Color32) {
    let painter = ui.painter();
    paint_meter_bar(painter, rect, fraction.unwrap_or_default(), accent, "", "");
    // Bridge the kit's segment dividers with a continuous luminous core.
    let mut fill = rect.shrink(painter.pixels_per_point().recip());
    if let Some(fraction) = fraction {
        fill.set_width(fill.width() * fraction);
    } else if accent != CRIMSON {
        let phase = ui.input(|i| {
            if i.time.is_finite() {
                (i.time.rem_euclid(std::f64::consts::TAU) * 3.0).cos() as f32
            } else {
                1.0
            }
        });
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
    let accent = view.accent();
    let fraction = view
        .progress_fraction
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0));
    let percent = fraction.map_or_else(|| "--%".into(), |f| format!("{:.0}%", f * 100.0));
    let eta = view
        .eta_secs
        .map_or_else(|| "--:--".into(), format_duration_clock);
    let (mut row, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
    let meter_width = if message.is_empty() && view.da_summary.is_empty() {
        (row.width() - 120.0).max(40.0)
    } else if view.da_summary.is_empty() {
        row.width() * 0.18
    } else {
        40.0
    };
    let meter = Rect::from_center_size(
        row.left_center() + vec2(meter_width / 2.0, 0.0),
        vec2(meter_width, 7.0),
    );
    draw_meter(ui, meter, fraction, accent);
    row.min.x = meter.right() + 6.0;
    for (value, color) in [(percent, accent), (format!("ETA {eta}"), TEXT_SECONDARY)] {
        let g = single_line(ui, value, FontId::monospace(11.0), color, row.width());
        let pos = row.left_center() - vec2(0.0, g.size().y / 2.0);
        row.min.x += g.size().x + 7.0;
        ui.painter().galley(pos, g, color);
    }

    if !view.da_summary.is_empty() {
        let reserve = if message.is_empty() { 0.0 } else { 82.0 };
        let available = if ui.available_width() >= 420.0 {
            row.width()
        } else {
            ui.available_width()
        };
        let text = single_line(
            ui,
            &view.da_summary,
            FontId::monospace(10.5),
            EMERALD,
            available - reserve - 14.0,
        );
        if row.width() < text.size().x + 14.0 + reserve {
            row = ui
                .allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover())
                .0;
        }
        let mut badge = row;
        badge.min.x = badge.right() - text.size().x - 14.0;
        paint_badge(ui, badge);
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
        let text = single_line(ui, message, FontId::proportional(11.0), color, row.width());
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
    value: impl Into<String>,
    font: FontId,
    color: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(value.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(0.0));
    ui.painter().layout_job(job)
}

fn draw_log(ui: &mut Ui, lines: &[String], open: f32, width: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(width.max(0.0), LOG_HEIGHT * open), Sense::hover());
    paint_glass_panel(ui.painter(), rect, RADIUS, false);
    let clip = rect.shrink2(vec2(11.0, 7.0));
    if !clip.is_positive() {
        return;
    }
    let painter = ui.painter().with_clip_rect(clip);
    let tail = &lines[lines.len().saturating_sub(LOG_LINES)..];
    for (index, line) in tail.iter().enumerate() {
        let y = clip.top() + index as f32 * LOG_ROW;
        if y >= clip.bottom() {
            break;
        }
        let row = Rect::from_min_size(pos2(clip.left(), y), vec2(clip.width(), LOG_ROW));
        let color = if index + 1 == tail.len() {
            EMERALD
        } else {
            TEXT_SECONDARY
        };
        let text = single_line(ui, line, FontId::monospace(11.0), color, row.width());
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
        scale: Option<f32>,
    }

    impl Hud {
        fn frame(
            &mut self,
            view: &SimProgressView<'_>,
            width: f32,
            events: Vec<Event>,
        ) -> (FullOutput, SimProgressAction) {
            crate::theme::apply_radarscope_theme(&self.ctx);
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    vec2(width, width * 9.0 / 16.0),
                )),
                events,
                ..Default::default()
            };
            input
                .viewports
                .get_mut(&input.viewport_id)
                .unwrap()
                .native_pixels_per_point = self.scale;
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
        let active = hud.render(&SimProgressView::from((&status, 3.0)), 960.0);
        text(&active, "ASSIM");
        text(&active, "Stop");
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
    fn pipeline_checks_follow_the_solver_and_first_published_frame() {
        let mut hud = Hud::default();
        let mut view = SimProgressView {
            running: true,
            tile_streaming: true,
            ..Default::default()
        };
        for _ in 0..12 {
            hud.frame(&view, 960.0, vec![]);
        }
        for (step, frames, stage, color) in [
            (0, 0, Stage::Init, SKY),
            (1, 0, Stage::Init, SKY),
            (2, 0, Stage::Init, SKY),
            (3, 0, Stage::Init, SKY),
            (4, 0, Stage::Assim, EMERALD),
            (5, 0, Stage::Solve, SKY),
            (5, 1, Stage::Stream, EMERALD),
        ] {
            view.phase_step = step;
            view.frames_generated = frames;
            assert_eq!(view.pipeline_stage(), stage);
            let output = hud.render(&view, 960.0);
            assert_pulse(&output, color);
            let completed = output.shapes.iter().filter(|s| {
                matches!(&s.shape, Shape::Circle(c) if c.radius == 5.5 && c.fill == EMERALD)
            }).count();
            assert_eq!(completed, stage as usize);
            let label = text(&output, STEPS[completed]);
            assert_eq!(label.galley.job.sections[0].format.color, color);
            assert!(output.shapes.iter().any(|s| {
                matches!(&s.shape, Shape::Circle(c) if c.radius == 3.5 && c.fill == color
                    && (label.pos.x - c.center.x - 12.0).abs() < 1.0)
            }));
        }
        view.running = false;
        view.stage = "error";
        assert_pulse(&hud.render(&view, 960.0), CRIMSON);
        assert_eq!(view.pipeline_stage(), Stage::Stream);
        view.stage = "done";
        view.da_active = true;
        assert_eq!(view.pipeline_stage(), Stage::Assim);
    }

    #[test]
    fn cpu_assimilation_and_invalid_estimates_hide_the_gpu_badge() {
        let mut hud = Hud::default();
        let mut status = running();
        status.estimated_vram_gb = 4.5;
        let mut render = |status: &rs_core::ArwenStatus| {
            hud.render(&SimProgressView::from((status, 1.0)), 480.0)
        };
        assert!(!labels(&render(&status)).any(|t| t.galley.text() == "VRAM"));
        status.da.used_cuda = true;
        text(&render(&status), "~4.5 GB");
        status.da.active = false;
        status.phase_step = 5;
        text(&render(&status), "VRAM");
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            status.estimated_vram_gb = bad;
            assert!(!labels(&render(&status)).any(|t| t.galley.text() == "VRAM"));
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
        assert_eq!(
            text(&output, "ASSIM").galley.job.sections[0].format.color,
            EMERALD
        );
        assert_pulse(&output, EMERALD);
        view.da_active = false;
        view.running = true;
        view.phase_step = 2;
        assert_pulse(&hud.render(&view, 960.0), SKY);
        view.running = false;
        view.stage = "error";
        let output = hud.render(&view, 960.0);
        assert_pulse(&output, CRIMSON);
        assert_eq!(
            text(&output, "INIT").galley.job.sections[0].format.color,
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
        status.frames_generated = 0;
        status.da.active = false;
        status.da.bg_refl_rms_dbz = 40.8;
        status.da.an_refl_rms_dbz = 1.9;
        status.da.total_da_ms = 300.0;
        let output = Hud::default().render(&SimProgressView::from((&status, 3.0)), 960.0);
        text(&output, "DA: 40.8 -> 1.9 dBZ | 0.3s");
        assert_eq!(
            text(&output, "ASSIM").galley.job.sections[0].format.color,
            EMERALD
        );
        assert_eq!(
            text(&output, "SOLVE").galley.job.sections[0].format.color,
            SKY
        );
    }

    #[test]
    fn centered_island_fits_pipeline_and_live_telemetry() {
        let mut status = running();
        status.sim_lead_minutes = 15.0;
        status.da.used_cuda = true;
        status.da.peak_vram_mb = 6144.0;
        let view = SimProgressView::from((&status, 1.0));
        let mut hud = Hud::default();
        for scale in [1.0, 1.25, 1.5, 1.75, 2.0] {
            hud.scale = Some(scale);
            for width in [
                320.0,
                960.0 / scale,
                1280.0 / scale,
                1920.0 / scale,
                3840.0 / scale,
            ] {
                let output = hud.render(&view, width);
                assert_eq!(output.pixels_per_point, scale);
                let rect = area_rect(&hud);
                assert!((rect.width() - MAX_WIDTH.min(width - 16.0)).abs() < 1.0);
                assert!(
                    (rect.center().x - width * 0.5).abs() < 1.0,
                    "{rect:?} at {width} and {scale}x"
                );
                assert_eq!(rect.top(), 12.0);
                if width >= 480.0 {
                    assert!(rect.height() <= 80.0, "{rect:?} at {scale}x");
                    assert!(BELOW_TOOLBAR + rect.height() < width * 9.0 / 32.0);
                    assert!(
                        !text(&output, view.last_message).galley.elided,
                        "status elided at {width} and {scale}x"
                    );
                }
                assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                    Shape::LineSegment { points, stroke }
                        if (stroke.width * scale - 1.0).abs() < 0.001
                        && (points[0].y * scale - (rect.top() * scale).round() - 0.5).abs() < 0.001
                        && points[1].x - points[0].x > rect.width() - 24.0
                )));
                for (name, color) in STEPS.iter().zip([EMERALD, EMERALD, SLATE, SLATE]) {
                    let step = text(&output, name);
                    assert_eq!(step.galley.job.sections[0].format.color, color);
                    assert!(!step.galley.elided);
                }
                for label in [
                    "42%",
                    "15/36",
                    "ELAPSED",
                    "01:14",
                    "LEAD",
                    "+15m / +60m",
                    "FRAMES",
                    "VRAM",
                    "~6.0 GB",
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
    fn expanded_log_leaves_the_radar_center_clear_on_short_displays() {
        let mut status = running();
        status.phase_step = 5;
        status.da.active = false;
        status.estimated_vram_gb = 12.5;
        status.elapsed_secs = 7380.0;
        status.sim_lead_minutes = 360.0;
        status.frames_generated = 361;
        status.expected_frames = 721;
        let mut hud = Hud {
            expanded: true,
            scale: Some(2.0),
            ..Default::default()
        };
        let view = SimProgressView::from((&status, 12.0));
        let output = hud.render(&view, 480.0);
        for label in [
            "2h 03m",
            "+360m / +720m",
            "361/721",
            "~12.5 GB",
            "message 3",
            "message 8",
        ] {
            assert!(!text(&output, label).galley.elided);
        }
        let panel = area_rect(&hud);
        let center = pos2(240.0, 135.0 - BELOW_TOOLBAR + panel.top());
        assert!(panel.contains(center));
        for shape in &output.shapes {
            if let Shape::Rect(body) = &shape.shape {
                assert!(
                    !body.rect.contains(center),
                    "panel covers map center: {body:?}"
                );
            }
        }
        assert!(text(&output, "message 8").visual_bounding_rect().right() < center.x);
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
    fn invalid_da_readings_and_empty_log_keep_the_strip_usable() {
        let mut status = running();
        status.da.an_refl_rms_dbz = -1.0;
        status.da.total_da_ms = f32::INFINITY;
        status.da.used_cuda = true;
        status.da.peak_vram_mb = f32::NAN;
        status.recent_log.clear();
        status.elapsed_secs = f32::INFINITY;
        status.eta_secs = Some(f32::NAN);
        status.sim_lead_minutes = f32::NEG_INFINITY;
        let view = SimProgressView::from((&status, f32::MAX));
        let mut hud = Hud {
            expanded: true,
            ..Default::default()
        };
        let output = hud.render(&view, 960.0);
        for label in ["DA: active", "-- / --", "--:--", "ETA --:--", "Stop"] {
            text(&output, label);
        }
        assert!(!labels(&output).any(|t| t.galley.text() == "VRAM"));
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
