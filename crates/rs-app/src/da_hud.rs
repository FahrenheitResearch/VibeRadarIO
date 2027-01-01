//! Floating FlashDA diagnostics. The host owns the cycle history and map layers.

use std::fmt::{self, Write as _};

use egui::{
    Align, Align2, Area, Color32, Context, FontId, Id, Layout, Order, Painter, Pos2, Rect,
    RichText, ScrollArea, Sense, Stroke, StrokeKind, Ui, WidgetInfo, WidgetType, vec2,
};
use rs_core::FlashDaTelemetry;

use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_EMERALD, GLASS_BASE, GLASS_RIM, GLASS_SPECULAR, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, glass_window_frame,
};
use crate::ui_kit::{badge_pill, paint_meter_bar, paint_pulse_dot, pill_button, section_eyebrow};

#[derive(Clone, Debug, Default)]
pub struct DaHudSnapshot {
    pub telemetry: FlashDaTelemetry,
    /// Completed cycles, oldest first. Both histories end at the same cycle.
    pub bg_dbz_history: Vec<f32>,
    pub an_dbz_history: Vec<f32>,
    pub surface_stations_blended: usize,
    pub effective_loc_km: f32,
    pub active_layer_code: Option<String>,
    /// Remaining time from the host scheduler. Zero is due, None is manual.
    pub next_cycle_secs: Option<u32>,
    pub auto_cycle_enabled: bool,
    pub adaptive_loc_enabled: bool,
    pub barnes_blend_enabled: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DaHudAction {
    pub toggle_delta_dbz_overlay: bool,
    pub toggle_prob_overlay: bool,
    pub trigger_cycle_now: bool,
    pub toggle_auto_cycle: bool,
    pub close: bool,
}

const CARD_ID: &str = "flash_da_telemetry_card";
const WIDTH: f32 = 310.0;

/// Draw over the map while open, retaining the last result between cycles.
/// Close updates the caller's flag immediately. Other actions are one-frame requests.
pub fn draw_da_telemetry_card(
    ctx: &Context,
    open: &mut bool,
    snap: &DaHudSnapshot,
    anchor_top_right: Pos2,
) -> DaHudAction {
    let screen = ctx.content_rect();
    let mut action = DaHudAction::default();
    // Keep room for the fixed close control even when the body must scroll.
    if !*open || !screen.is_finite() || screen.width() < 56.0 || screen.height() < 58.0 {
        return action;
    }
    let width = WIDTH.min(screen.width());
    let anchor = if anchor_top_right.is_finite() {
        anchor_top_right
    } else {
        screen.right_top()
    };
    let area = Area::new(Id::new(CARD_ID)).order(Order::Foreground);
    // The host skips closed frames. Seed the animation on each new appearance,
    // since egui otherwise starts a new animation at its target.
    if !ctx.memory(|m| m.areas().visible_last_frame(&area.layer())) {
        ctx.animate_bool_with_time(Id::new("da_hud_open_anim"), false, 0.0);
    }
    let progress = ctx.animate_bool_with_time(Id::new("da_hud_open_anim"), true, 0.14);
    let offset = 8.0 * (1.0 - progress).powi(3);
    area.fixed_pos(anchor + vec2(-width, offset))
        .constrain_to(screen)
        .default_width(width)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.set_max_height(screen.height());
            ui.spacing_mut().item_spacing = vec2(6.0, 7.0);
            glass_window_frame()
                .stroke(Stroke::new(1.0, GLASS_SPECULAR))
                .show(ui, |ui| {
                    action.close = header(ui, &snap.telemetry);
                    ScrollArea::vertical()
                        .min_scrolled_height(0.0)
                        .show(ui, |ui| {
                            let da = &snap.telemetry;
                            badges(ui, da);
                            action.toggle_auto_cycle = refresh_bar(ui, snap);
                            reduction(
                                ui,
                                "Reflectivity RMS",
                                da.bg_refl_rms_dbz,
                                da.an_refl_rms_dbz,
                                "dBZ",
                                ACCENT_EMERALD,
                            );
                            reduction(
                                ui,
                                "Radial Velocity RMS",
                                da.bg_vel_rms_mps,
                                da.an_vel_rms_mps,
                                "m/s",
                                ACCENT_CYAN,
                            );
                            convergence(ui, &snap.bg_dbz_history, &snap.an_dbz_history);
                            telemetry_grid(ui, snap);
                            actions(ui, snap.active_layer_code.as_deref(), &mut action);
                        });
                });
        });
    if action.close {
        *open = false;
    }
    action
}

fn row(ui: &mut Ui, height: f32) -> Rect {
    ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover())
        .0
}

fn countdown_label(seconds: Option<u32>) -> String {
    match seconds {
        Some(0) => "READY".into(),
        Some(s) => format!("NEXT DA {:02}:{:02}", s / 60, s % 60),
        None => "MANUAL".into(),
    }
}

fn refresh_bar(ui: &mut Ui, snap: &DaHudSnapshot) -> bool {
    let clock_color = match snap.next_cycle_secs {
        Some(0) => ACCENT_EMERALD,
        Some(_) => {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_secs(1));
            ACCENT_CYAN
        }
        None => TEXT_MUTED,
    };
    let width = ui.available_width();
    let chip = |label: &str, enabled| {
        let color = if enabled { ACCENT_EMERALD } else { TEXT_MUTED };
        let galley = ui.painter().layout(
            label.into(),
            FontId::proportional(10.5),
            color,
            width - 10.0,
        );
        (galley, color)
    };
    let clock = |label| {
        ui.painter()
            .layout(label, FontId::monospace(10.5), clock_color, width - 10.0)
    };
    let countdown = clock(countdown_label(snap.next_cycle_secs));
    // Reserve the same space for READY and MANUAL so a tick cannot reflow
    // the controls below the clock, even when the countdown wraps.
    let clock_size = if matches!(snap.next_cycle_secs, Some(1..)) {
        countdown.size()
    } else {
        countdown.size().max(clock("NEXT DA 00:00".into()).size())
    };
    let chips = [
        chip("AUTO 5M", snap.auto_cycle_enabled),
        (countdown, clock_color),
        chip("CORE LOC", snap.adaptive_loc_enabled),
        chip("BARNES SFC", snap.barnes_blend_enabled),
    ];
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        let mut clicked = false;
        for (index, (galley, color)) in chips.into_iter().enumerate() {
            let (text, height, sense) = match index {
                0 => (galley.size(), 24.0, Sense::click()),
                1 => (clock_size, 19.0, Sense::hover()),
                _ => (galley.size(), 19.0, Sense::hover()),
            };
            let size = vec2((text.x + 10.0).min(width), (text.y + 6.0).max(height));
            let (rect, response) = ui.allocate_exact_size(size, sense);
            let p = ui.painter();
            let radius = rect.height() * 0.5;
            let mut rim = color.gamma_multiply(0.48);
            if index == 0 {
                response.widget_info(|| {
                    WidgetInfo::selected(
                        WidgetType::Button,
                        ui.is_enabled(),
                        snap.auto_cycle_enabled,
                        galley.text(),
                    )
                });
                if snap.auto_cycle_enabled {
                    p.rect_stroke(
                        rect,
                        radius,
                        Stroke::new(3.0, color.gamma_multiply(0.18)),
                        StrokeKind::Outside,
                    );
                    rim = color;
                }
                if response.hovered() || response.has_focus() {
                    rim = TEXT_PRIMARY;
                }
                clicked = response
                    .on_hover_text("Toggle automatic assimilation every 5 minutes")
                    .clicked();
            }
            p.rect(
                rect,
                radius,
                GLASS_BASE.blend(color.gamma_multiply(0.12)),
                Stroke::new(1.0 / p.pixels_per_point(), rim),
                StrokeKind::Inside,
            );
            p.galley(rect.center() - galley.size() * 0.5, galley, color);
        }
        clicked
    })
    .inner
}

fn status(da: &FlashDaTelemetry) -> (&'static str, Color32) {
    if da.active {
        ("Assimilating", ACCENT_AMBER)
    } else if da.cycle_index == 0 {
        ("Waiting", ACCENT_AMBER)
    } else if da.superobs_count == 0 {
        ("No super-obs", ACCENT_AMBER)
    } else {
        ("Complete", ACCENT_EMERALD)
    }
}

fn header(ui: &mut Ui, da: &FlashDaTelemetry) -> bool {
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), 24.0),
        Layout::right_to_left(Align::Center),
        |ui| {
            let close = pill_button(ui, "×", false, TEXT_PRIMARY)
                .on_hover_text("Close assimilation telemetry")
                .clicked();
            let title = ui.available_rect_before_wrap();
            if title.width() >= 20.0 {
                paint_pulse_dot(
                    ui.painter(),
                    title.left_center() + vec2(7.0, 0.0),
                    3.5,
                    status(da).1,
                    ui.input(|i| i.time),
                );
                let label = match title.width() - 19.0 {
                    w if w >= 140.0 => "FLASHDA + 4DENVAR",
                    w if w >= 55.0 => "FLASHDA",
                    w if w >= 20.0 => "DA",
                    _ => return close,
                };
                ui.allocate_ui_with_layout(
                    title.size() - vec2(19.0, 0.0),
                    Layout::left_to_right(Align::Center),
                    |ui| section_eyebrow(ui, label),
                );
            }
            close
        },
    )
    .inner
}

fn badges(ui: &mut Ui, da: &FlashDaTelemetry) {
    let cycle_label = format!("CYCLE #{}", da.cycle_index);
    let (backend, color) = if da.used_cuda {
        ("CUDA PTX", ACCENT_EMERALD)
    } else {
        ("RAYON", TEXT_SECONDARY)
    };
    let badge_width = |label: &str| {
        ui.painter()
            .layout_no_wrap(label.into(), FontId::monospace(11.0), Color32::PLACEHOLDER)
            .size()
            .x
            + 16.0
    };
    let cycle_width = badge_width(&cycle_label);
    let backend_width = badge_width(backend);
    if ui.available_width() < cycle_width.max(backend_width) {
        let response = ui
            .vertical_centered(|ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                ui.label(
                    RichText::new(cycle_label)
                        .monospace()
                        .size(11.0)
                        .color(ACCENT_CYAN),
                );
                ui.label(RichText::new(backend).monospace().size(11.0).color(color));
            })
            .response;
        if !da.stage_label.is_empty() {
            response.on_hover_text(&da.stage_label);
        }
        return;
    }
    let stacked = ui.available_width() < cycle_width + backend_width + 6.0;
    let badges = row(ui, if stacked { 40.0 } else { 18.0 });
    let painter = ui.painter().with_clip_rect(badges);
    let start = badges.left_top() + vec2(0.0, 9.0);
    let cycle = badge_pill(&painter, start, &cycle_label, ACCENT_CYAN);
    let next = if stacked {
        start + vec2(0.0, 22.0)
    } else {
        cycle.right_center() + vec2(6.0, 0.0)
    };
    let compute = badge_pill(&painter, next, backend, color);
    if !stacked && compute.right() + 80.0 <= badges.right() {
        let (label, color) = status(da);
        painter.text(
            badges.right_center(),
            Align2::RIGHT_CENTER,
            label,
            FontId::proportional(11.0),
            color,
        );
    }
    if !da.stage_label.is_empty() {
        ui.interact(badges, ui.id().with("stage"), Sense::hover())
            .on_hover_text(&da.stage_label);
    }
}

fn valid(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}

/// Nonnegative telemetry formatted directly into the enclosing HUD label.
pub(crate) struct Measurement(pub(crate) f32);

impl fmt::Display for Measurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if valid(self.0) {
            fmt::Display::fmt(&self.0, f)
        } else {
            f.write_str("—")
        }
    }
}

fn reduction(ui: &mut Ui, label: &str, bg: f32, an: f32, unit: &str, accent: Color32) {
    // A zero background has no defined relative change. Never show a gain
    // for a missing measurement or turn an increase into a positive fill.
    let mut value = String::with_capacity(40);
    let _ = write!(
        value,
        "{:.1} → {:.1} {unit}",
        Measurement(bg),
        Measurement(an)
    );
    let mut fraction = 0.0;
    let mut ink = TEXT_SECONDARY;
    if valid(bg) && bg > 0.0 && valid(an) {
        let change = f64::from(an) / f64::from(bg) - 1.0;
        fraction = (-change).max(0.0) as f32;
        let percent = (change * 100.0).round();
        if percent == 0.0 {
            value.push_str(" (0%)");
        } else {
            let _ = write!(value, " ({percent:+.0}%)");
        }
        ink = if change > 0.0 { ACCENT_AMBER } else { accent };
    }
    let width = ui.available_width();
    let key = ui.painter().layout(
        label.into(),
        FontId::proportional(11.5),
        TEXT_SECONDARY,
        width,
    );
    let number = ui
        .painter()
        .layout(value, FontId::monospace(12.0), ink, width);
    let (offset, height) = if key.size().x + number.size().x + 8.0 > width {
        (vec2(0.0, key.size().y), key.size().y + number.size().y)
    } else {
        (
            vec2(width - number.size().x, 0.0),
            key.size().y.max(number.size().y),
        )
    };
    let rect = row(ui, height + 13.0);
    // Leave room for glyph overhang at fractional scale factors.
    let painter = ui.painter();
    painter.galley(rect.left_top(), key, TEXT_SECONDARY);
    painter.galley(rect.left_top() + offset, number, ink);
    let track = rect.split_top_bottom_at_y(rect.bottom() - 8.0).1;
    paint_meter_bar(painter, track, fraction, accent, "", "");
}

fn convergence(ui: &mut Ui, bg: &[f32], an: &[f32]) {
    // Align the newest samples. Bound per-frame work to the visible resolution.
    let n = bg.len().min(an.len()).min(128);
    if n < 2 {
        return;
    }
    let bg = &bg[bg.len() - n..];
    let an = &an[an.len() - n..];
    // Independent autoscaling would make different residuals look identical.
    let peak = bg
        .iter()
        .chain(an)
        .copied()
        .filter(|&v| valid(v))
        .fold(0.0, f32::max);
    let rect = row(ui, 74.0);
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, 7.0, GLASS_BASE);
    let legend = rect.shrink(8.0);
    let amber = ACCENT_AMBER.gamma_multiply(0.72);
    let font = FontId::monospace(10.5);
    let title = p.layout_no_wrap("dBZ RMS".into(), font.clone(), TEXT_SECONDARY);
    if title.size().x <= legend.width() {
        p.galley(legend.left_top(), title, TEXT_SECONDARY);
    }
    if legend.width() >= 190.0 {
        p.text(
            legend.right_top() - vec2(62.0, 0.0),
            Align2::RIGHT_TOP,
            "Background",
            font.clone(),
            amber,
        );
        p.text(
            legend.right_top(),
            Align2::RIGHT_TOP,
            "Analysis",
            font,
            ACCENT_EMERALD,
        );
    }
    let plot = legend.split_top_bottom_at_y(rect.top() + 28.0).1;
    for y in [plot.top(), plot.center().y, plot.bottom()] {
        p.hline(plot.x_range(), y, Stroke::new(1.0, GLASS_RIM));
    }
    trace(&p, plot, bg, peak, amber);
    trace(&p, plot, an, peak, ACCENT_EMERALD);
}

fn trace(p: &Painter, plot: Rect, values: &[f32], peak: f32, color: Color32) {
    if values.len() < 2 || !plot.is_positive() {
        return;
    }
    let last = values.len() - 1;
    let mut previous = None;
    for (i, &value) in values.iter().enumerate() {
        if !valid(value) {
            previous = None;
            continue;
        }
        let x = i as f32 / last as f32;
        let y = if peak > 0.0 { value / peak } else { 0.0 };
        let point = plot.left_bottom() + vec2(x * plot.width(), -y * plot.height());
        if let Some(from) = previous {
            if color == ACCENT_EMERALD {
                p.line_segment([from, point], Stroke::new(5.0, color.gamma_multiply(0.19)));
            }
            p.line_segment([from, point], Stroke::new(1.6, color));
        }
        if i == last {
            p.circle_filled(point, 5.0, color.gamma_multiply(0.22));
            p.circle_filled(point, 2.5, color);
        } else if previous.is_none() && !valid(values[i + 1]) {
            p.circle_filled(point, 1.5, color);
        }
        previous = Some(point);
    }
}

fn telemetry_grid(ui: &mut Ui, snap: &DaHudSnapshot) {
    let da = &snap.telemetry;
    let cells = [
        ("Super-Obs", da.superobs_count.to_string()),
        ("Radars", da.radar_sites_used.to_string()),
        ("ASOS Blended", snap.surface_stations_blended.to_string()),
        (
            "Loc Radius",
            format!("{:.1} km", Measurement(snap.effective_loc_km)),
        ),
        ("Total ms", format!("{:.1}", Measurement(da.total_da_ms))),
        (
            "Peak VRAM MB",
            format!("{:.0}", Measurement(da.peak_vram_mb)),
        ),
    ];
    if ui.available_width() < 86.0 {
        ui.vertical_centered(|ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
            ui.spacing_mut().item_spacing.y = 3.0;
            for (label, value) in cells {
                ui.label(RichText::new(label).size(10.5).color(TEXT_MUTED));
                ui.label(
                    RichText::new(value)
                        .monospace()
                        .size(13.0)
                        .color(TEXT_PRIMARY),
                );
            }
        });
        return;
    }
    let cols = ((ui.available_width() / 86.0) as usize).clamp(1, 3);
    let grid = row(ui, 40.0 * (cells.len() / cols) as f32);
    let width = grid.width() / cols as f32;
    let p = ui.painter();
    for (i, (label, value)) in cells.into_iter().enumerate() {
        let min = grid.min + vec2((i % cols) as f32 * width, (i / cols) as f32 * 40.0);
        let cell = Rect::from_min_size(min, vec2(width, 40.0));
        if i % cols != 0 {
            p.vline(
                cell.left(),
                cell.shrink(5.0).y_range(),
                Stroke::new(1.0, GLASS_RIM),
            );
        }
        let p = p.with_clip_rect(cell);
        p.text(
            cell.center() - vec2(0.0, 8.0),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(10.5),
            TEXT_MUTED,
        );
        let value = p.layout_no_wrap(value, FontId::monospace(13.0), TEXT_PRIMARY);
        p.galley(
            cell.center() + vec2(0.0, 8.0) - value.size() * 0.5,
            value,
            TEXT_PRIMARY,
        );
    }
}

fn actions(ui: &mut Ui, layer: Option<&str>, action: &mut DaHudAction) {
    let mut buttons = [
        (
            "ΔdBZ Map",
            layer == Some("dBZ INC"),
            ACCENT_EMERALD,
            &mut action.toggle_delta_dbz_overlay,
        ),
        (
            "P(45 dBZ)",
            layer == Some("P(45)"),
            ACCENT_CYAN,
            &mut action.toggle_prob_overlay,
        ),
        (
            "Cycle Now",
            false,
            ACCENT_AMBER,
            &mut action.trigger_cycle_now,
        ),
    ];
    let cols = ((ui.available_width() / 90.0) as usize).clamp(1, 3);
    for group in buttons.chunks_mut(cols) {
        ui.columns(group.len(), |columns| {
            for (col, (label, active, color, clicked)) in columns.iter_mut().zip(group) {
                col.vertical_centered(|ui| {
                    **clicked = if ui.available_width() < 80.0 {
                        ui.spacing_mut().button_padding.x = 3.0;
                        ui.add(
                            egui::Button::new(*label)
                                .wrap()
                                .selected(*active)
                                .corner_radius(10),
                        )
                    } else {
                        pill_button(ui, label, *active, *color)
                    }
                    .clicked();
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{
        Event, FullOutput, Modifiers, PointerButton, RawInput, Shape, epaint::Primitive, pos2,
    };

    fn sample() -> DaHudSnapshot {
        DaHudSnapshot {
            telemetry: FlashDaTelemetry {
                cycle_index: 1,
                superobs_count: 12743,
                radar_sites_used: 4,
                total_da_ms: 37.4,
                peak_vram_mb: 1820.0,
                bg_refl_rms_dbz: 40.8,
                an_refl_rms_dbz: 1.9,
                bg_vel_rms_mps: 11.2,
                an_vel_rms_mps: 0.2,
                used_cuda: true,
                ..Default::default()
            },
            bg_dbz_history: vec![40.8],
            an_dbz_history: vec![1.9],
            surface_stations_blended: 19,
            effective_loc_km: 18.0,
            active_layer_code: Some("dBZ INC".into()),
            ..Default::default()
        }
    }

    struct Hud {
        ctx: Context,
        screen: Rect,
        anchor: Pos2,
        open: bool,
    }

    impl Hud {
        fn new() -> Self {
            let ctx = Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            Self {
                ctx,
                screen: Rect::from_min_size(Pos2::ZERO, vec2(900.0, 700.0)),
                anchor: pos2(840.0, 48.0),
                open: true,
            }
        }

        fn frame(&mut self, snap: &DaHudSnapshot, events: Vec<Event>) -> (FullOutput, DaHudAction) {
            let mut action = DaHudAction::default();
            let input = RawInput {
                screen_rect: Some(self.screen),
                events,
                ..Default::default()
            };
            let out = self.ctx.run_ui(input, |ui| {
                let before = ui.available_rect_before_wrap();
                action = draw_da_telemetry_card(ui.ctx(), &mut self.open, snap, self.anchor);
                assert_eq!(before, ui.available_rect_before_wrap());
            });
            for primitive in self
                .ctx
                .tessellate(out.shapes.clone(), out.pixels_per_point)
            {
                assert!(primitive.clip_rect.is_finite());
                if let Primitive::Mesh(mesh) = primitive.primitive {
                    assert!(mesh.is_valid());
                    assert!(
                        mesh.vertices
                            .iter()
                            .all(|v| v.pos.is_finite() && v.uv.is_finite())
                    );
                }
            }
            (out, action)
        }

        fn render(&mut self, snap: &DaHudSnapshot) -> FullOutput {
            // Allow the invisible sizing pass and the 140 ms entrance to finish.
            if self.ctx.memory(|m| m.area_rect(Id::new(CARD_ID)).is_none()) {
                for _ in 0..9 {
                    self.frame(snap, vec![]);
                }
            }
            self.frame(snap, vec![]);
            let (out, action) = self.frame(snap, vec![]);
            assert_eq!(action, DaHudAction::default());
            out
        }

        fn bounds(&self) -> Rect {
            self.ctx.memory(|m| m.area_rect(Id::new(CARD_ID)).unwrap())
        }

        fn click(&mut self, snap: &DaHudSnapshot, label: &str) -> DaHudAction {
            let out = self.render(snap);
            let pos = text_rect(&out, label).center();
            let button = |pressed| Event::PointerButton {
                pos,
                pressed,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            };
            self.frame(
                snap,
                vec![Event::PointerMoved(pos), button(true), button(false)],
            )
            .1
        }
    }

    fn labels(out: &FullOutput) -> impl Iterator<Item = (&str, Rect)> {
        out.shapes.iter().filter_map(|s| match &s.shape {
            Shape::Text(t) => Some((t.galley.text(), t.visual_bounding_rect())),
            _ => None,
        })
    }

    fn text_rect(out: &FullOutput, label: &str) -> Rect {
        labels(out)
            .find(|(s, _)| *s == label)
            .unwrap_or_else(|| panic!("missing {label:?} in {:?}", labels(out).collect::<Vec<_>>()))
            .1
    }

    fn lines(out: &FullOutput, color: Color32) -> Vec<[Pos2; 2]> {
        out.shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::LineSegment { points, stroke } if stroke.color == color => Some(*points),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn countdown_formats_remaining_time_and_scheduler_states() {
        assert_eq!(countdown_label(Some(252)), "NEXT DA 04:12");
        assert_eq!(countdown_label(Some(60)), "NEXT DA 01:00");
        assert_eq!(countdown_label(Some(1)), "NEXT DA 00:01");
        assert_eq!(countdown_label(Some(0)), "READY");
        assert_eq!(countdown_label(None), "MANUAL");
    }

    #[test]
    fn auto_cycle_click_only_requests_one_toggle() {
        let mut hud = Hud::new();
        let mut snap = sample();
        for enabled in [false, true] {
            snap.auto_cycle_enabled = enabled;
            snap.next_cycle_secs = enabled.then_some(252);
            assert_eq!(
                hud.click(&snap, "AUTO 5M"),
                DaHudAction {
                    toggle_auto_cycle: true,
                    ..Default::default()
                }
            );
            assert_eq!(hud.frame(&snap, vec![]).1, DaHudAction::default());
            assert!(hud.open);
        }
        for label in ["NEXT DA 04:12", "CORE LOC", "BARNES SFC"] {
            assert_eq!(hud.click(&snap, label), DaHudAction::default());
        }
    }

    #[test]
    fn scheduler_states_keep_controls_still_and_light_chips_independently() {
        let mut hud = Hud::new();
        hud.screen = Rect::from_min_size(Pos2::ZERO, vec2(104.0, 960.0));
        hud.anchor = hud.screen.right_top();
        let mut snap = sample();
        let initial = hud.render(&snap);
        for (seconds, label, loc, barnes) in [
            (Some(252), "NEXT DA 04:12", true, false),
            (Some(0), "READY", false, true),
            (None, "MANUAL", false, false),
        ] {
            snap.next_cycle_secs = seconds;
            snap.adaptive_loc_enabled = loc;
            snap.barnes_blend_enabled = barnes;
            let out = hud.frame(&snap, vec![]).0;
            text_rect(&out, label);
            for control in ["AUTO 5M", "Cycle Now"] {
                assert_eq!(text_rect(&out, control), text_rect(&initial, control));
            }
            for (chip, enabled) in [("CORE LOC", loc), ("BARNES SFC", barnes)] {
                let ink = if enabled { ACCENT_EMERALD } else { TEXT_MUTED };
                assert!(out.shapes.iter().any(|s| matches!(&s.shape, Shape::Text(t)
                    if t.galley.text() == chip && t.fallback_color == ink)));
            }
        }
    }

    #[test]
    fn refresh_bar_wraps_without_clipping_or_overlapping_at_display_scales() {
        let snap = DaHudSnapshot {
            next_cycle_secs: Some(252),
            auto_cycle_enabled: true,
            adaptive_loc_enabled: true,
            barnes_blend_enabled: true,
            ..sample()
        };
        for scale in [1.0, 1.25, 1.5, 1.75, 2.0] {
            let mut hud = Hud::new();
            hud.ctx.set_pixels_per_point(scale);
            for width in [WIDTH, 240.0, 180.0, 120.0, 104.0, 90.0, 72.0, 56.0] {
                hud.screen = Rect::from_min_size(Pos2::ZERO, vec2(width, 1800.0));
                hud.anchor = hud.screen.right_top();
                let out = hud.render(&snap);
                assert_eq!(out.pixels_per_point, scale);
                assert!(
                    hud.screen.expand(0.5).contains_rect(hud.bounds()),
                    "{width} at {scale}: {:?}",
                    hud.bounds()
                );
                for shape in &out.shapes {
                    if let Shape::Text(t) = &shape.shape {
                        assert!(
                            !t.galley.elided,
                            "truncated {:?} at {width} points, scale {scale}",
                            t.galley.text()
                        );
                        assert!(
                            shape
                                .clip_rect
                                .expand(1.0)
                                .contains_rect(t.visual_bounding_rect()),
                            "clipped {:?} at {width} points, scale {scale}",
                            t.galley.text()
                        );
                    }
                }
                let rects = ["AUTO 5M", "NEXT DA 04:12", "CORE LOC", "BARNES SFC"]
                    .map(|label| text_rect(&out, label));
                for (i, rect) in rects.iter().enumerate() {
                    assert!(
                        hud.bounds().shrink(11.0).contains_rect(*rect),
                        "{width} at {scale}: {rect:?}"
                    );
                    assert!(rects[..i].iter().all(|r| !r.intersects(*rect)));
                }
                if width <= 120.0 {
                    assert!(
                        rects
                            .windows(2)
                            .all(|pair| pair[0].bottom() < pair[1].top())
                    );
                    assert!(hud.click(&snap, "AUTO 5M").toggle_auto_cycle);
                }
            }
        }
    }

    #[test]
    fn opening_glides_then_stays_anchored_and_replays_after_hidden_frames() {
        let mut hud = Hud::new();
        let snap = sample();
        hud.frame(&snap, vec![]);
        hud.frame(&snap, vec![]);
        let start = hud.bounds().top();
        assert!(start > hud.anchor.y);
        hud.frame(&snap, vec![]);
        assert!(hud.bounds().top() < start);
        for _ in 0..9 {
            hud.frame(&snap, vec![]);
        }
        let settled = hud.bounds();
        assert_eq!(settled.right_top(), hud.anchor);
        assert!(hud.click(&snap, "AUTO 5M").toggle_auto_cycle);
        assert_eq!(hud.bounds(), settled);
        hud.open = false;
        hud.frame(&snap, vec![]);
        hud.open = true;
        hud.frame(&snap, vec![]);
        assert!(hud.bounds().top() > settled.top());
    }

    #[test]
    fn single_cycle_has_two_proportional_meters_and_no_plot() {
        let mut hud = Hud::new();
        let out = hud.render(&sample());
        let card = hud.bounds();
        assert_eq!(card.right_top(), hud.anchor);
        assert_eq!(card.width(), WIDTH);
        for label in [
            "FLASHDA + 4DENVAR",
            "CYCLE #1",
            "CUDA PTX",
            "Complete",
            "×",
            "Reflectivity RMS",
            "40.8 → 1.9 dBZ (-95%)",
            "Radial Velocity RMS",
            "11.2 → 0.2 m/s (-98%)",
            "Super-Obs",
            "12743",
            "Radars",
            "4",
            "ASOS Blended",
            "19",
            "Loc Radius",
            "18.0 km",
            "Total ms",
            "37.4",
            "Peak VRAM MB",
            "1820",
            "ΔdBZ Map",
            "P(45 dBZ)",
            "Cycle Now",
        ] {
            assert!(card.contains_rect(text_rect(&out, label)), "{label}");
        }
        assert!(!labels(&out).any(|(s, _)| s == "dBZ RMS"));
        for (color, fraction) in [
            (ACCENT_EMERALD, 1.0 - 1.9 / 40.8),
            (ACCENT_CYAN, 1.0 - 0.2 / 11.2),
        ] {
            let width = out
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Rect(r) if r.fill == color.gamma_multiply_u8(196) => {
                        Some(r.rect.width())
                    }
                    _ => None,
                })
                .unwrap();
            assert!((width - (card.width() - 28.0) * fraction).abs() < 1.0);
        }
    }

    #[test]
    fn second_completed_cycle_adds_both_traces_and_updates_pulse() {
        let mut hud = Hud::new();
        let mut snap = sample();
        snap.telemetry.active = true;
        let running = hud.render(&snap);
        let dot = |out: &FullOutput, color| {
            out.shapes
                .iter()
                .any(|s| matches!(&s.shape, Shape::Circle(c) if c.radius == 3.5 && c.fill == color))
        };
        assert!(dot(&running, ACCENT_AMBER));
        snap.telemetry.active = false;
        snap.telemetry.cycle_index = 2;
        snap.bg_dbz_history.push(30.0);
        snap.an_dbz_history.push(1.2);
        let complete = hud.frame(&snap, vec![]).0;
        assert!(dot(&complete, ACCENT_EMERALD));
        assert_eq!(lines(&complete, ACCENT_AMBER.gamma_multiply(0.72)).len(), 1);
        assert_eq!(lines(&complete, ACCENT_EMERALD).len(), 1);
    }

    #[test]
    fn histories_use_one_scale_and_align_latest_cycles() {
        let mut hud = Hud::new();
        let mut snap = sample();
        let _ = hud.render(&snap);
        let before = hud.bounds();
        snap.telemetry.cycle_index = 3;
        snap.telemetry.active = true;
        snap.telemetry.used_cuda = false;
        snap.bg_dbz_history = vec![999.0, 40.0, 30.0, 20.0];
        snap.an_dbz_history = vec![20.0, 10.0, 0.0];
        let out = hud.frame(&snap, vec![]).0;
        assert!(hud.bounds().height() > before.height());
        for label in [
            "CYCLE #3",
            "RAYON",
            "Assimilating",
            "dBZ RMS",
            "Background",
            "Analysis",
        ] {
            text_rect(&out, label);
        }
        let bg = lines(&out, ACCENT_AMBER.gamma_multiply(0.72));
        let an = lines(&out, ACCENT_EMERALD);
        assert_eq!((bg.len(), an.len()), (2, 2));
        assert_eq!(bg[0][0].x, an[0][0].x);
        assert_eq!(bg[1][1].y, an[0][0].y);
        assert!(bg[0][0].y < an[0][0].y && an[0][0].y < an[1][1].y);
        assert_eq!(bg[1][1].x, an[1][1].x);
    }

    #[test]
    fn unmatched_and_extreme_histories_keep_the_plot_finite() {
        let mut hud = Hud::new();
        let mut snap = sample();
        snap.bg_dbz_history = vec![f32::MAX, 0.0, f32::MIN_POSITIVE];
        for history in [vec![], vec![1.0]] {
            snap.an_dbz_history = history;
            let output = hud.render(&snap);
            assert!(!labels(&output).any(|(label, _)| label == "dBZ RMS"));
        }
        snap.an_dbz_history = vec![f32::INFINITY, 0.0, f32::MAX];
        let output = hud.render(&snap);
        assert_eq!(lines(&output, ACCENT_EMERALD).len(), 1);
        assert_eq!(lines(&output, ACCENT_AMBER.gamma_multiply(0.72)).len(), 2);
    }

    #[test]
    fn invalid_samples_leave_gaps_and_zero_has_no_relative_change() {
        let mut hud = Hud::new();
        let mut snap = DaHudSnapshot::default();
        let empty = hud.render(&snap);
        text_rect(&empty, "0.0 → 0.0 dBZ");
        text_rect(&empty, "Waiting");
        snap.telemetry.bg_refl_rms_dbz = f32::NAN;
        snap.telemetry.an_vel_rms_mps = f32::INFINITY;
        snap.effective_loc_km = -1.0;
        snap.telemetry.total_da_ms = f32::NEG_INFINITY;
        snap.bg_dbz_history = vec![0.0; 4];
        snap.an_dbz_history = vec![0.0, f32::NAN, 0.0, 0.0];
        let out = hud.render(&snap);
        text_rect(&out, "— → 0.0 dBZ");
        text_rect(&out, "0.0 → — m/s");
        assert!(
            !labels(&out).any(|(s, _)| s.contains("NaN") || s.contains("inf") || s.contains('%'))
        );
        let an = lines(&out, ACCENT_EMERALD);
        assert_eq!(an.len(), 1);
        assert_eq!(an[0][0].y, an[0][1].y);
        snap.telemetry.bg_vel_rms_mps = 2.0;
        snap.telemetry.an_vel_rms_mps = 3.0;
        let worse = hud.render(&snap);
        text_rect(&worse, "2.0 → 3.0 m/s (+50%)");
        assert!(!worse.shapes.iter().any(
            |s| matches!(&s.shape, Shape::Rect(r) if r.fill == ACCENT_CYAN.gamma_multiply_u8(196))
        ));
    }

    #[test]
    fn clicks_dispatch_one_request_and_close_hides_card() {
        let mut hud = Hud::new();
        let mut snap = sample();
        assert_eq!(
            hud.click(&snap, "ΔdBZ Map"),
            DaHudAction {
                toggle_delta_dbz_overlay: true,
                ..Default::default()
            }
        );
        snap.active_layer_code = Some("P(45)".into());
        assert_eq!(
            hud.click(&snap, "P(45 dBZ)"),
            DaHudAction {
                toggle_prob_overlay: true,
                ..Default::default()
            }
        );
        snap.active_layer_code = Some("TPI".into());
        assert_eq!(
            hud.click(&snap, "Cycle Now"),
            DaHudAction {
                trigger_cycle_now: true,
                ..Default::default()
            }
        );
        assert!(hud.open);
        assert_eq!(
            hud.click(&snap, "×"),
            DaHudAction {
                close: true,
                ..Default::default()
            }
        );
        assert!(!hud.open);
        let (out, action) = hud.frame(&snap, vec![]);
        assert_eq!(action, DaHudAction::default());
        assert_eq!(labels(&out).count(), 0);
    }

    #[test]
    fn narrow_readouts_wrap_without_losing_the_percentage() {
        let mut hud = Hud::new();
        hud.screen = Rect::from_min_size(Pos2::ZERO, vec2(120.0, 800.0));
        let snap = sample();
        let out = hud.render(&snap);
        for label in ["40.8 → 1.9 dBZ (-95%)", "11.2 → 0.2 m/s (-98%)"] {
            let rect = text_rect(&out, label);
            assert!(rect.height() > 16.0);
            assert!(hud.bounds().shrink(11.0).contains_rect(rect));
        }
        assert!(hud.click(&snap, "Cycle Now").trigger_cycle_now);
    }

    #[test]
    fn narrow_offset_screens_clamp_anchor_and_keep_close_reachable() {
        let mut hud = Hud::new();
        let snap = sample();
        for (w, h) in [
            (240.0, 540.0),
            (180.0, 240.0),
            (104.0, 164.0),
            (310.0, 510.0),
        ] {
            hud.screen = Rect::from_min_size(pos2(30.0, 20.0), vec2(w, h));
            hud.anchor = pos2(-500.0, 999.0);
            let out = hud.render(&snap);
            let bounds = hud.bounds();
            assert!(
                hud.screen.expand(0.5).contains_rect(bounds),
                "{bounds:?} in {:?}",
                hud.screen
            );
            assert!(bounds.contains_rect(text_rect(&out, "×")));
        }
        hud.anchor = pos2(f32::NAN, f32::NAN);
        hud.render(&snap);
        assert_eq!(hud.bounds().right_top(), hud.screen.right_top());
        assert!(hud.click(&snap, "×").close);
    }
}
