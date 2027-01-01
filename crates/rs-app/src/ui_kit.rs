//! Obsidian glass surfaces, controls and telemetry for the radar HUD.
//! Painter functions take bounds in points. Hairlines follow the display scale.

use std::sync::Arc;

use crate::theme::GLASS_SPECULAR;
use egui::{
    emath::GuiRounding,
    pos2,
    text::{Galley, LayoutJob, TextFormat, TextWrapping},
    vec2,
};

use egui::{
    Color32, FontId, Frame, Margin, Mesh, Painter, Pos2, Rect, Response, Sense, Shadow, Shape,
    Stroke, StrokeKind, Ui, WidgetInfo, WidgetType,
};

const ICE: Color32 = Color32::from_rgb(228, 237, 247);
const MUTED: Color32 = Color32::from_rgb(143, 165, 189);
const PANEL_RIM: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 26);
const PANEL_SHEEN: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 14);
const TRANSITION: f32 = 0.14;
const PILL_HEIGHT: f32 = 24.0;

fn obsidian(elevated: bool) -> Color32 {
    if elevated {
        Color32::from_rgba_unmultiplied(14, 20, 34, 238)
    } else {
        Color32::from_rgba_unmultiplied(9, 13, 22, 232)
    }
}

fn drawable(rect: Rect) -> bool {
    rect.is_positive() && rect.is_finite() && rect.size().length_sq().is_finite()
}

fn pixel(painter: &Painter) -> f32 {
    painter.pixels_per_point().recip()
}

// Painter-only readouts should respect clipping and overlapping windows without
// registering an interactive widget over the map.
fn hovered(painter: &Painter, rect: Rect) -> bool {
    painter
        .ctx()
        .rect_contains_pointer(painter.layer_id(), rect.intersect(painter.clip_rect()))
}

fn capsule_highlight(painter: &Painter, rect: Rect, hover: f32) {
    let scale = painter.pixels_per_point();
    let px = pixel(painter);
    let radius = rect.height() * 0.5;
    let left = (rect.left() + radius).round_to_pixels(scale);
    let right = (rect.right() - radius).round_to_pixels(scale);
    if right <= left || rect.height() < px {
        return;
    }
    // Center the hairline on the first pixel row, clear of both rounded ends.
    let y = rect.top().round_to_pixels(scale) + 0.5 * px;
    let color = GLASS_SPECULAR.lerp_to_gamma(Color32::from_white_alpha(76), hover);
    painter.hline(left..=right, y, Stroke::new(px, color));
}

/// Paint a floating panel. Allow four points outside the body for the shadow.
pub fn paint_glass_panel(painter: &Painter, rect: Rect, radius: f32, elevated: bool) {
    if !drawable(rect) {
        return;
    }
    let rect = rect.round_to_pixels(painter.pixels_per_point());
    if !rect.is_positive() {
        return;
    }
    let r = radius.max(0.0).min(rect.width().min(rect.height()) * 0.5);
    let px = pixel(painter);
    for (spread, alpha) in [(4.0, 14), (1.5, 26)] {
        painter.rect_filled(
            rect.expand(spread),
            r + spread,
            Color32::from_black_alpha(alpha),
        );
    }
    painter.rect_filled(rect, r, obsidian(elevated));

    // A dark inner keyline separates the rim from bright radar returns.
    let inner = rect.shrink(px);
    if inner.is_positive() {
        painter.rect_stroke(
            inner,
            (r - px).max(0.0),
            Stroke::new(px, Color32::from_black_alpha(64)),
            StrokeKind::Inside,
        );
    }
    painter.rect_stroke(rect, r, Stroke::new(px, PANEL_RIM), StrokeKind::Inside);
    if rect.width() > 2.0 * r {
        let left = rect.left() + r;
        let right = rect.right() - r;
        // Fade the reflection into the body and taper it before the curved corners.
        let depth = (rect.height() * 0.25).min(18.0);
        if depth > px {
            let fade = depth.min((right - left) * 0.5);
            let top = rect.top() + px;
            let bottom = rect.top() + depth;
            let mut sheen = Mesh::default();
            sheen.colored_vertex(pos2(left, top), Color32::TRANSPARENT);
            sheen.colored_vertex(pos2(left + fade, top), PANEL_SHEEN);
            sheen.colored_vertex(pos2(left, bottom), Color32::TRANSPARENT);
            sheen.colored_vertex(pos2(right - fade, top), PANEL_SHEEN);
            sheen.colored_vertex(pos2(right, bottom), Color32::TRANSPARENT);
            sheen.colored_vertex(pos2(right, top), Color32::TRANSPARENT);
            sheen.indices.extend([0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5]);
            painter.add(sheen);
        }
        painter.hline(
            left..=right,
            rect.top() + 0.5 * px,
            Stroke::new(px, Color32::from_white_alpha(54)),
        );
    }
}

/// Layout-aware companion to [`paint_glass_panel`] for drawers and HUD islands.
pub fn glass_frame(radius: f32, elevated: bool) -> Frame {
    Frame::new()
        .inner_margin(Margin::symmetric(10, 8))
        .corner_radius(radius.max(0.0))
        .fill(obsidian(elevated))
        .stroke(Stroke::new(1.0, PANEL_RIM))
        .shadow(Shadow {
            offset: [0, 2],
            blur: if elevated { 14 } else { 8 },
            spread: 1,
            color: Color32::from_black_alpha(if elevated { 72 } else { 46 }),
        })
}

// Use placeholder ink to keep animated colors out of the text layout cache key.
fn single_line(painter: &Painter, text: &str, font: FontId, width: f32) -> Arc<Galley> {
    let mut job = LayoutJob::simple_singleline(text.to_owned(), font, Color32::PLACEHOLDER);
    job.wrap = TextWrapping::truncate_at_width(width.max(0.0));
    painter.layout_job(job)
}

fn centered(painter: &Painter, rect: Rect, galley: Arc<Galley>, color: Color32) {
    let pos = rect.center() - galley.size() * 0.5;
    painter.with_clip_rect(rect).galley(pos, galley, color);
}

fn paint_capsule(
    ui: &Ui,
    rect: Rect,
    response: &Response,
    galley: Arc<Galley>,
    active: bool,
    accent: Color32,
    recessed: bool,
) {
    if !drawable(rect) {
        return;
    }
    let painter = ui.painter();
    let animate = |key: &str, on| {
        painter
            .ctx()
            .animate_bool_with_time(response.id.with(key), on, TRANSITION)
    };
    let focused = response.has_focus();
    let hover = animate("hover", response.hovered() || focused);
    let selected = animate("active", active);
    let r = rect.height() * 0.5;
    let px = pixel(painter);
    let (base, border) = if recessed {
        (Color32::TRANSPARENT, Color32::TRANSPARENT)
    } else {
        (obsidian(true), Color32::from_white_alpha(28))
    };
    let face = base.lerp_to_gamma(Color32::from_rgba_unmultiplied(36, 48, 69, 245), hover);
    let rim = border.lerp_to_gamma(Color32::from_white_alpha(78), hover);
    if selected > 0.0 {
        painter.rect_stroke(
            rect,
            r,
            Stroke::new(3.0 * px, accent.gamma_multiply(0.15 * selected)),
            StrokeKind::Outside,
        );
    }
    painter.rect_filled(rect, r, face);
    painter.rect(
        rect,
        r,
        accent.gamma_multiply_u8(36).gamma_multiply(selected),
        Stroke::new(px, rim.lerp_to_gamma(accent, selected)),
        StrokeKind::Inside,
    );
    if !recessed || selected > 0.0 || hover > 0.0 {
        capsule_highlight(painter, rect, hover);
    }
    if focused {
        painter.rect_stroke(rect, r, ui.visuals().selection.stroke, StrokeKind::Outside);
    }
    let ink = ICE
        .lerp_to_gamma(Color32::WHITE, hover)
        .lerp_to_gamma(ICE.lerp_to_gamma(accent, 0.48), selected);
    centered(painter, rect, galley, ink);
}

/// A selectable action. The caller owns the state and handles the returned click.
pub fn pill_button(ui: &mut Ui, label: &str, active: bool, accent: Color32) -> Response {
    let available = ui.available_width();
    let galley = single_line(
        ui.painter(),
        label,
        FontId::proportional(12.5),
        available - 16.0,
    );
    let width = (galley.size().x + 20.0).max(PILL_HEIGHT).min(available);
    let (rect, response) = ui.allocate_exact_size(vec2(width, PILL_HEIGHT), Sense::click());
    response
        .widget_info(|| WidgetInfo::selected(WidgetType::Button, ui.is_enabled(), active, label));
    paint_capsule(ui, rect, &response, galley, active, accent, false);
    response
}

fn recessed_track(painter: &Painter, rect: Rect) {
    painter.rect(
        rect,
        rect.height() * 0.5,
        Color32::from_rgba_unmultiplied(3, 6, 13, 230),
        Stroke::new(pixel(painter), Color32::from_white_alpha(25)),
        StrokeKind::Inside,
    );
}

/// Returns true only when an interaction changes the selection. Use a stable,
/// distinct `id` for each control in the same UI, even if the labels change.
pub fn segmented_control<T: Copy + PartialEq>(
    ui: &mut Ui,
    id: &str,
    items: &[(T, &str)],
    current: &mut T,
    accent: Color32,
) -> bool {
    const INSET: f32 = 3.0;
    if items.is_empty() || ui.available_width() <= INSET * 2.0 {
        return false;
    }
    let count = items.len() as f32;
    let limit = (ui.available_width() - INSET * 2.0) / count;
    let mut width = PILL_HEIGHT;
    let labels: Vec<_> = items
        .iter()
        .map(|&(_, label)| {
            let galley = single_line(
                ui.painter(),
                label,
                FontId::proportional(12.0),
                limit - 10.0,
            );
            width = width.max(galley.size().x + 18.0);
            galley
        })
        .collect();
    width = width.min(limit);
    let size = vec2(width * count, PILL_HEIGHT) + vec2(INSET, INSET) * 2.0;
    let (track, _) = ui.allocate_exact_size(size, Sense::hover());
    recessed_track(ui.painter(), track);
    let inner = track.shrink(INSET);
    let group = ui.make_persistent_id(id);
    let mut changed = false;
    // Resolve clicks before painting so switching in either direction starts
    // the two capsule transitions on the same frame.
    let responses: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(i, &(value, _))| {
            let min = inner.min + vec2(i as f32 * width, 0.0);
            let rect = Rect::from_min_size(min, vec2(width, inner.height()));
            let mut response = ui.interact(rect, group.with(i), Sense::click());
            if response.clicked() && value != *current {
                *current = value;
                response.mark_changed();
                changed = true;
            }
            response
        })
        .collect();
    for ((&(value, label), galley), response) in items.iter().zip(labels).zip(responses) {
        let active = *current == value;
        response.widget_info(|| {
            WidgetInfo::selected(WidgetType::RadioButton, ui.is_enabled(), active, label)
        });
        paint_capsule(ui, response.rect, &response, galley, active, accent, true);
    }
    changed
}

/// Paint a live beacon with a two-second sonar sweep. Pass egui's input time in seconds.
pub fn paint_pulse_dot(
    painter: &Painter,
    center: Pos2,
    radius: f32,
    color: Color32,
    time_sec: f64,
) {
    let bounds = Rect::from_center_size(center, vec2(radius, radius) * 7.0);
    if !drawable(bounds) || !bounds.intersects(painter.clip_rect()) {
        return;
    }
    let phase = if time_sec.is_finite() {
        (time_sec.rem_euclid(2.0) * 0.5) as f32
    } else {
        0.0
    };
    painter.circle_stroke(
        center,
        radius * (1.0 + 2.25 * phase),
        Stroke::new(1.25, color.gamma_multiply(0.72 * (1.0 - phase).powi(2))),
    );
    painter.circle_filled(center, radius * 1.8, color.gamma_multiply_u8(25));
    painter.circle_filled(center, radius * 1.3, color.gamma_multiply_u8(50));
    painter.circle_filled(center, radius, color);
    painter.circle_filled(
        center,
        radius * 0.5,
        color.lerp_to_gamma(Color32::WHITE, 0.6),
    );
    painter
        .ctx()
        .request_repaint_after(std::time::Duration::from_millis(33));
}

/// Autoscale finite samples, retaining the time slots of missing data as gaps.
/// Flat series sit on the midline. A single sample sits at the center.
pub fn paint_sparkline(
    painter: &Painter,
    rect: Rect,
    values: &[f32],
    color: Color32,
    fill_alpha: u8,
) {
    if !drawable(rect) || !rect.intersects(painter.clip_rect()) {
        return;
    }
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for &value in values.iter().filter(|v| v.is_finite()) {
        low = low.min(value);
        high = high.max(value);
    }
    if low > high {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let inset = 3.5_f32.min(rect.width().min(rect.height()) * 0.25);
    let plot = rect.shrink(inset);
    // Promote before subtracting: finite f32 extrema can span more than f32::MAX.
    let span = f64::from(high) - f64::from(low);
    let mut run = Vec::new();
    let mut last = rect.center();
    for (i, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            paint_run(
                &painter,
                std::mem::take(&mut run),
                rect.bottom(),
                color,
                fill_alpha,
            );
            continue;
        }
        let x = if values.len() == 1 {
            0.5
        } else {
            i as f32 / (values.len() - 1) as f32
        };
        let y = if span == 0.0 {
            0.5
        } else {
            ((f64::from(high) - f64::from(value)) / span) as f32
        };
        last = plot.min + vec2(x * plot.width(), y * plot.height());
        run.push(last);
    }
    paint_run(&painter, run, rect.bottom(), color, fill_alpha);
    painter.circle_filled(last, inset, color.gamma_multiply_u8(64));
    painter.circle_filled(last, inset * 0.65, color);
    painter.circle_filled(last, inset * 0.32, ICE);
}

fn paint_run(painter: &Painter, points: Vec<Pos2>, bottom: f32, color: Color32, fill_alpha: u8) {
    if points.len() < 2 {
        if let Some(&point) = points.first() {
            painter.circle_filled(point, 1.0, color);
        }
        return;
    }
    if fill_alpha > 0 {
        // A shared strip avoids seams and works for concave traces.
        let mut mesh = Mesh::default();
        mesh.vertices.reserve(2 * points.len());
        mesh.indices.reserve(6 * (points.len() - 1));
        let top = color.gamma_multiply_u8(fill_alpha);
        for &point in &points {
            let i = mesh.vertices.len() as u32;
            mesh.colored_vertex(point, top);
            mesh.colored_vertex(pos2(point.x, bottom), Color32::TRANSPARENT);
            if i > 0 {
                mesh.add_triangle(i - 2, i - 1, i);
                mesh.add_triangle(i, i - 1, i + 1);
            }
        }
        painter.add(mesh);
    }
    painter.add(Shape::line(points, Stroke::new(1.5, color)));
}

/// Paint a segmented gauge. Tall bounds place labels above the rail. Compact
/// bounds use an inset readout, and very short rails omit text.
pub fn paint_meter_bar(
    painter: &Painter,
    rect: Rect,
    fraction: f32,
    accent: Color32,
    left_label: &str,
    right_label: &str,
) {
    if !drawable(rect) || !rect.intersects(painter.clip_rect()) {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let px = pixel(&painter);
    let hover = hovered(&painter, rect);
    let accent = if hover {
        accent.lerp_to_gamma(ICE, 0.08)
    } else {
        accent
    };
    let show_labels = rect.height() >= 14.0 && !(left_label.is_empty() && right_label.is_empty());
    let stacked = show_labels && rect.height() >= 23.0;
    let mut track = rect;
    if stacked {
        track.min.y = rect.bottom() - (rect.height() - 17.0).min(10.0);
    }
    recessed_track(&painter, track);
    let rail = track.shrink(px);
    if rail.is_positive() {
        let t = if fraction.is_nan() {
            0.0
        } else {
            fraction.clamp(0.0, 1.0)
        };
        let tip = rail.left() + rail.width() * t;
        if tip > rail.left() {
            let mut fill = rail;
            fill.max.x = tip;
            let r = rail.height() * 0.5;
            painter.rect_filled(fill.expand(px), r + px, accent.gamma_multiply_u8(54));
            let inline = show_labels && !stacked;
            let alpha = if inline { 86 } else { 196 };
            painter.rect_filled(fill, r, accent.gamma_multiply_u8(alpha));
            let edge = fill.width().min(2.0 * px);
            // Keep the leading highlight clear of the digits on an inline meter.
            let highlight = Stroke::new(edge, accent.lerp_to_gamma(ICE, 0.65));
            if inline {
                let end = tip - r.min(fill.width() * 0.5);
                let start = (end - 5.0).max(fill.left());
                painter.hline(start..=end, rail.bottom() - edge * 0.5, highlight);
            } else {
                let half = (fill.height() * 0.32).min(fill.width() * 0.5);
                let mid = fill.center().y;
                painter.vline(tip - edge * 0.5, mid - half..=mid + half, highlight);
            }
        }
        let segments = (rail.width() / 9.0).round().clamp(1.0, 48.0) as usize;
        for i in 1..segments {
            let x = rail.left() + rail.width() * i as f32 / segments as f32;
            if (tip - x).abs() < 2.0 * px {
                continue;
            }
            let divider = if x < tip {
                Color32::from_black_alpha(130)
            } else {
                Color32::from_white_alpha(18)
            };
            painter.vline(x, rail.y_range(), Stroke::new(px, divider));
        }
    }
    capsule_highlight(&painter, track, f32::from(hover));
    if !show_labels {
        return;
    }
    let mut row = rect;
    if stacked {
        row.max.y = track.top() - 2.0;
    } else {
        row = row.shrink2(vec2(6.0, 0.0));
    }
    let pair = layout_pair(
        &painter,
        row.width(),
        left_label,
        right_label,
        FontId::monospace(11.0),
    );
    paint_pair(&painter, row, pair, ICE);
}

// Give the numeric field priority when space runs out.
fn layout_pair(
    painter: &Painter,
    width: f32,
    key: &str,
    value: &str,
    key_font: FontId,
) -> (Arc<Galley>, Arc<Galley>) {
    let right = single_line(painter, value, FontId::monospace(11.5), width);
    let remaining = width - right.size().x - if value.is_empty() { 0.0 } else { 6.0 };
    let key = if remaining < 10.0 { "" } else { key };
    let left = single_line(painter, key, key_font, remaining);
    (left, right)
}

fn paint_pair(
    painter: &Painter,
    rect: Rect,
    (left, right): (Arc<Galley>, Arc<Galley>),
    ink: Color32,
) {
    if !rect.is_positive() {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let x = rect.right() - right.size().x;
    let pos = pos2(rect.left(), rect.center().y - left.size().y * 0.5);
    painter.galley(pos, left, MUTED);
    let pos = pos2(x, rect.center().y - right.size().y * 0.5);
    painter.galley(pos, right, ink);
}

/// Compact, tracked section title with single-line overflow.
pub fn section_eyebrow(ui: &mut Ui, text: &str) {
    let mut job = LayoutJob::single_section(
        text.to_uppercase(),
        TextFormat {
            font_id: FontId::proportional(10.0),
            extra_letter_spacing: 1.4,
            color: MUTED,
            ..Default::default()
        },
    );
    job.break_on_newline = false;
    job.wrap = TextWrapping::truncate_at_width(ui.available_width());
    let galley = ui.painter().layout_job(job);
    let size = vec2(galley.size().x.min(ui.available_width()), 16.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    centered(ui.painter(), rect, galley, MUTED);
}

/// A compact label and tabular reading. The value takes priority on narrow panels.
pub fn telemetry_chip(ui: &mut Ui, label: &str, value: &str, accent: Color32) {
    let available = ui.available_width();
    let (key, reading) = layout_pair(
        ui.painter(),
        available - 18.0,
        label,
        value,
        FontId::proportional(11.0),
    );
    let width = (key.size().x + reading.size().x + 24.0).min(available);
    let (rect, _) = ui.allocate_exact_size(vec2(width, 22.0), Sense::hover());
    if rect.is_positive() {
        let painter = ui.painter();
        painter.rect(
            rect,
            11.0,
            obsidian(true),
            Stroke::new(pixel(painter), accent.gamma_multiply_u8(70)),
            StrokeKind::Inside,
        );
        paint_pair(
            painter,
            rect.shrink2(vec2(9.0, 0.0)),
            (key, reading),
            ICE.lerp_to_gamma(accent, 0.65),
        );
    }
}

/// Place a status capsule by its left-center anchor. Returns its full painted bounds.
pub fn badge_pill(
    painter: &Painter,
    anchor_left_center: Pos2,
    text: &str,
    accent: Color32,
) -> Rect {
    if !anchor_left_center.is_finite() {
        return Rect::NOTHING;
    }
    let galley = single_line(painter, text, FontId::monospace(11.0), f32::INFINITY);
    let rect = Rect::from_min_size(
        anchor_left_center - vec2(0.0, 9.0),
        vec2(galley.size().x + 16.0, 18.0),
    );
    let hover = hovered(painter, rect);
    let mut face = obsidian(true).blend(accent.gamma_multiply_u8(32));
    if hover {
        face = face.blend(Color32::from_white_alpha(8));
    }
    painter.rect(
        rect,
        9.0,
        face,
        Stroke::new(pixel(painter), accent.gamma_multiply_u8(123)),
        StrokeKind::Inside,
    );
    capsule_highlight(painter, rect, f32::from(hover));
    centered(painter, rect, galley, ICE.lerp_to_gamma(accent, 0.55));
    rect
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, Modifiers, PointerButton, RawInput};

    const CYAN: Color32 = Color32::from_rgb(0, 229, 255);

    // Exercise egui's actual tessellator: valid input shapes can still generate
    // invalid triangles, especially for subpixel widths and extreme samples.
    fn render(ctx: &Context, input: RawInput, draw: impl FnMut(&mut Ui)) -> FullOutput {
        let out = ctx.run_ui(input, draw);
        for primitive in ctx.tessellate(out.shapes.clone(), out.pixels_per_point) {
            assert!(primitive.clip_rect.is_finite());
            if let egui::epaint::Primitive::Mesh(mesh) = primitive.primitive {
                assert!(mesh.is_valid());
                for vertex in mesh.vertices {
                    assert!(vertex.pos.is_finite() && vertex.uv.is_finite());
                }
            }
        }
        out
    }

    fn paint(draw: impl Fn(&Painter)) -> FullOutput {
        render(&Context::default(), RawInput::default(), |ui| {
            draw(ui.painter())
        })
    }

    fn shapes(out: &FullOutput) -> impl Iterator<Item = &Shape> {
        out.shapes.iter().map(|s| &s.shape)
    }

    fn text<'a>(out: &'a FullOutput, label: &str) -> &'a egui::epaint::TextShape {
        out.shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == label => Some(t),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing text {label:?}"))
    }

    fn click(pos: Pos2) -> Vec<Event> {
        let button = |pressed| Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: Modifiers::NONE,
        };
        vec![Event::PointerMoved(pos), button(true), button(false)]
    }

    #[test]
    fn complete_hud_tessellates_at_multiple_sizes_and_scales() {
        let long = "Reflectivity ".repeat(100);
        for (width, scale, label) in [
            (1600.0, 2.0, "Live"),
            (135.0, 1.25, long.as_str()),
            (32.0, 1.0, ""),
            (1.0, 1.5, "X"),
        ] {
            let ctx = Context::default();
            ctx.set_pixels_per_point(scale);
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 440.0))),
                ..Default::default()
            };
            let out = render(&ctx, input, |ui| {
                section_eyebrow(ui, label);
                pill_button(ui, label, true, CYAN);
                let mut selected = 0;
                assert!(!segmented_control(
                    ui,
                    "view",
                    &[(0, label), (1, "B")],
                    &mut selected,
                    CYAN
                ));
                telemetry_chip(ui, label, "12.4", CYAN);
                glass_frame(9.0, false).show(ui, |ui| {
                    pill_button(ui, "", false, CYAN);
                });
                let p = ui.painter();
                let area = Rect::from_min_size(pos2(0.0, 180.0), vec2(width, 56.0));
                paint_glass_panel(p, area, f32::MAX, true);
                paint_pulse_dot(p, area.center(), 3.5, CYAN, f64::MAX);
                paint_sparkline(p, area, &[f32::MIN, 0.0, f32::MAX], CYAN, 255);
                paint_meter_bar(
                    p,
                    area.translate(vec2(0.0, 70.0)),
                    0.35,
                    CYAN,
                    label,
                    "16 GB",
                );
                badge_pill(p, pos2(0.0, 320.0), label, CYAN);
            });
            assert!(!out.shapes.is_empty());
            assert_eq!(out.pixels_per_point, scale);
        }
    }

    #[test]
    fn glass_layers_follow_the_rounded_body_and_physical_pixel_size() {
        let ctx = Context::default();
        ctx.set_pixels_per_point(2.0);
        let rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(240.0, 100.0));
        for elevated in [false, true] {
            let out = render(&ctx, RawInput::default(), |ui| {
                paint_glass_panel(ui.painter(), rect, 14.0, elevated);
            });
            let layers: Vec<_> = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Rect(r) => Some(r),
                    _ => None,
                })
                .collect();
            assert_eq!(layers[0].rect, rect.expand(4.0));
            assert_eq!(layers[1].rect, rect.expand(1.5));
            let frame = glass_frame(14.0, elevated);
            assert_eq!(layers[2].fill, frame.fill);
            assert_eq!(layers[2].fill.a(), if elevated { 238 } else { 232 });
            assert_eq!(layers[3].rect, rect.shrink(0.5));
            assert_eq!(
                layers[3].stroke,
                Stroke::new(0.5, Color32::from_black_alpha(64))
            );
            assert_eq!(layers[4].stroke, Stroke::new(0.5, frame.stroke.color));
            let sheen = shapes(&out)
                .find_map(|shape| match shape {
                    Shape::Mesh(mesh) => Some(mesh),
                    _ => None,
                })
                .expect("top reflection");
            let bounds = Rect::from_min_max(pos2(24.0, 10.5), pos2(236.0, 28.0));
            assert!(sheen.vertices.iter().all(|v| bounds.contains(v.pos)));
            assert!(sheen.vertices.iter().any(|v| v.color == PANEL_SHEEN));
            assert!(
                sheen
                    .vertices
                    .iter()
                    .all(|v| v.pos.y == bounds.top() || v.color.a() == 0)
            );
            let highlight = Stroke::new(0.5, Color32::from_white_alpha(54));
            assert!(shapes(&out).any(|s| {
                matches!(s, Shape::LineSegment { stroke, .. } if *stroke == highlight)
            }));
        }
    }

    #[test]
    fn glass_keeps_telemetry_legible_over_dark_and_saturated_maps() {
        let luminance = |color| {
            let rgb = egui::Rgba::from(color);
            0.2126 * rgb.r() + 0.7152 * rgb.g() + 0.0722 * rgb.b()
        };
        for elevated in [false, true] {
            for map in [
                Color32::BLACK,
                Color32::RED,
                Color32::YELLOW,
                Color32::WHITE,
            ] {
                // Ignore the shadows to exercise the brightest possible background.
                let body = map.blend(obsidian(elevated));
                for bg in [body, body.blend(PANEL_SHEEN)] {
                    for (ink, minimum) in [(ICE, 7.0), (MUTED, 4.5)] {
                        let ratio = (luminance(ink) + 0.05) / (luminance(bg) + 0.05);
                        assert!(
                            ratio >= minimum,
                            "{ink:?} on {bg:?} has contrast {ratio:.2}:1"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn capsule_reflections_follow_the_physical_pixel_grid() {
        for scale in [1.0, 1.25, 1.5, 2.0] {
            let ctx = Context::default();
            ctx.set_pixels_per_point(scale);
            let anchor = pos2(10.3, 54.7);
            let meter = Rect::from_min_size(pos2(10.3, 80.3), vec2(130.0, 28.0));
            let mut pill_top = 0.0;
            let out = render(&ctx, RawInput::default(), |ui| {
                pill_top = pill_button(ui, "Loop", false, CYAN).rect.top();
                badge_pill(ui.painter(), anchor, "LIVE", CYAN);
                paint_meter_bar(ui.painter(), meter, 0.5, CYAN, "RAM", "50%");
            });
            let mut tops = vec![];
            for shape in shapes(&out) {
                if let Shape::LineSegment {
                    points: [a, b],
                    stroke,
                } = shape
                    && stroke.color == GLASS_SPECULAR
                {
                    assert_eq!(stroke.width, 1.0 / scale);
                    assert_eq!(a.y, b.y);
                    assert!(a.x < b.x);
                    for x in [a.x * scale, b.x * scale] {
                        assert!((x - x.round()).abs() < 1e-4);
                    }
                    tops.push(a.y * scale);
                }
            }
            assert_eq!(tops.len(), 3);
            for (actual, top) in
                tops.into_iter()
                    .zip([pill_top, anchor.y - 9.0, meter.bottom() - 10.0])
            {
                let expected = (top * scale).round() + 0.5;
                assert!((actual - expected).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn badge_and_meter_hover_lift_only_the_target() {
        let ctx = Context::default();
        let anchor = pos2(20.0, 50.0);
        let meter = Rect::from_min_size(pos2(20.0, 90.0), vec2(150.0, 10.0));
        let frame = |pointer| {
            let input = RawInput {
                events: vec![Event::PointerMoved(pointer)],
                ..Default::default()
            };
            let mut badge = Rect::NOTHING;
            let out = render(&ctx, input, |ui| {
                badge = badge_pill(ui.painter(), anchor, "LIVE", CYAN);
                paint_meter_bar(ui.painter(), meter, 1.0, CYAN, "", "");
            });
            let fill = |rect| {
                shapes(&out)
                    .find_map(|shape| match shape {
                        Shape::Rect(r) if r.rect == rect => Some(r.fill),
                        _ => None,
                    })
                    .unwrap()
            };
            (fill(badge), fill(meter.shrink(1.0)))
        };
        let base = frame(Pos2::ZERO);
        let badge = frame(anchor + vec2(8.0, 0.0));
        let rail = frame(meter.center());
        assert!(badge.0.r() > base.0.r());
        assert_eq!(badge.1, base.1);
        assert_eq!(rail.0, base.0);
        assert!(rail.1.r() > base.1.r());
    }

    #[test]
    fn focused_pill_uses_the_theme_ring_even_when_selected() {
        let ctx = Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let ring = ctx.global_style().visuals.selection.stroke;
        let draw = |ui: &mut Ui| pill_button(ui, "Loop", true, Color32::RED).request_focus();
        render(&ctx, RawInput::default(), draw);
        let out = render(&ctx, RawInput::default(), draw);
        assert!(shapes(&out).any(|shape| matches!(shape, Shape::Rect(r)
            if r.stroke == ring && r.stroke_kind == StrokeKind::Outside)));
    }

    #[test]
    fn pill_hover_and_selection_interpolate_and_return_clicks() {
        let ctx = Context::default();
        let frame = |time, active, events| {
            let mut clicked = false;
            let input = RawInput {
                time: Some(time),
                events,
                ..Default::default()
            };
            let out = render(&ctx, input, |ui| {
                clicked = pill_button(ui, "Loop", active, CYAN).clicked();
            });
            (out, clicked)
        };
        let (initial, _) = frame(0.0, false, vec![]);
        let pos = text(&initial, "Loop").visual_bounding_rect().center();
        assert_eq!(text(&initial, "Loop").fallback_color, ICE);
        let (over, _) = frame(0.02, false, vec![Event::PointerMoved(pos)]);
        let ink = text(&over, "Loop").fallback_color;
        assert!(ink.r() > ICE.r() && ink.r() < 255);
        assert!(frame(0.04, false, click(pos)).1);
        let wash = |out: &FullOutput| {
            out.shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Rect(r) if r.stroke_kind == StrokeKind::Inside => Some(r.fill.a()),
                    _ => None,
                })
                .next_back()
                .unwrap()
        };
        let (transition, _) = frame(0.06, true, vec![]);
        assert!((1..36).contains(&wash(&transition)));
        let mut settled = transition;
        for i in 4..=11 {
            settled = frame(i as f64 * 0.02, true, vec![]).0;
        }
        assert_eq!(wash(&settled), 36);
        assert!(shapes(&settled).any(|s| matches!(s, Shape::Rect(r) if r.stroke.color == CYAN)));
    }

    #[test]
    fn segment_clicks_are_local_and_report_only_changes() {
        let ctx = Context::default();
        let mut selected = 1;
        let mut frame = |events| {
            let mut changed = false;
            let out = render(
                &ctx,
                RawInput {
                    events,
                    ..Default::default()
                },
                |ui| {
                    assert!(!segmented_control(ui, "empty", &[], &mut selected, CYAN));
                    let items = [(1, "Base"), (2, "Velocity")];
                    changed = segmented_control(ui, "first", &items, &mut selected, CYAN);
                    let mut other = 1;
                    assert!(!segmented_control(ui, "second", &items, &mut other, CYAN));
                    assert_eq!(other, 1);
                },
            );
            (out, (changed, selected))
        };
        let (out, state) = frame(vec![]);
        assert_eq!(state, (false, 1));
        let base = text(&out, "Base").visual_bounding_rect().center();
        let velocity = text(&out, "Velocity").visual_bounding_rect().center();
        assert_eq!(frame(click(velocity)).1, (true, 2));
        assert_eq!(frame(click(velocity)).1, (false, 2));
        assert_eq!(frame(click(base)).1, (true, 1));
    }

    #[test]
    fn sonar_expands_fades_and_repeats_every_two_seconds() {
        let halo = |time| {
            let out = paint(|p| paint_pulse_dot(p, pos2(50.0, 50.0), 4.0, CYAN, time));
            out.shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Circle(c) if c.stroke.width > 0.0 => {
                        Some((c.radius, c.stroke.color.a()))
                    }
                    _ => None,
                })
                .unwrap()
        };
        let start = halo(0.0);
        let mid = halo(1.0);
        assert!(start.0 < mid.0 && start.1 > mid.1);
        assert_eq!(mid, halo(-1.0));
        assert_eq!(mid, halo(3.0));
        assert_eq!(start, halo(f64::NAN));
    }

    #[test]
    fn sparkline_gradient_and_paths_stop_at_gaps() {
        let rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(207.0, 47.0));
        let samples = [f32::MIN, f32::MAX, f32::NAN, 0.0, 0.0];
        let out = paint(|p| paint_sparkline(p, rect, &samples, CYAN, 80));
        let mut paths = Vec::new();
        let mut fills = 0;
        for shape in &out.shapes {
            assert_eq!(shape.clip_rect, rect);
            match &shape.shape {
                Shape::Mesh(m) => {
                    fills += 1;
                    assert_eq!(m.indices.len(), 6);
                    for column in m.vertices.chunks_exact(2) {
                        assert_eq!(column[0].color.a(), 80);
                        assert_eq!(column[1].color.a(), 0);
                        assert_eq!(column[1].pos.y, rect.bottom());
                    }
                }
                Shape::Path(path) => paths.push(&path.points),
                _ => {}
            }
        }
        assert_eq!(fills, 2);
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0], &[pos2(13.5, 53.5), pos2(63.5, 13.5)]);
        assert_eq!(paths[1], &[pos2(163.5, 33.5), pos2(213.5, 33.5)]);
        assert!(out.shapes.iter().any(
            |s| matches!(&s.shape, Shape::Circle(c) if c.center == paths[1][1] && c.fill == ICE)
        ));
    }

    #[test]
    fn empty_flat_and_single_sample_traces() {
        let rect = Rect::from_min_size(pos2(4.0, 4.0), vec2(120.0, 30.0));
        let draw = |values: &[f32]| paint(|p| paint_sparkline(p, rect, values, CYAN, 0));
        for values in [&[][..], &[f32::NAN, f32::INFINITY]] {
            assert!(draw(values).shapes.is_empty());
        }
        let single = draw(&[1.0]);
        let center = rect.center();
        assert!(shapes(&single).any(|s| matches!(s, Shape::Circle(c) if c.center == center)));
        let flat = draw(&[7.0; 4096]);
        assert!(!shapes(&flat).any(|s| matches!(s, Shape::Mesh(_))));
        let midline = |p: &Pos2| p.y == rect.center().y;
        assert!(shapes(&flat).any(|s| matches!(s, Shape::Path(p) if p.points.iter().all(midline))));
    }

    #[test]
    fn meter_clamps_fill_and_keeps_labels_apart() {
        let rect = Rect::from_min_size(pos2(4.0, 4.0), vec2(202.0, 28.0));
        for (fraction, width) in [
            (f32::NAN, 0.0),
            (f32::MIN, 0.0),
            (0.0, 0.0),
            (0.25, 50.0),
            (1.0, 200.0),
            (f32::INFINITY, 200.0),
        ] {
            let out = paint(|p| paint_meter_bar(p, rect, fraction, CYAN, "VRAM", "8 GB"));
            let fill = out.shapes.iter().find_map(|s| match &s.shape {
                Shape::Rect(r) if r.fill == CYAN.gamma_multiply_u8(196) => Some(r.rect.width()),
                _ => None,
            });
            assert_eq!(fill.unwrap_or_default(), width);
            let left = text(&out, "VRAM");
            let right = text(&out, "8 GB");
            assert!(left.visual_bounding_rect().right() < right.visual_bounding_rect().left());
            for label in [left, right] {
                assert_eq!(
                    label.galley.job.sections[0].format.font_id.family,
                    egui::FontFamily::Monospace
                );
            }
        }
    }

    #[test]
    fn readouts_track_titles_preserve_values_and_anchor_badges() {
        let anchor = pos2(36.0, 86.0);
        let out = render(&Context::default(), RawInput::default(), |ui| {
            ui.set_width(80.0);
            section_eyebrow(ui, "radar");
            telemetry_chip(ui, "Frame duration", "9.1 ms", CYAN);
            let rect = badge_pill(ui.painter(), anchor, "LIVE", CYAN);
            assert_eq!(rect.left_center(), anchor);
            assert!(rect.width() > rect.height());
        });
        let title = text(&out, "RADAR");
        assert!(title.galley.job.sections[0].format.extra_letter_spacing > 0.0);
        assert!(!text(&out, "9.1 ms").galley.elided);
        assert!(text(&out, "LIVE").visual_bounding_rect().left() > anchor.x);
    }

    #[test]
    fn invalid_geometry_is_ignored_and_small_rails_are_safe() {
        let out = paint(|p| {
            for rect in [Rect::ZERO, Rect::NOTHING, Rect::EVERYTHING, Rect::NAN] {
                paint_glass_panel(p, rect, f32::NAN, false);
                paint_sparkline(p, rect, &[0.0, 1.0], CYAN, 255);
                paint_meter_bar(p, rect, 1.0, CYAN, "", "");
            }
            for radius in [0.0, -1.0, f32::NAN, f32::MAX] {
                paint_pulse_dot(p, Pos2::ZERO, radius, CYAN, 0.0);
            }
            assert_eq!(badge_pill(p, pos2(f32::NAN, 0.0), "", CYAN), Rect::NOTHING);
        });
        assert!(out.shapes.is_empty());
        for size in [vec2(0.1, 0.1), vec2(12.0, 4.0), vec2(96.0, 16.0)] {
            let rect = Rect::from_min_size(pos2(8.0, 8.0), size);
            paint(|p| {
                paint_glass_panel(p, rect, -1.0, false);
                paint_sparkline(p, rect, &[0.0, 1.0, 0.0], CYAN, 50);
                paint_meter_bar(p, rect, 0.5, CYAN, "RAM", "50%");
            });
        }
    }
}
