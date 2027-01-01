//! Floating glass legends for horizontal and vertical 256-step color scales.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use egui::cache::{ComputerMut, FrameCache};
use egui::emath::GuiRounding;
use egui::epaint::{Mesh, Shadow};
use egui::{Color32, FontId, Painter, Rect, Sense, Stroke, StrokeKind, Tooltip, pos2, vec2};
use rs_arwen::TacticalRasterLayer;
use rs_core::{MesoField, Product, colorbar_range_with_palette, display_ramp_256_with_palette};

use crate::theme::{
    ACCENT_CYAN, GLASS_BASE, GLASS_ELEVATED, GLASS_RIM, GLASS_SPECULAR, TEXT_PRIMARY,
    TEXT_SECONDARY, glass_pill_frame,
};

const SHADOW: Shadow = Shadow {
    offset: [0, 2],
    blur: 10,
    spread: 0,
    color: Color32::from_black_alpha(96),
};

struct TickSpec {
    value: f32,
    label: &'static str,
}

// Use the same numeric literals for the tick position and its printed precision.
macro_rules! ticks {
    ($($v:literal),+) => {
        &[$(TickSpec { value: $v as f32, label: stringify!($v) }),+]
    };
}

const REF_TICKS: &[TickSpec] = ticks!(-20, 0, 20, 40, 60, 80);

const ARWEN_REF_TICKS: &[TickSpec] = ticks!(5, 15, 25, 35, 45, 55, 65, 75);

const VEL_TICKS: &[TickSpec] = ticks!(-60, -30, 0, 30, 60);

const CC_TICKS: &[TickSpec] = ticks!(0.2, 0.5, 0.8, 0.95, 1.05);

const ZDR_TICKS: &[TickSpec] = ticks!(-4, -2, 0, 2, 4, 6, 8);

const PHI_TICKS: &[TickSpec] = ticks!(0, 90, 180, 270, 360);

const SW_TICKS: &[TickSpec] = ticks!(0, 10, 20, 30);

const AZS_TICKS: &[TickSpec] = ticks!(-15, -8, 0, 8, 15);

const ET_TICKS: &[TickSpec] = ticks!(5, 20, 35, 50, 65);

const VIL_TICKS: &[TickSpec] = ticks!(0, 20, 40, 60, 80);

const MESH_TICKS: &[TickSpec] = ticks!(0.5, 1.5, 2.5, 3.5, 4.5);

fn ticks_for(product: Product, arwen_palette: bool) -> &'static [TickSpec] {
    match product {
        Product::Reflectivity | Product::CompositeReflectivity => {
            if arwen_palette {
                ARWEN_REF_TICKS
            } else {
                REF_TICKS
            }
        }
        Product::Velocity | Product::StormRelativeVelocity => VEL_TICKS,
        Product::CorrelationCoefficient => CC_TICKS,
        Product::DifferentialReflectivity => ZDR_TICKS,
        Product::DifferentialPhase => PHI_TICKS,
        Product::SpectrumWidth => SW_TICKS,
        Product::AzimuthalShear => AZS_TICKS,
        Product::EchoTops => ET_TICKS,
        Product::Vil => VIL_TICKS,
        Product::Mesh => MESH_TICKS,
    }
}

fn format_product_value(product: Product, value: f32) -> String {
    let unit = product.unit();
    let precision = match product {
        Product::CorrelationCoefficient => 2,
        Product::DifferentialReflectivity | Product::AzimuthalShear | Product::Mesh => 1,
        _ => 0,
    };
    let space = if unit.is_empty() { "" } else { " " };
    format!("{value:.precision$}{space}{unit}")
}

fn meso_ticks(field: MesoField) -> &'static [TickSpec] {
    match field {
        MesoField::Temp2m => ticks!(-20, 0, 32, 50, 70, 90, 110),
        MesoField::Dewpoint2m => ticks!(-10, 20, 40, 55, 70, 85),
        MesoField::Rh2m => ticks!(0, 20, 40, 60, 80, 100),
        MesoField::Wind10m => ticks!(10, 25, 40, 55, 65),
        MesoField::RelVort500 => ticks!(-40, -20, 0, 20, 40, 60),
        MesoField::SbCape | MesoField::MlCape => ticks!(250, 1500, 3000, 4000, 5000),
        MesoField::Cape03 => ticks!(25, 100, 200, 300, 400),
        MesoField::Stp | MesoField::Ehi => ticks!(0.5, 2, 4, 6, 8, 10),
        MesoField::Srh01 => ticks!(50, 150, 300, 500),
        MesoField::Srh03 => ticks!(100, 300, 500, 700),
        MesoField::Uh25 => ticks!(25, 75, 150, 250),
        MesoField::Shear06 => ticks!(20, 40, 60, 85),
        MesoField::Mslp => ticks!(980, 996, 1012, 1024, 1036),
        MesoField::SbCin => ticks!(-300, -200, -100, -15),
        MesoField::Ecape => ticks!(0, 500, 1000, 2000, 3000, 4500),
        MesoField::Srh05 => ticks!(0, 50, 100, 175, 250, 400),
        MesoField::EffectiveSrh => ticks!(0, 100, 200, 350, 500, 750),
        MesoField::StpEff => ticks!(0, 1, 2, 4, 6, 10),
        MesoField::Scp => ticks!(0, 2, 6, 12, 20, 30),
        MesoField::Dcape => ticks!(0, 400, 800, 1200, 1600, 2200),
        MesoField::Mfc => ticks!(-4, -2, 0, 2, 4, 8),
        MesoField::Frontogenesis => ticks!(-4, 0, 4, 8, 12, 20),
        MesoField::StreamwiseFrac => ticks!(0, 25, 50, 75, 90, 100),
        MesoField::Vppgf => ticks!(-2, 0, 2, 5, 8, 12),
    }
}

fn meso_labels(field: MesoField) -> (&'static str, &'static str) {
    match field {
        MesoField::Srh05 => ("0-500m SRH", "m2/s2"),
        MesoField::EffectiveSrh => ("EFF SRH", "m2/s2"),
        MesoField::StpEff => ("STP-EFF", "index"),
        MesoField::Stp | MesoField::Ehi | MesoField::Scp => (field.code(), "index"),
        MesoField::Mfc => ("MFC", "g/kg/h"),
        MesoField::Vppgf => ("VPPGF", "1e-2 m/s2"),
        _ => (field.code(), field.unit()),
    }
}

fn meso_heading(field: MesoField) -> String {
    let (code, unit) = meso_labels(field);
    match unit {
        "index" => code.to_owned(),
        "%" => format!("{code} %"),
        _ => format!("{code} ({unit})"),
    }
}

// The instrument scale can extend past a palette's masking or saturation thresholds.
// Use one domain for the ramp, pixel positions and interactive readout.
fn meso_range(field: MesoField) -> (f32, f32) {
    if field == MesoField::SbCin {
        return field.range(); // Include the weak-inhibition cutoff beyond the last mark.
    }
    let ticks = meso_ticks(field);
    (ticks[0].value, ticks[ticks.len() - 1].value)
}

fn meso_ramp(field: MesoField) -> [[u8; 4]; 256] {
    let (lo, hi) = meso_range(field);
    std::array::from_fn(|i| {
        let v = lo + (hi - lo) * (i as f32 / 255.0);
        let [r, g, b, _] = rs_core::sample_meso_color(field, v);
        [r, g, b, 255]
    })
}

fn tactical_ticks(layer: TacticalRasterLayer) -> &'static [TickSpec] {
    use TacticalRasterLayer::*;
    match layer {
        FlashDaDeltaDbz => ticks!(-25, -10, 0, 10, 25),
        FlashDaDeltaUpdraft => ticks!(-8, -4, 0, 4, 8),
        FlashDaSpreadDbz => ticks!(0, 4, 9, 14, 20),
        // Keep every probability band boundary marked, even on narrow strips.
        ProbRefl45 => ticks!(0, 5, 15, 30, 45, 60, 75, 90, 100),
        ProbUh75 => ticks!(0, 2, 5, 10, 15, 30, 45, 60, 100),
        VortTilting => ticks!(0, 3, 8, 14, 20),
        VortStretching => ticks!(0, 4, 10, 17, 25),
        TornadogenesisIndex => ticks!(0, 1, 2, 3.5, 5),
    }
}

#[derive(Clone, Copy, Hash)]
enum Strip {
    Radar(Product, bool),
    Meso(MesoField),
    Tactical(TacticalRasterLayer),
}

fn paint_glass(painter: &Painter, rect: Rect) {
    let rect = rect.round_to_pixels(painter.pixels_per_point());
    painter.add(SHADOW.as_shape(rect, 8));
    painter.rect(
        rect,
        8,
        GLASS_BASE,
        Stroke::new(1.0 / painter.pixels_per_point(), GLASS_RIM),
        StrokeKind::Inside,
    );
}

fn paint_unit(painter: &Painter, center: egui::Pos2, unit: Arc<egui::Galley>) {
    let pill = Rect::from_center_size(center, unit.size() + vec2(10.0, 2.0));
    painter.rect_filled(pill, pill.height() * 0.5, Color32::from_white_alpha(20));
    painter.galley(center - unit.size() * 0.5, unit, TEXT_PRIMARY);
}

#[derive(Clone, Copy)]
struct RampKey {
    strip: Strip,
    bar: Rect,
    vertical: bool,
}

impl Hash for RampKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.strip.hash(state);
        self.vertical.hash(state);
        let bar = self.bar;
        [bar.min.x, bar.min.y, bar.max.x, bar.max.y]
            .map(f32::to_bits)
            .hash(state);
    }
}

#[derive(Default)]
struct RampBuilder;

impl ComputerMut<RampKey, Arc<Mesh>> for RampBuilder {
    fn compute(&mut self, key: RampKey) -> Arc<Mesh> {
        let ramp = match key.strip {
            Strip::Radar(product, arwen) => display_ramp_256_with_palette(product, arwen),
            Strip::Meso(field) => meso_ramp(field),
            Strip::Tactical(layer) => {
                let (lo, hi) = layer.range();
                std::array::from_fn(|i| {
                    let value = lo + (hi - lo) * (i as f32 / 255.0);
                    rs_arwen::sample_tactical_layer_rgba(layer, value, 1.0)
                })
            }
        };
        Arc::new(build_ramp(key.bar, &ramp, key.vertical))
    }
}

const RADIUS: f32 = 3.0;

fn build_ramp(bar: Rect, ramp: &[[u8; 4]; 256], vertical: bool) -> Mesh {
    // Each sample owns one shared edge. Interpolation stays continuous even
    // when the legend is narrower than 256 physical pixels.
    let mut mesh = Mesh::default();
    mesh.reserve_vertices(2 * ramp.len());
    mesh.reserve_triangles(2 * (ramp.len() - 1));
    let length = if vertical { bar.height() } else { bar.width() };
    for (i, &[r, g, b, a]) in ramp.iter().enumerate() {
        let d = length * (i as f32 / 255.0);
        // Clip both edges to the quarter circles of the inner frame.
        let dx = (RADIUS - d.min(length - d)).max(0.0);
        let inset = RADIUS - (RADIUS * RADIUS - dx * dx).sqrt();
        let color = Color32::from_rgba_unmultiplied(r, g, b, a);
        if vertical {
            let y = bar.bottom() - d;
            mesh.colored_vertex(pos2(bar.left() + inset, y), color);
            mesh.colored_vertex(pos2(bar.right() - inset, y), color);
        } else {
            let x = bar.left() + d;
            mesh.colored_vertex(pos2(x, bar.top() + inset), color);
            mesh.colored_vertex(pos2(x, bar.bottom() - inset), color);
        }
        if i > 0 {
            let n = 2 * i as u32;
            mesh.add_triangle(n - 2, n - 1, n);
            mesh.add_triangle(n, n - 1, n + 1);
        }
    }
    mesh
}

fn paint_ramp(painter: &Painter, bar: Rect, strip: Strip, vertical: bool) {
    // Retain only recently drawn meshes. The snapped bounds include any DPI changes.
    type RampCache = FrameCache<Arc<Mesh>, RampBuilder>;
    let key = RampKey {
        strip,
        bar,
        vertical,
    };
    let mesh = painter
        .ctx()
        .memory_mut(|mem| Arc::clone(mem.caches.cache::<RampCache>().get(key)));
    painter.add(mesh);
    painter.rect_stroke(
        bar,
        RADIUS,
        Stroke::new(
            1.0 / painter.pixels_per_point(),
            Color32::from_black_alpha(168),
        ),
        StrokeKind::Inside,
    );
}

fn show_readout(mut tooltip: Tooltip<'_>, tip: String) {
    let px = tooltip.popup.ctx().pixels_per_point().recip();
    let frame = glass_pill_frame()
        .inner_margin(egui::Margin::symmetric(11, 5))
        .fill(GLASS_ELEVATED)
        .stroke(Stroke::new(px, GLASS_SPECULAR))
        .shadow(SHADOW);
    tooltip.popup = tooltip.popup.frame(frame);
    tooltip.at_pointer().gap(12.0).show(|ui| {
        ui.label(
            egui::RichText::new(tip)
                .monospace()
                .size(12.0)
                .color(TEXT_PRIMARY),
        );
    });
}

fn paint_cursor(painter: &Painter, response: &egui::Response, line: [egui::Pos2; 2], tip: String) {
    let px = 1.0 / painter.pixels_per_point();
    painter.line_segment(line, Stroke::new(3.0 * px, Color32::from_black_alpha(180)));
    painter.line_segment(line, Stroke::new(px, TEXT_PRIMARY));
    show_readout(Tooltip::for_widget(response), tip);
}

/// Draw a WOOF model field at full intensity, independent of map overlay opacity.
pub fn draw_meso_colorbar_strip(
    ui: &mut egui::Ui,
    field: rs_core::MesoField,
    width: f32,
    height: f32,
) {
    draw_strip(ui, Strip::Meso(field), width, height);
}

/// Draw a horizontal RadarScope-style 256-step colorbar strip with product badge,
/// smooth ramp segments, tick marks/labels, and interactive value hover readout.
pub fn draw_colorbar_strip(
    ui: &mut egui::Ui,
    product: Product,
    arwen_palette: bool,
    width: f32,
    height: f32,
) {
    draw_strip(ui, Strip::Radar(product, arwen_palette), width, height);
}

/// Paint a floating tactical legend without moving the layout cursor.
/// Allow at least 110 by 26 points to separate the 0% and 2% marks.
pub fn draw_tactical_layer_colorbar(ui: &mut egui::Ui, rect: Rect, layer: TacticalRasterLayer) {
    if rect.width() < 110.0 || rect.height() < 26.0 {
        return;
    }
    let response = ui.interact(rect, ui.next_auto_id(), Sense::hover());
    ui.skip_ahead_auto_ids(1);
    paint_strip(ui, Strip::Tactical(layer), rect, response);
}

fn draw_strip(ui: &mut egui::Ui, strip: Strip, width: f32, height: f32) {
    let w = width.max(140.0);
    let h = height.max(28.0);
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    paint_strip(ui, strip, rect, response);
}

fn paint_strip(ui: &egui::Ui, strip: Strip, rect: Rect, response: egui::Response) {
    if !ui.is_rect_visible(rect) {
        return;
    }

    let h = rect.height();
    let (code, name, unit, (lo, hi), ticks) = match strip {
        Strip::Radar(product, arwen) => (
            product.short_code(),
            product.display_name(),
            product.unit(),
            colorbar_range_with_palette(product, arwen),
            ticks_for(product, arwen),
        ),
        Strip::Meso(field) => {
            let (code, unit) = meso_labels(field);
            (
                code,
                field.label(),
                unit,
                meso_range(field),
                meso_ticks(field),
            )
        }
        Strip::Tactical(layer) => (
            layer.code(),
            layer.label(),
            if layer.unit().is_empty() {
                "index"
            } else {
                layer.unit()
            },
            layer.range(),
            tactical_ticks(layer),
        ),
    };
    let painter = ui.painter();

    paint_glass(painter, rect);
    let inner = rect.shrink2(vec2(7.0, 0.0));

    // Stack the unit under the code to keep both ramp ends readable in small panes.
    let model = matches!(strip, Strip::Meso(_) | Strip::Tactical(_));
    let code_size = if h < 32.0 { 9.0 } else { 10.5 };
    let badge = painter.layout_no_wrap(code.into(), FontId::monospace(code_size), ACCENT_CYAN);
    let units = (!unit.is_empty())
        .then(|| painter.layout_no_wrap(unit.into(), FontId::monospace(9.0), TEXT_PRIMARY));
    let badge_w = badge
        .size()
        .x
        .max(units.as_ref().map_or(0.0, |u| u.size().x + 10.0))
        .max(30.0);
    let center = pos2(inner.left() + badge_w * 0.5, rect.center().y);
    let mut badge_pos = center - badge.size() * 0.5;
    if let Some(units) = units {
        badge_pos.y -= (units.size().y + 2.0) * 0.5;
        paint_unit(
            painter,
            center + vec2(0.0, badge.size().y * 0.5 + 1.0),
            units,
        );
    }
    painter.galley(badge_pos, badge, ACCENT_CYAN);

    let bar_height = (h - 20.0).clamp(8.0, 10.0);
    let top = rect.center().y - (bar_height + 14.0) * 0.5;
    let bar_rect = Rect::from_min_max(
        pos2(inner.left() + badge_w + 8.0, top),
        pos2(inner.right(), top + bar_height),
    )
    .round_to_pixels(painter.pixels_per_point());
    let px = 1.0 / painter.pixels_per_point();

    paint_ramp(painter, bar_rect, strip, false);

    let span = (hi - lo).max(1e-6);
    if let Some(last) = ticks.last() {
        let tick_font = FontId::monospace(9.5);
        let tick_stroke = Stroke::new(px, TEXT_PRIMARY);
        // Reserve the last label first so narrow panes retain both ends of the scale.
        let label = |tick: &TickSpec| {
            painter.layout_no_wrap(tick.label.into(), tick_font.clone(), TEXT_SECONDARY)
        };
        let last_label = label(last);
        let last_left = bar_rect.right() - last_label.size().x;
        let mut next_left = bar_rect.left();
        for (i, tick) in ticks.iter().enumerate() {
            let t = ((tick.value - lo) / span).clamp(0.0, 1.0);
            let x = painter.round_to_pixel_center(bar_rect.left() + t * bar_rect.width());
            painter.vline(x, bar_rect.bottom()..=bar_rect.bottom() + 3.0, tick_stroke);
            let galley = if i + 1 == ticks.len() {
                Arc::clone(&last_label)
            } else {
                label(tick)
            };
            let width = galley.size().x;
            let mut left = (x - width * 0.5)
                .min(bar_rect.right() - width)
                .max(bar_rect.left());
            // Let closely spaced probability labels shift while still covering their marks.
            if matches!(strip, Strip::Tactical(_)) && unit == "%" && x >= next_left {
                left = left.max(next_left);
            }
            if model && i + 2 == ticks.len() && last_left - 3.0 >= x {
                left = left.min(last_left - 3.0 - width);
            }
            if left < next_left || (i + 1 < ticks.len() && left + width + 3.0 > last_left) {
                continue;
            }
            painter.galley(pos2(left, bar_rect.bottom() + 3.0), galley, TEXT_SECONDARY);
            next_left = left + width + 3.0;
        }
    }

    // Interactive hover cursor marker + tooltip readout
    if let Some(hover_pos) = response.hover_pos() {
        let format_value = |value: f32| match strip {
            Strip::Radar(product, _) => format_product_value(product, value),
            Strip::Meso(field) if field.unit().is_empty() => format!("{value:.2}"),
            Strip::Tactical(layer) if layer.unit().is_empty() => format!("{value:.2}"),
            Strip::Meso(_) | Strip::Tactical(_) => format!("{value:.1} {unit}"),
        };
        if bar_rect.contains(hover_pos) {
            let t = ((hover_pos.x - bar_rect.left()) / bar_rect.width().max(1.0)).clamp(0.0, 1.0);
            let val = lo + t * span;
            let x = painter.round_to_pixel_center(hover_pos.x);
            paint_cursor(
                painter,
                &response,
                [
                    pos2(x, bar_rect.top() - 1.0),
                    pos2(x, bar_rect.bottom() + 1.0),
                ],
                format!("{name} ({code})  {}", format_value(val)),
            );
        } else if let Strip::Meso(field) = strip {
            show_readout(
                Tooltip::for_enabled(&response),
                format!("{}  [{lo} .. {hi}]\n{name}", meso_heading(field)),
            );
        } else {
            show_readout(
                Tooltip::for_enabled(&response),
                format!(
                    "{name} ({code})  [{} .. {}]",
                    format_value(lo),
                    format_value(hi),
                ),
            );
        }
    }
}

/// Draw a vertical RadarScope-style 256-step colorbar legend (high values at top, low at bottom).
#[cfg(test)]
pub fn draw_colorbar_vertical(ui: &mut egui::Ui, product: Product, width: f32, height: f32) {
    let w = width.max(54.0);
    let h = height.max(140.0);
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());

    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    paint_glass(painter, rect);
    let inner = rect.shrink2(vec2(5.0, 6.0));
    let badge_rect = Rect::from_min_size(inner.min, vec2(inner.width(), 16.0));
    painter.text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        product.short_code(),
        FontId::monospace(10.0),
        ACCENT_CYAN,
    );

    let unit = product.unit();
    let footer_h = if unit.is_empty() { 0.0 } else { 18.0 };
    let bar_top = badge_rect.bottom() + 6.0;
    let bar_bottom = inner.bottom() - footer_h;
    let bar_rect = Rect::from_min_size(
        pos2(inner.left() + 1.0, bar_top),
        vec2(10.0, bar_bottom - bar_top),
    )
    .round_to_pixels(painter.pixels_per_point());

    let px = 1.0 / painter.pixels_per_point();
    paint_ramp(painter, bar_rect, Strip::Radar(product, false), true);

    // Reserve space for the bottom label when adjacent ticks are less than a line apart.
    let (lo, hi) = colorbar_range_with_palette(product, false);
    let span = (hi - lo).max(1e-6);
    let tick_font = FontId::monospace(9.5);
    let tick_stroke = Stroke::new(px, TEXT_PRIMARY);
    let mut next_top = bar_rect.top();
    for (i, tick) in ticks_for(product, false).iter().enumerate().rev() {
        let t = ((tick.value - lo) / span).clamp(0.0, 1.0);
        let y = painter.round_to_pixel_center(bar_rect.bottom() - t * bar_rect.height());
        painter.hline(bar_rect.right()..=bar_rect.right() + 4.0, y, tick_stroke);

        let label = painter.layout_no_wrap(tick.label.into(), tick_font.clone(), TEXT_SECONDARY);
        let height = label.size().y;
        let bottom_top = bar_rect.bottom() - height;
        let top = (y - height * 0.5).clamp(bar_rect.top(), bottom_top);
        if top < next_top || (i > 0 && top + height + 1.0 > bottom_top) {
            continue;
        }
        painter.galley(pos2(bar_rect.right() + 6.0, top), label, TEXT_SECONDARY);
        next_top = top + height + 1.0;
    }

    if !unit.is_empty() {
        let units = painter.layout_no_wrap(unit.into(), FontId::monospace(9.0), TEXT_PRIMARY);
        paint_unit(painter, inner.center_bottom() - vec2(0.0, 6.5), units);
    }

    if let Some(hover_pos) = response.hover_pos()
        && bar_rect.contains(hover_pos)
    {
        let t = ((bar_rect.bottom() - hover_pos.y) / bar_rect.height().max(1.0)).clamp(0.0, 1.0);
        let val = lo + t * span;
        let y = painter.round_to_pixel_center(hover_pos.y);
        paint_cursor(
            painter,
            &response,
            [
                pos2(bar_rect.left() - 1.0, y),
                pos2(bar_rect.right() + 1.0, y),
            ],
            format!(
                "{} ({})  {}",
                product.display_name(),
                product.short_code(),
                format_product_value(product, val),
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TacticalRasterLayer::*;

    const TACTICAL_LAYERS: [TacticalRasterLayer; 8] = [
        FlashDaDeltaDbz,
        FlashDaDeltaUpdraft,
        FlashDaSpreadDbz,
        ProbRefl45,
        ProbUh75,
        VortTilting,
        VortStretching,
        TornadogenesisIndex,
    ];

    fn ramp_mesh(out: &egui::FullOutput) -> &Mesh {
        out.shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Mesh(mesh) => Some(mesh.as_ref()),
                _ => None,
            })
            .expect("continuous ramp")
    }

    #[test]
    fn ramp_reuses_only_matching_palette_geometry_and_direction() {
        let ctx = egui::Context::default();
        let bar = Rect::from_min_size(pos2(12.0, 18.0), vec2(256.0, 10.0));
        let frame = |bar, arwen, vertical| {
            ctx.run_ui(Default::default(), |ui| {
                paint_ramp(
                    ui.painter(),
                    bar,
                    Strip::Radar(Product::Reflectivity, arwen),
                    vertical,
                );
            })
        };
        let first = frame(bar, false, false);
        let repeated = frame(bar, false, false);
        assert!(std::ptr::eq(ramp_mesh(&first), ramp_mesh(&repeated)));

        let changed = frame(bar, true, false);
        assert_ne!(ramp_mesh(&first).vertices, ramp_mesh(&changed).vertices);
        let moved = bar.translate(vec2(17.0, 2.0));
        let shifted = frame(moved, true, false);
        assert_eq!(ramp_mesh(&shifted).calc_bounds(), moved);
        let vertical = frame(moved, true, true);
        assert_ne!(ramp_mesh(&shifted).vertices, ramp_mesh(&vertical).vertices);
    }

    #[test]
    fn tactical_ticks_span_each_layer_in_native_units() {
        for layer in TACTICAL_LAYERS {
            let ticks = tactical_ticks(layer);
            let (lo, hi) = layer.range();
            assert!(!layer.label().trim().is_empty());
            assert!(!layer.code().trim().is_empty());
            assert_eq!(ticks.first().unwrap().value, lo);
            assert_eq!(ticks.last().unwrap().value, hi);
            assert!(ticks.windows(2).all(|w| w[0].value < w[1].value));
            assert!(ticks.iter().any(|t| t.value == 0.0));
            for tick in ticks {
                assert_eq!(tick.label.parse::<f32>(), Ok(tick.value), "{layer:?}");
            }
        }
    }

    #[test]
    fn tactical_strips_keep_exact_marks_and_legible_labels() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        for layer in TACTICAL_LAYERS {
            for (width, height) in [(110.0, 26.0), (140.0, 28.0), (290.0, 34.0), (680.0, 34.0)] {
                let rect = Rect::from_min_size(pos2(37.0, 56.0), vec2(width, height));
                let out = ctx.run_ui(Default::default(), |ui| {
                    let cursor = ui.cursor();
                    draw_tactical_layer_colorbar(ui, rect, layer);
                    assert_eq!(ui.cursor(), cursor);
                });
                let bar = ramp_mesh(&out).calc_bounds();
                assert!(rect.contains_rect(bar));
                let mut labels = Vec::new();
                let mut bounds = vec![bar];
                let mut marks = Vec::new();
                for shape in &out.shapes {
                    match &shape.shape {
                        egui::Shape::LineSegment { points, stroke }
                            if stroke.color == TEXT_PRIMARY =>
                        {
                            marks.push(points[0].x);
                        }
                        egui::Shape::Text(text) => {
                            let r = Rect::from_min_size(text.pos, text.galley.size());
                            assert!(rect.contains_rect(r), "{layer:?} {r:?}");
                            assert!(bounds.iter().all(|&b| !r.intersects(b)), "{layer:?}");
                            bounds.push(r);
                            assert!(!text.galley.text().trim().is_empty());
                            labels.push(text.galley.text());
                        }
                        _ => {}
                    }
                }
                let unit = if layer == TornadogenesisIndex {
                    "index"
                } else {
                    layer.unit()
                };
                assert!(labels.contains(&layer.code()) && labels.contains(&unit));
                let ticks = tactical_ticks(layer);
                let (lo, hi) = layer.range();
                assert_eq!(marks.len(), ticks.len());
                assert!(
                    marks.windows(2).all(|w| w[0] < w[1]),
                    "{layer:?} at {width}: {marks:?}"
                );
                for (tick, x) in ticks.iter().zip(marks) {
                    let expected = egui::remap(tick.value, lo..=hi, bar.x_range());
                    assert!((x - expected).abs() <= 0.51, "{layer:?} at {width}");
                    if width == 680.0 || [lo, 0.0, hi].contains(&tick.value) {
                        assert!(
                            labels.contains(&tick.label),
                            "{layer:?} at {width}: {labels:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tactical_ramps_preserve_alpha_and_report_hover_values() {
        for layer in TACTICAL_LAYERS {
            let ctx = egui::Context::default();
            ctx.global_style_mut(|style| {
                style.interaction.tooltip_delay = 0.0;
                style.interaction.show_tooltips_only_when_still = false;
            });
            let rect = Rect::from_min_size(pos2(50.0, 80.0), vec2(290.0, 34.0));
            let frame = |events| {
                ctx.run_ui(
                    egui::RawInput {
                        events,
                        ..Default::default()
                    },
                    |ui| {
                        draw_tactical_layer_colorbar(ui, rect, layer);
                    },
                )
            };
            let out = frame(vec![]);
            let mesh = ramp_mesh(&out);
            assert!(mesh.is_valid());
            assert_eq!(mesh.vertices.len(), 512);
            let (lo, hi) = layer.range();
            for (i, edge) in mesh.vertices.chunks_exact(2).enumerate() {
                let value = lo + (hi - lo) * (i as f32 / 255.0);
                let [r, g, b, a] = rs_arwen::sample_tactical_layer_rgba(layer, value, 1.0);
                let expected = Color32::from_rgba_unmultiplied(r, g, b, a);
                assert!(
                    edge.iter().all(|v| v.color == expected),
                    "{layer:?} at {value}"
                );
            }
            let bar = mesh.calc_bounds();
            let pos = pos2(bar.left() + bar.width() * 0.2, bar.center().y);
            frame(vec![egui::Event::PointerMoved(pos)]);
            let hovered = frame(vec![]);
            let value = match layer {
                FlashDaDeltaDbz => "-15.0 dBZ",
                FlashDaDeltaUpdraft => "-4.8 m/s",
                FlashDaSpreadDbz => "4.0 dBZ",
                ProbRefl45 | ProbUh75 => "20.0 %",
                VortTilting => "4.0 10⁻⁵ s⁻²",
                VortStretching => "5.0 10⁻⁵ s⁻²",
                TornadogenesisIndex => "1.00",
            };
            let tip = format!("{} ({})  {value}", layer.label(), layer.code());
            assert!(
                hovered.shapes.iter().any(|s| {
                    matches!(&s.shape, egui::Shape::Text(t) if t.galley.text() == tip)
                }),
                "{tip}"
            );
        }
    }

    #[test]
    fn slim_ramps_preserve_all_palette_samples_and_scale_direction() {
        let ctx = egui::Context::default();
        let product = Product::Reflectivity;
        for (vertical, height, thickness) in
            [(false, 28.0, 8.0), (false, 34.0, 10.0), (true, 140.0, 10.0)]
        {
            let out = ctx.run_ui(Default::default(), |ui| {
                if vertical {
                    draw_colorbar_vertical(ui, product, 54.0, height);
                } else {
                    draw_colorbar_strip(ui, product, true, 240.0, height);
                }
            });
            let mesh = ramp_mesh(&out);
            assert!(mesh.is_valid());
            let bounds = mesh.calc_bounds();
            assert_eq!(bounds.width().min(bounds.height()), thickness);
            let ramp = display_ramp_256_with_palette(product, !vertical);
            assert_eq!(mesh.vertices.len(), 2 * ramp.len());
            let mut previous = f32::NEG_INFINITY;
            for (edge, [r, g, b, a]) in mesh.vertices.chunks_exact(2).zip(ramp) {
                let color = Color32::from_rgba_unmultiplied(r, g, b, a);
                assert!(edge.iter().all(|v| v.color == color));
                let pos = edge[0].pos;
                let current = if vertical { -pos.y } else { pos.x };
                assert!(current > previous);
                previous = current;
            }
        }
    }

    #[test]
    fn compact_radar_legends_keep_end_labels_and_all_tick_marks() {
        let ctx = egui::Context::default();
        for &product in Product::ALL {
            for (vertical, arwen) in [(true, false), (false, false), (false, true)] {
                let out = ctx.run_ui(Default::default(), |ui| {
                    if vertical {
                        draw_colorbar_vertical(ui, product, 54.0, 140.0);
                    } else {
                        draw_colorbar_strip(ui, product, arwen, 140.0, 28.0);
                    }
                });
                let ticks = ticks_for(product, arwen);
                let mut labels = Vec::new();
                let mut marks = 0;
                let mut bounds = Vec::new();
                for shape in &out.shapes {
                    match &shape.shape {
                        egui::Shape::LineSegment { stroke, .. } if stroke.color == TEXT_PRIMARY => {
                            marks += 1;
                        }
                        egui::Shape::Text(text) => {
                            let rect = Rect::from_min_size(text.pos, text.galley.size());
                            assert!(bounds.iter().all(|&r| !rect.intersects(r)), "{product:?}");
                            bounds.push(rect);
                            labels.push(text.galley.text());
                        }
                        _ => {}
                    }
                }
                assert_eq!(marks, ticks.len(), "{product:?}");
                assert!(labels.contains(&ticks[0].label), "{product:?}");
                assert!(labels.contains(&ticks.last().unwrap().label), "{product:?}");
            }
        }
    }

    #[test]
    fn frontier_headings_use_workstation_units() {
        for (field, heading) in [
            (MesoField::Ecape, "ECAPE (J/kg)"),
            (MesoField::Srh05, "0-500m SRH (m2/s2)"),
            (MesoField::EffectiveSrh, "EFF SRH (m2/s2)"),
            (MesoField::StpEff, "STP-EFF"),
            (MesoField::Scp, "SCP"),
            (MesoField::Dcape, "DCAPE (J/kg)"),
            (MesoField::Mfc, "MFC (g/kg/h)"),
            (MesoField::Frontogenesis, "FRNT (K/100km/3h)"),
            (MesoField::StreamwiseFrac, "STRMW %"),
            (MesoField::Vppgf, "VPPGF (1e-2 m/s2)"),
        ] {
            assert_eq!(meso_heading(field), heading);
            assert_eq!(meso_ticks(field).len(), 6);
        }
    }

    #[test]
    fn all_meso_fields_have_ordered_ticks_and_labeled_units() {
        let mut seen = std::collections::HashSet::new();
        for &field in MesoField::ALL {
            assert!(seen.insert(field), "duplicate {field:?}");
            let (code, units) = meso_labels(field);
            assert!(
                !code.trim().is_empty() && !units.trim().is_empty(),
                "{field:?}"
            );
            let ticks = meso_ticks(field);
            assert!(ticks.len() >= 2, "{field:?}");
            assert!(
                ticks.windows(2).all(|w| w[0].value < w[1].value),
                "{field:?}"
            );
            let (lo, hi) = meso_range(field);
            for tick in ticks {
                assert!(tick.value.is_finite() && (lo..=hi).contains(&tick.value));
                assert_eq!(tick.label.parse::<f32>(), Ok(tick.value), "{field:?}");
            }
        }
        assert_eq!(seen.len(), 26);
    }

    #[test]
    fn meso_ramps_cover_the_display_range_at_full_opacity() {
        for &field in MesoField::ALL {
            let (lo, hi) = meso_range(field);
            let ramp = meso_ramp(field);
            assert!(ramp.iter().all(|rgba| rgba[3] == 255), "{field:?}");
            for (index, value) in [(0, lo), (85, lo + (hi - lo) / 3.0), (255, hi)] {
                let color = rs_core::sample_meso_color(field, value);
                assert_eq!(ramp[index][..3], color[..3], "{field:?} at {value}");
            }
        }
    }

    #[test]
    fn meso_strips_show_codes_units_and_readable_ticks() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        for &field in MesoField::ALL {
            for width in [140.0, 290.0] {
                let output = ctx.run_ui(Default::default(), |ui| {
                    draw_meso_colorbar_strip(ui, field, width, 34.0);
                });
                let labels: Vec<_> = output
                    .shapes
                    .iter()
                    .filter_map(|shape| match &shape.shape {
                        egui::Shape::Text(text) => Some(text.galley.text()),
                        _ => None,
                    })
                    .collect();
                let (code, units) = meso_labels(field);
                assert!(
                    labels.contains(&code) && labels.contains(&units),
                    "{field:?}"
                );
                let ticks = meso_ticks(field);
                let marks: Vec<_> = output
                    .shapes
                    .iter()
                    .filter_map(|s| match &s.shape {
                        egui::Shape::LineSegment { points, stroke }
                            if stroke.color == TEXT_PRIMARY =>
                        {
                            Some(points[0].x)
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(marks.len(), ticks.len(), "{field:?}");
                assert!(
                    marks.windows(2).all(|w| w[0] < w[1]),
                    "{field:?} at {width}"
                );
                for (i, tick) in ticks.iter().enumerate() {
                    assert_eq!(tick.label, tick.value.to_string());
                    if width == 290.0 || i == 0 || i + 1 == ticks.len() {
                        assert!(
                            labels.contains(&tick.label),
                            "{field:?} at {width}: {labels:?}"
                        );
                    }
                }
            }
        }
    }
}
