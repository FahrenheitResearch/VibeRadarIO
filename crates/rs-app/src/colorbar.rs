//! Authentic RadarScope Pro horizontal and vertical 256-step colorbar legends.

use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, pos2, vec2,
};
use rs_core::{MesoField, Product, colorbar_range_with_palette, display_ramp_256_with_palette};

use crate::theme::{ACCENT_CYAN, BG_PANEL, BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY};

struct TickSpec {
    value: f32,
    label: &'static str,
}

const REF_TICKS: &[TickSpec] = &[
    TickSpec { value: -20.0, label: "-20" },
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 20.0, label: "20" },
    TickSpec { value: 40.0, label: "40" },
    TickSpec { value: 60.0, label: "60" },
    TickSpec { value: 80.0, label: "80" },
];

const ARWEN_REF_TICKS: &[TickSpec] = &[
    TickSpec { value: 5.0, label: "5" },
    TickSpec { value: 15.0, label: "15" },
    TickSpec { value: 25.0, label: "25" },
    TickSpec { value: 35.0, label: "35" },
    TickSpec { value: 45.0, label: "45" },
    TickSpec { value: 55.0, label: "55" },
    TickSpec { value: 65.0, label: "65" },
    TickSpec { value: 75.0, label: "75" },
];

const VEL_TICKS: &[TickSpec] = &[
    TickSpec { value: -60.0, label: "-60" },
    TickSpec { value: -30.0, label: "-30" },
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 30.0, label: "30" },
    TickSpec { value: 60.0, label: "60" },
];

const CC_TICKS: &[TickSpec] = &[
    TickSpec { value: 0.20, label: "0.2" },
    TickSpec { value: 0.50, label: "0.5" },
    TickSpec { value: 0.80, label: "0.8" },
    TickSpec { value: 0.95, label: "0.95" },
    TickSpec { value: 1.05, label: "1.05" },
];

const ZDR_TICKS: &[TickSpec] = &[
    TickSpec { value: -4.0, label: "-4" },
    TickSpec { value: -2.0, label: "-2" },
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 2.0, label: "2" },
    TickSpec { value: 4.0, label: "4" },
    TickSpec { value: 6.0, label: "6" },
    TickSpec { value: 8.0, label: "8" },
];

const PHI_TICKS: &[TickSpec] = &[
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 90.0, label: "90" },
    TickSpec { value: 180.0, label: "180" },
    TickSpec { value: 270.0, label: "270" },
    TickSpec { value: 360.0, label: "360" },
];

const SW_TICKS: &[TickSpec] = &[
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 10.0, label: "10" },
    TickSpec { value: 20.0, label: "20" },
    TickSpec { value: 30.0, label: "30" },
];

const AZS_TICKS: &[TickSpec] = &[
    TickSpec { value: -15.0, label: "-15" },
    TickSpec { value: -8.0, label: "-8" },
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 8.0, label: "8" },
    TickSpec { value: 15.0, label: "15" },
];

const ET_TICKS: &[TickSpec] = &[
    TickSpec { value: 5.0, label: "5" },
    TickSpec { value: 20.0, label: "20" },
    TickSpec { value: 35.0, label: "35" },
    TickSpec { value: 50.0, label: "50" },
    TickSpec { value: 65.0, label: "65" },
];

const VIL_TICKS: &[TickSpec] = &[
    TickSpec { value: 0.0, label: "0" },
    TickSpec { value: 20.0, label: "20" },
    TickSpec { value: 40.0, label: "40" },
    TickSpec { value: 60.0, label: "60" },
    TickSpec { value: 80.0, label: "80" },
];

const MESH_TICKS: &[TickSpec] = &[
    TickSpec { value: 0.5, label: "0.5" },
    TickSpec { value: 1.5, label: "1.5" },
    TickSpec { value: 2.5, label: "2.5" },
    TickSpec { value: 3.5, label: "3.5" },
    TickSpec { value: 4.5, label: "4.5" },
];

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
    let num = match product {
        Product::CorrelationCoefficient => format!("{value:.2}"),
        Product::DifferentialReflectivity | Product::AzimuthalShear | Product::Mesh => {
            format!("{value:.1}")
        }
        _ => format!("{value:.0}"),
    };
    if unit.is_empty() {
        num
    } else {
        format!("{num} {unit}")
    }
}

fn meso_ticks(field: MesoField) -> &'static [TickSpec] {
    // Use the same numeric literals for the tick position and its printed precision.
    macro_rules! ticks {
        ($($v:literal),+) => {
            &[$(TickSpec { value: $v as f32, label: stringify!($v) }),+]
        };
    }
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
    }
}

fn meso_ramp(field: MesoField) -> [[u8; 4]; 256] {
    let (lo, hi) = field.range();
    std::array::from_fn(|i| {
        let v = lo + (hi - lo) * (i as f32 / 255.0);
        let [r, g, b, _] = rs_core::sample_meso_color(field, v);
        [r, g, b, 255]
    })
}

enum Strip {
    Radar(Product, bool),
    Meso(MesoField),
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

fn draw_strip(ui: &mut egui::Ui, strip: Strip, width: f32, height: f32) {
    let w = width.max(140.0);
    let h = height.max(28.0);
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());

    if !ui.is_rect_visible(rect) {
        return;
    }

    let (code, name, unit, (lo, hi), ticks) = match strip {
        Strip::Radar(product, arwen) => (
            product.short_code(),
            product.display_name(),
            product.unit(),
            colorbar_range_with_palette(product, arwen),
            ticks_for(product, arwen),
        ),
        Strip::Meso(field) => (
            field.code(),
            field.label(),
            field.unit(),
            field.range(),
            meso_ticks(field),
        ),
    };
    let painter = ui.painter();

    // Translucent obsidian capsule backdrop
    let bg = Color32::from_rgba_unmultiplied(BG_PANEL.r(), BG_PANEL.g(), BG_PANEL.b(), 230);
    painter.rect(
        rect,
        CornerRadius::same(6),
        bg,
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let pad_x = 6.0;
    let pad_y = 4.0;
    let inner = rect.shrink2(vec2(pad_x, pad_y));

    // Allow space for six-character codes such as MLCAPE.
    let badge = painter.layout_no_wrap(code.into(), FontId::monospace(10.5), ACCENT_CYAN);
    let badge_w = (badge.size().x + 8.0).max(34.0);
    let badge_rect = Rect::from_min_size(inner.min, vec2(badge_w, inner.height()));
    let badge_bg =
        Color32::from_rgba_unmultiplied(BG_SURFACE.r(), BG_SURFACE.g(), BG_SURFACE.b(), 245);
    painter.rect(
        badge_rect,
        CornerRadius::same(4),
        badge_bg,
        Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 95),
        ),
        StrokeKind::Inside,
    );
    painter.galley(badge_rect.center() - badge.size() * 0.5, badge, ACCENT_CYAN);

    // Always keep model units visible, even in a narrow pane.
    let show_unit = !unit.is_empty() && (matches!(strip, Strip::Meso(_)) || inner.width() >= 190.0);
    let suffix =
        show_unit.then(|| painter.layout_no_wrap(unit.into(), FontId::monospace(9.5), TEXT_MUTED));
    let unit_w = suffix.as_ref().map_or(0.0, |text| text.size().x + 5.0);
    let ramp_left = badge_rect.right() + 6.0;
    let ramp_right = (inner.right() - unit_w).max(ramp_left + 20.0);

    // Split vertical space between color ramp bar and tick labels below
    let show_ticks = inner.height() >= 20.0;
    let label_band_h = if show_ticks { 12.0 } else { 0.0 };
    let bar_h = (inner.height() - label_band_h - if show_ticks { 2.0 } else { 0.0 }).max(6.0);
    let bar_rect = Rect::from_min_max(
        pos2(ramp_left, inner.top()),
        pos2(ramp_right, inner.top() + bar_h),
    );

    // Draw smooth 256-step ramp segments
    let ramp = match strip {
        Strip::Radar(product, arwen) => display_ramp_256_with_palette(product, arwen),
        Strip::Meso(field) => meso_ramp(field),
    };
    let step_w = bar_rect.width() / 256.0;
    for (i, c) in ramp.iter().enumerate() {
        let x0 = bar_rect.left() + (i as f32) * step_w;
        // Slight overlap avoids HiDPI subpixel seams while clamping cleanly to bar_rect.right().
        let x1 = (x0 + step_w + 0.6).min(bar_rect.right());
        let seg = Rect::from_min_max(pos2(x0, bar_rect.top()), pos2(x1, bar_rect.bottom()));
        painter.rect_filled(
            seg,
            0.0,
            Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]),
        );
    }

    // Crisp hairline border around ramp
    painter.rect_stroke(
        bar_rect,
        CornerRadius::same(2),
        Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(
                BORDER_SUBTLE.r(),
                BORDER_SUBTLE.g(),
                BORDER_SUBTLE.b(),
                210,
            ),
        ),
        StrokeKind::Outside,
    );

    // Tick marks & labels
    let span = (hi - lo).max(1e-6);
    if show_ticks && let Some(last) = ticks.last() {
        let tick_font = FontId::monospace(9.5);
        let tick_stroke = Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(TEXT_MUTED.r(), TEXT_MUTED.g(), TEXT_MUTED.b(), 150),
        );
        // Reserve the last label first so narrow panes retain both ends of the scale.
        let label = |tick: &TickSpec| {
            painter.layout_no_wrap(tick.label.into(), tick_font.clone(), TEXT_MUTED)
        };
        let last_left = bar_rect.right() - label(last).size().x;
        let mut next_left = bar_rect.left();
        for (i, tick) in ticks.iter().enumerate() {
            let t = ((tick.value - lo) / span).clamp(0.0, 1.0);
            let x = bar_rect.left() + t * bar_rect.width();
            painter.line_segment(
                [pos2(x, bar_rect.bottom()), pos2(x, bar_rect.bottom() + 2.5)],
                tick_stroke,
            );
            let galley = label(tick);
            let width = galley.size().x;
            let left = (x - width * 0.5)
                .min(bar_rect.right() - width)
                .max(bar_rect.left());
            if left < next_left || (i + 1 < ticks.len() && left + width + 3.0 > last_left) {
                continue;
            }
            painter.galley(pos2(left, bar_rect.bottom() + 2.5), galley, TEXT_MUTED);
            next_left = left + width + 3.0;
        }
    }

    // Unit label on the right
    if let Some(suffix) = suffix {
        let size = suffix.size();
        let pos = pos2(inner.right() - size.x, bar_rect.center().y - size.y * 0.5);
        painter.galley(pos, suffix, TEXT_MUTED);
    }

    // Interactive hover cursor marker + tooltip readout
    if let Some(hover_pos) = response.hover_pos() {
        let format_value = |value: f32| match strip {
            Strip::Radar(product, _) => format_product_value(product, value),
            Strip::Meso(_) if unit.is_empty() => format!("{value:.2}"),
            Strip::Meso(_) => format!("{value:.1} {unit}"),
        };
        if bar_rect.contains(hover_pos) {
            let t = ((hover_pos.x - bar_rect.left()) / bar_rect.width().max(1.0)).clamp(0.0, 1.0);
            let val = lo + t * span;
            painter.line_segment(
                [
                    pos2(hover_pos.x, bar_rect.top() - 1.0),
                    pos2(hover_pos.x, bar_rect.bottom() + 1.0),
                ],
                Stroke::new(1.5, TEXT_PRIMARY),
            );
            let tip = format!("{name} ({code}): {}", format_value(val));
            response.on_hover_text(tip);
        } else {
            response.on_hover_text(format!(
                "{name} ({code})  [{} .. {}]",
                format_value(lo),
                format_value(hi),
            ));
        }
    }
}

/// Draw a vertical RadarScope-style 256-step colorbar legend (high values at top, low at bottom).
#[allow(dead_code)]
pub fn draw_colorbar_vertical(ui: &mut egui::Ui, product: Product, width: f32, height: f32) {
    let w = width.max(54.0);
    let h = height.max(140.0);
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());

    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    let bg = Color32::from_rgba_unmultiplied(BG_PANEL.r(), BG_PANEL.g(), BG_PANEL.b(), 230);
    painter.rect(
        rect,
        CornerRadius::same(6),
        bg,
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let inner = rect.shrink2(vec2(5.0, 6.0));

    // Top product short-code pill
    let header_h = 16.0;
    let badge_rect = Rect::from_min_size(inner.min, vec2(inner.width(), header_h));
    painter.rect(
        badge_rect,
        CornerRadius::same(4),
        BG_SURFACE,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 95)),
        StrokeKind::Inside,
    );
    painter.text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        product.short_code(),
        FontId::monospace(10.0),
        ACCENT_CYAN,
    );

    let unit = product.unit();
    let footer_h = if unit.is_empty() { 0.0 } else { 14.0 };
    let bar_top = badge_rect.bottom() + 6.0;
    let bar_bottom = (inner.bottom() - footer_h - if footer_h > 0.0 { 4.0 } else { 0.0 }).max(bar_top + 20.0);
    let bar_w = 12.0_f32.min(inner.width() * 0.34);
    let bar_rect = Rect::from_min_max(
        pos2(inner.left() + 1.0, bar_top),
        pos2(inner.left() + 1.0 + bar_w, bar_bottom),
    );

    // Paint 256 vertical ramp steps (index 255 at top, index 0 at bottom)
    let ramp = display_ramp_256_with_palette(product, false);
    let step_h = bar_rect.height() / 256.0;
    for (i, c) in ramp.iter().enumerate() {
        let inv = 255 - i;
        let y0 = bar_rect.top() + (inv as f32) * step_h;
        let y1 = (y0 + step_h + 0.6).min(bar_rect.bottom());
        let seg = Rect::from_min_max(pos2(bar_rect.left(), y0), pos2(bar_rect.right(), y1));
        painter.rect_filled(seg, 0.0, Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]));
    }

    painter.rect_stroke(
        bar_rect,
        CornerRadius::same(2),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(BORDER_SUBTLE.r(), BORDER_SUBTLE.g(), BORDER_SUBTLE.b(), 210)),
        StrokeKind::Outside,
    );

    // Right-side ticks and labels
    let (lo, hi) = colorbar_range_with_palette(product, false);
    let span = (hi - lo).max(1e-6);
    let tick_font = FontId::monospace(9.5);
    let tick_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(TEXT_MUTED.r(), TEXT_MUTED.g(), TEXT_MUTED.b(), 150));

    for tick in ticks_for(product, false) {
        let t = ((tick.value - lo) / span).clamp(0.0, 1.0);
        let y = bar_rect.bottom() - t * bar_rect.height();
        painter.line_segment(
            [Pos2::new(bar_rect.right(), y), Pos2::new(bar_rect.right() + 3.0, y)],
            tick_stroke,
        );
        let align = if t >= 0.96 {
            Align2::LEFT_TOP
        } else if t <= 0.04 {
            Align2::LEFT_BOTTOM
        } else {
            Align2::LEFT_CENTER
        };
        painter.text(
            pos2(bar_rect.right() + 4.5, y),
            align,
            tick.label,
            tick_font.clone(),
            TEXT_MUTED,
        );
    }

    if !unit.is_empty() {
        painter.text(
            pos2(inner.center().x, inner.bottom()),
            Align2::CENTER_BOTTOM,
            unit,
            FontId::monospace(9.5),
            TEXT_MUTED,
        );
    }

    if let Some(hover_pos) = response.hover_pos() {
        if bar_rect.contains(hover_pos) {
            let t = ((bar_rect.bottom() - hover_pos.y) / bar_rect.height().max(1.0)).clamp(0.0, 1.0);
            let val = lo + t * span;
            painter.line_segment(
                [pos2(bar_rect.left() - 1.0, hover_pos.y), pos2(bar_rect.right() + 1.0, hover_pos.y)],
                Stroke::new(1.5, TEXT_PRIMARY),
            );
            response.on_hover_text(format!(
                "{} ({}): {}",
                product.display_name(),
                product.short_code(),
                format_product_value(product, val),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meso_ramps_cover_the_display_range_at_full_opacity() {
        for &field in MesoField::ALL {
            let (lo, hi) = field.range();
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
                assert!(labels.contains(&field.code()), "{field:?}");
                assert!(
                    field.unit().is_empty() || labels.contains(&field.unit()),
                    "{field:?}"
                );
                let ticks = meso_ticks(field);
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
