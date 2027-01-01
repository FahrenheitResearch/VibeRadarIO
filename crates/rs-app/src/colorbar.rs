//! Authentic RadarScope Pro horizontal and vertical 256-step colorbar legends.

use egui::{Align2, Color32, FontId, Rect, Sense, Stroke, pos2, vec2};
use rs_core::{MesoField, Product, colorbar_range_with_palette, display_ramp_256_with_palette};

use crate::overlays::draw_beveled_rect;
use crate::theme::{ACCENT_CYAN, BG_PANEL, BG_SURFACE, TEXT_PRIMARY};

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
    };
    let painter = ui.painter();

    draw_beveled_rect(painter, rect, BG_PANEL);
    let inner = rect.shrink2(vec2(5.0, 3.0));

    // Stack meso units inside the badge so long units leave both ramp ends readable.
    let meso = matches!(strip, Strip::Meso(_));
    let code_size = if meso && h < 32.0 { 9.0 } else { 10.5 };
    let badge = painter.layout_no_wrap(code.into(), FontId::monospace(code_size), ACCENT_CYAN);
    let mut suffix = (!unit.is_empty() && (meso || inner.width() >= 190.0))
        .then(|| painter.layout_no_wrap(unit.into(), FontId::monospace(9.5), TEXT_PRIMARY));
    let stacked = if meso { suffix.take() } else { None };
    let unit_width = stacked.as_ref().map_or(0.0, |s| s.size().x);
    let badge_w = (badge.size().x.max(unit_width) + 8.0).max(34.0);
    let badge_rect = Rect::from_min_size(inner.min, vec2(badge_w, inner.height()));
    draw_beveled_rect(painter, badge_rect, BG_SURFACE);
    let mut badge_pos = badge_rect.center() - badge.size() * 0.5;
    if let Some(units) = stacked {
        badge_pos.y -= units.size().y * 0.5;
        let pos = pos2(
            badge_rect.center().x - unit_width * 0.5,
            badge_pos.y + badge.size().y,
        );
        painter.galley(pos, units, TEXT_PRIMARY);
    }
    painter.galley(badge_pos, badge, ACCENT_CYAN);
    let unit_w = suffix.as_ref().map_or(0.0, |text| text.size().x + 5.0);
    let ramp_left = badge_rect.right() + 6.0;
    let ramp_right = (inner.right() - unit_w).max(ramp_left + 20.0);

    // Leave one line below the ticks even at the minimum strip height.
    let bar_rect = Rect::from_min_max(
        pos2(ramp_left, inner.top() + 1.0),
        pos2(ramp_right, inner.bottom() - 15.0),
    );
    let px = 1.0 / painter.pixels_per_point();
    draw_beveled_rect(painter, bar_rect.expand(px), BG_SURFACE);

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

    let span = (hi - lo).max(1e-6);
    if let Some(last) = ticks.last() {
        let tick_font = FontId::monospace(9.5);
        let tick_stroke = Stroke::new(px, TEXT_PRIMARY);
        // Reserve the last label first so narrow panes retain both ends of the scale.
        let label = |tick: &TickSpec| {
            painter.layout_no_wrap(tick.label.into(), tick_font.clone(), TEXT_PRIMARY)
        };
        let last_left = bar_rect.right() - label(last).size().x;
        let mut next_left = bar_rect.left();
        for (i, tick) in ticks.iter().enumerate() {
            let t = ((tick.value - lo) / span).clamp(0.0, 1.0);
            let x = painter.round_to_pixel_center(bar_rect.left() + t * bar_rect.width());
            painter.vline(x, bar_rect.bottom()..=bar_rect.bottom() + 3.0, tick_stroke);
            let galley = label(tick);
            let width = galley.size().x;
            let mut left = (x - width * 0.5)
                .min(bar_rect.right() - width)
                .max(bar_rect.left());
            // Keep the 90% label under its mark while leaving room for 100%.
            if meso && i + 2 == ticks.len() && last_left - 3.0 >= x {
                left = left.min(last_left - 3.0 - width);
            }
            if left < next_left || (i + 1 < ticks.len() && left + width + 3.0 > last_left) {
                continue;
            }
            painter.galley(pos2(left, bar_rect.bottom() + 3.0), galley, TEXT_PRIMARY);
            next_left = left + width + 3.0;
        }
    }

    // Unit label on the right
    if let Some(suffix) = suffix {
        let size = suffix.size();
        let pos = pos2(inner.right() - size.x, bar_rect.center().y - size.y * 0.5);
        painter.galley(pos, suffix, TEXT_PRIMARY);
    }

    // Interactive hover cursor marker + tooltip readout
    if let Some(hover_pos) = response.hover_pos() {
        let format_value = |value: f32| match strip {
            Strip::Radar(product, _) => format_product_value(product, value),
            Strip::Meso(field) if field.unit().is_empty() => format!("{value:.2}"),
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
        } else if let Strip::Meso(field) = strip {
            response.on_hover_text(format!("{}  [{lo} .. {hi}]\n{name}", meso_heading(field)));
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
    draw_beveled_rect(painter, rect, BG_PANEL);
    let inner = rect.shrink2(vec2(5.0, 6.0));
    let badge_rect = Rect::from_min_size(inner.min, vec2(inner.width(), 16.0));
    draw_beveled_rect(painter, badge_rect, BG_SURFACE);
    painter.text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        product.short_code(),
        FontId::monospace(10.0),
        ACCENT_CYAN,
    );

    let unit = product.unit();
    let footer_h = if unit.is_empty() { 0.0 } else { 18.0 };
    let bar_top = badge_rect.bottom() + 6.0;
    let bar_bottom = inner.bottom() - footer_h;
    let bar_w = 12.0_f32.min(inner.width() * 0.34);
    let bar_rect = Rect::from_min_max(
        pos2(inner.left() + 1.0, bar_top),
        pos2(inner.left() + 1.0 + bar_w, bar_bottom),
    );

    let px = 1.0 / painter.pixels_per_point();
    draw_beveled_rect(painter, bar_rect.expand(px), BG_SURFACE);

    // Paint 256 vertical ramp steps (index 255 at top, index 0 at bottom)
    let ramp = display_ramp_256_with_palette(product, false);
    let step_h = bar_rect.height() / 256.0;
    for (i, c) in ramp.iter().enumerate() {
        let inv = 255 - i;
        let y0 = bar_rect.top() + (inv as f32) * step_h;
        let y1 = (y0 + step_h + 0.6).min(bar_rect.bottom());
        let seg = Rect::from_min_max(pos2(bar_rect.left(), y0), pos2(bar_rect.right(), y1));
        painter.rect_filled(
            seg,
            0.0,
            Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]),
        );
    }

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

        let label = painter.layout_no_wrap(tick.label.into(), tick_font.clone(), TEXT_PRIMARY);
        let height = label.size().y;
        let bottom_top = bar_rect.bottom() - height;
        let top = (y - height * 0.5).clamp(bar_rect.top(), bottom_top);
        if top < next_top || (i > 0 && top + height + 1.0 > bottom_top) {
            continue;
        }
        painter.galley(pos2(bar_rect.right() + 6.0, top), label, TEXT_PRIMARY);
        next_top = top + height + 1.0;
    }

    if !unit.is_empty() {
        painter.text(
            pos2(inner.center().x, inner.bottom()),
            Align2::CENTER_BOTTOM,
            unit,
            FontId::monospace(9.5),
            TEXT_PRIMARY,
        );
    }

    if let Some(hover_pos) = response.hover_pos()
        && bar_rect.contains(hover_pos)
    {
        let t = ((bar_rect.bottom() - hover_pos.y) / bar_rect.height().max(1.0)).clamp(0.0, 1.0);
        let val = lo + t * span;
        painter.hline(
            bar_rect.left() - 1.0..=bar_rect.right() + 1.0,
            hover_pos.y,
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

#[cfg(test)]
mod tests {
    use super::*;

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
