//! Docked range-height indicator for a geographic A→B slice.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, RichText, Sense, Stroke, pos2, vec2};
use rs_core::{CrossSectionLine, CrossSectionParams, Product, haversine_bearing_km};

use crate::theme::{
    ACCENT_CUDA, ACCENT_CYAN, ACCENT_WARN_SVR, BG_ACTIVE, BG_CANVAS, BG_PANEL, BG_SURFACE,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, pill_badge,
};

const FEET_PER_KM: f32 = 1000.0 / 0.3048;
const PROMPT: &str = "Press X or click 'Redraw Line' and drag across any storm on the map to slice it vertically in 3D.";

#[derive(Debug, Default)]
pub struct RhiPanelAction {
    /// Requested texture dimensions, excluding the toolbar and axis labels.
    pub desired_size: (u32, u32),
    pub close_requested: bool,
    pub redraw_line_requested: bool,
    /// A rendering control changed. Resizing is reported separately in `desired_size`.
    pub params_changed: bool,
}

/// Draw before the map's central panel. The caller owns line selection and texture rendering.
pub fn draw_rhi_dock(
    ui: &mut egui::Ui,
    line: Option<CrossSectionLine>,
    params: &mut CrossSectionParams,
    texture: Option<egui::TextureId>,
    render_us: f64,
    using_cuda: bool,
) -> RhiPanelAction {
    let baseline =
        line.map(|l| haversine_bearing_km(l.start_lat, l.start_lon, l.end_lat, l.end_lon));
    let mut action = RhiPanelAction::default();
    egui::Panel::bottom("viberadar_rhi_dock")
        .resizable(true)
        .default_size(250.0)
        .min_size(160.0)
        .max_size(460.0)
        .show_inside(ui, |ui| {
            let before = *params;
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(5.0, 3.0);
                ui.spacing_mut().button_padding = vec2(6.0, 3.0);
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                pill_badge(ui, "✂ VERTICAL CROSS-SECTION (RHI)", BG_ACTIVE, ACCENT_CYAN);
                if let Some((km, bearing)) = baseline {
                    ui.label(
                        RichText::new(format!(
                            "A→B  {km:.1} km / {:.1} mi  ·  {bearing:.1}°",
                            km / 1.609_344
                        ))
                        .font(FontId::monospace(11.0))
                        .color(TEXT_PRIMARY),
                    );
                }
                ui.separator();
                for product in [
                    Product::Reflectivity,
                    Product::Velocity,
                    Product::CorrelationCoefficient,
                    Product::DifferentialReflectivity,
                ] {
                    let selected = params.product == product;
                    let label = RichText::new(product.short_code())
                        .size(11.5)
                        .color(if selected { ACCENT_CYAN } else { TEXT_PRIMARY });
                    let pill = egui::Button::new(label)
                        .selected(selected)
                        .corner_radius(11);
                    if ui.add(pill).on_hover_text(product.display_name()).clicked() {
                        params.product = product;
                    }
                }
                ui.separator();
                let row_height = ui.spacing().interact_size.y;
                ui.allocate_ui(vec2(175.0, row_height), |ui| {
                    ui.label(RichText::new("Max Height").small().color(TEXT_MUTED));
                    ui.selectable_value(&mut params.max_height_km, 15.0, "15 km");
                    ui.selectable_value(&mut params.max_height_km, 20.0, "20 km");
                });
                ui.checkbox(&mut params.smooth_bilinear, "Smooth");
                ui.checkbox(&mut params.dealias, "Dealias");
                ui.separator();
                // Wrap these together so the timing badge cannot expand the dock.
                ui.allocate_ui(vec2(300.0, row_height), |ui| {
                    action.redraw_line_requested = ui.button("Redraw Line (X)").clicked()
                        || (!ui.ctx().egui_wants_keyboard_input()
                            && ui
                                .input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::X)));
                    let (backend, color) = if using_cuda {
                        ("CUDA PTX", ACCENT_CUDA)
                    } else {
                        ("CPU Rayon", TEXT_MUTED)
                    };
                    let timing = format!("{:.2} ms {backend}", render_us / 1000.0);
                    pill_badge(ui, &timing, BG_SURFACE, color);
                    action.close_requested = ui.button("✕ Close").clicked();
                });
            });
            action.params_changed = *params != before;

            let (canvas, response) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
            let painter = ui.painter_at(canvas);
            painter.rect_filled(canvas, 4.0, BG_CANVAS);
            let plot = canvas
                - egui::Margin {
                    left: 106,
                    right: 10,
                    top: 10,
                    bottom: 24,
                };
            action.desired_size = (
                plot.width().round().max(1.0) as u32,
                plot.height().round().max(1.0) as u32,
            );
            let Some((km, _)) = baseline else {
                let prompt = painter.layout(
                    PROMPT.into(),
                    FontId::proportional(13.0),
                    TEXT_PRIMARY,
                    (canvas.width() - 24.0).max(1.0),
                );
                painter.galley(canvas.center() - prompt.size() * 0.5, prompt, TEXT_PRIMARY);
                return;
            };
            if !plot.is_positive() {
                return;
            }

            // Texture row zero is the ceiling. The bottom row is ground level.
            if let Some(id) = texture {
                painter.image(
                    id,
                    plot,
                    Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            let ceiling = params.max_height_km.max(1.0);
            draw_altitudes(&painter, plot, ceiling);
            draw_distances(&painter, plot, km);
            if let Some(pos) = response.hover_pos().filter(|p| plot.contains(*p)) {
                response.on_hover_cursor(egui::CursorIcon::Crosshair);
                draw_probe(&painter, plot, pos, km, ceiling);
            }
        });
    action
}

fn draw_altitudes(painter: &Painter, plot: Rect, ceiling: f32) {
    let y_at = |km: f32| plot.bottom() - plot.height() * (km / ceiling);
    let axis = Stroke::new(1.0, BORDER_SUBTLE);
    painter.vline(plot.left(), plot.y_range(), axis);
    for km in [0.0, 5.0, 10.0, 15.0, 20.0] {
        if km > ceiling {
            break;
        }
        let y = y_at(km);
        painter.hline(
            plot.x_range(),
            y,
            Stroke::new(1.0, TEXT_MUTED.gamma_multiply(0.25)),
        );
        painter.hline(plot.left() - 5.0..=plot.left(), y, axis);
        painter.text(
            pos2(plot.left() - 9.0, y),
            Align2::RIGHT_CENTER,
            format!("{km:.0} km  {:>4.1} kft", km * FEET_PER_KM / 1000.0),
            FontId::monospace(10.0),
            TEXT_MUTED,
        );
    }

    // These are approximate levels, not temperatures sampled from a sounding.
    for (km, label, color) in [
        (3.5, "0°C Freezing  ~3.5 km", ACCENT_CYAN),
        (6.5, "-20°C Hail Growth Zone  ~6.5 km", ACCENT_WARN_SVR),
    ] {
        if km > ceiling {
            continue;
        }
        let y = y_at(km);
        painter.extend(egui::Shape::dashed_line(
            &[pos2(plot.left(), y), pos2(plot.right(), y)],
            Stroke::new(1.0, color.gamma_multiply(0.55)),
            6.0,
            5.0,
        ));
        let text = painter.layout_no_wrap(label.into(), FontId::proportional(10.5), color);
        // Separate the labels on short docks while keeping the lines at their true heights.
        let gap = (16.0 - 3.0 * plot.height() / ceiling).max(0.0) * 0.5;
        let center_y = if km < 5.0 { y + gap } else { y - gap };
        let rect =
            Align2::RIGHT_CENTER.anchor_size(pos2(plot.right() - 5.0, center_y), text.size());
        painter.rect_filled(rect.expand2(vec2(4.0, 1.0)), 3.0, BG_PANEL);
        painter.galley(rect.min, text, color);
    }
}

fn draw_distances(painter: &Painter, plot: Rect, km: f64) {
    let tick = |x, align, label: String| {
        painter.vline(
            x,
            plot.bottom()..=plot.bottom() + 4.0,
            Stroke::new(1.0, TEXT_MUTED),
        );
        painter.text(
            pos2(x, plot.bottom() + 6.0),
            align,
            label,
            FontId::monospace(10.5),
            TEXT_MUTED,
        );
    };
    tick(plot.left(), Align2::LEFT_TOP, "A (0 km)".into());
    tick(plot.right(), Align2::RIGHT_TOP, format!("B ({km:.1} km)"));
    if km <= 0.0 {
        return;
    }
    // Choose a 1, 2 or 5 × 10^n step and leave room for the endpoint labels.
    let target = km * 80.0 / f64::from(plot.width());
    let scale = 10_f64.powf(target.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|s| s * scale)
        .find(|&s| s >= target)
        .unwrap_or(target);
    let decimals = (-step.log10().floor()).max(0.0) as usize;
    for i in 1..=(km / step) as usize {
        let at = i as f64 * step;
        let x = plot.left() + plot.width() * (at / km) as f32;
        if x > plot.left() + 76.0 && x < plot.right() - 105.0 {
            tick(x, Align2::CENTER_TOP, format!("{at:.decimals$} km"));
        }
    }
}

fn draw_probe(painter: &Painter, plot: Rect, pos: Pos2, km: f64, ceiling: f32) {
    let distance = km * f64::from((pos.x - plot.left()) / plot.width());
    let altitude = ceiling * ((plot.bottom() - pos.y) / plot.height());
    let stroke = Stroke::new(1.0, TEXT_PRIMARY);
    painter.vline(pos.x, plot.y_range(), stroke);
    painter.hline(plot.x_range(), pos.y, stroke);
    let text = painter.layout_no_wrap(
        format!(
            "Distance  {distance:.2} km\nAltitude  {altitude:.2} km / {:.0} ft AGL",
            altitude * FEET_PER_KM
        ),
        FontId::monospace(11.0),
        TEXT_PRIMARY,
    );
    let x = if pos.x < plot.center().x {
        plot.right() - text.size().x - 10.0
    } else {
        plot.left() + 10.0
    };
    let rect = Rect::from_min_size(pos2(x, plot.top() + 8.0), text.size());
    painter.rect_filled(rect.expand2(vec2(6.0, 4.0)), 4.0, BG_ACTIVE);
    painter.galley(rect.min, text, TEXT_PRIMARY);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, RawInput, Shape, TextureId};

    fn has_text(output: &FullOutput, needle: &str) -> bool {
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text().contains(needle)))
    }

    #[test]
    fn empty_dock_prompts_for_a_line_and_accepts_x() {
        let ctx = egui::Context::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
            events: vec![Event::Key {
                key: egui::Key::X,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            let mut params = CrossSectionParams::default();
            let action = draw_rhi_dock(ui, None, &mut params, None, 0.0, false);
            assert!(action.redraw_line_requested);
            assert!(!action.close_requested && !action.params_changed);
            assert!(action.desired_size.0 > 0 && action.desired_size.1 > 0);
        });
        assert!(has_text(&out, PROMPT));
    }

    #[test]
    fn probe_uses_the_texture_bounds_and_selected_ceiling() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let line = CrossSectionLine {
            start_lat: 0.0,
            start_lon: 0.0,
            end_lat: 0.0,
            end_lon: 1.0,
        };
        let mut params = CrossSectionParams {
            max_height_km: 15.0,
            ..Default::default()
        };
        let texture = TextureId::User(42);
        let mut action = RhiPanelAction::default();
        let mut draw = |ui: &mut egui::Ui| {
            action = draw_rhi_dock(ui, Some(line), &mut params, Some(texture), 210.0, true);
        };
        let mut input = RawInput {
            // Force the toolbar to wrap without pushing the texture beyond the dock.
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 720.0))),
            ..Default::default()
        };
        let out = ctx.run_ui(input.clone(), &mut draw);
        let plot = out
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Mesh(mesh) if mesh.texture_id == texture => Some(mesh.calc_bounds()),
                _ => None,
            })
            .expect("slice texture");
        assert!(input.screen_rect.unwrap().contains_rect(plot));
        input.events.push(Event::PointerMoved(plot.center()));
        let hovered = ctx.run_ui(input, draw);
        assert_eq!(
            action.desired_size,
            (plot.width().round() as u32, plot.height().round() as u32)
        );
        assert!(has_text(&hovered, "0.21 ms CUDA PTX"));
        assert!(has_text(&hovered, "Distance  55.60 km"));
        assert!(has_text(&hovered, "Altitude  7.50 km / 24606 ft AGL"));
    }
}
