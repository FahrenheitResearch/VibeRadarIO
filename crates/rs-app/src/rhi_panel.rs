//! Docked range-height indicator for a geographic A→B slice.

use std::sync::Arc;

use egui::{
    Align, Align2, Color32, FontId, Layout, Painter, Pos2, Rect, Sense, Stroke, Ui, pos2, vec2,
};
use rs_core::{
    CrossSectionLine, CrossSectionParams, Product, haversine_bearing_km, sample_stops_with_palette,
};

use crate::theme::{
    ACCENT_CUDA, ACCENT_CYAN, ACCENT_WARN_SVR, BG_CANVAS, GLASS_PILL, GLASS_RIM, GLASS_SPECULAR,
    RADIUS_CARD, RADIUS_CHIP, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, mono_readout,
};
use crate::ui_kit::{badge_pill, glass_frame, paint_glass_panel, pill_button, segmented_control};

const FEET_PER_KM: f32 = 1000.0 / 0.3048;
const PROMPT: &str = "Press X or select Redraw line, then drag across the storm on the map.";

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
    // The engine uploads the slice after layout, including on the first frame.
    if ui.ctx().plugin_opt::<SliceTexture>().is_none() {
        ui.ctx().add_plugin(SliceTexture {
            manager: ui.ctx().tex_manager(),
            image: None,
        });
    }
    let baseline =
        line.map(|l| haversine_bearing_km(l.start_lat, l.start_lon, l.end_lat, l.end_lon));
    let mut action = RhiPanelAction::default();
    egui::Panel::bottom("viberadar_rhi_dock")
        .frame(glass_frame(RADIUS_CARD, true).inner_margin(egui::Margin::symmetric(9, 6)))
        .show_separator_line(false)
        .resizable(true)
        .default_size(250.0)
        .min_size(160.0)
        .max_size(460.0)
        .show_inside(ui, |ui| {
            let before = *params;

            ui.spacing_mut().item_spacing = vec2(7.0, 4.0);
            let wide = ui.available_width() >= 1200.0;
            ui.horizontal(|ui| {
                let (title, _) = ui.allocate_exact_size(vec2(42.0, 24.0), Sense::hover());
                badge_pill(ui.painter(), title.left_center(), "RHI", ACCENT_CYAN);
                if ui.available_width() >= 615.0 {
                    ui.label(
                        egui::RichText::new("Vertical cross-section")
                            .strong()
                            .size(14.0)
                            .color(TEXT_PRIMARY),
                    );
                }
                if let Some((km, bearing)) = baseline
                    && ui.available_width() >= 500.0
                {
                    ui.label(mono_readout(
                        format!("A–B  {km:.1} km  ·  {bearing:.1}°"),
                        TEXT_SECONDARY,
                    ))
                    .on_hover_text(format!("{:.1} mi", km / 1.609_344));
                }
                if wide {
                    slice_controls(ui, params);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    action.close_requested = pill_button(ui, "Close", false, ACCENT_CYAN).clicked();
                    action.redraw_line_requested =
                        pill_button(ui, "Redraw line", line.is_none(), ACCENT_CYAN)
                            .on_hover_text("Draw a new section (X)")
                            .clicked()
                            || (!ui.ctx().egui_wants_keyboard_input()
                                && ui.input_mut(|i| {
                                    i.consume_key(egui::Modifiers::NONE, egui::Key::X)
                                }));
                    if ui.available_width() >= 120.0 {
                        render_timing(ui, render_us, using_cuda);
                    }
                });
            });
            if !wide {
                egui::ScrollArea::horizontal()
                    .id_salt("rhi_controls")
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.set_width(525.0);
                            slice_controls(ui, params);
                        });
                    });
            }
            action.params_changed = *params != before;

            let (canvas, response) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
            let painter = ui.painter_at(canvas);
            painter.rect(
                canvas,
                RADIUS_CHIP,
                BG_CANVAS,
                Stroke::new(1.0, GLASS_RIM),
                egui::StrokeKind::Inside,
            );
            let plot = canvas
                - egui::Margin {
                    left: if canvas.width() >= 520.0 { 122 } else { 52 },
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
            let pixel = 1.0 / painter.pixels_per_point();
            painter.rect_stroke(
                plot,
                0,
                Stroke::new(pixel, GLASS_SPECULAR),
                egui::StrokeKind::Inside,
            );
            let ceiling = params.max_height_km.max(1.0);
            draw_altitudes(&painter, plot, ceiling);
            draw_distances(&painter, plot, km);
            if let Some(pos) = response.hover_pos().filter(|p| plot.contains(*p)) {
                response.on_hover_cursor(egui::CursorIcon::Crosshair);
                let sample = texture.filter(|_| !action.params_changed).and_then(|id| {
                    ui.ctx()
                        .plugin::<SliceTexture>()
                        .lock()
                        .pixel(id, plot, pos)
                });
                draw_probe(&painter, plot, pos, km, ceiling, params.product, sample);
            }
        });
    action
}

fn slice_controls(ui: &mut Ui, params: &mut CrossSectionParams) {
    let products = Product::QUAD_DEFAULTS.map(|p| (p, p.short_code()));
    segmented_control(
        ui,
        "rhi_product",
        &products,
        &mut params.product,
        ACCENT_CYAN,
    );
    ui.label(mono_readout("Top", TEXT_MUTED).size(11.0));
    segmented_control(
        ui,
        "rhi_ceiling",
        &[(15.0, "15 km"), (20.0, "20 km")],
        &mut params.max_height_km,
        ACCENT_CYAN,
    );
    for (name, flag, hint) in [
        (
            "Smooth",
            &mut params.smooth_bilinear,
            "Bilinear interpolation",
        ),
        ("Dealias", &mut params.dealias, "Unfold radial velocity"),
    ] {
        if pill_button(ui, name, *flag, ACCENT_CYAN)
            .on_hover_text(hint)
            .clicked()
        {
            *flag = !*flag;
        }
    }
}

/// Keep the width stable as timings change so the other controls stay still.
pub(crate) fn render_timing(ui: &mut Ui, render_us: f64, using_cuda: bool) {
    let backend = if using_cuda { "CUDA" } else { "CPU" };
    let timing = if render_us >= 1_000_000.0 {
        format!("{backend} · {:.2} s", render_us / 1_000_000.0)
    } else {
        format!("{backend} · {:.2} ms", render_us / 1000.0)
    };
    let (slot, response) = ui.allocate_exact_size(vec2(120.0, 22.0), Sense::hover());
    let blend = ui
        .ctx()
        .animate_bool_with_time(response.id.with("cuda"), using_cuda, 0.14);
    let color = ACCENT_CYAN.lerp_to_gamma(ACCENT_CUDA, blend);
    badge_pill(ui.painter(), slot.left_center(), &timing, color);
}

fn draw_altitudes(painter: &Painter, plot: Rect, ceiling: f32) {
    let y_at = |km: f32| plot.bottom() - plot.height() * (km / ceiling);
    let pixel = 1.0 / painter.pixels_per_point();
    let axis = Stroke::new(pixel, GLASS_SPECULAR);
    let compact = plot.left() - painter.clip_rect().left() < 110.0;
    let tight = plot.height() * 5.0 / ceiling < 15.0;
    for km in [0.0, 5.0, 10.0, 15.0, 20.0] {
        if km > ceiling {
            break;
        }
        let y = y_at(km);
        painter.hline(
            plot.x_range(),
            y,
            Stroke::new(pixel, TEXT_MUTED.gamma_multiply(0.25)),
        );
        if tight && km != 0.0 && km != ceiling {
            continue;
        }
        painter.hline(plot.left() - 5.0..=plot.left(), y, axis);
        painter.text(
            pos2(plot.left() - 9.0, y),
            Align2::RIGHT_CENTER,
            if compact {
                format!("{km:.0} km")
            } else {
                format!("{km:.0} km  {:>4.1} kft", km * FEET_PER_KM / 1000.0)
            },
            FontId::monospace(11.5),
            TEXT_SECONDARY,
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
            Stroke::new(pixel, color.gamma_multiply(0.55)),
            6.0,
            5.0,
        ));
        let text = painter.layout_no_wrap(label.into(), FontId::monospace(10.5), color);
        if plot.width() < text.size().x + 14.0 || plot.height() < 52.0 {
            continue;
        }
        // Separate the labels on short docks while keeping the lines at their true heights.
        let gap = (16.0 - 3.0 * plot.height() / ceiling).max(0.0) * 0.5;
        let center_y = (if km < 5.0 { y + gap } else { y - gap }).min(plot.bottom() - 8.0);
        let rect =
            Align2::RIGHT_CENTER.anchor_size(pos2(plot.right() - 5.0, center_y), text.size());
        painter.rect(
            rect.expand2(vec2(4.0, 1.0)),
            RADIUS_CHIP,
            GLASS_PILL,
            Stroke::new(pixel, color.gamma_multiply(0.4)),
            egui::StrokeKind::Inside,
        );
        painter.galley(rect.min, text, color);
    }
}

fn draw_distances(painter: &Painter, plot: Rect, km: f64) {
    let tick = |x, align, label: String| {
        painter.vline(
            x,
            plot.bottom()..=plot.bottom() + 4.0,
            Stroke::new(1.0 / painter.pixels_per_point(), TEXT_MUTED),
        );
        painter.text(
            pos2(x, plot.bottom() + 6.0),
            align,
            label,
            FontId::monospace(11.0),
            TEXT_PRIMARY,
        );
    };
    if plot.width() < 140.0 {
        tick(
            plot.center().x,
            Align2::CENTER_TOP,
            format!("A–B  {km:.1} km"),
        );
        return;
    }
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
            painter.vline(
                x,
                plot.y_range(),
                Stroke::new(
                    1.0 / painter.pixels_per_point(),
                    TEXT_MUTED.gamma_multiply(0.18),
                ),
            );
            tick(x, Align2::CENTER_TOP, format!("{at:.decimals$} km"));
        }
    }
}

// Keep a shared reference to the last full slice upload without copying pixels
// or reading back from the GPU. A texture ID alone contains no radar values.
struct SliceTexture {
    manager: Arc<egui::epaint::mutex::RwLock<egui::epaint::TextureManager>>,
    image: Option<(egui::TextureId, Arc<egui::ColorImage>)>,
}

impl egui::Plugin for SliceTexture {
    fn debug_name(&self) -> &'static str {
        "RHI probe"
    }

    fn output_hook(&mut self, output: &mut egui::FullOutput) {
        let delta = &output.textures_delta;
        let manager = self.manager.read();
        for (id, update) in &delta.set {
            if manager
                .meta(*id)
                .is_some_and(|m| m.name == "vertical_slice")
            {
                let egui::ImageData::Color(image) = &update.image;
                self.image = update.pos.is_none().then(|| (*id, Arc::clone(image)));
            }
        }
        if self
            .image
            .as_ref()
            .is_some_and(|(id, _)| delta.free.contains(id))
        {
            self.image = None;
        }
    }
}

impl SliceTexture {
    fn pixel(&self, id: egui::TextureId, plot: Rect, pos: Pos2) -> Option<Color32> {
        let (stored, image) = self.image.as_ref()?;
        let [w, h] = image.size;
        if id != *stored || w == 0 || h == 0 {
            return None;
        }
        let uv = (pos - plot.min) / plot.size();
        let x = ((uv.x * w as f32) as usize).min(w - 1);
        let y = ((uv.y * h as f32) as usize).min(h - 1);
        Some(image[(x, y)])
    }
}

// The displayed palette is quantized. Mark estimates explicitly and reject
// transparent or unmatched pixels instead of interpreting them as weak echoes.
fn palette_estimate(product: Product, pixel: Color32) -> Option<f32> {
    if pixel.a() == 0 {
        return None;
    }
    let color_at = |value, model| {
        let [r, g, b, a] = sample_stops_with_palette(product, value, model);
        Color32::from_rgba_unmultiplied(r, g, b, a)
    };
    if product == Product::Reflectivity {
        // Model reflectivity uses discrete 2.5 dBZ bins.
        for bin in 0..=26 {
            let value = 5.0 + bin as f32 * 2.5;
            if color_at(value, true) == pixel {
                return Some(value);
            }
        }
    }
    let (lo, hi) = product.value_range();
    let (error, value) = (0..=1024)
        .map(|i| {
            let value = lo + (hi - lo) * i as f32 / 1024.0;
            let color = color_at(value, false);
            let error = color
                .to_array()
                .into_iter()
                .zip(pixel.to_array())
                .map(|(a, b)| a.abs_diff(b))
                .max()
                .unwrap_or_default();
            (error, value)
        })
        .min_by_key(|&(error, _)| error)?;
    (error <= 3).then_some(value)
}

fn draw_probe(
    painter: &Painter,
    plot: Rect,
    pos: Pos2,
    km: f64,
    ceiling: f32,
    product: Product,
    sample: Option<Color32>,
) {
    let distance = km * f64::from((pos.x - plot.left()) / plot.width());
    let altitude = ceiling * ((plot.bottom() - pos.y) / plot.height());
    let stroke = Stroke::new(1.0 / painter.pixels_per_point(), TEXT_PRIMARY);
    painter.vline(pos.x, plot.y_range(), stroke);
    painter.hline(plot.x_range(), pos.y, stroke);
    let value = match sample.and_then(|color| palette_estimate(product, color)) {
        Some(v) if product == Product::CorrelationCoefficient => format!("~{v:.2}"),
        Some(v) => format!("~{v:.1}"),
        None => "--".to_owned(),
    };
    let reading = format!("{:<10}{value} {}", product.short_code(), product.unit());
    let readout = painter.layout_no_wrap(reading, FontId::monospace(12.0), ACCENT_CYAN);
    let text = painter.layout_no_wrap(
        format!(
            "Distance  {distance:.2} km\nAltitude  {altitude:.2} km / {:.0} ft AGL",
            altitude * FEET_PER_KM
        ),
        FontId::monospace(12.0),
        TEXT_PRIMARY,
    );
    let size = text.size() + vec2(0.0, readout.size().y);
    let x = if pos.x < plot.center().x {
        plot.right() - size.x - 10.0
    } else {
        plot.left() + 10.0
    };
    let clip = painter.clip_rect().shrink(6.0);
    let x = x.min(clip.right() - size.x).max(clip.left());
    let y = (plot.top() + 8.0)
        .min(clip.bottom() - size.y)
        .max(clip.top());
    let rect = Rect::from_min_size(pos2(x, y), size);
    let card = rect.expand2(vec2(6.0, 4.0));
    paint_glass_panel(painter, card, RADIUS_CHIP, true);
    painter.galley(rect.min + vec2(0.0, text.size().y), readout, ACCENT_CYAN);
    painter.galley(rect.min, text, TEXT_PRIMARY);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, RawInput, Shape, TextureId};

    #[test]
    fn probe_tracks_slice_uploads_and_clamps_the_far_edge() {
        let ctx = egui::Context::default();
        let mut texture = None;
        let _ = ctx.run_ui(RawInput::default(), |ui| {
            draw_rhi_dock(
                ui,
                None,
                &mut CrossSectionParams::default(),
                None,
                0.0,
                false,
            );
            let mut image = egui::ColorImage::filled([2, 2], Color32::TRANSPARENT);
            image[(1, 1)] = Color32::from_rgb(235, 22, 12);
            texture = Some(ui.ctx().load_texture(
                "vertical_slice",
                image,
                egui::TextureOptions::LINEAR,
            ));
        });
        let texture = texture.unwrap();
        let probe = ctx.plugin::<SliceTexture>();
        let plot = Rect::from_min_size(pos2(25.0, 10.0), vec2(300.0, 80.0));
        let sample = |pos| {
            probe
                .lock()
                .pixel(texture.id(), plot, pos)
                .and_then(|pixel| palette_estimate(Product::Reflectivity, pixel))
        };
        assert_eq!(sample(plot.min), None);
        assert!((sample(plot.max).unwrap() - 50.0).abs() < 0.1);
        assert_eq!(probe.lock().pixel(TextureId::User(7), plot, plot.max), None);
        drop(texture);
        let _ = ctx.run_ui(RawInput::default(), |_| {});
        assert!(probe.lock().image.is_none());
    }

    #[test]
    fn probe_distinguishes_model_bins_and_radar_units() {
        for (product, value, model) in [
            (Product::Reflectivity, 52.5, true),
            (Product::Reflectivity, 10.0, false),
            (Product::Velocity, -18.0, false),
            (Product::CorrelationCoefficient, 0.95, false),
            (Product::DifferentialReflectivity, 2.5, false),
        ] {
            let [r, g, b, a] = sample_stops_with_palette(product, value, model);
            let pixel = Color32::from_rgba_unmultiplied(r, g, b, a);
            let estimate = palette_estimate(product, pixel).unwrap();
            assert!((estimate - value).abs() < 0.1, "{product:?} {estimate}");
        }
        assert_eq!(
            palette_estimate(Product::Reflectivity, Color32::BLACK),
            None
        );
    }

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
        assert!(has_text(&hovered, "CUDA · 0.21 ms"));
        assert!(has_text(&hovered, "Distance  55.60 km"));
        assert!(has_text(&hovered, "Altitude  7.50 km / 24606 ft AGL"));
    }
}
