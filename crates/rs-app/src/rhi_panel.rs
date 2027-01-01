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
const VCP_LABEL: &str = "0.5°-19.5° VCP";

/// Sounding and rendered slice for this frame. RGBA is unmultiplied, packed
/// left to right from the ceiling down, with its actual texture dimensions.
#[derive(Clone, Copy, Debug, Default)]
pub struct RhiLiveContext<'a> {
    pub freezing_level_km: Option<f32>,
    pub rgba_pixels: Option<(&'a [u8], u32, u32)>,
}

#[derive(Debug, Default)]
pub struct RhiPanelAction {
    /// Requested texture dimensions, excluding the toolbar and axis labels.
    pub desired_size: (u32, u32),
    pub close_requested: bool,
    pub redraw_line_requested: bool,
    /// A rendering control changed. Resizing is reported separately in `desired_size`.
    pub params_changed: bool,
}

/// Physical samples of the displayed product, row-major from the ceiling down.
pub struct RhiGrid<'a> {
    pub size: [usize; 2],
    pub values: &'a [f32],
}

impl RhiGrid<'_> {
    fn sample(&self, plot: Rect, pos: Pos2) -> Option<f32> {
        let [x, y] = grid_cell(self.size, plot, pos)?;
        let [w, h] = self.size;
        if w.checked_mul(h)? != self.values.len() {
            return None;
        }
        self.values
            .get(y * w + x)
            .copied()
            .filter(|v| v.is_finite())
    }
}

/// The caller can pass the whole UI state for sounding data and attach the
/// renderer's scalar grid without copying it. Texture-only callers still work.
pub struct RhiInputs<'a> {
    pub params: &'a mut CrossSectionParams,
    pub freezing_km: Option<f32>,
    pub grid: Option<RhiGrid<'a>>,
}

impl<'a> From<&'a mut CrossSectionParams> for RhiInputs<'a> {
    fn from(params: &'a mut CrossSectionParams) -> Self {
        Self {
            params,
            freezing_km: None,
            grid: None,
        }
    }
}

impl<'a> From<&'a mut crate::state::UiState> for RhiInputs<'a> {
    fn from(state: &'a mut crate::state::UiState) -> Self {
        Self {
            freezing_km: state
                .active_sharp_analysis
                .as_ref()
                .map(|a| a.freezing_level_m / 1000.0),
            ..Self::from(&mut state.rhi_params)
        }
    }
}

/// Draw before the map's central panel. The caller owns line selection and texture rendering.
#[allow(
    dead_code,
    reason = "Compatibility entry point for callers without live data"
)]
pub fn draw_rhi_dock<'a>(
    ui: &mut egui::Ui,
    line: Option<CrossSectionLine>,
    inputs: impl Into<RhiInputs<'a>>,
    texture: Option<egui::TextureId>,
    render_us: f64,
    using_cuda: bool,
) -> RhiPanelAction {
    draw_rhi_dock_with_context(
        ui,
        line,
        inputs,
        texture,
        render_us,
        using_cuda,
        RhiLiveContext::default(),
    )
}

/// Draw the dock with optional live sounding and pixel data borrowed for this pass.
pub fn draw_rhi_dock_with_context<'a>(
    ui: &mut egui::Ui,
    line: Option<CrossSectionLine>,
    inputs: impl Into<RhiInputs<'a>>,
    texture: Option<egui::TextureId>,
    render_us: f64,
    using_cuda: bool,
    live: RhiLiveContext<'_>,
) -> RhiPanelAction {
    let RhiInputs {
        params,
        freezing_km,
        grid,
    } = inputs.into();
    // The engine uploads the slice after layout, including on the first frame.
    if live.rgba_pixels.is_none() && ui.ctx().plugin_opt::<SliceTexture>().is_none() {
        ui.ctx().add_plugin(SliceTexture {
            manager: ui.ctx().tex_manager(),
            image: None,
        });
    }
    let baseline = line
        .filter(|l| {
            (-90.0..=90.0).contains(&l.start_lat)
                && (-90.0..=90.0).contains(&l.end_lat)
                && (-180.0..=180.0).contains(&l.start_lon)
                && (-180.0..=180.0).contains(&l.end_lon)
        })
        .map(|l| haversine_bearing_km(l.start_lat, l.start_lon, l.end_lat, l.end_lon));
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
            if !(1.0..=rs_core::VOL3D_HEIGHT_KM).contains(&params.max_height_km) {
                params.max_height_km = CrossSectionParams::default().max_height_km;
            }

            ui.spacing_mut().item_spacing = vec2(7.0, 4.0);
            let wide = ui.available_width() >= 1320.0;
            ui.horizontal(|ui| {
                let (title, _) = ui.allocate_exact_size(vec2(42.0, 24.0), Sense::hover());
                badge_pill(ui.painter(), title.left_center(), "RHI", ACCENT_CYAN);
                if ui.available_width() >= 300.0 {
                    let (slot, response) =
                        ui.allocate_exact_size(vec2(116.0, 22.0), Sense::hover());
                    badge_pill(ui.painter(), slot.left_center(), VCP_LABEL, TEXT_SECONDARY);
                    response.on_hover_text("Nominal elevation sweep range");
                }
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
                    .on_hover_ui(|ui| {
                        ui.label(format!("{:.1} mi", km / 1.609_344));
                    });
                }
                if wide {
                    slice_controls(ui, params);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    action.close_requested = pill_button(ui, "Close", false, ACCENT_CYAN).clicked();
                    action.redraw_line_requested =
                        pill_button(ui, "Redraw line", baseline.is_none(), ACCENT_CYAN)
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
            let ceiling = params.max_height_km;
            draw_altitudes(&painter, plot, ceiling);
            draw_distances(&painter, plot, km);
            let painter = painter.with_clip_rect(plot);
            draw_levels(
                &painter,
                plot,
                ceiling,
                live.freezing_level_km.or(freezing_km),
            );
            if let Some(pos) = response.hover_pos().filter(|p| plot.contains(*p)) {
                response.on_hover_cursor(egui::CursorIcon::Crosshair);
                let sample = if action.params_changed {
                    None
                } else if let Some((pixels, w, h)) = live.rgba_pixels {
                    rgba_at(pixels, w, h, plot, pos)
                        .and_then(|rgba| pixel_reading(params.product, rgba))
                } else if let Some(grid) = &grid {
                    grid.sample(plot, pos).map(Reading::Measured)
                } else {
                    texture
                        .and_then(|id| {
                            ui.ctx()
                                .plugin::<SliceTexture>()
                                .lock()
                                .pixel(id, plot, pos)
                        })
                        .and_then(|color| {
                            pixel_reading(params.product, color.to_srgba_unmultiplied())
                        })
                };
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
    let timing = if !render_us.is_finite() || render_us < 0.0 {
        format!("{backend} · --")
    } else if render_us >= 1e9 {
        format!("{backend} · {:.1e} s", render_us / 1_000_000.0)
    } else if render_us >= 1_000_000.0 {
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
    let grid = Stroke::new(pixel, TEXT_MUTED.gamma_multiply(0.22));
    let levels = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]
        .into_iter()
        .take_while(|&km| km < ceiling)
        .chain([ceiling]);
    let mut last_label = f32::INFINITY;
    for km in levels {
        let y = painter.round_to_pixel_center(y_at(km));
        painter.hline(plot.x_range(), y, grid);
        // Preserve every reference line even when a short dock needs fewer labels.
        if km != 0.0 && km != ceiling && (last_label - y < 14.0 || y - plot.top() < 14.0) {
            continue;
        }
        last_label = y;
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
}

fn freezing_level(km: Option<f32>, ceiling: f32) -> (f32, &'static str) {
    match km {
        Some(km) if km.is_finite() && (0.2..=ceiling).contains(&km) => (km, "RAOB"),
        _ => (3.8, "STD"),
    }
}

fn draw_levels(painter: &Painter, plot: Rect, ceiling: f32, freezing_km: Option<f32>) {
    let (frz, source) = freezing_level(freezing_km, ceiling);
    let pixel = painter.pixels_per_point().recip();
    let mut freezing_tag = Rect::NOTHING;
    for (km, label, color) in [
        (frz, format!("0 C FRZ {frz:.1} km ({source})"), ACCENT_CYAN),
        (
            6.5,
            "-20°C Hail Growth Zone  ~6.5 km".into(),
            ACCENT_WARN_SVR,
        ),
    ] {
        if km > ceiling {
            continue;
        }
        let y = plot.bottom() - plot.height() * (km / ceiling);
        // Keep the sounding reference legible if the nominal hail level coincides.
        if color == ACCENT_WARN_SVR && (km - frz).abs() * plot.height() / ceiling < 2.0 * pixel {
            continue;
        }
        painter.extend(egui::Shape::dashed_line(
            &[pos2(plot.left(), y), pos2(plot.right(), y)],
            Stroke::new(pixel, color.gamma_multiply(0.82)),
            6.0,
            4.0,
        ));
        let text = painter.layout_no_wrap(label, FontId::monospace(10.5), color);
        let size = text.size() + vec2(10.0, 4.0);
        if plot.width() < size.x + 8.0 || plot.height() < size.y {
            continue;
        }
        let top = (y - size.y * 0.5).clamp(plot.top(), plot.bottom() - size.y);
        let mut tag = Rect::from_min_size(pos2(plot.right() - size.x - 4.0, top), size);
        if color == ACCENT_CYAN {
            freezing_tag = tag.expand(2.0);
        } else if tag.intersects(freezing_tag) {
            tag = tag.translate(vec2(freezing_tag.left() - tag.right(), 0.0));
            if tag.left() < plot.left() {
                continue;
            }
        }
        painter.rect(
            tag,
            RADIUS_CHIP,
            GLASS_PILL,
            Stroke::new(pixel, color.gamma_multiply(0.45)),
            egui::StrokeKind::Inside,
        );
        painter.galley(tag.min + vec2(5.0, 2.0), text, color);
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
    if km < 0.001 {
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
        if id != *stored {
            return None;
        }
        let [x, y] = grid_cell(image.size, plot, pos)?;
        image
            .pixels
            .get(y.checked_mul(image.width())?.checked_add(x)?)
            .copied()
    }
}

fn grid_cell([w, h]: [usize; 2], plot: Rect, pos: Pos2) -> Option<[usize; 2]> {
    if w == 0 || h == 0 || !plot.is_positive() || !plot.size().is_finite() || !plot.contains(pos) {
        return None;
    }
    let uv = (pos - plot.min) / plot.size();
    Some([
        ((uv.x * w as f32) as usize).min(w - 1),
        ((uv.y * h as f32) as usize).min(h - 1),
    ])
}

fn rgba_at(pixels: &[u8], w: u32, h: u32, plot: Rect, pos: Pos2) -> Option<[u8; 4]> {
    let (w, h) = (w as usize, h as usize);
    let (pixels, remainder) = pixels.as_chunks::<4>();
    if !remainder.is_empty() || w.checked_mul(h)? != pixels.len() {
        return None;
    }
    let [x, y] = grid_cell([w, h], plot, pos)?;
    pixels.get(y * w + x).copied()
}

fn pixel_reading(product: Product, rgba: [u8; 4]) -> Option<Reading> {
    if rgba[3] < 16 {
        return Some(Reading::NoEcho);
    }
    palette_estimate(product, rgba).map(Reading::Estimated)
}

// The displayed palette is quantized. Reject unmatched pixels rather than
// assigning an arbitrary value to a color outside the active product ramp.
fn palette_estimate(product: Product, pixel: [u8; 4]) -> Option<f32> {
    if product == Product::Reflectivity {
        // Model reflectivity uses discrete 2.5 dBZ bins.
        for bin in 0..=26 {
            let value = 5.0 + bin as f32 * 2.5;
            if sample_stops_with_palette(product, value, true) == pixel {
                return Some(value);
            }
        }
    }
    let (lo, hi) = product.value_range();
    let steps = match product {
        Product::Reflectivity => 1000,             // 0.1 dBZ
        Product::Velocity => 1280,                 // 0.1 m/s
        Product::CorrelationCoefficient => 1700,   // 0.0005 through the steep ramp near 0.99
        Product::DifferentialReflectivity => 1200, // 0.01 dB
        _ => 1024,
    };
    let mut best = None;
    let mut best_error = 4;
    for i in 0..=steps {
        let value = lo + (hi - lo) * i as f32 / steps as f32;
        let rgba = sample_stops_with_palette(product, value, false);
        if rgba == pixel {
            return Some(value);
        }
        let error = rgba
            .into_iter()
            .zip(pixel)
            .map(|(a, b)| a.abs_diff(b))
            .max()?;
        if error < best_error {
            best = Some(value);
            best_error = error;
        }
    }
    best
}

enum Reading {
    NoEcho,
    Measured(f32),
    Estimated(f32),
}

fn product_readout(product: Product, sample: Option<Reading>) -> String {
    let code = product.short_code();
    let value = match sample {
        Some(Reading::NoEcho) => return format!("{code} NO ECHO"),
        Some(Reading::Measured(v)) => format!("{v:.2}"),
        Some(Reading::Estimated(v)) => match product {
            Product::CorrelationCoefficient => format!("~{v:.3}"),
            Product::DifferentialReflectivity => format!("~{v:.2}"),
            _ => format!("~{v:.1}"),
        },
        None => return format!("{code} --"),
    };
    match product.unit() {
        "" => format!("{code} {value}"),
        unit => format!("{code} {value} {unit}"),
    }
}

fn probe_card(plot: Rect, pos: Pos2, size: egui::Vec2) -> Rect {
    let size = size.min(plot.size());
    let place = |at: f32, lo: f32, hi: f32, length: f32| {
        let offset = if at + length + 12.0 <= hi {
            12.0
        } else {
            -length - 12.0
        };
        (at + offset).max(lo).min((hi - length).max(lo))
    };
    Rect::from_min_size(
        pos2(
            place(pos.x, plot.left(), plot.right(), size.x),
            place(pos.y, plot.top(), plot.bottom(), size.y),
        ),
        size,
    )
}

fn draw_probe(
    painter: &Painter,
    plot: Rect,
    pos: Pos2,
    km: f64,
    ceiling: f32,
    product: Product,
    sample: Option<Reading>,
) {
    let distance = km * f64::from((pos.x - plot.left()) / plot.width());
    let altitude = ceiling * ((plot.bottom() - pos.y) / plot.height());
    let pixel = painter.pixels_per_point().recip();
    let stroke = Stroke::new(pixel, ACCENT_CYAN);
    painter.vline(pos.x, plot.y_range(), stroke);
    painter.hline(plot.x_range(), pos.y, stroke);
    painter.circle(pos, 3.0, BG_CANVAS, stroke);

    let kft = altitude * FEET_PER_KM / 1000.0;
    let fields = [
        format!("Height {altitude:.2} km AGL ({kft:.2} kft)"),
        format!("Range {distance:.2} km"),
        product_readout(product, sample),
    ];
    let font = FontId::monospace(11.5);
    let pad = vec2(8.0, 5.0);
    let mut job = egui::text::LayoutJob::default();
    let width = plot.width() - 2.0 * pad.x;
    let sep = " · ";
    let sep_width = painter
        .layout_no_wrap(sep.into(), font.clone(), TEXT_MUTED)
        .size()
        .x;
    let mut row_width = 0.0;
    for (i, field) in fields.iter().enumerate() {
        let color = if i == 2 { ACCENT_CYAN } else { TEXT_PRIMARY };
        let format = egui::TextFormat::simple(font.clone(), color);
        let field_width = painter
            .layout_no_wrap(field.clone(), font.clone(), color)
            .size()
            .x;
        if i != 0 {
            if row_width + sep_width + field_width > width {
                job.append("\n", 0.0, format.clone());
                row_width = 0.0;
            } else {
                job.append(sep, 0.0, egui::TextFormat::simple(font.clone(), TEXT_MUTED));
                row_width += sep_width;
            }
        }
        job.append(field, 0.0, format);
        row_width += field_width;
    }
    let text = painter.layout_job(job);
    let card = probe_card(plot, pos, text.size() + 2.0 * pad);
    paint_glass_panel(painter, card, RADIUS_CHIP, true);
    painter
        .with_clip_rect(card)
        .galley(card.min + pad, text, TEXT_PRIMARY);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, RawInput, Shape, TextureId};

    #[test]
    fn scalar_probe_samples_top_down_and_keeps_card_inside_plot() {
        let plot = Rect::from_min_size(pos2(30.0, 15.0), vec2(460.0, 120.0));
        let grid = RhiGrid {
            size: [3, 2],
            values: &[1.25, 2.0, 3.5, f32::NAN, -4.75, 6.0],
        };
        assert_eq!(grid.sample(plot, plot.min), Some(1.25));
        assert_eq!(grid.sample(plot, plot.right_top()), Some(3.5));
        assert_eq!(grid.sample(plot, plot.left_bottom()), None);
        assert_eq!(grid.sample(plot, plot.center()), Some(-4.75));
        assert_eq!(grid.sample(plot, plot.max), Some(6.0));
        assert_eq!(grid.sample(plot, Pos2::ZERO), None);
        for pos in [
            plot.min,
            plot.max,
            plot.right_top(),
            plot.left_bottom(),
            plot.center(),
        ] {
            for size in [vec2(310.0, 24.0), vec2(580.0, 160.0)] {
                assert!(plot.contains_rect(probe_card(plot, pos, size)));
            }
        }
    }

    #[test]
    fn invalid_section_uses_prompt_and_repairs_ceiling_once() {
        let ctx = egui::Context::default();
        let mut params = CrossSectionParams {
            max_height_km: f32::NAN,
            ..Default::default()
        };
        let line = CrossSectionLine {
            start_lat: f64::INFINITY,
            start_lon: 0.,
            end_lat: 35.,
            end_lon: f64::MAX,
        };
        for changed in [true, false] {
            let out = ctx.run_ui(RawInput::default(), |ui| {
                let action = draw_rhi_dock(ui, Some(line), &mut params, None, f64::NAN, false);
                assert_eq!(action.params_changed, changed);
                assert_eq!(
                    params.max_height_km,
                    CrossSectionParams::default().max_height_km
                );
            });
            assert!(has_text(&out, PROMPT));
            assert!(!has_text(&out, "NaN") && !has_text(&out, "inf"));
        }
    }

    #[test]
    fn probe_rejects_unbounded_geometry_and_overflowing_dimensions() {
        assert_eq!(grid_cell([1, 1], Rect::EVERYTHING, Pos2::ZERO), None);
        let plot = Rect::from_min_size(Pos2::ZERO, vec2(120., 60.));
        let grid = RhiGrid {
            size: [usize::MAX, 2],
            values: &[],
        };
        assert_eq!(grid.sample(plot, plot.max), None);
        assert_eq!(grid_cell([1, 1], plot, pos2(f32::NAN, 2.)), None);
    }

    #[test]
    fn freezing_reference_uses_sounding_and_rejects_invalid_heights() {
        let mut state = crate::state::UiState {
            active_sharp_analysis: Some(rs_core::SharpSoundingAnalysis {
                freezing_level_m: 4250.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        let km = RhiInputs::from(&mut state).freezing_km;
        assert_eq!(freezing_level(km, 15.0), (4.25, "RAOB"));
        for valid in [0.2, 15.0] {
            assert_eq!(freezing_level(Some(valid), 15.0), (valid, "RAOB"));
        }
        for bad in [
            None,
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(0.19),
            Some(-1.0),
            Some(15.1),
        ] {
            assert_eq!(freezing_level(bad, 15.0), (3.8, "STD"));
        }
        let ctx = egui::Context::default();
        let plot = Rect::from_min_size(pos2(12.0, 20.0), vec2(640.0, 150.0));
        let out = ctx.run_ui(RawInput::default(), |ui| {
            draw_levels(&ui.painter_at(plot), plot, 15.0, km);
        });
        assert!(has_text(&out, "0 C FRZ 4.2 km (RAOB)"));
        assert!(out.shapes.iter().any(|s| matches!(&s.shape,
            Shape::LineSegment { points, .. } if points[0] == pos2(plot.left(), 127.5)
                && points[1].y == 127.5 && points[1].x < plot.right()
        )));
    }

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
                .and_then(|pixel| {
                    pixel_reading(Product::Reflectivity, pixel.to_srgba_unmultiplied())
                })
        };
        assert!(matches!(sample(plot.min), Some(Reading::NoEcho)));
        assert!(matches!(sample(plot.max), Some(Reading::Estimated(v)) if (v - 50.0).abs() < 0.1));
        assert_eq!(probe.lock().pixel(TextureId::User(7), plot, plot.max), None);
        drop(texture);
        let _ = ctx.run_ui(RawInput::default(), |_| {});
        assert!(probe.lock().image.is_none());
    }

    #[test]
    fn probe_distinguishes_model_bins_and_radar_units() {
        for (product, value, model, expected) in [
            (Product::Reflectivity, 52.5, true, "REF ~52.5 dBZ"),
            (Product::Reflectivity, 10.0, false, "REF ~10.0 dBZ"),
            (Product::Velocity, -18.0, false, "VEL ~-18.0 m/s"),
            (Product::CorrelationCoefficient, 0.95, false, "CC ~0.950"),
            (
                Product::DifferentialReflectivity,
                2.5,
                false,
                "ZDR ~2.50 dB",
            ),
        ] {
            let pixel = sample_stops_with_palette(product, value, model);
            assert_eq!(
                product_readout(product, pixel_reading(product, pixel)),
                expected
            );
        }
        assert_eq!(
            palette_estimate(Product::Reflectivity, Color32::BLACK.to_array()),
            None
        );
    }

    fn has_text(output: &FullOutput, needle: &str) -> bool {
        output
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text().contains(needle)))
    }

    fn texture_plot(output: &FullOutput, texture: TextureId) -> Rect {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Mesh(mesh) if mesh.texture_id == texture => Some(mesh.calc_bounds()),
                _ => None,
            })
            .expect("slice texture")
    }

    #[test]
    fn live_context_draws_sounding_grid_and_hovered_rgba_cell() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let texture = TextureId::User(7);
        let line = CrossSectionLine {
            start_lat: 0.0,
            start_lon: 0.0,
            end_lat: 0.0,
            end_lon: 1.0,
        };
        let rgba = [
            [235, 22, 12, 15],
            sample_stops_with_palette(Product::Reflectivity, 10.0, false),
            [0; 4],
            sample_stops_with_palette(Product::Reflectivity, 50.0, false),
        ];
        let draw = |pointer: Option<Pos2>, freezing_level_km| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1440.0, 720.0))),
                events: pointer.into_iter().map(Event::PointerMoved).collect(),
                ..Default::default()
            };
            ctx.run_ui(input, |ui| {
                draw_rhi_dock_with_context(
                    ui,
                    Some(line),
                    &mut CrossSectionParams::default(),
                    Some(texture),
                    210.0,
                    true,
                    RhiLiveContext {
                        freezing_level_km,
                        rgba_pixels: Some((rgba.as_flattened(), 2, 2)),
                    },
                );
            })
        };
        let out = draw(None, Some(3.9));
        let plot = texture_plot(&out, texture);
        assert!(has_text(&out, "0.5°-19.5° VCP"));
        assert!(has_text(&out, "0 C FRZ 3.9 km (RAOB)"));
        for km in [3, 6, 9, 12, 15] {
            assert!(has_text(&out, &format!("{km} km")));
            let y = plot.bottom() - plot.height() * km as f32 / 20.0;
            assert!(out.shapes.iter().any(|s| matches!(&s.shape,
                Shape::LineSegment { points, stroke }
                    if points[0].x == plot.left() && points[1].x == plot.right()
                    && points[0].y == points[1].y && (points[0].y - y).abs() <= 0.5
                    && stroke.width * out.pixels_per_point == 1.0
            )));
        }
        let hover = |x, y| draw(Some(plot.lerp_inside(vec2(x, y))), Some(0.1));
        let clear = hover(0.25, 0.25);
        assert!(has_text(&clear, "0 C FRZ 3.8 km (STD)"));
        assert!(has_text(&clear, "REF NO ECHO"));
        assert!(has_text(&hover(0.75, 0.25), "REF ~10.0 dBZ"));
        assert!(has_text(&hover(0.25, 0.75), "REF NO ECHO"));
        assert!(has_text(&hover(0.75, 0.75), "REF ~50.0 dBZ"));
    }

    #[test]
    fn live_pixels_validate_dimensions_and_alpha_threshold() {
        let plot = Rect::from_min_size(Pos2::ZERO, vec2(120.0, 80.0));
        let pixel = sample_stops_with_palette(Product::Reflectivity, -4.1, false);
        assert_eq!(pixel[3], 16);
        assert!(matches!(
            pixel_reading(Product::Reflectivity, pixel),
            Some(Reading::Estimated(_))
        ));
        assert_eq!(rgba_at(&pixel, 1, 1, plot, plot.max), Some(pixel));
        assert_eq!(rgba_at(&pixel[..3], 1, 1, plot, plot.min), None);
        assert_eq!(rgba_at(&pixel, 2, 1, plot, plot.min), None);
        assert_eq!(rgba_at(&[], 0, 0, plot, plot.min), None);
        assert_eq!(rgba_at(&pixel, u32::MAX, u32::MAX, plot, plot.max), None);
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
            let inputs = RhiInputs {
                grid: Some(RhiGrid {
                    size: [1, 1],
                    values: &[47.37],
                }),
                ..RhiInputs::from(&mut params)
            };
            action = draw_rhi_dock(ui, Some(line), inputs, Some(texture), 210.0, true);
        };
        let mut input = RawInput {
            // Force the toolbar to wrap without pushing the texture beyond the dock.
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 720.0))),
            ..Default::default()
        };
        let out = ctx.run_ui(input.clone(), &mut draw);
        let plot = texture_plot(&out, texture);
        assert!(input.screen_rect.unwrap().contains_rect(plot));
        input.events.push(Event::PointerMoved(plot.center()));
        let hovered = ctx.run_ui(input, draw);
        assert_eq!(
            action.desired_size,
            (plot.width().round() as u32, plot.height().round() as u32)
        );
        assert!(has_text(&hovered, "CUDA · 0.21 ms"));
        assert!(has_text(&hovered, "0 C FRZ 3.8 km (STD)"));
        assert!(has_text(
            &hovered,
            "Height 7.50 km AGL (24.61 kft) · Range 55.60 km · REF 47.37 dBZ"
        ));
        for endpoints in [
            [plot.center_top(), plot.center_bottom()],
            [plot.left_center(), plot.right_center()],
        ] {
            assert!(hovered.shapes.iter().any(|s| s.clip_rect == plot
                && matches!(
                    &s.shape, Shape::LineSegment { points, stroke }
                        if *points == endpoints && stroke.color == ACCENT_CYAN
                )));
        }
    }
}
