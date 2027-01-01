//! Interactive storm volume and its in-viewport controls.

use egui::{
    Align, Button, Color32, CornerRadius, FontId, Layout, Margin, PointerButton, Rect, Sense,
    Slider, Stroke, Ui, UiBuilder, Vec2, vec2,
};
use rs_core::{Camera3D, Product, VOL3D_HEIGHT_KM, VOL3D_RANGE_KM, Volume3DParams};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CUDA, ACCENT_CYAN, BG_ACTIVE, BG_CANVAS, BG_PANEL, BG_SURFACE,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, card_frame, draw_bevel_rect, mono_readout, pill_badge,
};

pub struct View3dOutput {
    /// Requested texture dimensions, in the same units as the 2D panes.
    pub desired_size: (u32, u32),
    pub camera_changed: bool,
    pub params_changed: bool,
}

/// Paint the last completed render and report changes for the next render.
pub fn draw_volume_3d_panel(
    ui: &mut egui::Ui,
    camera: &mut Camera3D,
    params: &mut Volume3DParams,
    texture: Option<egui::TextureId>,
    render_us: f64,
    using_cuda: bool,
    frame_label: &str,
) -> View3dOutput {
    let (old_camera, old_params) = (*camera, *params);
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0, BG_CANVAS);
    if let Some(texture) = texture {
        let uv = Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
        painter.image(texture, rect, uv, Color32::WHITE);
    }

    navigate(&response, camera);
    let bounds = rect.shrink(10.0);
    if bounds.width() >= 280.0 && bounds.height() >= 140.0 {
        let mut panel = ui.new_child(UiBuilder::new().id_salt(response.id).max_rect(bounds));
        panel.shrink_clip_rect(rect);
        panel.spacing_mut().item_spacing = vec2(4.0, 4.0);
        panel.spacing_mut().button_padding = vec2(6.0, 3.0);
        panel.spacing_mut().interact_size = vec2(30.0, 22.0);

        let top = header(
            &mut panel,
            bounds,
            camera,
            params,
            render_us,
            using_cuda,
            frame_label,
        );
        let mut lower = Rect::from_min_max(egui::pos2(bounds.left(), top + 6.0), bounds.max);
        let card = controls(&mut panel, lower, params);
        if card.left() < lower.left() + 250.0 {
            lower.max.y = card.top() - 6.0;
        }
        let arwen_palette = frame_label.contains("ArWen")
            || frame_label.contains("wrfout_")
            || frame_label.contains("WOOF");
        legend(&mut panel, lower, camera, params.product, arwen_palette);
    }

    View3dOutput {
        desired_size: (
            rect.width().round().max(1.0) as u32,
            rect.height().round().max(1.0) as u32,
        ),
        camera_changed: *camera != old_camera,
        params_changed: *params != old_params,
    }
}

fn navigate(response: &egui::Response, camera: &mut Camera3D) {
    if response.double_clicked() {
        *camera = Camera3D::default();
        return;
    }
    let delta = response.drag_delta();
    let left = response.dragged_by(PointerButton::Primary);
    if response.dragged_by(PointerButton::Secondary)
        || (left && response.ctx.input(|i| i.modifiers.shift))
    {
        // Rotate the grab motion into east/north, scaling with the view distance.
        let (sin, cos) = camera.orbit_deg.to_radians().sin_cos();
        let scale = camera.distance_km / response.rect.height().max(1.0);
        camera.pan(
            (-delta.x * cos - delta.y * sin) * scale,
            (-delta.x * sin + delta.y * cos) * scale,
        );
    } else if left {
        camera.orbit(delta.x * 0.35, delta.y * 0.25);
    }

    if response.hovered() {
        // Apply each wheel step once. egui's smoothed delta trails a notch for many frames.
        response.ctx.input(|input| {
            for event in &input.events {
                if let egui::Event::MouseWheel { delta, .. } = event {
                    let scroll = delta.y;
                    if scroll != 0.0 {
                        camera.zoom(if scroll > 0.0 { 0.88 } else { 1.14 });
                    }
                }
            }
        });
    }
}

// Child UIs float over the already allocated canvas. Their backgrounds catch
// drags as well, so grabbing the space between sliders never rotates the storm.
fn overlay(ui: &mut Ui, id: &str, rect: Rect, layout: Layout) -> Ui {
    ui.new_child(
        UiBuilder::new()
            .id_salt(id)
            .max_rect(rect)
            .layout(layout)
            .sense(Sense::click_and_drag()),
    )
}

fn hud_card(ui: &mut Ui, contents: impl FnOnce(&mut Ui)) {
    let card = card_frame()
        .fill(BG_PANEL)
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::symmetric(6, 4))
        .show(ui, contents);
    draw_bevel_rect(
        ui.painter(),
        card.response.rect,
        Color32::TRANSPARENT,
        false,
    );
}

fn hud_button(ui: &mut Ui, label: &str, active: bool) -> egui::Response {
    let color = if active { ACCENT_CYAN } else { TEXT_PRIMARY };
    let mut button =
        Button::new(mono_readout(label, color).size(11.0)).corner_radius(CornerRadius::same(1));
    if active {
        button = button.fill(BG_ACTIVE).stroke(Stroke::new(1.0, ACCENT_CYAN));
    }
    ui.add(button)
}

fn product_buttons(ui: &mut Ui, params: &mut Volume3DParams) {
    for product in Product::QUAD_DEFAULTS {
        let selected = params.product == product;
        let button =
            hud_button(ui, product.short_code(), selected).on_hover_text(product.display_name());
        if button.clicked() && !selected {
            // A dBZ threshold would hide the entire CC or ZDR volume.
            let id = ui.id().with("threshold");
            let default = if product == Product::Reflectivity {
                Volume3DParams::default().min_threshold
            } else {
                0.0
            };
            params.min_threshold = ui.data_mut(|data| {
                data.insert_temp(id.with(params.product), params.min_threshold);
                data.get_temp(id.with(product)).unwrap_or(default)
            });
            params.product = product;
        }
    }
}

fn header(
    ui: &mut Ui,
    bounds: Rect,
    camera: &mut Camera3D,
    params: &mut Volume3DParams,
    render_us: f64,
    using_cuda: bool,
    frame_label: &str,
) -> f32 {
    let stacked = bounds.width() < 600.0;
    let mut left = bounds;
    if !stacked {
        left.max.x -= 320.0;
    }
    let mut info = overlay(ui, "info", left, Layout::top_down(Align::Min));
    let metadata = |ui: &mut Ui| {
        let width = (ui.available_width() - 130.0).max(0.0);
        ui.scope(|ui| {
            ui.set_max_width(width);
            ui.add(egui::Label::new(mono_readout(frame_label, TEXT_PRIMARY).size(11.0)).truncate());
        });
        let (backend, color) = if using_cuda {
            ("CUDA", ACCENT_CUDA)
        } else {
            ("CPU", TEXT_MUTED)
        };
        let timing = format!("{backend} · {:.2} ms", render_us / 1000.0);
        pill_badge(ui, &timing, BG_SURFACE, color);
    };
    hud_card(&mut info, |ui| {
        let inline = ui.available_width() >= 480.0;
        ui.horizontal(|ui| {
            pill_badge(ui, "3D VOLUME", BG_ACTIVE, ACCENT_CYAN);
            product_buttons(ui, params);
            if inline {
                metadata(ui);
            }
        });
        if !inline {
            ui.horizontal(metadata);
        }
    });

    let mut right = bounds;
    if stacked {
        right.min.y = info.min_rect().bottom() + 4.0;
    }
    let mut presets = overlay(ui, "presets", right, Layout::top_down(Align::Max));
    // Keep all five presets on one line in the narrowest supported pane.
    presets.spacing_mut().button_padding.x = if bounds.width() < 320.0 { 1.0 } else { 4.0 };
    hud_card(&mut presets, |ui| {
        // Right-to-left layout. Keep the horizontal target when changing angles.
        ui.horizontal(|ui| {
            if hud_button(ui, "Reset", false).clicked() {
                *camera = Camera3D::default();
            }
            for (name, orbit_deg, tilt_deg, distance_km, target_z_km) in [
                ("Anvil Side", 90.0, 8.0, 220.0, 12.0),
                ("Hook Low", 155.0, 6.0, 85.0, 2.0),
                ("Overhead", 0.0, 85.0, 300.0, 5.5),
                ("Chase", 215.0, 15.0, 135.0, 3.5),
            ] {
                let preset = Camera3D {
                    orbit_deg,
                    tilt_deg,
                    distance_km,
                    target_z_km,
                    ..*camera
                };
                if hud_button(ui, name, *camera == preset).clicked() {
                    *camera = preset;
                }
            }
        });
    });
    info.min_rect().bottom().max(presets.min_rect().bottom())
}

fn controls(ui: &mut Ui, bounds: Rect, params: &mut Volume3DParams) -> Rect {
    let id = ui.id().with("controls_open");
    let mut open = ui.data(|data| data.get_temp::<bool>(id).unwrap_or_default());
    let mut toggle = overlay(ui, "toggle", bounds, Layout::bottom_up(Align::Max));
    if hud_button(&mut toggle, "3D Controls", open).clicked() {
        open = !open;
        ui.data_mut(|data| data.insert_temp(id, open));
    }
    if !open {
        return toggle.min_rect();
    }

    let mut rect = bounds;
    rect.max.y = toggle.min_rect().top() - 6.0;
    rect.min.x = rect.right() - 278.0;
    rect.min.y = rect.top().max(rect.bottom() - 234.0);
    let mut card = overlay(ui, "controls", rect, Layout::top_down(Align::Min));
    hud_card(&mut card, |ui| {
        egui::ScrollArea::vertical()
            .min_scrolled_height(0.0)
            .auto_shrink([false, false])
            .show(ui, |ui| control_rows(ui, params));
    });
    card.min_rect().union(toggle.min_rect())
}

fn control_rows(ui: &mut Ui, params: &mut Volume3DParams) {
    ui.spacing_mut().slider_width = 100.0;
    let label = |ui: &mut Ui, name: &str| {
        ui.scope(|ui| {
            ui.set_min_width(92.0);
            ui.label(mono_readout(name, TEXT_MUTED).size(11.0));
        });
    };
    let row = |ui: &mut Ui, name: &str, slider: Slider<'_>| {
        ui.horizontal(|ui| {
            label(ui, name);
            ui.add(slider.clamping(egui::SliderClamping::Edits));
        });
    };
    let threshold = if params.product == Product::Reflectivity {
        "Min dBZ"
    } else {
        "Threshold"
    };
    let mut slider = Slider::new(&mut params.min_threshold, 0.0..=55.0);
    if params.product == Product::CorrelationCoefficient {
        slider = slider
            .logarithmic(true)
            .smallest_positive(0.1)
            .fixed_decimals(2);
    } else {
        slider = slider.max_decimals(1);
    }
    row(ui, threshold, slider);
    row(
        ui,
        "Vertical scale",
        Slider::new(&mut params.z_exaggeration, 1.5..=10.0)
            .fixed_decimals(1)
            .suffix("×"),
    );
    row(
        ui,
        "Density",
        Slider::new(&mut params.density, 0.3..=2.5).fixed_decimals(2),
    );
    ui.separator();
    // Display physical coordinates while keeping the renderer's normalized fractions.
    for (label, clip, min, max) in [
        (
            "Slice X",
            &mut params.clip_x,
            -VOL3D_RANGE_KM,
            VOL3D_RANGE_KM,
        ),
        (
            "Slice Y",
            &mut params.clip_y,
            -VOL3D_RANGE_KM,
            VOL3D_RANGE_KM,
        ),
        ("Ceiling Z", &mut params.clip_z, 0.0, VOL3D_HEIGHT_KM),
    ] {
        let km = min + *clip * (max - min);
        let mut value = km;
        row(
            ui,
            label,
            Slider::new(&mut value, min..=max)
                .max_decimals(1)
                .suffix(" km"),
        );
        if value != km {
            *clip = (value - min) / (max - min);
        }
    }
    ui.horizontal(|ui| {
        label(ui, "Smoothing");
        for passes in 0..=2 {
            if hud_button(ui, &passes.to_string(), params.smooth_passes == passes).clicked() {
                params.smooth_passes = passes;
            }
        }
    });
    ui.checkbox(&mut params.show_ground_grid, "Ground Range Grid");
}

fn legend(ui: &mut Ui, bounds: Rect, camera: &Camera3D, product: Product, arwen_palette: bool) {
    const WIDTH: f32 = 240.0;
    const STRIP_HEIGHT: f32 = 28.0;
    const MIN_DIAL: f32 = 24.0;
    if bounds.height() < MIN_DIAL {
        return;
    }
    let mut legend = overlay(ui, "legend", bounds, Layout::bottom_up(Align::Min));
    legend.spacing_mut().item_spacing.y = 2.0;
    if bounds.height() >= MIN_DIAL + STRIP_HEIGHT + legend.spacing().item_spacing.y {
        crate::colorbar::draw_colorbar_strip(
            &mut legend,
            product,
            arwen_palette,
            WIDTH,
            STRIP_HEIGHT,
        );
    }
    let dial_height = legend.available_height().min(32.0);
    let (rect, _) = legend.allocate_exact_size(vec2(WIDTH, dial_height), Sense::hover());
    let painter = legend.painter();
    painter.rect_filled(rect, CornerRadius::same(2), BG_PANEL);
    draw_bevel_rect(painter, rect, Color32::TRANSPARENT, false);

    let center = rect.left_center() + vec2(18.0, 0.0);
    let pixel = 1.0 / painter.pixels_per_point();
    let direction = |degrees: f32| Vec2::angled(degrees.to_radians() - std::f32::consts::FRAC_PI_2);
    painter.circle(center, 11.0, BG_CANVAS, Stroke::new(pixel, TEXT_MUTED));
    for tick in 0..12 {
        let dir = direction(tick as f32 * 30.0);
        let inner = if tick % 3 == 0 { 7.0 } else { 9.0 };
        let color = if tick == 0 {
            ACCENT_AMBER
        } else {
            TEXT_PRIMARY
        };
        painter.line_segment(
            [center + dir * inner, center + dir * 11.0],
            Stroke::new(pixel, color),
        );
    }
    let needle = direction(camera.orbit_deg);
    painter.line_segment(
        [center, center + needle * 9.0],
        Stroke::new(2.0, ACCENT_CYAN),
    );
    painter.circle_filled(center, 2.0, ACCENT_CYAN);

    let az = camera.orbit_deg.round().rem_euclid(360.0);
    for (x, label, value) in [
        (36.0, "AZ", format!("{az:03.0}°")),
        (99.0, "EL", format!("{:02.0}°", camera.tilt_deg)),
        (155.0, "RNG", format!("{:.0} km", camera.distance_km)),
    ] {
        let origin = rect.left_center() + vec2(x, 0.0);
        painter.vline(
            origin.x,
            rect.top() + 5.0..=rect.bottom() - 5.0,
            Stroke::new(pixel, BORDER_SUBTLE),
        );
        let key = painter.text(
            origin + vec2(6.0, 0.0),
            egui::Align2::LEFT_CENTER,
            label,
            FontId::monospace(11.0),
            ACCENT_CYAN,
        );
        painter.text(
            key.right_center() + vec2(5.0, 0.0),
            egui::Align2::LEFT_CENTER,
            value,
            FontId::monospace(12.0),
            TEXT_PRIMARY,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Pos2, RawInput, TextureId, pos2};

    #[test]
    fn compact_dial_fits_all_fields_and_wraps_north() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let camera = Camera3D {
            orbit_deg: 359.9,
            tilt_deg: 85.0,
            distance_km: 520.0,
            ..Default::default()
        };
        let bounds = Rect::from_min_size(pos2(10.0, 10.0), vec2(240.0, 24.0));
        let output = ctx.run_ui(RawInput::default(), |ui| {
            legend(ui, bounds, &camera, Product::Reflectivity, false);
        });
        let mut fields = Vec::new();
        let mut right = bounds.left();
        for shape in &output.shapes {
            if let egui::Shape::Text(text) = &shape.shape {
                let rect = Rect::from_min_size(text.pos, text.galley.size());
                assert!(bounds.contains_rect(rect) && rect.left() >= right, "{rect:?}");
                fields.push(text.galley.text());
                right = rect.right();
            }
        }
        assert_eq!(fields, ["AZ", "000°", "EL", "85°", "RNG", "520 km"]);
    }

    #[test]
    fn headless_volume_panel_paints_and_zooms_once_per_wheel_step() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut camera = Camera3D::default();
        let mut params = Volume3DParams::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 600.0));
        let texture = TextureId::User(7);

        for step in 0..3 {
            let mut input = RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            };
            input.events.push(Event::PointerMoved(pos2(480.0, 300.0)));
            if step == 1 {
                input.events.push(Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Line,
                    delta: vec2(0.0, 1.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let output = ctx.run_ui(input, |ui| {
                let result = draw_volume_3d_panel(
                    ui,
                    &mut camera,
                    &mut params,
                    (step > 0).then_some(texture),
                    800.0,
                    step > 0,
                    "KTLX · 20:14Z",
                );
                assert_eq!(result.desired_size, (960, 600));
                assert_eq!(result.camera_changed, step == 1);
                assert!(!result.params_changed);
            });
            assert!(!output.shapes.is_empty());
            let painted_texture = output.shapes.iter().any(|s| {
                matches!(&s.shape, egui::Shape::Mesh(mesh)
                    if mesh.texture_id == texture && mesh.calc_bounds() == screen)
            });
            assert_eq!(painted_texture, step > 0);
        }
        assert_eq!(camera.distance_km, Camera3D::default().distance_km * 0.88);
    }
}
