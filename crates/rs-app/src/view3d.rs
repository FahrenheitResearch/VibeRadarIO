//! Interactive storm volume with a glass HUD around the rendered scene.

use egui::{
    Align, Color32, FontId, Layout, Margin, PointerButton, Rect, Sense, Slider, Stroke, Ui,
    UiBuilder, Vec2, vec2,
};
use rs_core::{Camera3D, Product, VOL3D_HEIGHT_KM, VOL3D_RANGE_KM, Volume3DParams};

use crate::rhi_panel::render_timing;
use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, BG_CANVAS, GLASS_RIM, RADIUS_CARD, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, glass_pill_frame, mono_readout,
};
use crate::ui_kit::{
    glass_frame, paint_glass_panel, pill_button, section_eyebrow, segmented_control,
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
    let (id, rect) = ui.allocate_space(ui.available_size());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0, BG_CANVAS);
    let bounds = rect.shrink(6.0);
    let hud = bounds.width() >= 280.0 && bounds.height() >= 148.0;
    let controls_id = id.with("controls_open");
    let open = hud && ui.data(|data| data.get_temp::<bool>(controls_id).unwrap_or_default());
    let (scene, drawer) = scene_layout(rect, hud, open);
    let response = ui.interact(scene, id, Sense::click_and_drag());
    navigate(&response, camera);

    if let Some(texture) = texture
        && scene.is_positive()
    {
        // The engine always renders the full pane. Map [0,1] onto the aspect-fitted
        // scene and scissor the unused margins, even when the controls are expanded.
        let uv = Rect::from_min_max(
            ((rect.min - scene.min) / scene.size()).to_pos2(),
            ((rect.max - scene.min) / scene.size()).to_pos2(),
        );
        painter
            .with_clip_rect(scene)
            .image(texture, rect, uv, Color32::WHITE);
    }

    if hud {
        let mut panel = ui.new_child(UiBuilder::new().id_salt(id).max_rect(bounds));
        panel.shrink_clip_rect(rect);
        panel.spacing_mut().item_spacing = vec2(5.0, 5.0);
        panel.spacing_mut().button_padding = vec2(5.0, 3.0);
        panel.spacing_mut().interact_size = vec2(26.0, 22.0);
        let model_palette = frame_label.contains("ArWen")
            || frame_label.contains("wrfout_")
            || frame_label.contains("WOOF");
        header(
            &mut panel,
            bounds,
            camera,
            params,
            render_us,
            using_cuda,
            frame_label,
        );
        if footer(&mut panel, bounds, camera, params, model_palette, open) {
            ui.data_mut(|data| data.insert_temp(controls_id, !open));
        }
        if let Some(drawer) = drawer {
            controls(
                &mut panel,
                drawer,
                camera,
                params,
                model_palette,
                bounds.width(),
            );
        }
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

// Reserve the HUD's edge bands before fitting the entire texture. On a split
// screen the controls move below the image instead of crowding it sideways.
fn scene_layout(rect: Rect, hud: bool, open: bool) -> (Rect, Option<Rect>) {
    if !hud {
        return (rect, None);
    }
    let mut remaining = rect.shrink2(vec2(6.0, 48.0));
    let drawer = open.then(|| {
        let mut panel = remaining;
        if remaining.width() >= 740.0 {
            panel.min.x = panel.right() - 308.0;
            remaining.max.x = panel.left() - 8.0;
        } else {
            panel.min.y = panel.bottom() - (panel.height() * 0.46).min(162.0);
            remaining.max.y = panel.top() - 6.0;
        }
        panel
    });
    let scale = (remaining.size() / rect.size()).min_elem();
    (
        Rect::from_center_size(remaining.center(), rect.size() * scale),
        drawer,
    )
}

fn overlay(ui: &mut Ui, id: &str, rect: Rect, layout: Layout) -> Ui {
    let mut child = ui.new_child(UiBuilder::new().id_salt(id).max_rect(rect).layout(layout));
    child.shrink_clip_rect(rect);
    child
}

fn product_buttons(ui: &mut Ui, params: &mut Volume3DParams) {
    let mut product = params.product;
    let choices = Product::QUAD_DEFAULTS.map(|p| (p, p.short_code()));
    if segmented_control(ui, "volume_product", &choices, &mut product, ACCENT_CYAN) {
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

fn header(
    ui: &mut Ui,
    mut bounds: Rect,
    camera: &mut Camera3D,
    params: &mut Volume3DParams,
    render_us: f64,
    using_cuda: bool,
    frame_label: &str,
) {
    bounds.max.y = bounds.top() + 36.0;
    let mut row = overlay(
        ui,
        "volume_header",
        bounds,
        Layout::left_to_right(Align::Center),
    );
    let ui = &mut row;
    if bounds.width() >= 408.0 {
        glass_pill_frame()
            .show(ui, |ui| {
                ui.label(mono_readout("3D VOLUME", ACCENT_CYAN).strong());
            })
            .response
            .on_hover_text(
                "Drag to orbit · Shift-drag to pan · Scroll to zoom · Double-click to reset",
            );
    }
    ui.allocate_ui(vec2(192.0_f32.min(bounds.width() - 125.0), 30.0), |ui| {
        product_buttons(ui, params);
    });
    if bounds.width() >= 820.0 {
        presets(ui, camera);
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        render_timing(ui, render_us, using_cuda);
        if ui.available_width() > 60.0 {
            ui.add(
                egui::Label::new(mono_readout(frame_label, TEXT_SECONDARY).size(11.5)).truncate(),
            )
            .on_hover_text(frame_label);
        }
    });
}

fn presets(ui: &mut Ui, camera: &mut Camera3D) {
    // Changing angles preserves the horizontal target.
    for (name, orbit_deg, tilt_deg, distance_km, target_z_km) in [
        ("Chase", 215.0, 15.0, 135.0, 3.5),
        ("Overhead", 0.0, 85.0, 300.0, 5.5),
        ("Hook Low", 155.0, 6.0, 85.0, 2.0),
        ("Anvil Side", 90.0, 8.0, 220.0, 12.0),
    ] {
        let preset = Camera3D {
            orbit_deg,
            tilt_deg,
            distance_km,
            target_z_km,
            ..*camera
        };
        if pill_button(ui, name, *camera == preset, ACCENT_CYAN).clicked() {
            *camera = preset;
        }
    }
    if pill_button(ui, "Reset", false, ACCENT_CYAN).clicked() {
        *camera = Camera3D::default();
    }
}

fn footer(
    ui: &mut Ui,
    mut bounds: Rect,
    camera: &Camera3D,
    params: &mut Volume3DParams,
    model_palette: bool,
    open: bool,
) -> bool {
    bounds.min.y = bounds.bottom() - 36.0;
    let width = bounds.width();
    if width >= 360.0 {
        let dial = Rect::from_min_size(bounds.min, vec2(240.0, 34.0));
        legend(ui, dial, camera, params.product, model_palette);
        bounds.min.x += 248.0;
    }
    let mut row = overlay(
        ui,
        "volume_footer",
        bounds,
        Layout::left_to_right(Align::Center),
    );
    let ui = &mut row;
    if width >= 880.0 {
        crate::colorbar::draw_colorbar_strip(ui, params.product, model_palette, 240.0, 32.0);
    }
    if width >= 630.0 {
        glass_pill_frame().corner_radius(16.0).show(ui, |ui| {
            ui.spacing_mut().slider_width = 112.0;
            threshold_slider(ui, params);
        });
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        pill_button(ui, "3D Controls", open, ACCENT_CYAN).clicked()
    })
    .inner
}

fn threshold_slider(ui: &mut Ui, params: &mut Volume3DParams) {
    let product = params.product;
    let name = if product == Product::Reflectivity {
        "Iso dBZ"
    } else {
        "Threshold"
    };
    ui.label(mono_readout(name, TEXT_SECONDARY));
    let slider = Slider::new(&mut params.min_threshold, 0.0..=product.value_range().1)
        .clamping(egui::SliderClamping::Edits);
    ui.add(if product == Product::CorrelationCoefficient {
        slider.fixed_decimals(2)
    } else {
        slider.max_decimals(1)
    });
}

fn controls(
    ui: &mut Ui,
    bounds: Rect,
    camera: &mut Camera3D,
    params: &mut Volume3DParams,
    model_palette: bool,
    width: f32,
) {
    let mut panel = overlay(ui, "volume_controls", bounds, Layout::top_down(Align::Min));
    glass_frame(RADIUS_CARD, false)
        .inner_margin(Margin::symmetric(10, 6))
        .show(&mut panel, |ui| {
            egui::ScrollArea::vertical()
                .min_scrolled_height(0.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    control_rows(ui, camera, params, model_palette, width);
                });
        });
}

fn control_rows(
    ui: &mut Ui,
    camera: &mut Camera3D,
    params: &mut Volume3DParams,
    model_palette: bool,
    width: f32,
) {
    ui.spacing_mut().slider_width = (ui.available_width() - 165.0).clamp(65.0, 170.0);
    if width < 820.0 {
        ui.horizontal_wrapped(|ui| presets(ui, camera));
    }
    section_eyebrow(ui, "Camera");
    let row = |ui: &mut Ui, name: &str, slider: Slider<'_>| {
        ui.horizontal(|ui| {
            ui.allocate_ui(vec2(81.0, 22.0), |ui| {
                ui.set_min_width(81.0);
                ui.label(mono_readout(name, TEXT_SECONDARY).size(11.5));
            });
            ui.add(slider.clamping(egui::SliderClamping::Edits));
        });
    };
    row(
        ui,
        "Orbit",
        Slider::new(&mut camera.orbit_deg, 0.0..=359.9)
            .suffix("°")
            .max_decimals(1),
    );
    row(
        ui,
        "Elevation",
        Slider::new(&mut camera.tilt_deg, 5.0..=85.0)
            .suffix("°")
            .max_decimals(1),
    );
    row(
        ui,
        "Distance",
        Slider::new(&mut camera.distance_km, 30.0..=520.0)
            .suffix(" km")
            .max_decimals(1),
    );

    section_eyebrow(ui, "Volume");
    if width < 880.0 {
        crate::colorbar::draw_colorbar_strip(
            ui,
            params.product,
            model_palette,
            ui.available_width(),
            32.0,
        );
    }
    if width < 630.0 {
        ui.horizontal(|ui| threshold_slider(ui, params));
    }
    row(
        ui,
        "Vert. scale",
        Slider::new(&mut params.z_exaggeration, 1.5..=10.0)
            .fixed_decimals(1)
            .suffix("×"),
    );
    row(
        ui,
        "Density",
        Slider::new(&mut params.density, 0.3..=2.5).fixed_decimals(2),
    );
    ui.horizontal(|ui| {
        ui.label(mono_readout("Smooth", TEXT_SECONDARY));
        segmented_control(
            ui,
            "smooth",
            &[(0, "0"), (1, "1"), (2, "2")],
            &mut params.smooth_passes,
            ACCENT_CYAN,
        );
        if pill_button(ui, "Grid", params.show_ground_grid, ACCENT_CYAN)
            .on_hover_text("Ground range grid")
            .clicked()
        {
            params.show_ground_grid = !params.show_ground_grid;
        }
    });

    section_eyebrow(ui, "Cutaway");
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
        ui.horizontal(|ui| {
            let id = ui.id().with(label);
            ui.allocate_ui(vec2(81.0, 24.0), |ui| {
                ui.set_min_width(81.0);
                if pill_button(ui, label, *clip < 1.0, ACCENT_CYAN)
                    .on_hover_text("Toggle cutaway and remember the last position")
                    .clicked()
                {
                    if *clip < 1.0 {
                        ui.data_mut(|d| d.insert_temp(id, *clip));
                        *clip = 1.0;
                    } else {
                        *clip = ui.data(|d| d.get_temp(id).unwrap_or(0.5));
                    }
                }
            });
            // Sliders display physical coordinates. The renderer accepts normalized fractions.
            let mut km = min + *clip * (max - min);
            if ui
                .add(
                    Slider::new(&mut km, min..=max)
                        .max_decimals(1)
                        .suffix(" km"),
                )
                .changed()
            {
                *clip = (km - min) / (max - min);
            }
        });
    }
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
    paint_glass_panel(painter, rect, dial_height * 0.5, false);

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
            Stroke::new(pixel, GLASS_RIM),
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
    fn hud_preserves_the_full_scene_and_remembers_cutaway_positions() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut camera = Camera3D::default();
        let mut params = Volume3DParams {
            clip_x: 0.32,
            ..Default::default()
        };
        let texture = TextureId::User(92);
        let mut frame = |size: Vec2, click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                time: Some(ctx.input(|i| i.time) + 0.5),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    });
                }
            }
            let out = ctx.run_ui(input, |ui| {
                draw_volume_3d_panel(
                    ui,
                    &mut camera,
                    &mut params,
                    Some(texture),
                    1350.0,
                    true,
                    "KTLX · 20:14Z",
                );
            });
            let scene = out
                .shapes
                .iter()
                .find(|s| matches!(&s.shape, egui::Shape::Mesh(m) if m.texture_id == texture))
                .unwrap()
                .clip_rect;
            assert!((scene.width() / scene.height() - size.x / size.y).abs() < 0.001);
            let mut labels = std::collections::HashMap::new();
            for shape in &out.shapes {
                if let egui::Shape::Text(text) = &shape.shape {
                    let rect = text.visual_bounding_rect().intersect(shape.clip_rect);
                    if rect.is_positive() {
                        assert!(!scene.intersects(rect), "{}", text.galley.text());
                        labels.insert(text.galley.text().to_owned(), rect.center());
                    }
                }
            }
            (params.clip_x, labels)
        };
        let wide = vec2(1100.0, 700.0);
        let (_, labels) = frame(wide, None);
        frame(wide, Some(labels["3D Controls"]));
        let (_, open) = frame(wide, None);
        assert!(open.contains_key("Orbit") && open.contains_key("Elevation"));
        let slice = open["Slice X"];
        assert_eq!(frame(wide, Some(slice)).0, 1.0);
        assert_eq!(frame(wide, Some(slice)).0, 0.32);
        for size in [vec2(530.0, 430.0), vec2(310.0, 240.0)] {
            let (_, labels) = frame(size, None);
            assert!(labels.contains_key("3D Controls"));
            assert!(labels.contains_key("Reset"));
        }
    }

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
                assert!(
                    bounds.contains_rect(rect) && rect.left() >= right,
                    "{rect:?}"
                );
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
