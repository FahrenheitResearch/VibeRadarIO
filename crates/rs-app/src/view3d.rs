//! Interactive storm volume with a glass HUD around the rendered scene.

use egui::{
    Align, Color32, FontId, Layout, Margin, PointerButton, Rect, Sense, Slider, Stroke, Ui,
    UiBuilder, Vec2, vec2,
};
use rs_core::{Camera3D, Product, VOL3D_HEIGHT_KM, VOL3D_RANGE_KM, Volume3DParams};

use crate::rhi_panel::render_timing;
use crate::theme::{
    ACCENT_CYAN, BG_CANVAS, GLASS_ELEVATED, GLASS_RIM, GLASS_SPECULAR, RADIUS_CARD, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, glass_pill_frame, mono_readout,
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

const PRESETS_INLINE_WIDTH: f32 = 800.0;
const PRESETS_ROW_HEIGHT: f32 = 34.0;
const RULER_WIDTH: f32 = 51.0;
const COMPASS_WIDTH: f32 = 222.0;
const COMPACT_COMPASS_WIDTH: f32 = 178.0;

#[derive(Clone, Copy)]
struct CameraTransition {
    start: Camera3D,
    target: Camera3D,
    started: f64,
}

impl CameraTransition {
    /// Evaluate from the original pose so slow renders and repeated layout
    /// passes do not change the trajectory. Normalize to land exactly at 250 ms.
    fn advance(self, now: f64, camera: &mut Camera3D) -> bool {
        let t = ((now - self.started) / 0.25).clamp(0.0, 1.0) as f32;
        if !t.is_finite() || t >= 1.0 {
            *camera = self.target;
            return false;
        }
        let amount = (-4.0 * t).exp_m1() / (-4.0_f32).exp_m1();
        let lerp = |a, b| a + (b - a) * amount;
        let yaw = (self.target.orbit_deg - self.start.orbit_deg + 180.0).rem_euclid(360.0) - 180.0;
        camera.orbit_deg = (self.start.orbit_deg + amount * yaw).rem_euclid(360.0);
        camera.tilt_deg = lerp(self.start.tilt_deg, self.target.tilt_deg);
        camera.distance_km = lerp(self.start.distance_km, self.target.distance_km);
        camera.target_z_km = lerp(self.start.target_z_km, self.target.target_z_km);
        true
    }
}

fn default_threshold(product: Product) -> f32 {
    if product == Product::Reflectivity {
        Volume3DParams::default().min_threshold
    } else {
        0.0
    }
}

// Repair individual fields before navigation, even when the controls are hidden.
// The renderer accepts a wider range than the sliders for several parameters.
fn sanitize_view(camera: &mut Camera3D, params: &mut Volume3DParams) {
    let finite = |value: f32, fallback| if value.is_finite() { value } else { fallback };
    let pose = Camera3D::default();
    camera.orbit_deg = finite(camera.orbit_deg, pose.orbit_deg).rem_euclid(360.0);
    camera.tilt_deg = finite(camera.tilt_deg, pose.tilt_deg).clamp(5.0, 85.0);
    camera.distance_km = finite(camera.distance_km, pose.distance_km).clamp(30.0, 520.0);
    for offset in [&mut camera.target_x_km, &mut camera.target_y_km] {
        *offset = finite(*offset, 0.0).clamp(-VOL3D_RANGE_KM, VOL3D_RANGE_KM);
    }
    camera.target_z_km = finite(camera.target_z_km, pose.target_z_km).clamp(0.0, 18.0);

    let defaults = Volume3DParams::default();
    let (lo, hi) = params.product.value_range();
    params.min_threshold =
        finite(params.min_threshold, default_threshold(params.product)).clamp(lo.min(0.0), hi);
    params.z_exaggeration = finite(params.z_exaggeration, defaults.z_exaggeration).clamp(1.0, 12.0);
    params.ray_step_km = finite(params.ray_step_km, defaults.ray_step_km).clamp(0.4, 2.0);
    params.density = finite(params.density, defaults.density).clamp(0.2, 3.0);
    for clip in [&mut params.clip_x, &mut params.clip_y, &mut params.clip_z] {
        *clip = finite(*clip, 1.0).clamp(0.0, 1.0);
    }
    params.smooth_passes = params.smooth_passes.min(2);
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
    sanitize_view(camera, params);
    let (id, rect) = ui.allocate_space(ui.available_size());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0, BG_CANVAS);
    let bounds = rect.shrink(6.0);
    let hud = bounds.width() >= 280.0 && bounds.height() >= 148.0;
    let controls_id = id.with("controls_open");
    let open = hud && ui.data(|data| data.get_temp::<bool>(controls_id).unwrap_or_default());
    let layout = hud.then(|| HudLayout::new(rect, open));
    let scene = layout.as_ref().map_or(rect, |layout| layout.scene);
    let response = ui.interact(scene, id, Sense::click_and_drag());
    let transition_id = id.with("camera_transition");
    let now = ui.input(|input| input.time);
    let mut transition = ui.data(|data| data.get_temp::<CameraTransition>(transition_id));
    let was_moving = transition.is_some();
    navigate(&response, camera);
    if response.is_pointer_button_down_on()
        || response.dragged()
        || response.double_clicked()
        || *camera != old_camera
    {
        transition = None;
    } else if let Some(motion) = transition
        && !motion.advance(now, camera)
    {
        transition = None;
    }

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

    if let Some(layout) = layout {
        altitude_ruler(&painter, layout.ruler, camera.target_z_km);
        let mut panel = ui.new_child(UiBuilder::new().id_salt(id).max_rect(bounds));
        panel.shrink_clip_rect(rect);
        panel.style_mut().drag_value_text_style = egui::TextStyle::Monospace;
        panel.spacing_mut().item_spacing = vec2(5.0, 5.0);
        panel.spacing_mut().button_padding = vec2(5.0, 3.0);
        panel.spacing_mut().interact_size = vec2(26.0, 22.0);
        let model_palette = frame_label.contains("ArWen")
            || frame_label.contains("wrfout_")
            || frame_label.contains("WOOF");
        let target = transition.map_or(*camera, |motion| motion.target);
        let mut selected = target;
        header(
            &mut panel,
            layout.header,
            &mut selected,
            params,
            render_us,
            using_cuda,
            frame_label,
        );
        if compass(&mut panel, layout.compass, camera) {
            // Interrupt any preset at the displayed pose, including its zoom and tilt.
            transition = (camera.orbit_deg != 0.0).then_some(CameraTransition {
                start: *camera,
                target: Camera3D {
                    orbit_deg: 0.0,
                    ..*camera
                },
                started: now,
            });
        } else if selected != target {
            if selected == Camera3D::default() {
                *camera = selected;
                transition = None;
            } else {
                transition = Some(CameraTransition {
                    start: *camera,
                    target: selected,
                    started: now,
                });
            }
        }
        if footer(&mut panel, &layout, camera, params, model_palette) {
            ui.data_mut(|data| data.insert_temp(controls_id, !open));
        }
        if let Some(drawer) = layout.drawer {
            let before_controls = *camera;
            controls(
                &mut panel,
                drawer,
                camera,
                params,
                model_palette,
                bounds.width(),
            );
            if *camera != before_controls {
                transition = None;
            }
        }
    }

    if let Some(motion) = transition {
        ui.data_mut(|data| data.insert_temp(transition_id, motion));
        ui.ctx().request_repaint();
    } else if was_moving {
        ui.data_mut(|data| data.remove::<CameraTransition>(transition_id));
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
    if !delta.is_finite() {
        return;
    }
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
                    if scroll.is_finite() && scroll != 0.0 {
                        camera.zoom(if scroll > 0.0 { 0.88 } else { 1.14 });
                    }
                }
            }
        });
    }
}

struct HudLayout {
    header: Rect,
    compass: Rect,
    scene: Rect,
    ruler: Rect,
    drawer: Option<Rect>,
    footer: Rect,
}

impl HudLayout {
    fn new(rect: Rect, open: bool) -> Self {
        let bounds = rect.shrink(6.0);
        let mut header = bounds;
        header.max.y = bounds.top() + 2.0 * PRESETS_ROW_HEIGHT;
        let mut footer = bounds;
        footer.min.y = bounds.bottom() - 36.0;

        // Split panes need both header rows for the product and preset pills.
        let compass = if bounds.width() >= 540.0 {
            let mut dial = header;
            dial.min.x = dial.right() - COMPASS_WIDTH;
            header.max.x = dial.left() - 8.0;
            dial
        } else {
            let mut dial = footer;
            dial.max.x = dial.left() + COMPACT_COMPASS_WIDTH;
            footer.min.x = dial.right() + 5.0;
            dial
        };
        let mut remaining = bounds;
        remaining.min.y = header.bottom() + 6.0;
        remaining.max.y = footer.top() - 6.0;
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
        let scale = ((remaining.width() - RULER_WIDTH) / rect.width())
            .min(remaining.height() / rect.height());
        let mut center = remaining.center();
        center.x = center
            .x
            .max(remaining.left() + RULER_WIDTH + rect.width() * scale * 0.5);
        let scene = Rect::from_center_size(center, rect.size() * scale);
        let ruler = Rect::from_center_size(
            scene.left_center() - vec2(RULER_WIDTH * 0.5, 0.0),
            vec2(RULER_WIDTH - 4.0, scene.height().min(230.0)),
        );
        Self {
            header,
            compass,
            scene,
            ruler,
            drawer,
            footer,
        }
    }
}

/// Fixed AGL scale with a cyan marker for the camera's look-at altitude.
/// Perspective views have no single screen-space scale across all depths.
fn altitude_ruler(painter: &egui::Painter, bounds: Rect, target_km: f32) {
    if bounds.height() < 68.0 {
        return;
    }
    let pixel = painter.pixels_per_point().recip();
    let x = bounds.right() - 6.0;
    let y_at = |km| bounds.bottom() - 11.0 - (bounds.height() - 22.0) * km / 15.0;
    painter.rect_filled(bounds, 8.0, crate::theme::GLASS_PILL.gamma_multiply(0.68));
    painter.vline(x, y_at(15.0)..=y_at(0.0), Stroke::new(pixel, GLASS_RIM));
    for km in 0..=15 {
        let y = y_at(km as f32);
        let major = km % 5 == 0;
        let (len, color) = if major {
            (6.0, ACCENT_CYAN)
        } else {
            (3.0, TEXT_MUTED.gamma_multiply(0.5))
        };
        painter.hline(x - len..=x, y, Stroke::new(pixel, color));
        if major {
            painter.text(
                egui::pos2(x - 9.0, y),
                egui::Align2::RIGHT_CENTER,
                format!("{km} km"),
                FontId::monospace(10.0),
                TEXT_SECONDARY,
            );
        }
    }
    if (0.0..=15.0).contains(&target_km) {
        painter.circle_filled(egui::pos2(x, y_at(target_km)), 2.5, ACCENT_CYAN);
    }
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
        params.min_threshold = ui.data_mut(|data| {
            data.insert_temp(id.with(params.product), params.min_threshold);
            data.get_temp(id.with(product))
                .unwrap_or_else(|| default_threshold(product))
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
    if bounds.width() < PRESETS_INLINE_WIDTH {
        bounds.max.y = bounds.top() + PRESETS_ROW_HEIGHT;
        let band = bounds.translate(vec2(0.0, PRESETS_ROW_HEIGHT));
        let mut row = overlay(
            ui,
            "volume_presets",
            band,
            Layout::left_to_right(Align::Center),
        );
        if bounds.width() < 320.0 {
            row.spacing_mut().item_spacing.x = 1.0;
        }
        presets(&mut row, camera);
    }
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
    if bounds.width() >= PRESETS_INLINE_WIDTH {
        presets(ui, camera);
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        render_timing(ui, render_us, using_cuda);
        if ui.available_width() > 60.0 {
            ui.add(
                egui::Label::new(mono_readout(frame_label, TEXT_SECONDARY).size(11.5)).truncate(),
            )
            .on_hover_ui(|ui| {
                ui.label(frame_label);
            });
        }
    });
}

// Keep the storm's horizontal focus when switching viewing angles.
fn camera_presets(camera: Camera3D) -> [(&'static str, Camera3D); 4] {
    [
        ("Hook", 155.0, 6.0, 85.0, 2.0),
        ("Vault", 215.0, 18.0, 120.0, 6.5),
        ("Top-Down", 0.0, 85.0, 300.0, 5.5),
        ("Side", 90.0, 8.0, 220.0, 8.0),
    ]
    .map(|(label, orbit_deg, tilt_deg, distance_km, target_z_km)| {
        (
            label,
            Camera3D {
                orbit_deg,
                tilt_deg,
                distance_km,
                target_z_km,
                ..camera
            },
        )
    })
}

fn presets(ui: &mut Ui, camera: &mut Camera3D) {
    for (name, preset) in camera_presets(*camera) {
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
    layout: &HudLayout,
    camera: &Camera3D,
    params: &mut Volume3DParams,
    model_palette: bool,
) -> bool {
    let width = layout.footer.width();
    let open = layout.drawer.is_some();
    let mut row = overlay(
        ui,
        "volume_footer",
        layout.footer,
        Layout::left_to_right(Align::Center),
    );
    let ui = &mut row;
    if width >= 240.0 {
        glass_pill_frame().show(ui, |ui| {
            ui.label(mono_readout(
                format!("RNG {:03.0} km", camera.distance_km),
                TEXT_PRIMARY,
            ));
        });
    }
    if width >= 780.0 {
        crate::colorbar::draw_colorbar_strip(ui, params.product, model_palette, 240.0, 32.0);
    }
    if !open && width >= 540.0 {
        glass_pill_frame().corner_radius(16.0).show(ui, |ui| {
            ui.spacing_mut().slider_width = 112.0;
            ui.label(mono_readout(floor_label(params.product), TEXT_SECONDARY));
            ui.add(threshold_slider(params));
        });
    }
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        pill_button(ui, "3D Controls", open, ACCENT_CYAN).clicked()
    })
    .inner
}

fn floor_label(product: Product) -> &'static str {
    match product {
        Product::Reflectivity => "dBZ Floor",
        _ => "Threshold",
    }
}

fn threshold_slider(params: &mut Volume3DParams) -> Slider<'_> {
    let product = params.product;
    let slider = Slider::new(&mut params.min_threshold, 0.0..=product.value_range().1)
        .clamping(egui::SliderClamping::Edits);
    if product == Product::CorrelationCoefficient {
        slider.fixed_decimals(2)
    } else {
        slider
            .fixed_decimals(1)
            .suffix(format!(" {}", product.unit()))
    }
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
    ui.spacing_mut().slider_width = (ui.available_width() - 178.0).clamp(60.0, 170.0);
    ui.visuals_mut().selection.bg_fill = ACCENT_CYAN.gamma_multiply(0.75);
    ui.visuals_mut().widgets.inactive.weak_bg_fill = GLASS_ELEVATED;
    ui.visuals_mut().widgets.inactive.fg_stroke = Stroke::new(1.25, ACCENT_CYAN);
    cutaway_controls(ui, params);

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
    if width < 780.0 {
        crate::colorbar::draw_colorbar_strip(
            ui,
            params.product,
            model_palette,
            ui.available_width(),
            32.0,
        );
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
}

fn cutaway_controls(ui: &mut Ui, params: &mut Volume3DParams) {
    ui.horizontal(|ui| {
        section_eyebrow(ui, "BWER Cutaway");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if pill_button(ui, "Reset Cutaway", false, ACCENT_CYAN)
                .on_hover_text("Restore the full volume on all three axes")
                .clicked()
            {
                params.clip_x = 1.0;
                params.clip_y = 1.0;
                params.clip_z = 1.0;
            }
        });
    });

    ui.horizontal(|ui| {
        ui.allocate_ui(vec2(88.0, 24.0), |ui| {
            ui.set_min_width(88.0);
            ui.label(mono_readout(floor_label(params.product), TEXT_SECONDARY))
                .on_hover_text("Minimum value for the iso-surface");
        });
        ui.add(threshold_slider(params));
    });
    for (label, clip, scale, suffix) in [
        ("Z-Cap", &mut params.clip_z, VOL3D_HEIGHT_KM, " km"),
        ("X Cutaway", &mut params.clip_x, 100.0, "%"),
        ("Y Cutaway", &mut params.clip_y, 100.0, "%"),
    ] {
        ui.horizontal(|ui| {
            let id = ui.id().with(label);
            ui.allocate_ui(vec2(88.0, 24.0), |ui| {
                ui.set_min_width(88.0);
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
            // Keep the renderer's fractions untouched until the user edits the display value.
            let mut value = *clip * scale;
            if ui
                .add(
                    Slider::new(&mut value, 0.0..=scale)
                        .clamping(egui::SliderClamping::Edits)
                        .fixed_decimals(1)
                        .suffix(suffix),
                )
                .changed()
            {
                *clip = value / scale;
            }
        });
    }
}

fn compass(ui: &mut Ui, bounds: Rect, camera: &Camera3D) -> bool {
    let response = ui
        .interact(bounds, ui.id().with("volume_compass"), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Face north · Keep elevation, range and focus");
    response
        .widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Face north"));
    let painter = ui.painter_at(bounds);
    let pixel = painter.pixels_per_point().recip();
    let radius = bounds.height() * 0.5 - 2.0;
    let center = bounds.right_center() - vec2(radius + 2.0, 0.0);
    let compact = radius < 24.0;
    let hot = response.hovered() || response.has_focus();

    let readout = Rect::from_min_size(
        bounds.left_center() - vec2(0.0, 14.0),
        vec2(bounds.width() - bounds.height() - 6.0, 28.0),
    );
    paint_glass_panel(&painter, readout, 14.0, hot);
    let heading = camera.orbit_deg.round().rem_euclid(360.0);
    painter.text(
        readout.center(),
        egui::Align2::CENTER_CENTER,
        format!("HDG {heading:03.0}° · ELV {:02.0}°", camera.tilt_deg),
        FontId::monospace(if compact { 11.0 } else { 12.0 }),
        if hot { ACCENT_CYAN } else { TEXT_PRIMARY },
    );

    painter.circle(
        center,
        radius,
        GLASS_ELEVATED,
        Stroke::new(pixel, if hot { ACCENT_CYAN } else { GLASS_SPECULAR }),
    );
    // Positive orbit puts north to screen-right at 90 degrees.
    let north = Vec2::angled(camera.orbit_deg.to_radians() - std::f32::consts::FRAC_PI_2);
    if !compact {
        let east = -north.rot90();
        for i in 0..36 {
            let (sin, cos) = (i as f32 * 10.0).to_radians().sin_cos();
            let dir = north * cos + east * sin;
            let (len, ink) = match i {
                0 => (4.0, ACCENT_CYAN),
                9 | 18 | 27 => (4.0, TEXT_SECONDARY),
                _ if i % 3 == 0 => (3.0, TEXT_MUTED),
                _ => (1.5, GLASS_SPECULAR),
            };
            painter.line_segment(
                [
                    center + dir * (radius - 3.0 - len),
                    center + dir * (radius - 3.0),
                ],
                Stroke::new(pixel, ink),
            );
        }
        for (dir, label) in [(east, "E"), (-north, "S"), (-east, "W")] {
            painter.text(
                center + dir * 19.0,
                egui::Align2::CENTER_CENTER,
                label,
                FontId::monospace(10.0),
                TEXT_MUTED,
            );
        }
        let wing = east * 3.5;
        for (tip, color) in [(north, ACCENT_CYAN), (-north, TEXT_MUTED)] {
            painter.add(egui::Shape::convex_polygon(
                vec![center + tip * 12.0, center + wing, center - wing],
                color,
                Stroke::NONE,
            ));
        }
    }
    painter.circle(center, 2.5, BG_CANVAS, Stroke::new(pixel, ACCENT_CYAN));
    let beacon = center + north * if compact { 9.0 } else { 19.0 };
    painter.circle_filled(
        beacon,
        if compact { 6.0 } else { 7.0 },
        ACCENT_CYAN.gamma_multiply(0.16),
    );
    painter.text(
        beacon,
        egui::Align2::CENTER_CENTER,
        "N",
        FontId::monospace(if compact { 10.0 } else { 12.0 }),
        ACCENT_CYAN,
    );
    response.clicked()
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Pos2, RawInput, TextureId, pos2};

    #[test]
    fn invalid_view_is_repaired_once_without_resetting_valid_fields() {
        let ctx = egui::Context::default();
        let mut camera = Camera3D {
            orbit_deg: f32::NAN,
            tilt_deg: f32::MAX,
            distance_km: f32::NEG_INFINITY,
            target_x_km: f32::MIN,
            target_y_km: 12.,
            target_z_km: f32::INFINITY,
        };
        let mut params = Volume3DParams {
            product: Product::Velocity,
            min_threshold: f32::NAN,
            clip_x: f32::INFINITY,
            clip_y: -1.,
            clip_z: 0.38,
            ray_step_km: 0.,
            density: f32::NAN,
            z_exaggeration: f32::MAX,
            smooth_passes: u32::MAX,
            ..Default::default()
        };
        for changed in [true, false] {
            let out = ctx.run_ui(RawInput::default(), |ui| {
                let action = draw_volume_3d_panel(
                    ui,
                    &mut camera,
                    &mut params,
                    None,
                    f64::INFINITY,
                    false,
                    "",
                );
                assert_eq!(action.camera_changed, changed);
                assert_eq!(action.params_changed, changed);
            });
            for primitive in ctx.tessellate(out.shapes, out.pixels_per_point) {
                if let egui::epaint::Primitive::Mesh(mesh) = primitive.primitive {
                    assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()));
                }
            }
        }
        assert_eq!(
            camera,
            Camera3D {
                tilt_deg: 85.,
                target_x_km: -VOL3D_RANGE_KM,
                target_y_km: 12.,
                ..Default::default()
            }
        );
        assert_eq!(params.min_threshold, 0.);
        assert_eq!(
            [params.clip_x, params.clip_y, params.clip_z],
            [1., 0., 0.38]
        );
        assert_eq!(params.density, Volume3DParams::default().density);
        assert_eq!(params.z_exaggeration, 12.);
        assert_eq!(params.ray_step_km, 0.4);
        assert_eq!(params.smooth_passes, 2);
    }

    #[test]
    fn invalid_transition_clock_finishes_at_target() {
        let mut camera = Camera3D::default();
        let target = camera_presets(camera)[0].1;
        let motion = CameraTransition {
            start: camera,
            target,
            started: 1.,
        };
        assert!(!motion.advance(f64::NAN, &mut camera));
        assert_eq!(camera, target);
    }

    #[test]
    fn presets_preserve_pan_and_interpolate_over_the_short_arc() {
        let start = Camera3D {
            orbit_deg: 350.0,
            target_x_km: -17.0,
            target_y_km: 35.0,
            target_z_km: 1.0,
            ..Default::default()
        };
        let choices = camera_presets(start);
        assert_eq!(
            choices.map(|(label, _)| label),
            ["Hook", "Vault", "Top-Down", "Side"]
        );
        for (_, target) in choices {
            assert_eq!(target.target_x_km, start.target_x_km);
            assert_eq!(target.target_y_km, start.target_y_km);
            assert!((5.0..=85.0).contains(&target.tilt_deg));
            assert!((30.0..=520.0).contains(&target.distance_km));
        }
        let target = choices[2].1;
        let motion = CameraTransition {
            start,
            target,
            started: 1.0,
        };
        let mut camera = start;
        assert!(motion.advance(1.0, &mut camera));
        assert_eq!(camera, start);
        assert!(motion.advance(1.125, &mut camera));
        assert!((355.0..360.0).contains(&camera.orbit_deg));
        for (value, a, b) in [
            (camera.tilt_deg, start.tilt_deg, target.tilt_deg),
            (camera.distance_km, start.distance_km, target.distance_km),
            (camera.target_z_km, start.target_z_km, target.target_z_km),
        ] {
            assert!((0.87..0.89).contains(&((value - a) / (b - a))));
        }
        let midway = camera;
        assert!(motion.advance(1.125, &mut camera));
        assert_eq!(camera, midway);
        assert!(!motion.advance(1.25, &mut camera));
        assert_eq!(camera, target);
    }

    #[test]
    fn grabbing_then_dragging_stops_an_active_preset() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut camera = Camera3D::default();
        let mut params = Volume3DParams::default();
        let mut frame = |time, events| {
            let input = RawInput {
                time: Some(time),
                events,
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(960.0, 600.0))),
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| {
                draw_volume_3d_panel(ui, &mut camera, &mut params, None, 0.0, false, "");
            });
            (camera, out)
        };
        let (start, out) = frame(0.0, vec![]);
        let hook = out
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == "Hook" => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap();
        let button = |pos, pressed| Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        };
        let (clicked, _) = frame(
            0.01,
            vec![
                Event::PointerMoved(hook),
                button(hook, true),
                button(hook, false),
            ],
        );
        assert_eq!(clicked, start);
        let (moving, _) = frame(0.07, vec![]);
        assert!(moving.distance_km < start.distance_km && moving.distance_km > 85.0);
        let center = pos2(480.0, 300.0);
        let (grabbed, _) = frame(
            0.09,
            vec![Event::PointerMoved(center), button(center, true)],
        );
        assert_eq!(grabbed, moving);
        let end = center + vec2(40.0, 20.0);
        let (dragged, _) = frame(0.11, vec![Event::PointerMoved(end)]);
        assert_ne!(dragged.orbit_deg, moving.orbit_deg);
        assert_eq!(dragged.distance_km, moving.distance_km);
        frame(0.13, vec![button(end, false)]);
        assert_eq!(frame(0.45, vec![]).0, dragged);
    }

    #[test]
    fn hud_preserves_the_full_scene_and_remembers_cutaway_positions() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut camera = Camera3D::default();
        let mut params = Volume3DParams {
            clip_x: 0.32,
            clip_y: 0.67,
            clip_z: 0.75,
            min_threshold: 23.5,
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
            (params, labels)
        };
        let wide = vec2(1100.0, 700.0);
        let (_, labels) = frame(wide, None);
        for label in [
            "Hook", "Vault", "Top-Down", "Side", "0 km", "5 km", "10 km", "15 km",
        ] {
            assert!(labels.contains_key(label), "{label}");
        }
        frame(wide, Some(labels["3D Controls"]));
        let (_, open) = frame(wide, None);
        assert!(open.contains_key("Orbit") && open.contains_key("Elevation"));
        // egui paints editable values and unit suffixes as separate text shapes.
        for label in [
            "dBZ Floor",
            "23.5",
            " dBZ",
            "Z-Cap",
            "15.0",
            " km",
            "32.0",
            "67.0",
            "%",
        ] {
            assert!(open.contains_key(label), "{label}: {open:?}");
        }
        let slice = open["X Cutaway"];
        assert_eq!(frame(wide, Some(slice)).0.clip_x, 1.0);
        assert_eq!(frame(wide, Some(slice)).0.clip_x, 0.32);
        let reset = frame(wide, Some(open["Reset Cutaway"])).0;
        assert_eq!([reset.clip_x, reset.clip_y, reset.clip_z], [1.0; 3]);
        assert_eq!(reset.min_threshold, 23.5);
        for size in [
            vec2(1280.0, 720.0),
            vec2(1920.0, 1080.0),
            vec2(3840.0, 2160.0),
        ] {
            let (_, labels) = frame(size, None);
            let layout = HudLayout::new(Rect::from_min_size(Pos2::ZERO, size), true);
            for (region, names) in [
                (layout.header, &["Hook", "Vault", "Top-Down", "Side"][..]),
                (layout.compass, &["N", "HDG 215° · ELV 24°"]),
                (layout.ruler, &["0 km", "5 km", "10 km", "15 km"]),
                (
                    layout.drawer.unwrap(),
                    &[
                        "dBZ Floor",
                        "Z-Cap",
                        "X Cutaway",
                        "Y Cutaway",
                        "Reset Cutaway",
                    ],
                ),
            ] {
                for &name in names {
                    assert!(
                        region.contains(labels[name]),
                        "{name} outside {region:?} at {size:?}"
                    );
                }
            }
        }
        for size in [vec2(530.0, 430.0), vec2(310.0, 240.0)] {
            let (_, labels) = frame(size, None);
            assert!(labels.contains_key("3D Controls"));
            assert!(labels.contains_key("Reset"));
            for label in ["Hook", "Vault", "Top-Down", "Side"] {
                assert!(labels.contains_key(label), "{label}");
            }
        }
    }

    #[test]
    fn compact_dial_fits_all_fields_and_wraps_north() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let camera = Camera3D {
            orbit_deg: 359.9,
            tilt_deg: 85.0,
            ..Default::default()
        };
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(310.0, 240.0));
        let bounds = HudLayout::new(screen, false).compass;
        let output = ctx.run_ui(RawInput::default(), |ui| {
            compass(ui, bounds, &camera);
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
        assert_eq!(fields, ["HDG 000° · ELV 85°", "N"]);
    }

    #[test]
    fn compass_click_eases_to_north_without_changing_the_rest_of_the_pose() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0));
        let start = Camera3D {
            target_x_km: 8.0,
            target_y_km: -11.0,
            target_z_km: 3.7,
            ..Default::default()
        };
        let mut camera = start;
        let mut params = Volume3DParams::default();
        let mut frame = |time, events| {
            let input = RawInput {
                time: Some(time),
                events,
                screen_rect: Some(screen),
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                draw_volume_3d_panel(ui, &mut camera, &mut params, None, 0.0, false, "");
            });
            (camera, output)
        };
        let (_, first) = frame(0.0, vec![]);
        let label = |out: &egui::FullOutput, name: &str| {
            out.shapes
                .iter()
                .find_map(|shape| match &shape.shape {
                    egui::Shape::Text(t) if t.galley.text() == name => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing {name}"))
        };
        label(&first, "HDG 215° · ELV 24°");
        let pos = label(&first, "N");
        let mut events = vec![Event::PointerMoved(pos)];
        for pressed in [true, false] {
            events.push(Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
        }
        assert_eq!(frame(1.0, events).0, start);
        let (mid, output) = frame(1.125, vec![]);
        assert!((342.0..343.0).contains(&mid.orbit_deg));
        assert_eq!(
            Camera3D {
                orbit_deg: start.orbit_deg,
                ..mid
            },
            start
        );
        label(&output, "HDG 343° · ELV 24°");
        let (end, output) = frame(1.25, vec![]);
        assert_eq!(
            end,
            Camera3D {
                orbit_deg: 0.0,
                ..start
            }
        );
        label(&output, "HDG 000° · ELV 24°");
        assert!(label(&output, "N").y < pos.y);
    }

    #[test]
    fn hud_regions_are_disjoint_with_drawer_open_or_closed() {
        for (width, height) in [
            (310, 240),
            (551, 420),
            (552, 420),
            (751, 520),
            (752, 520),
            (1041, 600),
            (1042, 600),
            (1280, 720),
            (1366, 768),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
        ] {
            let screen = Rect::from_min_size(pos2(17.0, 23.0), vec2(width as f32, height as f32));
            for open in [false, true] {
                let layout = HudLayout::new(screen, open);
                assert_eq!(layout.drawer.is_some(), open);
                let mut regions = vec![
                    layout.header,
                    layout.compass,
                    layout.scene,
                    layout.ruler,
                    layout.footer,
                ];
                regions.extend(layout.drawer);
                for (i, region) in regions.iter().enumerate() {
                    assert!(region.is_positive() && screen.contains_rect(*region));
                    for other in &regions[..i] {
                        assert!(
                            !region.intersects(*other),
                            "{screen:?}: {region:?} vs {other:?}"
                        );
                    }
                }
            }
        }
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
