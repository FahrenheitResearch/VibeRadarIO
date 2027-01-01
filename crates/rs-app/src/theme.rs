//! Compact WSR-88D workstation palette, controls, and telemetry readouts.

use egui::emath::GuiRounding;
use egui::epaint::Shadow;
use egui::style::{HandleShape, ScrollStyle, Selection, TextCursorStyle, WidgetVisuals, Widgets};
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, RichText, Stroke,
    TextStyle, Visuals, vec2,
};

/// CRT canvas behind radar and map viewports.
pub const BG_CANVAS: Color32 = Color32::from_rgb(0x06, 0x0A, 0x0F);
/// Gunmetal panels and drawers.
pub const BG_PANEL: Color32 = Color32::from_rgb(0x0E, 0x14, 0x1D);
/// Alternating table rows.
pub const BG_FAINT: Color32 = Color32::from_rgb(0x11, 0x19, 0x24);
/// Raised toolbar controls and cards.
pub const BG_SURFACE: Color32 = Color32::from_rgb(0x15, 0x1E, 0x2B);
pub const BG_HOVER: Color32 = Color32::from_rgb(0x19, 0x26, 0x36);
/// Pressed controls and selection wells.
pub const BG_ACTIVE: Color32 = Color32::from_rgb(0x1D, 0x2E, 0x42);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x2A, 0x39, 0x4D);
pub const BORDER_BEVEL_LIGHT: Color32 = Color32::from_rgb(0x39, 0x4D, 0x66);
pub const BORDER_BEVEL_DARK: Color32 = Color32::from_rgb(0x04, 0x07, 0x0B);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE4, 0xED, 0xF7);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8F, 0xA5, 0xBD);

/// Active tools and telemetry.
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(0x00, 0xE5, 0xFF);
/// Live feeds, hardware acceleration, and healthy assimilation.
pub const ACCENT_PHOSPHOR: Color32 = Color32::from_rgb(0x33, 0xFF, 0x66);
/// Simulation, severe thunderstorms, and assimilation in progress.
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(0xFF, 0xB0, 0x00);
pub const ACCENT_CUDA: Color32 = ACCENT_PHOSPHOR;
pub const ACCENT_LIVE: Color32 = ACCENT_PHOSPHOR;
/// Tornado Warning red stays legible even on the lighter active surface.
pub const ACCENT_WARN_TOR: Color32 = Color32::from_rgb(0xFF, 0x5C, 0x66);
pub const ACCENT_WARN_SVR: Color32 = ACCENT_AMBER;
/// Flash Flood Warning accent (`#22C55E`).
pub const ACCENT_WARN_FFW: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
/// Special Marine Warning accent (`#FB923C`).
pub const ACCENT_WARN_SMW: Color32 = Color32::from_rgb(0xFB, 0x92, 0x3C);

const CONTROL_RADIUS: CornerRadius = CornerRadius::same(1);
const PANEL_RADIUS: CornerRadius = CornerRadius::same(2);

/// Configure the global `egui::Context` for a dense radar workstation.
pub fn apply_radarscope_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);

    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.window_corner_radius = PANEL_RADIUS;
    visuals.menu_corner_radius = CONTROL_RADIUS;
    visuals.faint_bg_color = BG_FAINT;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.text_edit_bg_color = Some(BG_CANVAS);
    visuals.code_bg_color = BG_SURFACE;
    visuals.hyperlink_color = ACCENT_CYAN;
    visuals.warn_fg_color = ACCENT_WARN_SVR;
    visuals.error_fg_color = ACCENT_WARN_TOR;
    visuals.button_frame = true;
    visuals.collapsing_header_frame = false;
    visuals.indent_has_left_vline = true;
    visuals.striped = false;
    visuals.slider_trailing_fill = true;
    visuals.handle_shape = HandleShape::Circle;
    visuals.window_highlight_topmost = true;

    visuals.window_shadow = Shadow {
        offset: [2, 2],
        blur: 0,
        spread: 0,
        color: BORDER_BEVEL_DARK,
    };
    visuals.popup_shadow = visuals.window_shadow;

    visuals.selection = Selection {
        bg_fill: BG_ACTIVE,
        stroke: Stroke::new(1.0, ACCENT_CYAN),
    };

    visuals.text_cursor = TextCursorStyle {
        stroke: Stroke::new(2.0, ACCENT_CYAN),
        ..Default::default()
    };

    let widget = |fill, border, width| WidgetVisuals {
        bg_fill: fill,
        weak_bg_fill: fill,
        bg_stroke: Stroke::new(1.0, border),
        corner_radius: CONTROL_RADIUS,
        fg_stroke: Stroke::new(width, TEXT_PRIMARY),
        expansion: 0.0,
    };
    visuals.widgets = Widgets {
        noninteractive: widget(BG_PANEL, BORDER_SUBTLE, 1.0),
        inactive: widget(BG_SURFACE, BORDER_SUBTLE, 1.0),
        hovered: widget(BG_HOVER, BORDER_BEVEL_LIGHT, 1.5),
        active: widget(BG_ACTIVE, ACCENT_CYAN, 1.5),
        open: widget(BG_ACTIVE, ACCENT_CYAN, 1.5),
    };

    ctx.all_styles_mut(move |style| {
        style.visuals = visuals.clone();

        style.spacing.item_spacing = vec2(4.0, 2.0);
        style.spacing.button_padding = vec2(4.0, 1.0);
        style.spacing.window_margin = Margin::same(5);
        style.spacing.menu_margin = Margin::same(3);
        style.spacing.indent = 12.0;
        style.spacing.interact_size = vec2(28.0, 18.0);
        style.spacing.slider_rail_height = 4.0;
        style.spacing.icon_width = 14.0;
        style.spacing.icon_width_inner = 8.0;
        style.spacing.icon_spacing = 3.0;
        style.spacing.scroll = ScrollStyle::thin();

        style.text_styles.insert(
            TextStyle::Small,
            FontId::new(10.5, FontFamily::Proportional),
        );
        style
            .text_styles
            .insert(TextStyle::Body, FontId::new(12.5, FontFamily::Proportional));
        style.text_styles.insert(
            TextStyle::Button,
            FontId::new(12.5, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Heading,
            FontId::new(15.5, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        );
    });
}

/// Paint a raised face or recessed well with a one-device-pixel bevel inside its bounds.
pub fn draw_bevel_rect(painter: &egui::Painter, rect: egui::Rect, fill: Color32, inset: bool) {
    let scale = painter.pixels_per_point();
    let rect = rect.round_to_pixels(scale);
    if !rect.is_positive() {
        return;
    }
    if fill != Color32::TRANSPARENT {
        painter.rect_filled(rect, 0, fill);
    }

    let pixel = 1.0 / scale;
    if rect.width() < 2.0 * pixel || rect.height() < 2.0 * pixel {
        return;
    }
    let light = Stroke::new(pixel, BORDER_BEVEL_LIGHT);
    let dark = Stroke::new(pixel, BORDER_BEVEL_DARK);
    let (top_left, bottom_right) = if inset { (dark, light) } else { (light, dark) };
    // Center the strokes on the first and last pixel rows and columns.
    let edges = rect.shrink(pixel * 0.5);
    painter.extend([
        egui::Shape::hline(rect.x_range(), edges.top(), top_left),
        egui::Shape::vline(edges.left(), rect.y_range(), top_left),
        egui::Shape::hline(rect.x_range(), edges.bottom(), bottom_right),
        egui::Shape::vline(edges.right(), rect.y_range(), bottom_right),
    ]);
}

/// Fixed-width telemetry using the workstation's monospace text style.
pub fn mono_readout(text: impl Into<String>, color: Color32) -> egui::RichText {
    RichText::new(text).monospace().color(color)
}

/// A six-point square status lamp with a matching, readable text indicator.
pub fn tactical_led(ui: &mut egui::Ui, color: Color32, label: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(6.0, 6.0), egui::Sense::hover());
        let rect = rect.round_to_pixels(ui.painter().pixels_per_point());
        ui.painter().rect_filled(rect, 0, color);
        ui.label(mono_readout(label, color));
    });
}

/// Compact raised status badge for products, warnings, and instrument modes.
pub fn pill_badge(ui: &mut egui::Ui, label: &str, bg: Color32, fg: Color32) {
    let badge = Frame::new()
        .fill(bg)
        .corner_radius(CONTROL_RADIUS)
        .inner_margin(Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.label(mono_readout(label, fg).size(11.0).strong());
        });
    draw_bevel_rect(
        ui.painter(),
        badge.response.rect,
        Color32::TRANSPARENT,
        false,
    );
}

/// Draw an aligned key-value telemetry/inspector readout row.
pub fn kv_row(ui: &mut egui::Ui, key: &str, val: &str, val_color: Color32) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(key)
                .font(FontId::new(11.5, FontFamily::Proportional))
                .color(TEXT_MUTED),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(mono_readout(val, val_color).strong());
        });
    });
}

/// Standard elevated obsidian card frame used inside drawers and floating HUD panels.
pub fn card_frame() -> Frame {
    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(PANEL_RADIUS)
        .inner_margin(Margin::same(4))
}

/// Compact section header for right-hand drawers and modals.
pub fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.add_space(2.0);
    ui.label(mono_readout(title, TEXT_MUTED).size(11.0).strong());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contrast_ratio(a: Color32, b: Color32) -> f32 {
        let luminance = |color| {
            // Rgba converts the opaque palette from sRGB to linear light.
            let rgb = egui::Rgba::from(color);
            0.2126 * rgb.r() + 0.7152 * rgb.g() + 0.0722 * rgb.b()
        };
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn text_and_status_colors_have_contrast_on_every_surface() {
        for bg in [
            BG_CANVAS, BG_PANEL, BG_FAINT, BG_SURFACE, BG_HOVER, BG_ACTIVE,
        ] {
            assert!(contrast_ratio(TEXT_PRIMARY, bg) >= 7.0);
            for fg in [
                TEXT_MUTED,
                ACCENT_CYAN,
                ACCENT_PHOSPHOR,
                ACCENT_AMBER,
                ACCENT_CUDA,
                ACCENT_LIVE,
                ACCENT_WARN_TOR,
                ACCENT_WARN_SVR,
                ACCENT_WARN_FFW,
                ACCENT_WARN_SMW,
            ] {
                let ratio = contrast_ratio(fg, bg);
                assert!(ratio >= 4.5, "{fg:?} on {bg:?} has contrast {ratio:.2}:1");
            }
        }
    }

    #[test]
    fn workstation_uses_sharp_corners_and_thin_borders() {
        let ctx = egui::Context::default();
        apply_radarscope_theme(&ctx);
        let style = ctx.global_style();
        let visuals = &style.visuals;
        assert_eq!(visuals.window_corner_radius, CornerRadius::same(2));
        assert_eq!(visuals.menu_corner_radius, CornerRadius::same(1));
        assert_eq!(card_frame().corner_radius, CornerRadius::same(2));
        assert_eq!(card_frame().stroke, Stroke::new(1.0, BORDER_SUBTLE));
        assert_eq!(visuals.window_stroke, card_frame().stroke);
        let widgets = &visuals.widgets;
        for widget in [
            &widgets.noninteractive,
            &widgets.inactive,
            &widgets.hovered,
            &widgets.active,
            &widgets.open,
        ] {
            assert_eq!(widget.corner_radius, CornerRadius::same(1));
            assert_eq!(widget.bg_stroke.width, 1.0);
            assert_eq!(widget.expansion, 0.0);
        }
    }

    #[test]
    fn inset_reverses_one_pixel_bevel_at_double_scale() {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(2.0);
        for (inset, upper, lower) in [
            (false, BORDER_BEVEL_LIGHT, BORDER_BEVEL_DARK),
            (true, BORDER_BEVEL_DARK, BORDER_BEVEL_LIGHT),
        ] {
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                let rect = egui::Rect::from_min_max(egui::pos2(8.0, 8.0), egui::pos2(32.0, 24.0));
                draw_bevel_rect(ui.painter(), rect, BG_SURFACE, inset);
            });
            for edge in [
                egui::Shape::hline(8.0..=32.0, 8.25, (0.5, upper)),
                egui::Shape::vline(8.25, 8.0..=24.0, (0.5, upper)),
                egui::Shape::hline(8.0..=32.0, 23.75, (0.5, lower)),
                egui::Shape::vline(31.75, 8.0..=24.0, (0.5, lower)),
            ] {
                assert!(output.shapes.iter().any(|s| s.shape == edge), "{edge:?}");
            }
        }
    }

    #[test]
    fn status_lamp_and_badge_paint_at_compact_sizes() {
        let ctx = egui::Context::default();
        apply_radarscope_theme(&ctx);
        let output = ctx.run_ui(egui::RawInput::default(), |ui| {
            tactical_led(ui, ACCENT_PHOSPHOR, "LIVE");
            pill_badge(ui, "SVR", BG_SURFACE, ACCENT_AMBER);
        });
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            egui::Shape::Rect(r) if r.fill == ACCENT_PHOSPHOR
                && r.rect.size() == vec2(6.0, 6.0) && r.corner_radius == CornerRadius::ZERO
        )));
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            egui::Shape::Rect(r) if r.fill == BG_SURFACE && r.corner_radius == CornerRadius::same(1)
        )));
    }
}
