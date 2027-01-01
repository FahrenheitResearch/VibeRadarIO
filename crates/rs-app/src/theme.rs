//! Obsidian glass surfaces, instrument controls, and radar telemetry.

use egui::emath::GuiRounding;
use egui::epaint::Shadow;
use egui::style::{HandleShape, ScrollStyle, Selection, TextCursorStyle, WidgetVisuals, Widgets};
use egui::vec2;
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, RichText, Stroke,
    StrokeKind, TextStyle, Visuals,
};

/// Opaque backing for radar and map viewports.
pub const BG_CANVAS: Color32 = Color32::from_rgb(5, 8, 14);
pub const BG_PANEL: Color32 = Color32::from_rgba_unmultiplied_const(10, 15, 26, 232);
pub const BG_FAINT: Color32 = Color32::from_rgba_unmultiplied_const(12, 18, 31, 232);
pub const BG_HEADER: Color32 = Color32::from_rgba_unmultiplied_const(14, 21, 36, 240);
pub const BG_SURFACE: Color32 = BG_HEADER;
pub const BG_ELEVATED: Color32 = Color32::from_rgba_unmultiplied_const(19, 28, 46, 244);
pub const BG_CARD: Color32 = BG_ELEVATED;
pub const BG_HOVER: Color32 = Color32::from_rgba_unmultiplied_const(27, 40, 64, 248);
/// Cool cyan tint for pressed controls and persistent selections.
pub const BG_ACTIVE: Color32 = Color32::from_rgba_unmultiplied_const(10, 32, 50, 248);

pub const GLASS_BASE: Color32 = Color32::from_rgba_unmultiplied_const(9, 13, 22, 218);
pub const GLASS_ELEVATED: Color32 = Color32::from_rgba_unmultiplied_const(14, 20, 34, 238);
pub const GLASS_PILL: Color32 = Color32::from_rgba_unmultiplied_const(12, 18, 30, 212);
pub const GLASS_RIM: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 22);
pub const GLASS_SPECULAR: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 44);
pub const GLASS_SHADOW: Color32 = Color32::from_black_alpha(128);

pub const BORDER_SUBTLE: Color32 = GLASS_RIM;
#[allow(dead_code, reason = "Compatibility alias for custom panel painters")]
pub const BORDER_BEVEL_LIGHT: Color32 = GLASS_SPECULAR;
#[allow(dead_code, reason = "Compatibility alias for custom panel painters")]
pub const BORDER_BEVEL_DARK: Color32 = GLASS_SHADOW;

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(203, 213, 225);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(123, 140, 166);

/// Active tools and telemetry.
pub const ACCENT_PRIMARY: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_CYAN: Color32 = ACCENT_PRIMARY;
/// Live feeds, hardware acceleration, and healthy assimilation.
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);
pub const ACCENT_PHOSPHOR: Color32 = ACCENT_EMERALD;
pub const ACCENT_CUDA: Color32 = ACCENT_PHOSPHOR;
pub const ACCENT_LIVE: Color32 = ACCENT_PHOSPHOR;
/// Simulation, severe thunderstorms, and assimilation in progress.
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_CRIMSON: Color32 = Color32::from_rgb(244, 63, 94);
/// Hail markers and overlays.
#[allow(dead_code, reason = "Reserved for hail overlays")]
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(168, 85, 247);
pub const ACCENT_WARN_TOR: Color32 = ACCENT_CRIMSON;
pub const ACCENT_WARN_SVR: Color32 = ACCENT_AMBER;
/// Flash Flood Warning accent (`#22C55E`).
pub const ACCENT_WARN_FFW: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
/// Special Marine Warning accent (`#FB923C`).
pub const ACCENT_WARN_SMW: Color32 = Color32::from_rgb(0xFB, 0x92, 0x3C);

pub const RADIUS_PILL: f32 = 10.0;
pub const RADIUS_CARD: f32 = 12.0;
pub const RADIUS_CHIP: f32 = 7.0;
pub const RADIUS_CONTROL: f32 = 6.0;
pub const SHADOW_ALPHA: u8 = 110;

/// Floating windows and menus share the same rim and corner geometry.
pub fn glass_window_frame() -> Frame {
    Frame::new()
        .fill(GLASS_ELEVATED)
        .stroke(Stroke::new(1.0, GLASS_RIM))
        .corner_radius(RADIUS_CARD)
        .inner_margin(Margin::same(12))
        .shadow(Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: GLASS_SHADOW,
        })
}

/// Low-profile floating label for radar overlays and status indicators.
pub fn glass_pill_frame() -> Frame {
    Frame::new()
        .fill(GLASS_PILL)
        .stroke(Stroke::new(1.0, GLASS_RIM))
        .corner_radius(RADIUS_PILL)
        .inner_margin(Margin::symmetric(8, 3))
}

/// Configure the global `egui::Context` for a dense radar workstation.
pub fn apply_radarscope_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);

    let window = glass_window_frame();
    let mut visuals = Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = window.fill;
    visuals.window_stroke = window.stroke;
    visuals.window_corner_radius = window.corner_radius;
    visuals.menu_corner_radius = window.corner_radius;
    visuals.faint_bg_color = BG_FAINT;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.text_edit_bg_color = Some(GLASS_BASE);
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

    visuals.window_shadow = window.shadow;
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_black_alpha(SHADOW_ALPHA),
    };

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
        corner_radius: CornerRadius::from(RADIUS_CHIP),
        fg_stroke: Stroke::new(width, TEXT_PRIMARY),
        expansion: 0.0,
    };
    let focus = ACCENT_PRIMARY.gamma_multiply(0.8);
    visuals.widgets = Widgets {
        noninteractive: widget(BG_PANEL, BORDER_SUBTLE, 1.0),
        inactive: widget(BG_SURFACE, BORDER_SUBTLE, 1.0),
        hovered: widget(BG_HOVER, ACCENT_PRIMARY.gamma_multiply(0.45), 1.5),
        active: widget(BG_ACTIVE, focus, 1.5),
        open: widget(BG_ACTIVE, focus, 1.5),
    };

    ctx.all_styles_mut(move |style| {
        style.visuals = visuals.clone();
        // Preserve explicit line breaks and keep compact actions on one line.
        style.wrap_mode = Some(egui::TextWrapMode::Extend);

        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(10.0, 5.0);
        style.spacing.window_margin = window.inner_margin;
        style.spacing.menu_margin = Margin::same(8);
        style.spacing.indent = 12.0;
        style.spacing.interact_size = vec2(28.0, 18.0);
        style.spacing.slider_rail_height = 4.0;
        style.spacing.icon_width = 14.0;
        style.spacing.icon_width_inner = 8.0;
        style.spacing.icon_spacing = 5.0;
        style.spacing.scroll = ScrollStyle {
            floating_width: 2.0,
            bar_width: 5.0,
            dormant_handle_opacity: 0.16,
            active_handle_opacity: 0.38,
            interact_handle_opacity: 0.72,
            active_background_opacity: 0.0,
            interact_background_opacity: 0.12,
            ..ScrollStyle::floating()
        };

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
            FontId::new(14.0, FontFamily::Monospace),
        );
    });
}

/// Legacy panel painter. A transparent fill preserves the chart or control underneath.
pub fn draw_bevel_rect(painter: &egui::Painter, rect: egui::Rect, fill: Color32, inset: bool) {
    let scale = painter.pixels_per_point();
    let rect = rect.round_to_pixels(scale);
    if !rect.is_finite() || !rect.is_positive() {
        return;
    }
    let pixel = 1.0 / scale;
    if rect.width() < 2.0 * pixel || rect.height() < 2.0 * pixel {
        if fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, RADIUS_CONTROL, fill);
        }
        return;
    }
    painter.rect(
        rect,
        RADIUS_CONTROL,
        fill,
        Stroke::new(pixel, GLASS_RIM),
        StrokeKind::Inside,
    );

    // Keep the reflection on the straight edge, dimming it for inset wells.
    if rect.width() > 2.0 * RADIUS_CONTROL {
        let highlight = if inset { GLASS_RIM } else { GLASS_SPECULAR };
        painter.hline(
            rect.left() + RADIUS_CONTROL..=rect.right() - RADIUS_CONTROL,
            rect.top() + pixel * 0.5,
            Stroke::new(pixel, highlight),
        );
    }
}

/// Keep telemetry compact alongside larger monospace editors and numeric inputs.
pub fn mono_readout(text: impl Into<String>, color: Color32) -> egui::RichText {
    RichText::new(text).monospace().size(12.0).color(color)
}

/// A six-point square status lamp with a matching, readable text indicator.
pub fn tactical_led(ui: &mut egui::Ui, color: Color32, label: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let (rect, _) = ui.allocate_exact_size(vec2(6.0, 6.0), egui::Sense::hover());
        let rect = rect.round_to_pixels(ui.painter().pixels_per_point());
        ui.painter()
            .circle_filled(rect.center(), 5.0, color.gamma_multiply(0.16));
        ui.painter().rect_filled(rect, 0, color);
        ui.label(mono_readout(label, color));
    });
}

/// Compact status badge for products, warnings, and instrument modes.
pub fn pill_badge(ui: &mut egui::Ui, label: &str, bg: Color32, fg: Color32) {
    glass_pill_frame()
        .fill(bg)
        .inner_margin(Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.label(mono_readout(label, fg).size(11.0).strong());
        });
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
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, GLASS_RIM))
        .corner_radius(RADIUS_CARD)
        .inner_margin(Margin::symmetric(8, 4))
}

/// Compact section header for right-hand drawers and modals.
pub fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.label(mono_readout(title, TEXT_SECONDARY).size(11.0).strong());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contrast_ratio(a: Color32, b: Color32) -> f32 {
        let luminance = |color| {
            // Convert the composited sRGB colors to linear light.
            let rgb = egui::Rgba::from(color);
            0.2126 * rgb.r() + 0.7152 * rgb.g() + 0.0722 * rgb.b()
        };
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn glass_surfaces_preserve_text_and_signal_contrast_over_the_canvas() {
        for surface in [
            BG_CANVAS,
            BG_PANEL,
            BG_FAINT,
            BG_SURFACE,
            BG_CARD,
            BG_HOVER,
            BG_ACTIVE,
            GLASS_BASE,
            GLASS_ELEVATED,
            GLASS_PILL,
        ] {
            let bg = BG_CANVAS.blend(surface);
            assert!(contrast_ratio(TEXT_PRIMARY, bg) >= 7.0);
            assert!(contrast_ratio(TEXT_SECONDARY, bg) >= 7.0);
            for fg in [
                ACCENT_CYAN,
                ACCENT_LIVE,
                ACCENT_WARN_SVR,
                ACCENT_WARN_FFW,
                ACCENT_WARN_SMW,
            ] {
                let ratio = contrast_ratio(fg, bg);
                assert!(ratio >= 4.5, "{fg:?} on {bg:?} has contrast {ratio:.2}:1");
            }
            // Hover uses brighter primary text. Violet is a marker color.
            let min_text = if surface == BG_HOVER { 4.0 } else { 4.5 };
            assert!(contrast_ratio(TEXT_MUTED, bg) >= min_text);
            assert!(contrast_ratio(ACCENT_WARN_TOR, bg) >= min_text);
            assert!(contrast_ratio(ACCENT_VIOLET, bg) >= 3.0);
        }
    }

    #[test]
    fn workstation_uses_glass_frames_and_rounded_controls() {
        let ctx = egui::Context::default();
        apply_radarscope_theme(&ctx);
        let style = ctx.global_style();
        let visuals = &style.visuals;
        assert_eq!(Frame::window(&style), glass_window_frame());
        assert_eq!(visuals.window_corner_radius, CornerRadius::same(12));
        assert_eq!(visuals.menu_corner_radius, CornerRadius::same(12));
        assert_eq!(visuals.window_fill, GLASS_ELEVATED);
        assert!(visuals.window_shadow.blur > 0 && visuals.popup_shadow.blur > 0);
        assert_eq!(card_frame().corner_radius, CornerRadius::same(12));
        assert_eq!(card_frame().fill, BG_ELEVATED);
        assert_eq!(glass_pill_frame().fill, GLASS_PILL);
        for frame in [glass_window_frame(), glass_pill_frame(), card_frame()] {
            assert_eq!(frame.stroke, Stroke::new(1.0, GLASS_RIM));
        }
        assert_eq!(style.spacing.item_spacing, vec2(8.0, 6.0));
        assert_eq!(style.spacing.button_padding, vec2(10.0, 5.0));
        assert!(style.spacing.scroll.floating);
        assert_eq!(style.spacing.scroll.allocated_width(), 0.0);
        assert_eq!(visuals.selection.stroke, Stroke::new(1.0, ACCENT_PRIMARY));
        let widgets = &visuals.widgets;
        for widget in [
            &widgets.noninteractive,
            &widgets.inactive,
            &widgets.hovered,
            &widgets.active,
            &widgets.open,
        ] {
            assert_eq!(widget.corner_radius, CornerRadius::same(7));
            assert_eq!(widget.bg_stroke.width, 1.0);
            assert_eq!(widget.expansion, 0.0);
        }
    }

    #[test]
    fn compact_actions_keep_explicit_lines_without_clipping_the_label() {
        let ctx = egui::Context::default();
        apply_radarscope_theme(&ctx);
        let bounds = egui::Rect::from_min_size(egui::pos2(7.0, 40.0), vec2(166.0, 48.0));
        let label = "No matching OBS radar\nFetch Matching NEXRAD";
        let output = ctx.run_ui(egui::RawInput::default(), |ui| {
            ui.put(
                bounds,
                egui::Button::new(mono_readout(label, ACCENT_CYAN)).small(),
            );
        });
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            egui::Shape::Text(t) if t.galley.text() == label
                && t.galley.rows.len() == 2 && !t.galley.elided
                && bounds.contains_rect(t.visual_bounding_rect())
        )));
    }

    #[test]
    fn glass_rim_stays_one_device_pixel_with_a_top_reflection() {
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_max(egui::pos2(8.0, 8.0), egui::pos2(32.0, 24.0));
        for (scale, inset, fill, highlight) in [
            (1.0, false, BG_SURFACE, GLASS_SPECULAR),
            (2.0, true, Color32::TRANSPARENT, GLASS_RIM),
        ] {
            ctx.set_pixels_per_point(scale);
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_bevel_rect(ui.painter(), rect, fill, inset);
            });
            let pixel = 1.0 / scale;
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                egui::Shape::Rect(r) if r.rect == rect && r.fill == fill
                    && r.corner_radius == CornerRadius::same(6)
                    && r.stroke == Stroke::new(pixel, GLASS_RIM)
                    && r.stroke_kind == StrokeKind::Inside
            )));
            let top = egui::Shape::hline(14.0..=26.0, 8.0 + pixel * 0.5, (pixel, highlight));
            assert!(output.shapes.iter().any(|s| s.shape == top));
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
                && r.rect.size() == vec2(6.0, 6.0)
        )));
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            egui::Shape::Rect(r) if r.fill == BG_SURFACE && r.corner_radius == CornerRadius::same(10)
        )));
    }
}
