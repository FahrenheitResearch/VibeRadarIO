//! Authentic RadarScope Pro obsidian dark theme, palette constants, and compact UI helpers.

use egui::epaint::Shadow;
use egui::style::{HandleShape, ScrollStyle, Selection, TextCursorStyle, WidgetVisuals, Widgets};
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, RichText, Stroke,
    TextStyle, Visuals, vec2,
};

/// Deep radar slate canvas behind map/radar viewports (`#070B12`).
pub const BG_CANVAS: Color32 = Color32::from_rgb(0x07, 0x0B, 0x12);
/// Obsidian toolbar, top HUD, and side-drawer background (`#0E141F`).
pub const BG_PANEL: Color32 = Color32::from_rgb(0x0E, 0x14, 0x1F);
/// Elevated card, button, and input surface (`#151E2E`).
pub const BG_SURFACE: Color32 = Color32::from_rgb(0x15, 0x1E, 0x2E);
/// Interactive hover surface (`#1E2A40`).
pub const BG_HOVER: Color32 = Color32::from_rgb(0x1E, 0x2A, 0x40);
/// Subtle crisp hairline divider & card border (`#24324A`).
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x24, 0x32, 0x4A);
/// Primary high-contrast foreground text (`#EEF3FA`).
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEE, 0xF3, 0xFA);
/// Secondary muted labels & metadata (`#8A9BB5`).
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8A, 0x9B, 0xB5);
/// Active product / map selection cyan (`#22D3EE`).
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(0x22, 0xD3, 0xEE);
/// NVIDIA CUDA PTX hardware-acceleration active badge green (`#76B900`).
pub const ACCENT_CUDA: Color32 = Color32::from_rgb(0x76, 0xB9, 0x00);
/// LIVE streaming pulse indicator green (`#34D399`).
pub const ACCENT_LIVE: Color32 = Color32::from_rgb(0x34, 0xD3, 0x99);
/// Tornado Warning accent (`#FF2E4C`).
pub const ACCENT_WARN_TOR: Color32 = Color32::from_rgb(0xFF, 0x2E, 0x4C);
/// Severe Thunderstorm Warning accent (`#FACC15`).
pub const ACCENT_WARN_SVR: Color32 = Color32::from_rgb(0xFA, 0xCC, 0x15);
/// Flash Flood Warning accent (`#22C55E`).
pub const ACCENT_WARN_FFW: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
/// Special Marine Warning accent (`#FB923C`).
pub const ACCENT_WARN_SMW: Color32 = Color32::from_rgb(0xFB, 0x92, 0x3C);

/// Pressed / active cyan-tinted surface for toggle buttons and active tabs.
pub const BG_ACTIVE: Color32 = Color32::from_rgb(0x16, 0x34, 0x4D);
/// Subtle striped/alternating table row surface.
pub const BG_FAINT: Color32 = Color32::from_rgb(0x11, 0x19, 0x27);

/// Configure the global `egui::Context` with the RecastScope obsidian dark theme.
pub fn apply_radarscope_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);

    let radius = CornerRadius::same(4);
    let hover_border = Color32::from_rgb(0x2A, 0x7A, 0x94);

    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.window_corner_radius = radius;
    visuals.menu_corner_radius = radius;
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
        offset: [0, 8],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(150),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 12,
        spread: 0,
        color: Color32::from_black_alpha(140),
    };

    visuals.selection = Selection {
        bg_fill: Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 52),
        stroke: Stroke::new(1.0, ACCENT_CYAN),
    };

    visuals.text_cursor = TextCursorStyle {
        stroke: Stroke::new(2.0, ACCENT_CYAN),
        ..Default::default()
    };

    visuals.widgets = Widgets {
        noninteractive: WidgetVisuals {
            bg_fill: BG_PANEL,
            weak_bg_fill: BG_PANEL,
            bg_stroke: Stroke::new(1.0, BORDER_SUBTLE),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.0, TEXT_PRIMARY),
            expansion: 0.0,
        },
        inactive: WidgetVisuals {
            bg_fill: BG_SURFACE,
            weak_bg_fill: BG_SURFACE,
            bg_stroke: Stroke::new(1.0, BORDER_SUBTLE),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.0, TEXT_PRIMARY),
            expansion: 0.0,
        },
        hovered: WidgetVisuals {
            bg_fill: BG_HOVER,
            weak_bg_fill: BG_HOVER,
            bg_stroke: Stroke::new(1.0, hover_border),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.5, TEXT_PRIMARY),
            expansion: 0.0,
        },
        active: WidgetVisuals {
            bg_fill: BG_ACTIVE,
            weak_bg_fill: BG_ACTIVE,
            bg_stroke: Stroke::new(1.2, ACCENT_CYAN),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.5, TEXT_PRIMARY),
            expansion: 0.0,
        },
        open: WidgetVisuals {
            bg_fill: BG_HOVER,
            weak_bg_fill: BG_HOVER,
            bg_stroke: Stroke::new(1.0, ACCENT_CYAN),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.2, TEXT_PRIMARY),
            expansion: 0.0,
        },
    };

    ctx.all_styles_mut(move |style| {
        style.visuals = visuals.clone();

        style.spacing.item_spacing = vec2(6.0, 5.0);
        style.spacing.button_padding = vec2(7.0, 3.0);
        style.spacing.window_margin = Margin::same(10);
        style.spacing.menu_margin = Margin::same(6);
        style.spacing.indent = 14.0;
        style.spacing.interact_size = vec2(36.0, 22.0);
        style.spacing.slider_rail_height = 6.0;
        style.spacing.icon_width = 14.0;
        style.spacing.icon_width_inner = 8.0;
        style.spacing.icon_spacing = 5.0;
        style.spacing.scroll = ScrollStyle::thin();

        style
            .text_styles
            .insert(TextStyle::Small, FontId::new(10.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Body, FontId::new(12.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::new(12.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Heading, FontId::new(15.5, FontFamily::Proportional));
        style
            .text_styles
            .insert(TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace));
    });
}

/// Draw a compact rounded obsidian pill badge (e.g. `CUDA PTX`, `LIVE`, `TOR`, `VCP 212`).
pub fn pill_badge(ui: &mut egui::Ui, label: &str, bg: Color32, fg: Color32) {
    let border = Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 72);
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(label)
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .strong()
                    .color(fg),
            );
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
            ui.label(
                RichText::new(val)
                    .font(FontId::new(11.5, FontFamily::Monospace))
                    .strong()
                    .color(val_color),
            );
        });
    });
}

/// Standard elevated obsidian card frame used inside drawers and floating HUD panels.
pub fn card_frame() -> Frame {
    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
}

/// Compact uppercase section header for right-hand drawers and modals.
pub fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        RichText::new(title)
            .font(FontId::new(10.5, FontFamily::Proportional))
            .strong()
            .color(TEXT_MUTED),
    );
    ui.add_space(1.0);
}
