//! Obsidian glass surfaces, instrument controls, and radar telemetry.

use egui::emath::GuiRounding;
use egui::epaint::Shadow;
use egui::style::{HandleShape, ScrollStyle, Selection, TextCursorStyle, WidgetVisuals, Widgets};
use egui::vec2;
use egui::{
    Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, RichText, Stroke, StrokeKind,
    TextStyle, Visuals,
};

/// Opaque backing for radar and map viewports.
pub const BG_CANVAS: Color32 = Color32::from_rgb(5, 8, 14);
// Limit light from the map so even crimson warning text passes AA over white tiles.
pub const BG_PANEL: Color32 = Color32::from_rgba_unmultiplied_const(10, 15, 26, 240);
pub const BG_FAINT: Color32 = Color32::from_rgba_unmultiplied_const(12, 18, 31, 244);
pub const BG_HEADER: Color32 = Color32::from_rgba_unmultiplied_const(14, 21, 36, 246);
pub const BG_SURFACE: Color32 = BG_HEADER;
pub const BG_ELEVATED: Color32 = Color32::from_rgba_unmultiplied_const(17, 24, 42, 250);
pub const BG_CARD: Color32 = BG_ELEVATED;
pub const BG_HOVER: Color32 = Color32::from_rgba_unmultiplied_const(21, 28, 53, 254);
/// Cool cyan tint for pressed controls and persistent selections.
pub const BG_ACTIVE: Color32 = Color32::from_rgba_unmultiplied_const(8, 29, 49, 254);

pub const GLASS_BASE: Color32 = Color32::from_rgba_unmultiplied_const(9, 13, 22, 238);
pub const GLASS_ELEVATED: Color32 = Color32::from_rgba_unmultiplied_const(10, 15, 24, 240);
pub const GLASS_PILL: Color32 = Color32::from_rgba_unmultiplied_const(12, 18, 30, 244);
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
pub const TEXT_MUTED: Color32 = Color32::from_rgb(137, 154, 180);

/// Active tools and telemetry.
pub const ACCENT_PRIMARY: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_CYAN: Color32 = ACCENT_PRIMARY;
/// Live feeds, hardware acceleration, and healthy assimilation.
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);
pub const ACCENT_PHOSPHOR: Color32 = ACCENT_EMERALD;
pub const ACCENT_CUDA: Color32 = ACCENT_PHOSPHOR;
#[allow(dead_code, reason = "Semantic color for live feed indicators")]
pub const ACCENT_LIVE: Color32 = ACCENT_PHOSPHOR;
/// Simulation, severe thunderstorms, and assimilation in progress.
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_CRIMSON: Color32 = Color32::from_rgb(244, 63, 94);
/// Hail markers and overlays.
#[allow(dead_code, reason = "Reserved for hail overlays")]
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(175, 95, 248);
pub const ACCENT_WARN_TOR: Color32 = ACCENT_CRIMSON;
pub const ACCENT_WARN_SVR: Color32 = ACCENT_AMBER;
/// Flash Flood Warning accent (`#22C55E`).
pub const ACCENT_WARN_FFW: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
/// Special Marine Warning accent (`#FB923C`).
pub const ACCENT_WARN_SMW: Color32 = Color32::from_rgb(0xFB, 0x92, 0x3C);

pub const RADIUS_PILL: f32 = 10.0;
const RADIUS_POPUP: f32 = 8.0;
pub const RADIUS_CARD: f32 = 12.0;
pub const RADIUS_CHIP: f32 = 7.0;
pub const RADIUS_CONTROL: f32 = 6.0;
pub const SHADOW_ALPHA: u8 = 96;

/// Floating windows, menus and tooltips share the same rim and corner geometry.
pub fn glass_window_frame() -> Frame {
    Frame::new()
        .fill(GLASS_ELEVATED)
        .stroke(Stroke::new(1.0, GLASS_SPECULAR))
        .corner_radius(RADIUS_POPUP)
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
        .corner_radius(RADIUS_POPUP)
        .inner_margin(Margin::symmetric(8, 3))
}

fn fallback_fonts() -> egui::FontDefinitions {
    use egui::FontFamily::{Monospace, Proportional};

    let mut fonts = egui::FontDefinitions::default();
    // egui's proportional stack lacks U+2192. Its bundled monospace face has it.
    if let Some(mono) = fonts.families[&Monospace].first().cloned() {
        fonts.families.entry(Proportional).or_default().push(mono);
    }
    fonts
}

fn workstation_fonts() -> &'static egui::FontDefinitions {
    use std::sync::OnceLock;

    // Cache misses too. Cloned definitions share the font bytes across contexts.
    static FONTS: OnceLock<egui::FontDefinitions> = OnceLock::new();
    FONTS.get_or_init(|| {
        let fonts = fallback_fonts();
        #[cfg(windows)]
        let fonts = prepend_windows_fonts(fonts);
        fonts
    })
}

#[cfg(windows)]
fn windows_font_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into()))
        .join("Fonts")
}

#[cfg(windows)]
fn prepend_windows_fonts(mut fonts: egui::FontDefinitions) -> egui::FontDefinitions {
    use egui::{FontData, FontFamily};

    let dir = windows_font_dir();
    for (family, candidates) in [
        (
            FontFamily::Proportional,
            ["SegUIVar.ttf", "segoeui.ttf", "arial.ttf"],
        ),
        (
            FontFamily::Monospace,
            ["CascadiaMono.ttf", "CascadiaCode.ttf", "consola.ttf"],
        ),
    ] {
        for name in candidates {
            let Ok(bytes) = std::fs::read(dir.join(name)) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            fonts
                .font_data
                .insert(name.into(), FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(family)
                .or_default()
                .insert(0, name.into());
            break;
        }
    }
    fonts
}

/// Configure the global `egui::Context` for a dense radar workstation.
pub fn apply_radarscope_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_fonts(workstation_fonts().clone());

    let window = glass_window_frame();
    let mut visuals = Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = window.fill;
    visuals.window_stroke = window.stroke;
    visuals.window_corner_radius = window.corner_radius;
    // Hover tooltips use Frame::popup, which takes its radius from menus.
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
    // Match the compact shadow used by the colorbar's custom readout frame.
    visuals.popup_shadow = Shadow {
        offset: [0, 2],
        blur: 10,
        spread: 0,
        color: Color32::from_black_alpha(SHADOW_ALPHA),
    };

    let focus = Stroke::new(2.0, ACCENT_PRIMARY);
    visuals.selection = Selection {
        bg_fill: BG_ACTIVE,
        stroke: focus,
    };

    visuals.text_cursor = TextCursorStyle {
        stroke: focus,
        ..Default::default()
    };

    let widget = |fill, bg_stroke, width| WidgetVisuals {
        bg_fill: fill,
        weak_bg_fill: fill,
        bg_stroke,
        corner_radius: CornerRadius::from(RADIUS_CHIP),
        fg_stroke: Stroke::new(width, TEXT_PRIMARY),
        expansion: 0.0,
    };
    let subtle = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets = Widgets {
        noninteractive: widget(BG_PANEL, subtle, 1.0),
        inactive: widget(BG_SURFACE, subtle, 1.0),
        hovered: widget(
            BG_HOVER,
            Stroke::new(1.0, ACCENT_PRIMARY.gamma_multiply(0.45)),
            1.5,
        ),
        // egui also uses the active background stroke for keyboard focus.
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

        style.text_styles.extend([
            (TextStyle::Heading, FontId::proportional(17.0)),
            (TextStyle::Body, FontId::proportional(13.0)),
            (TextStyle::Button, FontId::proportional(12.5)),
            (TextStyle::Small, FontId::proportional(11.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ]);
    });
}

/// Legacy panel painter. A transparent fill preserves the chart or control underneath.
#[allow(dead_code, reason = "Compatibility painter for legacy panel layouts")]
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

/// Keep telemetry at a consistent size even in locally restyled panels.
pub fn mono_readout(text: impl Into<String>, color: Color32) -> egui::RichText {
    RichText::new(text).monospace().size(12.0).color(color)
}

/// A six-point square status lamp with a matching, readable text indicator.
#[allow(dead_code, reason = "Reusable status indicator for telemetry panels")]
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
        .corner_radius(RADIUS_PILL)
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
                .font(FontId::proportional(11.5))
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
#[allow(dead_code, reason = "Shared compact heading for drawers and modals")]
pub fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.label(mono_readout(title, TEXT_SECONDARY).size(11.0).strong());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visual_qa::wcag_contrast_ratio;

    #[test]
    fn canvas_and_glass_contrast_reference_values() {
        // Reference ratios for opaque canvas and glass composited over that canvas.
        for (name, ink, canvas, glass) in [
            ("TEXT_PRIMARY", TEXT_PRIMARY, 18.299309, 17.757653),
            ("TEXT_SECONDARY", TEXT_SECONDARY, 13.502511, 13.102839),
            ("TEXT_MUTED", TEXT_MUTED, 7.011722, 6.804176),
            ("ACCENT_CYAN", ACCENT_CYAN, 9.357895, 9.080903),
            ("ACCENT_AMBER", ACCENT_AMBER, 9.334_43, 9.058133),
            ("ACCENT_EMERALD", ACCENT_EMERALD, 7.903003, 7.669076),
            ("ACCENT_CRIMSON", ACCENT_CRIMSON, 5.459764, 5.298156),
            ("ACCENT_VIOLET", ACCENT_VIOLET, 5.551299, 5.386981),
            ("ACCENT_WARN_FFW", ACCENT_WARN_FFW, 8.798001, 8.537582),
            ("ACCENT_WARN_SMW", ACCENT_WARN_SMW, 8.857666, 8.595481),
        ] {
            for (surface, bg, expected) in [
                ("BG_CANVAS", BG_CANVAS, canvas),
                ("GLASS_BASE", GLASS_BASE, glass),
            ] {
                let ratio = wcag_contrast_ratio(ink, bg);
                assert!(
                    (ratio - expected).abs() < 1e-5,
                    "{name} on {surface} expected {expected}:1, got {ratio}:1"
                );
            }
        }
    }

    #[test]
    fn wcag_2_1_contrast_matrix() {
        // Include aliases independently so changing one cannot bypass the AA check.
        let inks = [
            ("TEXT_PRIMARY", TEXT_PRIMARY),
            ("TEXT_SECONDARY", TEXT_SECONDARY),
            ("TEXT_MUTED", TEXT_MUTED),
            ("ACCENT_PRIMARY", ACCENT_PRIMARY),
            ("ACCENT_CYAN", ACCENT_CYAN),
            ("ACCENT_EMERALD", ACCENT_EMERALD),
            ("ACCENT_PHOSPHOR", ACCENT_PHOSPHOR),
            ("ACCENT_CUDA", ACCENT_CUDA),
            ("ACCENT_LIVE", ACCENT_LIVE),
            ("ACCENT_AMBER", ACCENT_AMBER),
            ("ACCENT_CRIMSON", ACCENT_CRIMSON),
            ("ACCENT_VIOLET", ACCENT_VIOLET),
            ("ACCENT_WARN_TOR", ACCENT_WARN_TOR),
            ("ACCENT_WARN_SVR", ACCENT_WARN_SVR),
            ("ACCENT_WARN_FFW", ACCENT_WARN_FFW),
            ("ACCENT_WARN_SMW", ACCENT_WARN_SMW),
        ];
        // Rims, reflections and shadows are decorative strokes, not text backings.
        let surfaces = [
            ("BG_CANVAS", BG_CANVAS),
            ("BG_PANEL", BG_PANEL),
            ("BG_FAINT", BG_FAINT),
            ("BG_HEADER", BG_HEADER),
            ("BG_SURFACE", BG_SURFACE),
            ("BG_ELEVATED", BG_ELEVATED),
            ("BG_CARD", BG_CARD),
            ("BG_HOVER", BG_HOVER),
            ("BG_ACTIVE", BG_ACTIVE),
            ("GLASS_BASE", GLASS_BASE),
            ("GLASS_ELEVATED", GLASS_ELEVATED),
            ("GLASS_PILL", GLASS_PILL),
        ];
        // White is the brightest possible tile behind a translucent surface.
        for (backing, tile) in [("canvas", BG_CANVAS), ("white", Color32::WHITE)] {
            let mut lowest = (f32::INFINITY, "", "");
            for (surface, fill) in surfaces {
                let bg = tile.blend(fill);
                for (name, ink) in inks {
                    let ratio = wcag_contrast_ratio(ink, bg);
                    let floor = match ink {
                        TEXT_PRIMARY | TEXT_SECONDARY => 7.0,
                        _ => 4.5,
                    };
                    assert!(
                        ratio >= floor,
                        "{name} on {surface} over {backing} has contrast {ratio}:1"
                    );
                    if ratio < lowest.0 {
                        lowest = (ratio, name, surface);
                    }
                }
            }
            let (ratio, name, surface) = lowest;
            println!("Minimum over {backing}: {name} on {surface} = {ratio}:1");
        }
    }

    #[cfg(windows)]
    #[test]
    fn installed_windows_fonts_take_priority() {
        use egui::FontFamily::{Monospace, Proportional};

        let fonts = workstation_fonts();
        for (family, name) in [
            (Proportional, "SegUIVar.ttf"),
            (Monospace, "CascadiaMono.ttf"),
        ] {
            if let Ok(bytes) = std::fs::read(windows_font_dir().join(name))
                && !bytes.is_empty()
            {
                assert_eq!(fonts.families[&family][0], name);
                assert_eq!(fonts.font_data[name].font.as_ref(), bytes);
            }
        }
    }

    #[test]
    fn workstation_typography_preserves_telemetry_glyphs_and_fallbacks() {
        let ctx = egui::Context::default();
        apply_radarscope_theme(&ctx);
        let style = ctx.global_style();
        for (role, font) in [
            (TextStyle::Heading, FontId::proportional(17.0)),
            (TextStyle::Body, FontId::proportional(13.0)),
            (TextStyle::Button, FontId::proportional(12.5)),
            (TextStyle::Small, FontId::proportional(11.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ] {
            assert_eq!(style.text_styles[&role], font);
        }

        let defaults = fallback_fonts();
        let check_fonts = |expected: &egui::FontDefinitions| {
            let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                ui.fonts_mut(|fonts| {
                    assert_eq!(fonts.definitions().families, expected.families);
                    for role in [TextStyle::Body, TextStyle::Monospace] {
                        let font = &style.text_styles[&role];
                        let names = &fonts.definitions().families[&font.family];
                        assert!(names.ends_with(&defaults.families[&font.family]));
                        for glyph in "−12° · 65 dBZ → Δ".chars() {
                            assert!(fonts.has_glyph(font, glyph), "{role:?} missing {glyph:?}");
                        }
                    }
                    let mono = &style.text_styles[&TextStyle::Monospace];
                    assert_eq!(fonts.glyph_width(mono, '1'), fonts.glyph_width(mono, '8'));
                });
            });
        };
        let cached = workstation_fonts();
        assert!(std::ptr::eq(cached, workstation_fonts()));
        check_fonts(cached);
        ctx.set_fonts(defaults.clone());
        check_fonts(&defaults);
    }

    #[test]
    fn workstation_uses_glass_frames_and_rounded_controls() {
        let ctx = egui::Context::default();
        apply_radarscope_theme(&ctx);
        let style = ctx.global_style();
        let visuals = &style.visuals;
        assert_eq!(Frame::window(&style), glass_window_frame());
        let popup = Frame::popup(&style);
        assert_eq!(popup, Frame::menu(&style));
        assert_eq!(popup.corner_radius, CornerRadius::same(8));
        assert_eq!(visuals.window_corner_radius, popup.corner_radius);
        assert_eq!(glass_pill_frame().corner_radius, popup.corner_radius);
        assert_eq!(popup.fill, Color32::from_rgba_unmultiplied(10, 15, 24, 240));
        assert_eq!(popup.stroke, Stroke::new(1.0, GLASS_SPECULAR));
        assert_eq!(popup.shadow, visuals.popup_shadow);
        assert!(visuals.window_shadow.blur > 0 && visuals.popup_shadow.blur > 0);
        assert_eq!(card_frame().corner_radius, CornerRadius::same(12));
        assert_eq!(card_frame().fill, BG_ELEVATED);
        assert_eq!(glass_pill_frame().fill, GLASS_PILL);
        for frame in [glass_pill_frame(), card_frame()] {
            assert_eq!(frame.stroke, Stroke::new(1.0, GLASS_RIM));
        }
        assert_eq!(style.spacing.item_spacing, vec2(8.0, 6.0));
        assert_eq!(style.spacing.button_padding, vec2(10.0, 5.0));
        assert!(style.spacing.scroll.floating);
        assert_eq!(style.spacing.scroll.allocated_width(), 0.0);
        assert_eq!(visuals.selection.stroke, Stroke::new(2.0, ACCENT_PRIMARY));
        let widgets = &visuals.widgets;
        assert_eq!(widgets.active.bg_stroke, visuals.selection.stroke);
        assert_eq!(widgets.open.bg_stroke, visuals.selection.stroke);
        for widget in [&widgets.noninteractive, &widgets.inactive, &widgets.hovered] {
            assert_eq!(widget.bg_stroke.width, 1.0);
        }
        for widget in [
            &widgets.noninteractive,
            &widgets.inactive,
            &widgets.hovered,
            &widgets.active,
            &widgets.open,
        ] {
            assert_eq!(widget.corner_radius, CornerRadius::same(7));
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
