//! Headless checks on egui paint output, before tessellation discards text and shape data.

use crate::theme::{BG_CANVAS, GLASS_BASE};
use egui::{Color32, FullOutput, Mesh, Pos2, Rect, Shape, epaint::TextShape};

/// WCAG relative luminance of the unassociated sRGB channels.
pub fn relative_luminance(c: Color32) -> f32 {
    fn linear(channel: u8) -> f32 {
        let s = f32::from(channel) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }

    let [r, g, b, _] = c.to_srgba_unmultiplied();
    0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
}

/// Source-over in egui's premultiplied sRGBA representation, including output alpha.
pub fn composite_over(fg: Color32, bg: Color32) -> Color32 {
    bg.blend(fg)
}

/// Symmetric WCAG 2.1 contrast of two sRGB colors. For layered ink use
/// [`wcag_contrast_ratio`] to composite the colors before comparing them.
pub fn contrast_ratio(a: Color32, b: Color32) -> f32 {
    // Keep the offset and division in f64 so white on black rounds to exactly 21.
    let a = f64::from(relative_luminance(a));
    let b = f64::from(relative_luminance(b));
    ((a.max(b) + 0.05) / (a.min(b) + 0.05)) as f32
}

/// WCAG 2.1 contrast after painting the background on the canvas and the ink on top.
pub fn wcag_contrast_ratio(fg: Color32, bg: Color32) -> f32 {
    let surface = composite_over(bg, BG_CANVAS);
    contrast_ratio(composite_over(fg, surface), surface)
}

#[derive(Clone, Debug, Default)]
pub struct VisualQaReport {
    /// Includes group nodes and their children.
    pub shapes_checked: usize,
    pub text_shapes_checked: usize,
    /// Any screen overflow or more than two points of local clipping.
    pub clipped_or_offscreen_texts: Vec<String>,
    /// Small local overhangs from glyph bearings or pixel snapping, reported
    /// separately so strict callers can check every edge.
    pub local_clip_overhangs: Vec<String>,
    pub non_ascii_emoji_found: Vec<String>,
    /// One finding per invalid shape or clip rectangle.
    pub non_finite_geometry_count: usize,
    /// One finding per inverted clip, shape, or text layout, including nested rows.
    pub negative_size_count: usize,
    /// Lowest rendered glyph contrast against the reference glass, or zero for no ink.
    pub min_glass_text_contrast: f32,
}

/// Check the original ink bounds before screen or local clipping can hide overflow.
pub fn audit_egui_output(output: &FullOutput, screen: Rect) -> VisualQaReport {
    let mut report = VisualQaReport::default();
    for clipped in &output.shapes {
        if !clipped.clip_rect.is_finite() {
            report.non_finite_geometry_count += 1;
        } else if clipped.clip_rect.is_negative() {
            report.negative_size_count += 1;
        }
        report.check_shape(&clipped.shape, screen, clipped.clip_rect);
    }
    report
}

fn finite_path(points: &[Pos2], width: f32) -> bool {
    width.is_finite() && points.iter().all(|p| p.is_finite())
}

fn finite_mesh(mesh: &Mesh) -> bool {
    mesh.vertices
        .iter()
        .all(|v| v.pos.is_finite() && v.uv.is_finite())
}

fn finite_rect(rect: Rect) -> bool {
    // Subtracting two finite endpoints can still overflow.
    rect.is_finite() && rect.size().is_finite()
}

fn finite_text(text: &TextShape) -> bool {
    let galley = &text.galley;
    text.pos.is_finite()
        && text.angle.is_finite()
        && text.opacity_factor.is_finite()
        && text.underline.width.is_finite()
        && finite_rect(galley.rect)
        && galley.intrinsic_size().is_finite()
        && galley.pixels_per_point.is_finite()
        && galley.job.first_row_min_height.is_finite()
        // egui uses Rect::NOTHING for empty rows and whitespace-only galleys.
        && (finite_rect(galley.mesh_bounds)
            || (galley.num_vertices == 0 && galley.mesh_bounds == Rect::NOTHING))
        && galley.job.sections.iter().all(|section| {
            let format = &section.format;
            section.leading_space.is_finite()
                && format.font_id.size.is_finite()
                && format.extra_letter_spacing.is_finite()
                && format.line_height.is_none_or(f32::is_finite)
                && format.expand_bg.is_finite()
                && format.underline.width.is_finite()
                && format.strikethrough.width.is_finite()
        })
        && galley.rows.iter().all(|row| {
            let visuals = &row.visuals;
            row.pos.is_finite()
                && row.size.is_finite()
                && (finite_rect(visuals.mesh_bounds)
                    || (visuals.mesh.vertices.is_empty() && visuals.mesh_bounds == Rect::NOTHING))
                && finite_mesh(&visuals.mesh)
                && row.glyphs.iter().all(|g| {
                    g.pos.is_finite()
                        && g.size().is_finite()
                        && g.font_ascent.is_finite()
                        && g.font_height.is_finite()
                        && g.font_face_ascent.is_finite()
                        && g.font_face_height.is_finite()
                        && g.uv_rect.offset.is_finite()
                        && g.uv_rect.size.is_finite()
                })
        })
}

fn restricted_emoji(c: char) -> bool {
    matches!(c as u32,
        // The HUD excludes these entire symbol and pictograph ranges.
        0x2600..=0x27BF | 0x1F300..=0x1FAFF |
        // Other default emoji (Unicode 17 Emoji_Presentation), including flags.
        0x231A..=0x231B | 0x23E9..=0x23EC | 0x23F0 | 0x23F3 | 0x25FD..=0x25FE |
        0x2B1B..=0x2B1C | 0x2B50 | 0x2B55 | 0x1F004 | 0x1F0CF | 0x1F18E |
        0x1F191..=0x1F19A | 0x1F1E6..=0x1F1FF | 0x1F201 | 0x1F21A | 0x1F22F |
        0x1F232..=0x1F236 | 0x1F238..=0x1F23A | 0x1F250..=0x1F251 |
        // Keycaps and explicit emoji presentation, without banning plain digits.
        0x20E3 | 0xFE0F)
}

impl VisualQaReport {
    fn check_shape(&mut self, shape: &Shape, screen: Rect, clip: Rect) {
        self.shapes_checked += 1;
        // Inspect inputs directly. Computing a bounding box can mask NaN control points.
        let finite = match shape {
            Shape::Noop => true,
            Shape::Vec(children) => {
                for child in children {
                    self.check_shape(child, screen, clip);
                }
                return;
            }
            Shape::Circle(c) => {
                c.center.is_finite() && c.radius.is_finite() && c.stroke.width.is_finite()
            }
            Shape::Ellipse(e) => {
                e.center.is_finite()
                    && e.radius.is_finite()
                    && e.angle.is_finite()
                    && e.stroke.width.is_finite()
            }
            Shape::LineSegment { points, stroke } => finite_path(points, stroke.width),
            Shape::Path(p) => finite_path(&p.points, p.stroke.width),
            Shape::QuadraticBezier(b) => finite_path(&b.points, b.stroke.width),
            Shape::CubicBezier(b) => finite_path(&b.points, b.stroke.width),
            Shape::Rect(r) => {
                // CornerRadius stores four u8 values.
                if r.rect.is_negative() {
                    self.negative_size_count += 1;
                }
                r.rect.is_finite()
                    && r.angle.is_finite()
                    && r.blur_width.is_finite()
                    && r.stroke.width.is_finite()
                    && r.brush.as_ref().is_none_or(|brush| brush.uv.is_finite())
            }
            Shape::Mesh(mesh) => finite_mesh(mesh),
            Shape::Callback(callback) => {
                if callback.rect.is_negative() {
                    self.negative_size_count += 1;
                }
                callback.rect.is_finite()
            }
            Shape::Text(text) => self.check_text(text, screen, clip),
        };
        if !finite {
            self.non_finite_geometry_count += 1;
        }
    }

    fn check_text(&mut self, text: &TextShape, screen: Rect, clip: Rect) -> bool {
        self.text_shapes_checked += 1;
        let label = text.galley.text();
        // Layout can insert its own overflow character when truncating a label.
        if label.chars().any(restricted_emoji)
            || text
                .galley
                .rows
                .iter()
                .any(|row| row.glyphs.iter().any(|g| restricted_emoji(g.chr)))
        {
            self.non_ascii_emoji_found.push(label.to_owned());
        }

        let finite = finite_text(text);
        let galley = &text.galley;
        let inverted = |rect: Rect| rect != Rect::NOTHING && rect.is_negative();
        if galley.rect.is_negative()
            || inverted(galley.mesh_bounds)
            || galley.intrinsic_size().min_elem() < 0.0
            || galley.rows.iter().any(|row| {
                row.size.min_elem() < 0.0
                    || inverted(row.visuals.mesh_bounds)
                    || row
                        .glyphs
                        .iter()
                        .any(|g| g.size().min_elem() < 0.0 || g.uv_rect.size.min_elem() < 0.0)
            })
        {
            self.negative_size_count += 1;
            return finite;
        }
        if !text.opacity_factor.is_finite() || text.opacity_factor <= 0.0 {
            return finite;
        }

        // Match egui's glyph color precedence. Background and decoration vertices
        // share the row mesh but must never contribute to text contrast.
        let rotation = egui::emath::Rot2::from_angle(text.angle);
        let mut rect = Rect::NOTHING;
        let mut previous = Color32::TRANSPARENT;
        for row in &text.galley.rows {
            let visuals = &row.visuals;
            for (i, vertex) in visuals.mesh.vertices.iter().enumerate() {
                if !visuals.glyph_vertex_range.contains(&i) {
                    continue;
                }
                let color = match text.override_text_color {
                    Some(color) => color,
                    None if vertex.color == Color32::PLACEHOLDER => text.fallback_color,
                    None => vertex.color,
                };
                let ink = color.gamma_multiply(text.opacity_factor.min(1.0));
                // Zero alpha with nonzero RGB is visible additive ink in egui.
                if ink == Color32::TRANSPARENT {
                    continue;
                }
                // Build bounds in galley space before translating to screen
                // coordinates, matching egui's rounding at fractional scales.
                // Rotating individual vertices excludes empty galley corners.
                let point = (rotation * (row.pos.to_vec2() + vertex.pos.to_vec2())).to_pos2();
                if !point.is_finite() {
                    return false;
                }
                rect.extend_with(point);
                if ink == previous {
                    continue;
                }
                previous = ink;
                let ratio = wcag_contrast_ratio(ink, GLASS_BASE);
                if self.min_glass_text_contrast == 0.0 || ratio < self.min_glass_text_contrast {
                    self.min_glass_text_contrast = ratio;
                }
            }
        }
        if finite && rect != Rect::NOTHING {
            let rect = rect.translate(text.pos.to_vec2());
            if !finite_rect(rect) {
                return false;
            }
            if !screen.contains_rect(rect) || !clip.expand(2.0).contains_rect(rect) {
                self.clipped_or_offscreen_texts.push(label.to_owned());
            } else if !clip.contains_rect(rect) {
                self.local_clip_overhangs.push(label.to_owned());
            }
        }
        finite
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{self, ACCENT_CYAN, TEXT_PRIMARY};
    use crate::ui_kit;
    use egui::{Context, FontId, RawInput, Stroke, epaint::ClippedShape, pos2};

    const SCREEN: Rect = Rect::from_min_max(Pos2::ZERO, pos2(640.0, 360.0));

    fn frame(draw: impl FnMut(&mut egui::Ui)) -> FullOutput {
        let input = RawInput {
            screen_rect: Some(SCREEN),
            ..Default::default()
        };
        Context::default().run_ui(input, draw)
    }

    fn label(ui: &egui::Ui, value: &str, pos: Pos2) -> TextShape {
        let galley = ui.painter().layout_no_wrap(
            value.to_owned(),
            FontId::monospace(14.0),
            Color32::PLACEHOLDER,
        );
        TextShape::new(pos, galley, TEXT_PRIMARY)
    }

    #[test]
    fn contrast_is_symmetric_and_primary_ink_clears_twelve_to_one() {
        assert_eq!(contrast_ratio(Color32::BLACK, Color32::WHITE), 21.0);
        assert_eq!(contrast_ratio(Color32::WHITE, Color32::BLACK), 21.0);
        for color in [Color32::BLACK, TEXT_PRIMARY, GLASS_BASE, ACCENT_CYAN] {
            assert_eq!(contrast_ratio(color, color), 1.0);
        }
        assert!(contrast_ratio(GLASS_BASE, TEXT_PRIMARY) >= 12.0);
        assert!(wcag_contrast_ratio(TEXT_PRIMARY, GLASS_BASE) >= 12.0);
    }

    #[test]
    fn wcag_reference_values_and_glass_tokens() {
        assert_eq!(relative_luminance(Color32::BLACK), 0.0);
        assert_eq!(relative_luminance(Color32::WHITE), 1.0);
        assert_eq!(relative_luminance(Color32::RED), 0.2126);
        for (gray, expected) in [(10, 0.00303527), (11, 0.00334654), (128, 0.2158605)] {
            assert!((relative_luminance(Color32::from_gray(gray)) - expected).abs() < 1e-7);
        }
        assert_eq!(wcag_contrast_ratio(Color32::WHITE, Color32::BLACK), 21.0);
        assert_eq!(wcag_contrast_ratio(Color32::BLACK, Color32::WHITE), 21.0);
        assert_eq!(wcag_contrast_ratio(Color32::TRANSPARENT, GLASS_BASE), 1.0);
        assert!(wcag_contrast_ratio(ACCENT_CYAN, GLASS_BASE) >= 7.0);
    }

    #[test]
    fn source_over_preserves_premultiplied_channels_and_alpha() {
        let red = Color32::from_rgba_premultiplied(128, 0, 0, 128);
        let blue = Color32::from_rgba_premultiplied(0, 0, 128, 128);
        assert_eq!(composite_over(Color32::TRANSPARENT, blue), blue);
        assert_eq!(composite_over(red, Color32::TRANSPARENT), red);
        assert_eq!(composite_over(TEXT_PRIMARY, red), TEXT_PRIMARY);
        assert_eq!(
            composite_over(red, blue),
            Color32::from_rgba_premultiplied(128, 0, 64, 192)
        );
        assert_eq!(BG_CANVAS, Color32::from_rgb(5, 8, 14));
        assert_eq!(
            composite_over(GLASS_BASE, BG_CANVAS),
            Color32::from_rgb(8, 13, 22)
        );
    }

    #[test]
    fn catches_non_finite_inputs_inside_nested_groups() {
        let mut mesh = Mesh::default();
        mesh.colored_vertex(Pos2::ZERO, TEXT_PRIMARY);
        mesh.vertices[0].uv.x = f32::NAN;
        let invalid = Rect::from_min_max(pos2(f32::NAN, 0.0), SCREEN.max);
        let output = FullOutput {
            shapes: vec![
                ClippedShape {
                    clip_rect: SCREEN,
                    shape: Shape::Vec(vec![
                        Shape::rect_filled(invalid, 0, GLASS_BASE),
                        Shape::Vec(vec![
                            Shape::circle_filled(Pos2::ZERO, f32::INFINITY, ACCENT_CYAN),
                            Shape::line_segment(
                                [SCREEN.min, SCREEN.max],
                                Stroke::new(f32::NEG_INFINITY, TEXT_PRIMARY),
                            ),
                            mesh.into(),
                        ]),
                    ]),
                },
                ClippedShape {
                    clip_rect: invalid,
                    shape: Shape::Noop,
                },
            ],
            ..Default::default()
        };
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.shapes_checked, 7);
        assert_eq!(report.non_finite_geometry_count, 5);
        assert_eq!(report.text_shapes_checked, 0);
        assert_eq!(report.min_glass_text_contrast, 0.0);
    }

    #[test]
    fn rejects_nan_strokes_even_on_transparent_shapes() {
        use egui::epaint::{CubicBezierShape, PathStroke, QuadraticBezierShape};

        let stroke = Stroke::new(f32::NAN, Color32::TRANSPARENT);
        let output = frame(|ui| {
            let p = SCREEN.center();
            // Converting an empty Stroke to PathStroke would discard its width.
            let path = PathStroke::new(f32::NAN, Color32::TRANSPARENT);
            ui.painter().add(Shape::Vec(vec![
                Shape::circle_stroke(p, 5.0, stroke),
                Shape::ellipse_stroke(p, egui::vec2(2.0, 3.0), stroke),
                Shape::rect_stroke(SCREEN, 0, stroke, egui::StrokeKind::Inside),
                Shape::line_segment([SCREEN.min, p], stroke),
                Shape::line(vec![SCREEN.min, p, SCREEN.max], path.clone()),
                QuadraticBezierShape::from_points_stroke(
                    [SCREEN.min, p, SCREEN.max],
                    false,
                    Color32::TRANSPARENT,
                    path.clone(),
                )
                .into(),
                CubicBezierShape::from_points_stroke(
                    [
                        SCREEN.min,
                        SCREEN.right_top(),
                        SCREEN.left_bottom(),
                        SCREEN.max,
                    ],
                    false,
                    Color32::TRANSPARENT,
                    path,
                )
                .into(),
                label(ui, "hidden", p)
                    .with_underline(stroke)
                    .with_opacity_factor(0.0)
                    .into(),
            ]));
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.non_finite_geometry_count, 8);
        assert_eq!(report.min_glass_text_contrast, 0.0);
    }

    #[test]
    fn invalid_text_geometry_is_counted_once_per_shape() {
        use std::sync::Arc;

        let output = frame(|ui| {
            let mut text = label(ui, "mesh", pos2(20.0, 20.0));
            let galley = Arc::make_mut(&mut text.galley);
            let row = Arc::make_mut(&mut galley.rows[0].row);
            row.visuals.mesh.vertices[0].pos.x = f32::NAN;
            row.visuals.mesh.vertices[1].uv.y = f32::INFINITY;
            ui.painter().add(text);
            ui.painter().add(
                label(ui, "stroke", pos2(20.0, 40.0))
                    .with_underline(Stroke::new(f32::INFINITY, TEXT_PRIMARY)),
            );
            ui.painter()
                .add(label(ui, "opacity", pos2(20.0, 60.0)).with_opacity_factor(f32::NAN));
            ui.painter()
                .add(label(ui, "origin", pos2(f32::NAN, f32::INFINITY)));
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.text_shapes_checked, 4);
        assert_eq!(report.non_finite_geometry_count, 4);
    }

    #[test]
    fn detects_inverted_layout_and_mesh_bounds_before_rotation() {
        use std::sync::Arc;

        let output = frame(|ui| {
            let mut layout = label(ui, "layout", pos2(20.0, 20.0));
            let galley = Arc::make_mut(&mut layout.galley);
            galley.rect.max.x = galley.rect.min.x - 1.0;
            ui.painter().add(layout);

            let mut mesh = label(ui, "mesh", pos2(20.0, 40.0));
            let galley = Arc::make_mut(&mut mesh.galley);
            galley.mesh_bounds.max.y = galley.mesh_bounds.min.y - 1.0;
            Arc::make_mut(&mut galley.rows[0].row).size.x = -1.0;
            ui.painter().add(mesh);
            ui.painter().add(label(ui, "   ", SCREEN.max));
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.negative_size_count, 2);
        assert_eq!(report.non_finite_geometry_count, 0);
        assert!(report.clipped_or_offscreen_texts.is_empty());
    }

    #[test]
    fn detects_one_pixel_overflow_on_each_screen_edge() {
        let output = frame(|ui| {
            for name in ["left", "top", "right", "bottom", "flush"] {
                let mut text = label(ui, name, SCREEN.center());
                let ink = text.visual_bounding_rect();
                match name {
                    "left" => text.pos.x += SCREEN.left() - ink.left() - 1.0,
                    "top" => text.pos.y += SCREEN.top() - ink.top() - 1.0,
                    "right" => text.pos.x += SCREEN.right() - ink.right() + 1.0,
                    "bottom" => text.pos.y += SCREEN.bottom() - ink.bottom() + 1.0,
                    _ => text.pos.x += SCREEN.right() - ink.right(),
                }
                ui.painter().add(text);
            }
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(
            report.clipped_or_offscreen_texts,
            ["left", "top", "right", "bottom"]
        );
    }

    #[test]
    fn reports_offscreen_rotated_and_locally_clipped_ink() {
        let output = frame(|ui| {
            let painter = ui.painter();
            let local = SCREEN.shrink(20.0);
            for (name, overflow) in [("overhang", 2.0), ("overrun", 2.5)] {
                let mut text = label(ui, name, pos2(0.0, 24.0));
                text.pos.x = local.right() + overflow - text.visual_bounding_rect().right();
                painter.with_clip_rect(local).add(text);
            }
            painter.add(label(ui, "outside", pos2(-200.0, 30.0)));
            painter.add(
                label(ui, "rotated", pos2(30.0, 350.0)).with_angle(std::f32::consts::FRAC_PI_2),
            );
            painter
                .with_clip_rect(Rect::from_min_max(Pos2::ZERO, pos2(50.0, 100.0)))
                .add(label(ui, "clipped", pos2(40.0, 40.0)));
            painter.add(label(ui, "hidden", SCREEN.max).with_opacity_factor(0.0));
            painter.add(label(ui, "   ", SCREEN.max));
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.non_finite_geometry_count, 0);
        assert_eq!(report.local_clip_overhangs, ["overhang"]);
        assert_eq!(
            report.clipped_or_offscreen_texts,
            ["overrun", "outside", "rotated", "clipped"]
        );
    }

    #[test]
    fn rotated_multiline_clipping_ignores_empty_corners_but_catches_cut_glyphs() {
        let output = frame(|ui| {
            for (value, cut) in [("long row\ni", 5.0), ("long row\nj", 22.0)] {
                let text =
                    label(ui, value, SCREEN.center()).with_angle(std::f32::consts::FRAC_PI_4);
                let mut clip = SCREEN;
                clip.max.y = text.visual_bounding_rect().bottom() - cut;
                ui.painter().with_clip_rect(clip).add(text);
            }
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.clipped_or_offscreen_texts, ["long row\nj"]);
        assert!(report.local_clip_overhangs.is_empty());
    }

    #[test]
    fn invisible_glyphs_do_not_affect_contrast_or_clipping() {
        let output = frame(|ui| {
            let mut hidden = label(ui, "fallback", SCREEN.max);
            hidden.fallback_color = Color32::TRANSPARENT;
            ui.painter().add(hidden);
            ui.painter().add(
                label(ui, "override", SCREEN.max).with_override_text_color(Color32::TRANSPARENT),
            );
            ui.painter()
                .add(label(ui, "rounded", SCREEN.max).with_opacity_factor(0.001));

            let mut job = egui::text::LayoutJob::default();
            for (value, color) in [
                ("OK", TEXT_PRIMARY),
                ("hidden suffix", Color32::TRANSPARENT),
            ] {
                job.append(
                    value,
                    0.0,
                    egui::TextFormat {
                        color,
                        ..Default::default()
                    },
                );
            }
            let text = TextShape::new(
                pos2(SCREEN.right() - 30.0, 20.0),
                ui.painter().layout_job(job),
                Color32::BLACK,
            );
            assert!(text.visual_bounding_rect().right() > SCREEN.right());
            ui.painter().add(text);
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.text_shapes_checked, 4);
        assert!(report.clipped_or_offscreen_texts.is_empty(), "{report:?}");
        assert!(report.local_clip_overhangs.is_empty());
        assert_eq!(
            report.min_glass_text_contrast,
            wcag_contrast_ratio(TEXT_PRIMARY, GLASS_BASE)
        );
    }

    #[test]
    fn detects_restricted_emoji_without_rejecting_units_or_ordinary_arrows() {
        let codes = [
            0x2600, 0x27BF, 0x1F300, 0x1FAFF, 0x1F1E6, 0x1F1FF, 0x20E3, 0xFE0F, 0x231A, 0x23F3,
            0x25FD, 0x2B50, 0x1F004, 0x1F0CF, 0x1F191, 0x1F251,
        ];
        let labels = codes.map(|code| format!("status {}", char::from_u32(code).unwrap()));
        let output = frame(|ui| {
            let mut children =
                vec![label(ui, "20 \u{b0}C \u{2192} m\u{b2}", pos2(40.0, 40.0)).into()];
            for value in &labels {
                children.push(label(ui, value, pos2(40.0, 60.0)).into());
            }
            ui.painter().add(Shape::Vec(children));
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(report.text_shapes_checked, labels.len() + 1);
        assert_eq!(report.non_ascii_emoji_found, labels);
    }

    #[test]
    fn contrast_tracks_the_weakest_glyph_run_and_ignores_backgrounds() {
        let output = frame(|ui| {
            let mut job = egui::text::LayoutJob::default();
            for (value, color) in [("Tilt ", TEXT_PRIMARY), ("0.5", ACCENT_CYAN)] {
                job.append(
                    value,
                    0.0,
                    egui::TextFormat {
                        color,
                        background: Color32::BLACK,
                        ..Default::default()
                    },
                );
            }
            let galley = ui.painter().layout_job(job);
            ui.painter()
                .add(TextShape::new(pos2(20.0, 20.0), galley, Color32::BLACK));
        });
        let report = audit_egui_output(&output, SCREEN);
        assert_eq!(
            report.min_glass_text_contrast,
            wcag_contrast_ratio(ACCENT_CYAN, GLASS_BASE)
        );
    }

    #[test]
    fn contrast_resolves_fallback_and_override_before_applying_opacity() {
        for (color, expected) in [(None, TEXT_PRIMARY), (Some(ACCENT_CYAN), ACCENT_CYAN)] {
            let output = frame(|ui| {
                let mut text = label(ui, "reading", pos2(20.0, 40.0));
                text.override_text_color = color;
                ui.painter().add(text.with_opacity_factor(0.5));
            });
            let report = audit_egui_output(&output, SCREEN);
            assert_eq!(
                report.min_glass_text_contrast,
                wcag_contrast_ratio(expected.gamma_multiply(0.5), GLASS_BASE)
            );
        }
    }

    #[test]
    fn minimized_hud_keeps_geometry_finite_and_preserves_palette_input() {
        use crate::command_palette::{CommandPaletteState, draw_command_palette};
        use crate::onboarding::{OnboardingState, draw_hint_ribbon};

        let ctx = Context::default();
        theme::apply_radarscope_theme(&ctx);
        let mut hints = OnboardingState::default();
        for query in [String::new(), "İ".repeat(4096)] {
            let mut palette = CommandPaletteState {
                open: true,
                query: query.clone(),
                selected_idx: usize::MAX,
                ..Default::default()
            };
            let input = RawInput {
                screen_rect: Some(Rect::ZERO),
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                theme::draw_bevel_rect(ui.painter(), Rect::ZERO, BG_CANVAS, false);
                ui_kit::paint_glass_panel(ui.painter(), Rect::ZERO, theme::RADIUS_CARD, true);
                assert_eq!(draw_hint_ribbon(ui.ctx(), &mut hints), None);
                assert_eq!(draw_command_palette(ui.ctx(), &mut palette), None);
            });
            let report = audit_egui_output(&output, Rect::ZERO);
            assert_eq!(report.non_finite_geometry_count, 0, "{report:?}");
            assert_eq!(palette.selected_idx, 0);
            assert_eq!(palette.query, query);
            assert!(palette.open);
        }
    }

    #[test]
    fn obsidian_glass_hud_passes_the_audit() {
        let output = frame(|ui| {
            ui.painter().rect_filled(SCREEN, 0, BG_CANVAS);
            ui_kit::paint_glass_panel(ui.painter(), SCREEN.shrink(10.0), theme::RADIUS_CARD, false);
            egui::Frame::NONE.inner_margin(24).show(ui, |ui| {
                ui_kit::section_eyebrow(ui, "Radar telemetry");
                theme::tactical_led(ui, ACCENT_CYAN, "LIVE");
                theme::pill_badge(ui, "KTLX", GLASS_BASE, TEXT_PRIMARY);
                ui_kit::telemetry_chip(ui, "Range", "120 km", ACCENT_CYAN);
            });
        });
        let report = audit_egui_output(&output, SCREEN);
        assert!(report.shapes_checked > report.text_shapes_checked);
        assert!(report.text_shapes_checked >= 5, "{report:?}");
        assert_eq!(report.non_finite_geometry_count, 0);
        assert_eq!(report.negative_size_count, 0);
        assert!(report.clipped_or_offscreen_texts.is_empty(), "{report:?}");
        assert!(report.non_ascii_emoji_found.is_empty(), "{report:?}");
        assert!(report.min_glass_text_contrast >= 4.5, "{report:?}");
    }
}
