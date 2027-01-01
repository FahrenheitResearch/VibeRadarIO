//! Dual-polarization detections anchored to a single Web Mercator map pane.

use egui::emath::GuiRounding;
use egui::epaint::RectShape;
use egui::text::{LayoutJob, TextFormat};
use egui::{Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2, vec2};
use rs_core::MercatorCamera;

#[derive(Clone, Debug, PartialEq)]
pub struct ZdrColBadge {
    pub lat: f64,
    pub lon: f64,
    pub depth_above_0c_km: f32,
    pub peak_zdr_db: f32,
    pub tilts: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tds3DBadge {
    pub lat: f64,
    pub lon: f64,
    pub debris_top_km: f32,
    pub min_cc: f32,
    pub delta_vr_mps: f32,
    pub tilts: u8,
}

const VIOLET: Color32 = Color32::from_rgb(168, 85, 247);
const AMBER: Color32 = Color32::from_rgb(255, 187, 55);
const CRIMSON: Color32 = Color32::from_rgb(244, 63, 94);
const TEXT: Color32 = Color32::from_rgb(241, 245, 249);
const GLASS: Color32 = Color32::from_rgba_unmultiplied_const(9, 13, 22, 228);
const HALO: Color32 = Color32::from_black_alpha(190);
const PULSE_SECONDS: f64 = 1.5;

fn draw_column(painter: &Painter, p: Pos2) {
    let x = vec2(10.0, 0.0);
    let y = vec2(0.0, 12.0);
    let diamond = [p - y, p + x, p + y, p - x];
    painter.add(Shape::closed_line(
        diamond.to_vec(),
        Stroke::new(8.0, VIOLET.gamma_multiply_u8(70)),
    ));
    painter.add(Shape::convex_polygon(
        diamond.to_vec(),
        GLASS,
        Stroke::new(4.0, HALO),
    ));
    painter.add(Shape::closed_line(
        diamond.to_vec(),
        Stroke::new(2.0, VIOLET),
    ));
    let tip = p - vec2(0.0, 4.0);
    let ink = Stroke::new(2.0, AMBER);
    painter.line_segment([p + vec2(0.0, 5.0), tip], ink);
    painter.add(Shape::line(
        vec![p - vec2(4.0, 0.0), tip, p + vec2(4.0, 0.0)],
        ink,
    ));
}

fn draw_debris(painter: &Painter, p: Pos2, pulse: f32) {
    let outer = 11.0 + 4.0 * pulse;
    let glow = CRIMSON.gamma_multiply(0.22 + 0.2 * pulse);
    painter.circle_stroke(p, outer, Stroke::new(7.0, glow));
    painter.circle_stroke(p, outer, Stroke::new(3.5, HALO));
    painter.circle_stroke(p, outer, Stroke::new(1.5, CRIMSON));
    painter.circle(p, 7.0, GLASS, Stroke::new(2.0, CRIMSON));
    painter.circle_filled(p, 3.0, CRIMSON.lerp_to_gamma(TEXT, 0.4 + 0.4 * pulse));
}

// Try the nearest side slots, then fan out above and below the fix. Clamping
// each candidate keeps labels near pane corners without moving the detection.
fn label_rect(painter: &Painter, p: Pos2, size: Vec2, occupied: &[Rect]) -> Option<Rect> {
    let clip = painter.clip_rect();
    let safe = clip.shrink2(size * 0.5 + Vec2::splat(2.0));
    if !safe.is_positive() {
        return None;
    }
    let dx = size.x * 0.5 + 24.0;
    let dy = size.y * 0.5 + 24.0;
    for offset in [
        vec2(dx, 0.0),
        vec2(-dx, 0.0),
        vec2(dx, -dy),
        vec2(-dx, -dy),
        vec2(dx, dy),
        vec2(-dx, dy),
        vec2(0.0, -dy),
        vec2(0.0, dy),
    ] {
        let candidate = Rect::from_center_size(safe.clamp(p + offset), size)
            .round_to_pixels(painter.pixels_per_point());
        let padded = candidate.expand(3.0);
        if clip.contains_rect(candidate) && !occupied.iter().rev().any(|r| r.intersects(padded)) {
            return Some(candidate);
        }
    }
    None
}

fn draw_glass(painter: &Painter, rect: Rect, accent: Color32, alert: bool) {
    let pixel = painter.pixels_per_point().recip();
    painter.rect_stroke(rect, 10, Stroke::new(pixel, HALO), StrokeKind::Outside);
    painter.rect(
        rect,
        10,
        GLASS,
        Stroke::new(pixel, accent.gamma_multiply_u8(170)),
        StrokeKind::Inside,
    );
    painter.hline(
        rect.left() + 10.0..=rect.right() - 10.0,
        rect.top() + pixel,
        Stroke::new(pixel, Color32::from_white_alpha(48)),
    );
    if alert {
        let bar = Rect::from_min_size(rect.min + vec2(6.0, 5.0), vec2(3.0, rect.height() - 10.0));
        painter.add(
            RectShape::filled(bar.expand(1.5), 3, CRIMSON.gamma_multiply_u8(135))
                .with_blur_width(7.0),
        );
        painter.rect_filled(bar, 2, CRIMSON);
    }
}

/// Project detections in pane-local coordinates. Debris alerts take first
/// choice of label slots. Crowded detections retain their geographic markers.
pub fn draw_dualpol_map_badges(
    painter: &Painter,
    viewport_rect: Rect,
    camera: &MercatorCamera,
    zdr_cols: &[ZdrColBadge],
    tds_list: &[Tds3DBadge],
    time_sec: f64,
) {
    if (zdr_cols.is_empty() && tds_list.is_empty()) || !viewport_rect.is_finite() {
        return;
    }
    let painter = painter.with_clip_rect(viewport_rect);
    let clip = painter.clip_rect();
    if !clip.is_positive() {
        return;
    }
    let project = |lat: f64, lon: f64| {
        if !lat.is_finite() || !lon.is_finite() {
            return None;
        }
        let (x, y) = camera.lat_lon_to_screen(
            lat,
            lon,
            viewport_rect.width().into(),
            viewport_rect.height().into(),
        );
        let p = viewport_rect.min + vec2(x, y);
        clip.contains(p).then_some(p)
    };
    let debris: Vec<_> = tds_list
        .iter()
        .filter(|d| d.debris_top_km.is_finite() && d.min_cc.is_finite())
        .filter_map(|d| Some((project(d.lat, d.lon)?, d)))
        .collect();
    let columns: Vec<_> = zdr_cols
        .iter()
        .filter(|c| c.depth_above_0c_km.is_finite() && c.peak_zdr_db.is_finite())
        .filter_map(|c| Some((project(c.lat, c.lon)?, c)))
        .collect();

    // Reserve every fix before placing any label. The maximum ring excursion
    // stays reserved throughout the pulse so the text never jumps.
    let mut occupied: Vec<_> = debris
        .iter()
        .map(|(p, _)| Rect::from_center_size(*p, Vec2::splat(38.0)))
        .chain(
            columns
                .iter()
                .map(|(p, _)| Rect::from_center_size(*p, Vec2::splat(32.0))),
        )
        .collect();
    let mut labels = Vec::new();
    let mut place = |p: Pos2, alert: bool, values: String| {
        let (name, accent) = if alert {
            ("TDS ", CRIMSON)
        } else {
            ("ZDR COL ", VIOLET)
        };
        let font = FontId::monospace(12.0);
        let mut job = LayoutJob::simple_singleline(
            name.into(),
            font.clone(),
            accent.lerp_to_gamma(TEXT, 0.45),
        );
        job.append(&values, 0.0, TextFormat::simple(font, TEXT));
        let galley = painter.layout_job(job);
        let size = galley.size() + vec2(if alert { 25.0 } else { 20.0 }, 9.0);
        if let Some(rect) = label_rect(&painter, p, size, &occupied) {
            occupied.push(rect);
            // Lay down all leaders beneath both the symbols and the glass.
            let line = [p, rect.shrink(6.0).clamp(p)];
            painter.line_segment(line, Stroke::new(3.0, HALO));
            painter.line_segment(line, Stroke::new(1.0, accent));
            labels.push((rect, galley, accent, alert));
        }
    };
    for &(p, d) in &debris {
        place(
            p,
            true,
            format!("{:.1}km LOFT · CC {:.2}", d.debris_top_km, d.min_cc),
        );
    }
    for &(p, c) in &columns {
        place(
            p,
            false,
            format!("{:+.1}km · {:.1}dB", c.depth_above_0c_km, c.peak_zdr_db),
        );
    }
    for (p, _) in columns {
        draw_column(&painter, p);
    }
    if !debris.is_empty() {
        let pulse = if time_sec.is_finite() {
            painter.ctx().request_repaint_after_secs(1.0 / 30.0);
            let phase = time_sec.rem_euclid(PULSE_SECONDS) / PULSE_SECONDS;
            (0.5 - 0.5 * (phase * std::f64::consts::TAU).cos()) as f32
        } else {
            0.0
        };
        for (p, _) in debris {
            draw_debris(&painter, p, pulse);
        }
    }
    for (rect, galley, accent, alert) in labels {
        draw_glass(&painter, rect, accent, alert);
        let origin = rect.right_center() - vec2(galley.size().x + 10.0, galley.size().y * 0.5);
        painter.galley(
            origin.round_to_pixels(painter.pixels_per_point()),
            galley,
            TEXT,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput, epaint::Primitive, pos2};

    fn pane() -> Rect {
        Rect::from_min_size(pos2(72.0, 48.0), vec2(800.0, 500.0))
    }

    fn column(x: f64, y: f64) -> ZdrColBadge {
        let (lat, lon) = MercatorCamera::default().screen_to_lat_lon(x, y, 800.0, 500.0);
        ZdrColBadge {
            lat,
            lon,
            depth_above_0c_km: 2.7,
            peak_zdr_db: 3.2,
            tilts: 4,
        }
    }

    fn debris(x: f64, y: f64) -> Tds3DBadge {
        let (lat, lon) = MercatorCamera::default().screen_to_lat_lon(x, y, 800.0, 500.0);
        Tds3DBadge {
            lat,
            lon,
            debris_top_km: 3.8,
            min_cc: 0.52,
            delta_vr_mps: 41.0,
            tilts: 3,
        }
    }

    fn render(clip: Rect, cols: &[ZdrColBadge], tds: &[Tds3DBadge], time: f64) -> Vec<Shape> {
        let ctx = Context::default();
        ctx.set_pixels_per_point(1.25);
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 720.0))),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| {
            draw_dualpol_map_badges(
                &ui.painter().with_clip_rect(clip),
                pane(),
                &MercatorCamera::default(),
                cols,
                tds,
                time,
            );
        });
        for shape in &out.shapes {
            assert_eq!(shape.clip_rect, pane().intersect(clip));
        }
        for primitive in ctx.tessellate(out.shapes.clone(), out.pixels_per_point) {
            if let Primitive::Mesh(mesh) = primitive.primitive {
                assert!(mesh.is_valid());
                assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()));
            }
        }
        let shapes: Vec<_> = out.shapes.into_iter().map(|s| s.shape).collect();
        let faces = pills(&shapes);
        let ink: Vec<_> = shapes
            .iter()
            .filter_map(|shape| match shape {
                Shape::Text(text) => Some(text.visual_bounding_rect()),
                _ => None,
            })
            .collect();
        assert_eq!(faces.len(), ink.len());
        for (i, face) in faces.iter().enumerate() {
            assert!(pane().intersect(clip).contains_rect(*face));
            assert!(face.shrink(1.0).contains_rect(ink[i]));
            assert!(
                faces[..i]
                    .iter()
                    .all(|other| !face.expand(2.0).intersects(*other))
            );
        }
        shapes
    }

    fn pills(shapes: &[Shape]) -> Vec<Rect> {
        shapes
            .iter()
            .filter_map(|s| match s {
                Shape::Rect(r) if r.fill == GLASS => Some(r.rect),
                _ => None,
            })
            .collect()
    }

    fn labels(shapes: &[Shape]) -> Vec<&str> {
        shapes
            .iter()
            .filter_map(|s| match s {
                Shape::Text(t) => Some(t.galley.text()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn empty_inputs_draw_nothing() {
        assert!(render(pane(), &[], &[], 0.0).is_empty());
    }

    #[test]
    fn culls_just_outside_all_edges_and_respects_parent_clip() {
        let cols = [column(-1.0, 200.0), column(801.0, 250.0)];
        let tds = [debris(400.0, -1.0), debris(400.0, 501.0)];
        assert!(render(pane().expand(30.0), &cols, &tds, 0.5).is_empty());
        let inner = pane().shrink(60.0);
        assert!(render(inner, &[column(59.0, 200.0)], &[debris(400.0, 441.0)], 0.5).is_empty());
        assert!(render(Rect::NOTHING, &[], &[debris(400.0, 250.0)], 0.0).is_empty());
    }

    #[test]
    fn diamond_and_loft_alert_have_distinct_readouts_and_glowing_bar() {
        let shapes = render(
            pane(),
            &[column(150.0, 120.0)],
            &[debris(500.0, 350.0)],
            0.0,
        );
        assert_eq!(
            labels(&shapes),
            ["TDS 3.8km LOFT · CC 0.52", "ZDR COL +2.7km · 3.2dB"]
        );
        let faces = pills(&shapes);
        assert_eq!(faces.len(), 2);
        let center = pane().min + vec2(150.0, 120.0);
        assert!(shapes.iter().any(|s| matches!(s, Shape::Path(path)
            if path.closed && path.points.len() == 4 && path.fill == GLASS
                && Rect::from_points(&path.points).center().distance(center) < 0.01)));
        assert!(
            shapes
                .iter()
                .any(|s| matches!(s, Shape::LineSegment { stroke, .. } if stroke.color == AMBER))
        );
        assert!(shapes.iter().any(|s| matches!(s, Shape::Rect(r)
            if r.fill == CRIMSON && faces[0].contains_rect(r.rect)
                && r.rect.right() < faces[0].left() + 10.0)));
        assert!(shapes.iter().any(|s| matches!(s, Shape::Rect(r)
            if r.blur_width > 0.0 && faces[0].contains_rect(r.rect))));
    }

    #[test]
    fn pulse_expands_only_outer_ring_and_repeats_without_label_jitter() {
        let frame = |time| {
            let shapes = render(pane(), &[], &[debris(400.0, 250.0)], time);
            let mut radii = Vec::new();
            for shape in &shapes {
                if let Shape::Circle(c) = shape
                    && c.stroke.color == CRIMSON
                {
                    assert!(c.center.distance(pane().center()) < 0.01);
                    radii.push(c.radius);
                }
            }
            radii.sort_by(f32::total_cmp);
            (radii, pills(&shapes))
        };
        let rest = frame(0.0);
        let peak = frame(PULSE_SECONDS * 0.5);
        assert_eq!(rest.0.len(), 2);
        assert_eq!(rest.0[0], peak.0[0]);
        assert!(peak.0[1] > rest.0[1]);
        assert_eq!(rest.1.len(), 1);
        assert_eq!(rest.1, peak.1);
        assert_eq!(rest, frame(PULSE_SECONDS));
        assert_eq!(rest, frame(f64::NAN));
    }

    #[test]
    fn dense_columns_share_space_without_overlapping_or_losing_fixes() {
        let cols: Vec<_> = (0..96)
            .map(|i| ZdrColBadge {
                depth_above_0c_km: 1.0 + i as f32 * 0.1,
                ..column(400.0 + (i % 3) as f64, 250.0 + (i % 5) as f64)
            })
            .collect();
        let shapes = render(pane(), &cols, &[], 0.0);
        let faces = pills(&shapes);
        assert!(faces.len() >= 4 && faces.len() < cols.len());
        for face in &faces {
            assert!(!face.expand(16.0).contains(pane().center()));
        }
        let diamonds = shapes
            .iter()
            .filter(|s| matches!(s, Shape::Path(path) if path.closed && path.fill == GLASS))
            .count();
        assert_eq!(diamonds, cols.len());
    }

    #[test]
    fn narrow_pane_fits_long_readouts_above_and_below_shared_fix() {
        let clip = Rect::from_center_size(pane().center(), vec2(240.0, 180.0));
        let cols = [ZdrColBadge {
            depth_above_0c_km: 10.2,
            peak_zdr_db: 5.1,
            ..column(400.0, 250.0)
        }];
        let tds = [Tds3DBadge {
            debris_top_km: 11.6,
            ..debris(400.0, 250.0)
        }];
        let shapes = render(clip, &cols, &tds, 0.25);
        assert_eq!(
            labels(&shapes),
            ["TDS 11.6km LOFT · CC 0.52", "ZDR COL +10.2km · 5.1dB"]
        );
        let faces = pills(&shapes);
        assert!(faces[0].bottom() < clip.center().y);
        assert!(faces[1].top() > clip.center().y);
    }

    #[test]
    fn debris_wins_single_slot_and_tiny_clip_keeps_only_markers() {
        let cols = [column(400.0, 250.0)];
        let tds = [debris(400.0, 250.0)];
        let clip = Rect::from_min_size(pane().center() - vec2(22.0, 20.0), vec2(290.0, 40.0));
        assert_eq!(
            labels(&render(clip, &cols, &tds, 0.0)),
            ["TDS 3.8km LOFT · CC 0.52"]
        );
        let tiny = Rect::from_center_size(pane().center(), Vec2::splat(36.0));
        let shapes = render(tiny, &cols, &tds, 0.0);
        assert!(labels(&shapes).is_empty());
        assert!(shapes.iter().any(|s| matches!(s, Shape::Path(_))));
        assert!(shapes.iter().any(|s| matches!(s, Shape::Circle(_))));
    }

    #[test]
    fn corners_and_other_detections_redirect_labels_inside_clip() {
        let clip = pane().shrink(25.0);
        let cols = [
            column(26.0, 26.0),
            column(774.0, 474.0),
            column(470.0, 250.0),
        ];
        let shapes = render(clip, &cols, &[debris(400.0, 250.0)], 0.0);
        let faces = pills(&shapes);
        assert_eq!(faces.len(), 4);
        assert!(faces.iter().all(|face| clip.contains_rect(*face)));
        assert!(faces[0].right() < pane().center().x);
    }

    #[test]
    fn nonfinite_coordinates_and_readouts_are_culled() {
        let cols = [
            ZdrColBadge {
                lat: f64::NAN,
                ..column(100.0, 100.0)
            },
            ZdrColBadge {
                peak_zdr_db: f32::INFINITY,
                ..column(300.0, 300.0)
            },
        ];
        let tds = [
            Tds3DBadge {
                lon: f64::INFINITY,
                ..debris(400.0, 200.0)
            },
            Tds3DBadge {
                min_cc: f32::NAN,
                ..debris(500.0, 300.0)
            },
        ];
        assert!(render(pane(), &cols, &tds, 0.0).is_empty());
    }
}
