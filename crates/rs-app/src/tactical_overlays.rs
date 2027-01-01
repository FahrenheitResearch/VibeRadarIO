//! Tactical map layers. All geographic pairs are WGS84 (latitude, longitude) in degrees.
//! The view models borrow the analysis geometry so repainting need not copy the tracks.

use egui::emath::GuiRounding;
use egui::text::{LayoutJob, TextFormat};
use egui::{Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2, vec2};
use rs_core::{MercatorCamera, destination_lat_lon};

// Workstation colors from theme.rs, kept local so this file also builds by itself.
const AMBER: Color32 = Color32::from_rgb(0xFF, 0xB0, 0x00);
const CYAN: Color32 = Color32::from_rgb(0x00, 0xE5, 0xFF);
const GREEN: Color32 = Color32::from_rgb(0x33, 0xFF, 0x66);
const BLUE: Color32 = Color32::from_rgb(0x38, 0xA8, 0xFF);
const MAGENTA: Color32 = Color32::from_rgb(0xFF, 0x30, 0x86);
const RED: Color32 = Color32::from_rgb(0xFF, 0x5C, 0x66);
const CANVAS: Color32 = Color32::from_rgb(0x06, 0x0A, 0x0F);
const COLD_FRONT_WIDTH: f32 = 2.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryStyle {
    Dryline,
    OutflowBoundary,
    ColdFront,
    ConvergenceLine,
}

#[derive(Clone, Copy, Debug)]
pub struct BoundaryOverlayItem<'a> {
    pub style: BoundaryStyle,
    /// Order vertices with the moist/warm sector on the right looking along the line.
    pub points_lat_lon: &'a [(f64, f64)],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StormTrendArrow {
    Intensifying,
    Steady,
    Weakening,
}

#[derive(Clone, Copy, Debug)]
pub struct StormConeRing {
    pub lead_minutes: u32,
    pub lat: f64,
    pub lon: f64,
    pub radius_km: f32,
}

#[derive(Clone, Debug)]
pub struct StormConeOverlayItem<'a> {
    pub id: &'a str,
    pub lat: f64,
    pub lon: f64,
    pub max_dbz: f32,
    /// Direction of travel clockwise from north.
    pub motion_dir_deg: f32,
    pub motion_speed_kt: f32,
    pub trend: StormTrendArrow,
    /// Oldest to newest. The renderer connects the last fix to the current centroid.
    pub history_lat_lon: &'a [(f64, f64)],
    /// Convex cone envelope, with or without a repeated closing vertex.
    pub cone_polygon_lat_lon: &'a [(f64, f64)],
    /// Increasing lead time, normally 15, 30, 45 and 60 minutes.
    pub forecast_rings: Vec<StormConeRing>,
}

fn project(rect: Rect, camera: &MercatorCamera, (lat, lon): (f64, f64)) -> Option<Pos2> {
    if !lat.is_finite() || !lon.is_finite() {
        return None;
    }
    let (x, y) = camera.lat_lon_to_screen(lat, lon, rect.width().into(), rect.height().into());
    let p = rect.min + vec2(x, y);
    p.is_finite().then_some(p)
}

// Clip *before* distributing symbols. A segment crossing a zoomed pane can be
// millions of points long even though neither endpoint is visible.
fn clip_segment(clip: Rect, a: Pos2, b: Pos2) -> Option<(Pos2, Pos2)> {
    let d = b - a;
    let (mut first, mut last) = (0.0_f32, 1.0_f32);
    for axis in 0..2 {
        if d[axis] == 0.0 {
            if a[axis] < clip.min[axis] || a[axis] > clip.max[axis] {
                return None;
            }
        } else {
            let lo = (clip.min[axis] - a[axis]) / d[axis];
            let hi = (clip.max[axis] - a[axis]) / d[axis];
            first = first.max(lo.min(hi));
            last = last.min(lo.max(hi));
        }
    }
    if first >= last || !d.is_finite() {
        return None;
    }
    let start = if first == 0.0 {
        a
    } else {
        clip.clamp(a + d * first)
    };
    let end = if last == 1.0 {
        b
    } else {
        clip.clamp(a + d * last)
    };
    (start != end).then_some((start, end))
}

/// Preserve dash and symbol spacing across samples, breaking at gaps and re-entry.
fn visible_runs(clip: Rect, points: impl IntoIterator<Item = Option<Pos2>>) -> Vec<Vec<Pos2>> {
    let mut runs = Vec::new();
    let mut path = Vec::new();
    let mut prev = None;
    for p in points {
        if let (Some(a), Some(b)) = (prev, p)
            && let Some((from, to)) = clip_segment(clip, a, b)
        {
            if path.is_empty() {
                path.push(from);
            }
            path.push(to);
        }
        if !path.is_empty() && !p.is_some_and(|p| clip.contains(p)) {
            runs.push(std::mem::take(&mut path));
        }
        prev = p;
    }
    if !path.is_empty() {
        runs.push(path);
    }
    runs
}

fn decorate_front(path: &[Pos2], style: BoundaryStyle, stroke: Stroke, shapes: &mut Vec<Shape>) {
    let (mut next, step) = match style {
        BoundaryStyle::Dryline => (10.0, 22.0),
        BoundaryStyle::ColdFront => (14.0, 32.0),
        // Center a tick on every other 10-point dash.
        BoundaryStyle::OutflowBoundary => (5.0, 32.0),
        BoundaryStyle::ConvergenceLine => return,
    };
    for pair in path.windows(2) {
        let delta = pair[1] - pair[0];
        let len = delta.length();
        let along = delta / len;
        // Screen y increases downward, so eastbound symbols face south.
        let right = vec2(-along.y, along.x);
        while next < len {
            let p = pair[0] + along * next;
            shapes.push(match style {
                BoundaryStyle::Dryline => {
                    let arc = (0..=12).map(|i| {
                        let (sin, cos) = (i as f32 * std::f32::consts::PI / 12.0).sin_cos();
                        p + (right * sin - along * cos) * 6.0
                    });
                    Shape::line(arc.collect(), stroke)
                }
                BoundaryStyle::ColdFront => Shape::convex_polygon(
                    vec![p - along * 6.0, p + along * 6.0, p + right * 9.0],
                    stroke.color,
                    Stroke::new(stroke.width - COLD_FRONT_WIDTH, stroke.color),
                ),
                BoundaryStyle::OutflowBoundary => Shape::line_segment(
                    [p, p + right * 5.0],
                    Stroke::new(stroke.width - 0.5, stroke.color),
                ),
                BoundaryStyle::ConvergenceLine => return,
            });
            next += step;
        }
        next -= len;
    }
}

fn point_on_path(path: &[Pos2], mut distance: f32) -> Option<Pos2> {
    for pair in path.windows(2) {
        let len = pair[0].distance(pair[1]);
        if distance <= len {
            return Some(pair[0].lerp(pair[1], distance / len));
        }
        distance -= len;
    }
    None
}

/// Draw AWIPS-style fronts and one badge on the longest visible run of each boundary.
pub fn draw_mesoscale_boundaries(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    boundaries: &[BoundaryOverlayItem<'_>],
) {
    let painter = painter.with_clip_rect(rect);
    let clip = painter.clip_rect();
    if !clip.is_positive() || !clip.is_finite() {
        return;
    }
    let scale = painter.pixels_per_point();
    let px = scale.recip();
    let mut badges = Vec::new();
    for boundary in boundaries {
        let (label, color, width, dashed) = match boundary.style {
            BoundaryStyle::Dryline => ("DL", AMBER, 2.0, false),
            BoundaryStyle::OutflowBoundary => ("OFB", CYAN, 2.0, true),
            BoundaryStyle::ColdFront => ("CF", BLUE, COLD_FRONT_WIDTH, false),
            BoundaryStyle::ConvergenceLine => ("CONV", GREEN, 1.75, true),
        };
        let points = boundary
            .points_lat_lon
            .iter()
            .map(|&ll| project(rect, camera, ll));
        let paths = visible_runs(clip, points);
        let mut longest = 0.0;
        let mut label_path = None;
        for path in &paths {
            let length: f32 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
            if length > longest {
                longest = length;
                label_path = Some(path);
            }
            // Finish the whole silhouette before applying color at joins.
            let mut shapes = Vec::new();
            for stroke in [
                Stroke::new(width + 2.0 * px, Color32::BLACK),
                Stroke::new(width, color),
            ] {
                if dashed {
                    Shape::dashed_line_many(path, stroke, 10.0, 6.0, &mut shapes);
                } else {
                    shapes.push(Shape::line(path.clone(), stroke));
                }
                decorate_front(path, boundary.style, stroke, &mut shapes);
            }
            painter.extend(shapes);
        }
        if let Some(path) = label_path {
            let text = painter.layout_no_wrap(label.into(), FontId::monospace(11.0), color);
            let size = text.size() + vec2(8.0, 4.0);
            let safe = clip.shrink2(size * 0.5 + Vec2::splat(2.0 * px));
            if !safe.is_positive() || longest < size.x + 8.0 {
                continue;
            }
            // Crossing boundaries often share a midpoint. Move along the
            // front before dropping a badge, keeping its association clear.
            for fraction in [0.5, 0.3, 0.7, 0.15, 0.85] {
                let Some(p) = point_on_path(path, longest * fraction) else {
                    continue;
                };
                let badge = Rect::from_center_size(safe.clamp(p), size).round_to_pixels(scale);
                if !badges
                    .iter()
                    .any(|(r, _, _)| badge.expand(3.0).intersects(*r))
                {
                    badges.push((badge, text, color));
                    break;
                }
            }
        }
    }
    for (badge, text, color) in badges {
        painter.rect_filled(badge.expand(px), 0, Color32::BLACK);
        painter.rect(badge, 0, CANVAS, Stroke::new(px, color), StrokeKind::Inside);
        painter.galley(badge.center() - text.size() * 0.5, text, color);
    }
}

fn intensity(dbz: f32) -> Color32 {
    if dbz >= 60.0 {
        MAGENTA
    } else if dbz >= 50.0 {
        AMBER
    } else {
        GREEN
    }
}

fn draw_cone(painter: &Painter, mut polygon: Vec<Pos2>, color: Color32) {
    polygon.dedup();
    if polygon.first() == polygon.last() {
        polygon.pop();
    }
    let clip = painter.clip_rect();
    if polygon.len() < 3 || !clip.intersects(Rect::from_points(&polygon)) {
        return;
    }
    let px = painter.pixels_per_point().recip();
    let perimeter = polygon.iter().chain(polygon.first()).copied().map(Some);
    let edges = visible_runs(clip, perimeter);
    painter.add(Shape::convex_polygon(
        polygon,
        color.gamma_multiply_u8(36),
        Stroke::NONE,
    ));
    for edge in edges {
        painter.extend(Shape::dashed_line(&edge, Stroke::new(px, color), 6.0, 4.0));
    }
}

fn draw_track(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    cell: &StormConeOverlayItem<'_>,
    center: Pos2,
    ticks: &mut Vec<(Pos2, u32, Color32)>,
) {
    let clip = painter.clip_rect();
    let px = painter.pixels_per_point().recip();
    let color = intensity(cell.max_dbz);
    let tail = if cell.max_dbz >= 50.0 { AMBER } else { GREEN };
    let fixes = cell
        .history_lat_lon
        .iter()
        .map(|&ll| project(rect, camera, ll));
    for fix in fixes.clone().flatten() {
        if clip.expand(3.0).contains(fix) && fix.distance(center) > 3.0 {
            painter.circle(fix, 2.25, tail, Stroke::new(px, Color32::BLACK));
        }
    }
    for path in visible_runs(clip, fixes.chain([Some(center)])) {
        painter.extend(Shape::dotted_line(&path, tail, 5.0, 1.0));
    }

    let mut prev = Some(center);
    for ring in &cell.forecast_rings {
        let point = project(rect, camera, (ring.lat, ring.lon));
        if let (Some(a), Some(b)) = (prev, point)
            && let Some((a, b)) = clip_segment(clip, a, b)
        {
            painter.line_segment([a, b], Stroke::new(px, color.gamma_multiply_u8(170)));
        }
        prev = point;
        let Some(p) = point else { continue };
        if !ring.radius_km.is_finite() || ring.radius_km < 0.0 {
            continue;
        }
        // Web Mercator is locally conformal. Project a due-north radius at
        // this fix so ring size follows both latitude and the current zoom.
        let north = destination_lat_lon(ring.lat, ring.lon, ring.radius_km.into(), 0.0);
        let Some(rim) = project(rect, camera, north) else {
            continue;
        };
        let radius = (rim.y - p.y).abs().max(3.0);
        if clip.expand(radius + px).contains(p) {
            painter.circle_stroke(p, radius, Stroke::new(px, color));
        }
        if clip.contains(p) {
            painter.circle_filled(p, 1.5, color);
            if matches!(ring.lead_minutes, 15 | 30 | 60) {
                ticks.push((p, ring.lead_minutes, color));
            }
        }
    }
}

fn storm_tag(cell: &StormConeOverlayItem<'_>) -> LayoutJob {
    const COMPASS: [&str; 16] = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
        "NW", "NNW",
    ];
    let dir = COMPASS[(cell.motion_dir_deg.rem_euclid(360.0) / 22.5).round() as usize % 16];
    let (arrow, color) = match cell.trend {
        StormTrendArrow::Intensifying => ("^", RED),
        StormTrendArrow::Steady => ("=", GREEN),
        StormTrendArrow::Weakening => ("v", CYAN),
    };
    let text = format!(
        "{} {:.0}dBZ {dir} {:.0}kt ",
        cell.id, cell.max_dbz, cell.motion_speed_kt
    );
    let font = FontId::monospace(12.0);
    let mut job = LayoutJob::simple_singleline(text, font.clone(), intensity(cell.max_dbz));
    job.append(arrow, 0.0, TextFormat::simple(font, color));
    job
}

// Search both sides of the fix, then adjacent rows. Keep every tag inside
// the pane and clear of all centroids, including cells yet to be labeled.
fn tag_position(
    painter: &Painter,
    center: Pos2,
    size: Vec2,
    toward_east: bool,
    occupied: &[Rect],
) -> Option<Rect> {
    let clip = painter.clip_rect();
    let side = if toward_east { -1.0 } else { 1.0 };
    let offset = size.x * 0.5 + 10.0;
    let safe = clip.shrink2(size * 0.5 + Vec2::splat(1.0));
    if !safe.is_positive() {
        return None;
    }
    for row in 0..=12 {
        let y = row as f32 * (size.y + 4.0);
        for dy in [-y, y] {
            for dx in [side * offset, -side * offset, 0.0] {
                let p = safe.clamp(center + vec2(dx, dy));
                let tag =
                    Rect::from_center_size(p, size).round_to_pixels(painter.pixels_per_point());
                if clip.contains_rect(tag)
                    && !occupied.iter().any(|r| r.expand(2.0).intersects(tag))
                {
                    return Some(tag);
                }
            }
        }
    }
    None
}

fn draw_tag_face(painter: &Painter, rect: Rect) {
    let px = painter.pixels_per_point().recip();
    painter.rect_filled(rect, 0, Color32::from_rgba_unmultiplied(6, 10, 15, 220));
    let light = Stroke::new(px, Color32::from_rgb(0x39, 0x4D, 0x66));
    let dark = Stroke::new(px, Color32::from_rgb(0x04, 0x07, 0x0B));
    let edge = rect.shrink(0.5 * px);
    painter.hline(rect.x_range(), edge.top(), light);
    painter.vline(edge.left(), rect.y_range(), light);
    painter.hline(rect.x_range(), edge.bottom(), dark);
    painter.vline(edge.right(), rect.y_range(), dark);
}

/// Draw SCIT history, uncertainty envelopes, forecast rings and collision-free IDs.
pub fn draw_storm_forecast_cones(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    cells: &[StormConeOverlayItem<'_>],
) {
    let painter = painter.with_clip_rect(rect);
    let clip = painter.clip_rect();
    if !clip.is_positive() || !clip.is_finite() {
        return;
    }
    let scale = painter.pixels_per_point();
    let px = scale.recip();
    let mut tracks = Vec::new();
    for cell in cells {
        let Some(center) = project(rect, camera, (cell.lat, cell.lon)) else {
            continue;
        };
        if !cell.max_dbz.is_finite() {
            continue;
        }
        // Off-screen cells can still have a cone or tail crossing the pane.
        if let Some(polygon) = cell
            .cone_polygon_lat_lon
            .iter()
            .map(|&ll| project(rect, camera, ll))
            .collect::<Option<Vec<_>>>()
        {
            draw_cone(&painter, polygon, intensity(cell.max_dbz));
        }
        tracks.push((cell, center));
    }
    let mut ticks = Vec::new();
    let mut occupied = Vec::new();
    for &(cell, center) in &tracks {
        draw_track(&painter, rect, camera, cell, center, &mut ticks);
        if clip.contains(center) {
            occupied.push(Rect::from_center_size(center, Vec2::splat(12.0)));
        }
    }

    // Strongest first if space is limited. Emit all leader lines underneath
    // every tag, then give the remaining space to secondary time annotations.
    tracks.retain(|&(_, center)| clip.contains(center));
    tracks.sort_by(|a, b| b.0.max_dbz.total_cmp(&a.0.max_dbz).then(a.0.id.cmp(b.0.id)));
    let mut tags = Vec::new();
    for &(cell, center) in &tracks {
        let text = painter.layout_job(storm_tag(cell));
        let size = text.size() + vec2(10.0, 5.0);
        let east = cell.motion_dir_deg.to_radians().sin() > 0.0;
        if let Some(tag) = tag_position(&painter, center, size, east, &occupied) {
            let line = [center, tag.clamp(center)];
            painter.line_segment(line, Stroke::new(3.0 * px, Color32::BLACK));
            painter.line_segment(line, Stroke::new(px, intensity(cell.max_dbz)));
            occupied.push(tag);
            tags.push((tag, text));
        }
    }
    for (cell, center) in tracks.into_iter().rev() {
        painter.circle(
            center,
            4.0,
            intensity(cell.max_dbz),
            Stroke::new(1.5, Color32::BLACK),
        );
    }
    for (tag, text) in tags {
        draw_tag_face(&painter, tag);
        painter.galley(tag.center() - text.size() * 0.5, text, Color32::WHITE);
    }
    let mut labeled_fixes: Vec<(Pos2, u32)> = Vec::new();
    for (p, lead, color) in ticks {
        if labeled_fixes
            .iter()
            .any(|&(other, time)| time == lead && p.distance(other) < 10.0)
        {
            continue;
        }
        let text = painter.layout_no_wrap(format!("+{lead}"), FontId::monospace(10.0), color);
        let size = text.size() + vec2(4.0, 1.0);
        for direction in [Vec2::UP, Vec2::DOWN, Vec2::RIGHT, Vec2::LEFT] {
            let pos = p + direction * (size * 0.5 + Vec2::splat(4.0));
            let tick = Rect::from_center_size(pos, size).round_to_pixels(scale);
            if clip.contains_rect(tick) && !occupied.iter().any(|r| r.expand(1.0).intersects(tick))
            {
                occupied.push(tick);
                labeled_fixes.push((p, lead));
                painter.rect_filled(tick, 0, Color32::from_black_alpha(180));
                painter.galley(tick.center() - text.size() * 0.5, text, color);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, RawInput, epaint::Primitive, pos2};

    fn pane() -> Rect {
        Rect::from_min_size(pos2(76.0, 42.0), vec2(800.0, 500.0))
    }

    fn ll(x: f64, y: f64) -> (f64, f64) {
        MercatorCamera::default().screen_to_lat_lon(x, y, 800.0, 500.0)
    }

    fn render(rect: Rect, scale: f32, draw: impl Fn(&Painter)) -> Vec<Shape> {
        let ctx = Context::default();
        ctx.set_pixels_per_point(scale);
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 720.0))),
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| draw(ui.painter()));
        assert_eq!(out.pixels_per_point, scale);
        for shape in &out.shapes {
            assert!(rect.contains_rect(shape.clip_rect));
        }
        for primitive in ctx.tessellate(out.shapes.clone(), scale) {
            if let Primitive::Mesh(mesh) = primitive.primitive {
                assert!(mesh.is_valid());
                assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()));
            }
        }
        out.shapes.into_iter().map(|s| s.shape).collect()
    }

    fn cell(id: &str) -> StormConeOverlayItem<'_> {
        let (lat, lon) = ll(400.0, 250.0);
        StormConeOverlayItem {
            id,
            lat,
            lon,
            max_dbz: 62.0,
            motion_dir_deg: 45.0,
            motion_speed_kt: 34.0,
            trend: StormTrendArrow::Intensifying,
            history_lat_lon: &[],
            cone_polygon_lat_lon: &[],
            forecast_rings: [15, 30, 45, 60]
                .map(|lead_minutes| {
                    let (lat, lon) = ll(
                        400.0 + 4.0 * lead_minutes as f64,
                        250.0 - 3.0 * lead_minutes as f64,
                    );
                    StormConeRing {
                        lead_minutes,
                        lat,
                        lon,
                        radius_km: lead_minutes as f32 * 0.5,
                    }
                })
                .into(),
        }
    }

    fn labels(shapes: &[Shape]) -> Vec<&str> {
        shapes
            .iter()
            .filter_map(|shape| match shape {
                Shape::Text(t) => Some(t.galley.text()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn fronts_have_badges_halos_and_right_hand_symbols_across_short_segments() {
        use BoundaryStyle::*;
        let cam = MercatorCamera::default();
        let points: Vec<_> = (0..=120)
            .map(|i| ll(100.0 + i as f64 * 5.0, 250.0))
            .collect();
        for (style, label, color) in [
            (Dryline, "DL", AMBER),
            (ColdFront, "CF", BLUE),
            (OutflowBoundary, "OFB", CYAN),
            (ConvergenceLine, "CONV", GREEN),
        ] {
            let shapes = render(pane(), 1.25, |p| {
                draw_mesoscale_boundaries(
                    p,
                    pane(),
                    &cam,
                    &[BoundaryOverlayItem {
                        style,
                        points_lat_lon: &points,
                    }],
                )
            });
            assert_eq!(labels(&shapes), [label]);
            assert!(
                shapes
                    .iter()
                    .any(|s| matches!(s, Shape::Rect(r) if r.fill == Color32::BLACK))
            );
            let y = pane().center().y;
            match style {
                Dryline | ColdFront => {
                    let paths: Vec<_> = shapes
                        .iter()
                        .filter_map(|s| match s {
                            Shape::Path(path) => Some(path),
                            _ => None,
                        })
                        .collect();
                    assert!(paths.len() > 20);
                    let (halo, ink) = paths.split_at(paths.len() / 2);
                    assert_eq!(halo[0].points, ink[0].points);
                    assert!((halo[0].stroke.width - ink[0].stroke.width - 1.6).abs() < 0.001);
                    for symbol in &ink[1..] {
                        assert!(symbol.points.iter().all(|p| p.y >= y - 0.01));
                        assert!(symbol.points.iter().any(|p| p.y > y + 5.9));
                        if style == ColdFront {
                            assert_eq!(symbol.fill, color);
                            assert_eq!(symbol.points.len(), 3);
                        } else {
                            assert_eq!(symbol.fill, Color32::TRANSPARENT);
                            assert_eq!(symbol.points.len(), 13);
                        }
                    }
                }
                OutflowBoundary | ConvergenceLine => {
                    let mut ticks = 0;
                    let mut dashes = 0;
                    for s in &shapes {
                        if let Shape::LineSegment { points, stroke } = s
                            && stroke.color == color
                        {
                            assert!(shapes.iter().any(|s| matches!(s,
                                Shape::LineSegment { points: h, stroke: bg }
                                    if h == points && bg.color == Color32::BLACK && bg.width > stroke.width
                            )));
                            if points[1].y > points[0].y {
                                ticks += 1;
                            } else {
                                dashes += 1;
                            }
                        }
                    }
                    assert!(dashes > 30);
                    assert_eq!(ticks > 0, style == OutflowBoundary);
                }
            }
        }
    }

    #[test]
    fn crossing_fronts_relocate_badges_and_westbound_scallops_face_north() {
        let fronts = [
            BoundaryOverlayItem {
                style: BoundaryStyle::Dryline,
                points_lat_lon: &[ll(700.0, 250.0), ll(100.0, 250.0)],
            },
            BoundaryOverlayItem {
                style: BoundaryStyle::ColdFront,
                points_lat_lon: &[ll(400.0, 50.0), ll(400.0, 450.0)],
            },
        ];
        let shapes = render(pane(), 1.0, |p| {
            draw_mesoscale_boundaries(p, pane(), &MercatorCamera::default(), &fronts);
        });
        assert_eq!(labels(&shapes), ["DL", "CF"]);
        let badges: Vec<_> = shapes
            .iter()
            .filter_map(|s| match s {
                Shape::Rect(r) if r.fill == CANVAS => Some(r.rect),
                _ => None,
            })
            .collect();
        assert_eq!(badges.len(), 2);
        assert!(!badges[0].intersects(badges[1]));
        assert!(shapes.iter().any(|s| matches!(s, Shape::Path(path)
            if path.points.len() == 13 && path.points[6].y < pane().center().y - 5.9)));
    }

    #[test]
    fn skips_degenerate_and_invalid_geometry_without_bridging_gaps() {
        let cam = MercatorCamera::default();
        let a = ll(100.0, 250.0);
        let b = ll(400.0, 250.0);
        let bad = (f64::NAN, 1.0);
        for points in [
            &[][..],
            &[a],
            &[a, a],
            &[a, bad, b],
            &[ll(-50.0, 0.0), ll(-60.0, 50.0)],
        ] {
            let front = BoundaryOverlayItem {
                style: BoundaryStyle::Dryline,
                points_lat_lon: points,
            };
            let mut storm = cell("A1");
            storm.lat = f64::NAN;
            let shapes = render(pane(), 1.0, |p| {
                draw_mesoscale_boundaries(p, pane(), &cam, &[front]);
                draw_storm_forecast_cones(p, pane(), &cam, std::slice::from_ref(&storm));
            });
            assert!(shapes.is_empty());
        }
        let empty = Rect::from_min_size(pane().center(), Vec2::ZERO);
        assert!(
            render(empty, 1.0, |p| {
                draw_mesoscale_boundaries(
                    p,
                    empty,
                    &cam,
                    &[BoundaryOverlayItem {
                        style: BoundaryStyle::ColdFront,
                        points_lat_lon: &[a, b],
                    }],
                );
                draw_storm_forecast_cones(p, empty, &cam, &[cell("A1")]);
            })
            .is_empty()
        );
    }

    #[test]
    fn clipping_limits_work_but_keeps_crossings_with_both_endpoints_outside() {
        let cam = MercatorCamera {
            zoom: MercatorCamera::MAX_ZOOM,
            ..Default::default()
        };
        let west = (cam.center_lat, -160.0);
        let east = (cam.center_lat, -40.0);
        let front = BoundaryOverlayItem {
            style: BoundaryStyle::OutflowBoundary,
            points_lat_lon: &[west, east],
        };
        let mut storm = cell("B2");
        storm.lon = east.1;
        storm.forecast_rings.clear();
        let polygon = [west, (cam.center_lat + 0.01, east.1), east, west];
        storm.history_lat_lon = front.points_lat_lon;
        storm.cone_polygon_lat_lon = &polygon;
        let clip = pane().shrink(100.0);
        let shapes = render(clip, 1.0, |p| {
            let p = p.with_clip_rect(clip);
            draw_mesoscale_boundaries(&p, pane(), &cam, &[front]);
            draw_storm_forecast_cones(&p, pane(), &cam, std::slice::from_ref(&storm));
        });
        assert_eq!(labels(&shapes), ["OFB"]);
        assert!(shapes.len() < 600);
        assert!(
            shapes
                .iter()
                .any(|s| matches!(s, Shape::Circle(c) if c.fill == AMBER))
        );
        assert!(
            shapes
                .iter()
                .any(|s| matches!(s, Shape::LineSegment { stroke, .. } if stroke.color == MAGENTA))
        );
        let repeated = [east, east];
        storm.history_lat_lon = &repeated[..1];
        storm.cone_polygon_lat_lon = &repeated;
        assert!(
            render(pane(), 1.0, |p| draw_storm_forecast_cones(
                p,
                pane(),
                &cam,
                std::slice::from_ref(&storm),
            ))
            .is_empty()
        );
    }

    #[test]
    fn scit_tags_rings_tracks_and_dashed_cones_use_physical_pixel_strokes() {
        use StormTrendArrow::*;
        let cam = MercatorCamera::default();
        let here = ll(400.0, 250.0);
        let history = [ll(300.0, 325.0), ll(350.0, 287.5), here];
        let polygon = [here, ll(610.0, 35.0), ll(685.0, 110.0), here];
        for (dbz, color, trend, arrow, arrow_color) in [
            (62.0, MAGENTA, Intensifying, "^", RED),
            (60.0, MAGENTA, Steady, "=", GREEN),
            (50.0, AMBER, Weakening, "v", CYAN),
            (49.0, GREEN, Steady, "=", GREEN),
        ] {
            let storm = StormConeOverlayItem {
                max_dbz: dbz,
                trend,
                history_lat_lon: &history,
                cone_polygon_lat_lon: &polygon,
                ..cell("A1")
            };
            let shapes = render(pane(), 2.0, |p| {
                draw_storm_forecast_cones(p, pane(), &cam, std::slice::from_ref(&storm))
            });
            let tag = format!("A1 {dbz:.0}dBZ NE 34kt {arrow}");
            assert_eq!(labels(&shapes), [tag.as_str(), "+15", "+30", "+60"]);
            assert!(shapes.iter().any(|s| matches!(s, Shape::Text(t)
                if t.galley.text() == tag && t.galley.job.sections.last().unwrap().format.color == arrow_color)));
            assert!(shapes.iter().any(|s| matches!(s, Shape::Path(path)
                if path.fill == color.gamma_multiply_u8(36) && path.points.len() == 3)));
            assert!(shapes.iter().filter(|s| matches!(s, Shape::LineSegment { points, stroke }
                if stroke.color == color && stroke.width == 0.5 && points[0].distance(points[1]) < 6.1)).count() > 25);
            let rings: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Circle(c) if c.stroke == Stroke::new(0.5, color) => Some(c.radius),
                    _ => None,
                })
                .collect();
            assert_eq!(rings.len(), 4);
            assert!(rings.windows(2).all(|r| r[0] < r[1]));
            assert_eq!(
                shapes
                    .iter()
                    .filter(|s| matches!(s, Shape::Circle(c) if c.radius == 2.25))
                    .count(),
                2
            );
            assert!(
                shapes
                    .iter()
                    .filter(|s| matches!(s, Shape::Circle(c) if c.radius == 1.0))
                    .count()
                    > 15
            );
            assert_eq!(
                shapes
                    .iter()
                    .filter(|s| matches!(s, Shape::LineSegment { stroke, .. }
                if stroke.width == 0.5 && stroke.color == Color32::from_rgb(0x39, 0x4D, 0x66)))
                    .count(),
                2
            );
        }
    }

    #[test]
    fn crowded_edge_keeps_strongest_tag_and_both_centroids() {
        let clip = Rect::from_min_size(pane().min + vec2(0.0, 236.0), vec2(310.0, 28.0));
        let mut cells = [cell("B2"), cell("C3")];
        for (i, storm) in cells.iter_mut().enumerate() {
            (storm.lat, storm.lon) = ll(90.0 + i as f64 * 15.0, 250.0);
            storm.max_dbz = 45.0 + i as f32 * 20.0;
            storm.forecast_rings.clear();
        }
        for _ in 0..2 {
            let shapes = render(clip, 1.0, |p| {
                draw_storm_forecast_cones(
                    &p.with_clip_rect(clip),
                    pane(),
                    &MercatorCamera::default(),
                    &cells,
                );
            });
            assert_eq!(labels(&shapes), ["C3 65dBZ NE 34kt ^"]);
            assert_eq!(
                shapes
                    .iter()
                    .filter(|s| matches!(s, Shape::Circle(_)))
                    .count(),
                2
            );
            cells.reverse();
        }
    }

    #[test]
    fn twenty_nearby_cells_keep_distinct_tags_and_clear_centroids() {
        let ids: Vec<_> = (0..20)
            .map(|i| format!("{}{}", if i < 10 { "A" } else { "B" }, i % 10))
            .collect();
        let storms: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let mut storm = cell(id);
                (storm.lat, storm.lon) = ll(400.0 + (i % 3) as f64, 250.0 + (i % 2) as f64);
                storm.max_dbz = 45.0 + i as f32;
                storm
            })
            .collect();
        let shapes = render(pane(), 1.25, |p| {
            draw_storm_forecast_cones(p, pane(), &MercatorCamera::default(), &storms)
        });
        let mut tags = Vec::new();
        let mut text_bounds = Vec::new();
        for shape in &shapes {
            if let Shape::Rect(r) = shape
                && r.fill == Color32::from_rgba_unmultiplied(6, 10, 15, 220)
            {
                assert!(pane().contains_rect(r.rect));
                assert!(!r.rect.contains(pane().center()));
                assert!(tags.iter().all(|&other| !r.rect.intersects(other)));
                tags.push(r.rect);
            }
            if let Shape::Text(t) = shape {
                let bounds = Rect::from_min_size(t.pos, t.galley.size());
                assert!(text_bounds.iter().all(|&other| !bounds.intersects(other)));
                text_bounds.push(bounds);
            }
        }
        assert_eq!(tags.len(), 20);
        for time in ["+15", "+30", "+60"] {
            assert!(labels(&shapes).iter().filter(|&&s| s == time).count() <= 1);
        }
        for id in ids {
            assert!(labels(&shapes).iter().any(|s| s.starts_with(&id)));
        }
    }
}
