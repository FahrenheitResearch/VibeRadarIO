//! Tactical map layers. All geographic pairs are WGS84 (latitude, longitude) in degrees.
//! The view models borrow the analysis geometry so repainting need not copy the tracks.

use egui::emath::GuiRounding;
use egui::epaint::{Mesh, RectShape};
use egui::text::{LayoutJob, TextFormat};
use egui::{Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2, vec2};
use rs_arwen::ForecastConeRing;
use rs_core::{MercatorCamera, destination_lat_lon};

// Workstation colors matching theme.rs.
const AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const SKY: Color32 = Color32::from_rgb(56, 189, 248);
const EMERALD: Color32 = Color32::from_rgb(16, 185, 129);
const COBALT: Color32 = Color32::from_rgb(59, 116, 255);
const CRIMSON: Color32 = Color32::from_rgb(244, 63, 94);
const TEXT: Color32 = Color32::from_rgb(241, 245, 249);
const OBSIDIAN: Color32 = Color32::from_rgba_unmultiplied_const(9, 13, 22, 226);
const SPECULAR: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 56);
const BADGE_GLASS: Color32 = Color32::from_rgba_unmultiplied_const(14, 21, 36, 224);
const HALO: Color32 = Color32::from_rgba_unmultiplied_const(3, 7, 15, 210);
const COLD_FRONT_WIDTH: f32 = 2.5;
const BADGE_INSET: f32 = 4.0;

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
    pub forecast_rings: &'a [ForecastConeRing],
}

impl StormConeOverlayItem<'_> {
    fn is_severe(&self) -> bool {
        self.max_dbz >= 60.0 || self.trend == StormTrendArrow::Intensifying
    }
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
    if !d.is_finite() {
        return None;
    }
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
    if first >= last {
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
    let length_sq = start.distance_sq(end);
    (length_sq > 0.0 && length_sq.is_finite()).then_some((start, end))
}

/// Preserve dash and symbol spacing across samples, breaking at gaps and re-entry.
fn visible_runs(
    clip: Rect,
    points: impl IntoIterator<Item = Option<Pos2>>,
) -> impl Iterator<Item = Vec<Pos2>> {
    // The trailing gap flushes the last run without buffering all paths.
    let mut points = points.into_iter().chain([None]);
    let mut prev = None;
    std::iter::from_fn(move || {
        let mut path = Vec::new();
        for p in points.by_ref() {
            let start = prev;
            prev = p;
            if let (Some(a), Some(b)) = (start, p)
                && let Some((from, to)) = clip_segment(clip, a, b)
            {
                if path.is_empty() {
                    path.push(from);
                }
                path.push(to);
            }
            if !path.is_empty() && !p.is_some_and(|p| clip.contains(p)) {
                return Some(path);
            }
        }
        None
    })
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
                    // All three strokes use the same semicircle in the front's local axes.
                    static ARC: std::sync::LazyLock<[(f32, f32); 13]> =
                        std::sync::LazyLock::new(|| {
                            std::array::from_fn(|i| {
                                (i as f32 * std::f32::consts::PI / 12.0).sin_cos()
                            })
                        });
                    let arc = ARC
                        .iter()
                        .map(|&(sin, cos)| p + (right * sin - along * cos) * 6.0);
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

fn draw_badge(painter: &Painter, rect: Rect, text: std::sync::Arc<egui::Galley>, accent: Color32) {
    let px = painter.pixels_per_point().recip();
    painter.rect(
        rect,
        5,
        BADGE_GLASS,
        Stroke::new(px, accent.gamma_multiply_u8(175)),
        StrokeKind::Inside,
    );
    painter.galley(rect.center() - text.size() * 0.5, text, TEXT);
}

/// Draw AWIPS-style fronts and one badge on the longest visible run of each boundary.
pub fn draw_mesoscale_boundaries(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    boundaries: &[BoundaryOverlayItem<'_>],
) {
    if !crate::viewport::valid_pane(rect) {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let clip = painter.clip_rect();
    if !clip.is_positive() || !clip.is_finite() {
        return;
    }
    let scale = painter.pixels_per_point();
    let px = scale.recip();
    let mut badges = Vec::new();
    let mut shapes = Vec::new();
    for boundary in boundaries {
        let (label, color, width, dashed) = match boundary.style {
            BoundaryStyle::Dryline => ("DL", AMBER, 2.0, false),
            BoundaryStyle::OutflowBoundary => ("OFB", SKY, 2.0, true),
            BoundaryStyle::ColdFront => ("CF", COBALT, COLD_FRONT_WIDTH, false),
            BoundaryStyle::ConvergenceLine => ("CONV", EMERALD, 1.75, true),
        };
        let points = boundary
            .points_lat_lon
            .iter()
            .map(|&ll| project(rect, camera, ll));
        let mut longest = 0.0;
        let mut candidates = [None; 5];
        for mut path in visible_runs(clip, points) {
            let length: f32 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
            if length > longest {
                longest = length;
                candidates = [0.5, 0.3, 0.7, 0.15, 0.85].map(|f| point_on_path(&path, length * f));
            }
            // Match the glow, dark keyline and ink at joins and along each symbol.
            let strokes = [
                Stroke::new(width + 6.0, color.gamma_multiply_u8(48)),
                Stroke::new(width + 2.0 * px, HALO),
                Stroke::new(width, color),
            ];
            for (i, stroke) in strokes.into_iter().enumerate() {
                let index = shapes.len();
                if dashed {
                    Shape::dashed_line_many(&path, stroke, 10.0, 6.0, &mut shapes);
                } else {
                    // Reserve the stroke below its symbols so the last layer
                    // can take ownership of the path after decoration.
                    shapes.push(Shape::Noop);
                }
                decorate_front(&path, boundary.style, stroke, &mut shapes);
                if !dashed {
                    let line = if i == strokes.len() - 1 {
                        std::mem::take(&mut path)
                    } else {
                        path.clone()
                    };
                    shapes[index] = Shape::line(line, stroke);
                }
            }
            painter.extend(shapes.drain(..));
        }
        if longest > 0.0 {
            let text = painter.layout_no_wrap(
                label.into(),
                FontId::monospace(11.0),
                color.lerp_to_gamma(TEXT, 0.35),
            );
            let size = text.size() + vec2(12.0, 5.0);
            let safe = clip.shrink2(size * 0.5 + Vec2::splat(2.0 * px));
            if !safe.is_positive() || longest < size.x + 8.0 {
                continue;
            }
            // Crossing boundaries often share a midpoint. Move along the
            // front before dropping a badge, keeping its association clear.
            for p in candidates.into_iter().flatten() {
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
        draw_badge(&painter, badge, text, color);
    }
}

fn intensity(dbz: f32) -> Color32 {
    if dbz >= 60.0 {
        CRIMSON
    } else if dbz >= 50.0 {
        AMBER
    } else {
        EMERALD
    }
}

fn draw_cone(
    painter: &Painter,
    mut polygon: Vec<Pos2>,
    center: Pos2,
    motion: Vec2,
    color: Color32,
) {
    polygon.dedup();
    if polygon.first() == polygon.last() {
        polygon.pop();
    }
    let clip = painter.clip_rect();
    if polygon.len() < 3 || !clip.intersects(Rect::from_points(&polygon)) {
        return;
    }
    let px = painter.pixels_per_point().recip();
    // A single triangle fan interpolates opacity down the convex envelope
    // without stacking translucent seams between forecast intervals.
    let mut fill = Mesh::default();
    fill.reserve_vertices(polygon.len());
    fill.reserve_triangles(polygon.len() - 2);
    let length_sq = motion.length_sq();
    for (i, &p) in polygon.iter().enumerate() {
        let progress = if length_sq > 1.0 {
            ((p - center).dot(motion) / length_sq).clamp(0.0, 1.0)
        } else {
            // A stationary cell's expanding rings supply the radial fade.
            0.75
        };
        let alpha = (24.0 - 19.0 * progress).round() as u8;
        fill.colored_vertex(p, color.gamma_multiply_u8(alpha));
        if i >= 2 {
            fill.add_triangle(0, i as u32 - 1, i as u32);
        }
    }
    painter.add(Shape::mesh(fill));
    let perimeter = polygon.iter().chain(polygon.first()).copied().map(Some);
    let mut dashes = Vec::new();
    for edge in visible_runs(clip, perimeter) {
        for stroke in [
            Stroke::new(4.0 * px, color.gamma_multiply_u8(58)),
            Stroke::new(px, color),
        ] {
            Shape::dashed_line_many(&edge, stroke, 6.0, 4.0, &mut dashes);
        }
        painter.extend(dashes.drain(..));
    }
}

struct LeadBadge {
    fix: Pos2,
    normal: Vec2,
    minutes: u32,
    color: Color32,
}

fn motion_chevron(painter: &Painter, start: Pos2, end: Pos2, color: Color32) -> Option<Rect> {
    let delta = end - start;
    if delta == Vec2::ZERO {
        return None;
    }
    let along = delta.normalized();
    // Keep the glyph clear of the centroid when zoomed out to a short track.
    let tip = start + along * delta.length().max(17.0);
    let wing = vec2(-along.y, along.x) * 5.0;
    let base = tip - along * 8.0;
    let points = [base + wing, tip, base - wing];
    for stroke in [
        Stroke::new(8.0, color.gamma_multiply_u8(58)),
        Stroke::new(4.0, HALO),
        Stroke::new(2.0, color.lerp_to_gamma(TEXT, 0.55)),
    ] {
        painter.add(Shape::line(points.to_vec(), stroke));
    }
    Some(Rect::from_points(&points).expand(3.0))
}

fn draw_track(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    cell: &StormConeOverlayItem<'_>,
    center: Pos2,
    badges: &mut Vec<LeadBadge>,
    occupied: &mut Vec<Rect>,
) {
    let clip = painter.clip_rect();
    let px = painter.pixels_per_point().recip();
    let color = intensity(cell.max_dbz);
    let tail = if cell.max_dbz >= 50.0 { AMBER } else { EMERALD };
    let fix_clip = clip.expand(3.0);
    let fixes = cell
        .history_lat_lon
        .iter()
        .map(|&ll| project(rect, camera, ll))
        .inspect(|point| {
            if let Some(fix) = *point
                && fix_clip.contains(fix)
                && fix.distance_sq(center) > 9.0
            {
                painter.circle(fix, 2.25, tail, Stroke::new(px, HALO));
            }
        });
    for path in visible_runs(clip, fixes.chain([Some(center)])) {
        painter.extend(Shape::dotted_line(&path, tail, 5.0, 1.0));
    }

    // Keep the usual 15/30/45/60 minute fixes inline, retaining longer forecasts.
    let mut inline = [None; 4];
    let mut extra;
    let n = cell.forecast_rings.len();
    let forecast = if n <= inline.len() {
        &mut inline[..n]
    } else {
        extra = vec![None; n];
        extra.as_mut_slice()
    };
    for (point, ring) in forecast.iter_mut().zip(cell.forecast_rings) {
        *point = project(rect, camera, (ring.lat, ring.lon));
    }
    // Stroke each continuous run as a unit so adjacent segments share a join
    // without stacking alpha at the forecast fixes.
    let spine = std::iter::once(Some(center)).chain(forecast.iter().copied());
    let mut chevron = None;
    for (i, path) in visible_runs(clip, spine).enumerate() {
        if i == 0
            && cell.is_severe()
            && let (Some(&start), Some(&end)) = (path.first(), path.last())
        {
            chevron = Some((start, point_on_path(&path, 28.0).unwrap_or(end)));
        }
        painter.add(Shape::line(
            path.clone(),
            Stroke::new(8.0, color.gamma_multiply_u8(32)),
        ));
        painter.add(Shape::line(
            path.clone(),
            Stroke::new(4.0, color.gamma_multiply_u8(76)),
        ));
        painter.add(Shape::line(
            path,
            Stroke::new(1.5, color.lerp_to_gamma(TEXT, 0.35)),
        ));
    }
    for (ring, &point) in cell.forecast_rings.iter().zip(forecast.iter()) {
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
        // Keep the individual tiers faint even when all four coincide.
        let alpha = match ring.lead_minutes {
            15 => 10,
            30 => 8,
            45 => 6,
            60 => 4,
            _ => 0,
        };
        if clip.expand(radius + px).contains(p) {
            painter.circle(
                p,
                radius,
                color.gamma_multiply_u8(alpha),
                Stroke::new(px, color),
            );
        }
        if clip.contains(p) {
            painter.circle(
                p,
                2.0,
                color.lerp_to_gamma(TEXT, 0.55),
                Stroke::new(px, HALO),
            );
            if alpha > 0 {
                let delta = p - center;
                badges.push(LeadBadge {
                    fix: p,
                    normal: if delta == Vec2::ZERO {
                        Vec2::UP
                    } else {
                        vec2(delta.y, -delta.x).normalized()
                    },
                    minutes: ring.lead_minutes,
                    color,
                });
            }
        }
    }
    if let Some((start, end)) = chevron
        && let Some(bounds) = motion_chevron(painter, start, end, color)
    {
        occupied.push(bounds);
    }
}

fn storm_tag(cell: &StormConeOverlayItem<'_>) -> LayoutJob {
    const COMPASS: [&str; 16] = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
        "NW", "NNW",
    ];
    let dir = COMPASS[(cell.motion_dir_deg.rem_euclid(360.0) / 22.5).round() as usize % 16];
    let (arrow, color) = match cell.trend {
        StormTrendArrow::Intensifying => ("^", CRIMSON),
        StormTrendArrow::Steady => ("=", EMERALD),
        StormTrendArrow::Weakening => ("v", SKY),
    };
    let font = FontId::monospace(12.0);
    let mut job = LayoutJob::simple_singleline(format!("{} · ", cell.id), font.clone(), TEXT);
    job.append(
        &format!("{:.0} dBZ", cell.max_dbz),
        0.0,
        TextFormat::simple(
            font.clone(),
            intensity(cell.max_dbz).lerp_to_gamma(TEXT, 0.4),
        ),
    );
    job.append(
        &format!(" · {dir} {:.0}kt ", cell.motion_speed_kt),
        0.0,
        TextFormat::simple(font.clone(), TEXT),
    );
    job.append(
        arrow,
        0.0,
        TextFormat::simple(font, color.lerp_to_gamma(TEXT, 0.3)),
    );
    job
}

// Intersect after snapping so fractional scale factors preserve the inset.
fn storm_badge_rect(
    painter: &Painter,
    preferred: Pos2,
    size: Vec2,
    occupied: &[Rect],
) -> Option<Rect> {
    let bounds = painter.clip_rect().shrink(BADGE_INSET);
    let safe = bounds.shrink2(size * 0.5);
    if safe.is_negative() {
        return None;
    }
    let badge = Rect::from_center_size(safe.clamp(preferred), size)
        .round_to_pixels(painter.pixels_per_point())
        .intersect(bounds);
    let padded = badge.expand(2.0);
    (!occupied.iter().any(|r| r.intersects(padded))).then_some(badge)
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
    // Step from the first usable row, even at the edge. Otherwise clamping
    // can collapse two rows and leave no space for times along the track.
    let safe = painter.clip_rect().shrink(BADGE_INSET).shrink2(size * 0.5);
    if safe.is_negative() {
        return None;
    }
    let anchor = Pos2::new(center.x, safe.clamp(center).y);
    let side = if toward_east { -1.0 } else { 1.0 };
    let offset = size.x * 0.5 + 10.0;
    for row in 0..=12 {
        let y = row as f32 * (size.y + 4.0);
        for dy in [-y, y] {
            for dx in [side * offset, -side * offset, 0.0] {
                if let Some(tag) = storm_badge_rect(painter, anchor + vec2(dx, dy), size, occupied)
                {
                    return Some(tag);
                }
            }
        }
    }
    None
}

fn draw_tag_face(painter: &Painter, rect: Rect, accent: Color32, severe: bool) {
    let px = painter.pixels_per_point().recip();
    painter.rect(
        rect,
        6,
        OBSIDIAN,
        Stroke::new(px, SPECULAR),
        StrokeKind::Inside,
    );
    if severe {
        painter.hline(
            rect.left() + 7.0..=rect.right() - 7.0,
            rect.top() + 1.5 * px,
            Stroke::new(px, Color32::from_white_alpha(68)),
        );
    }
    let bar = Rect::from_min_size(
        rect.min + vec2(5.0, 4.0),
        vec2(3.0 * px, rect.height() - 8.0),
    );
    painter.add(
        RectShape::filled(bar.expand(2.0), 4, accent.gamma_multiply_u8(110)).with_blur_width(7.0),
    );
    painter.rect_filled(bar, 2, accent);
}

/// Draw SCIT history, uncertainty envelopes, forecast rings and collision-free IDs.
pub fn draw_storm_forecast_cones(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    cells: &[StormConeOverlayItem<'_>],
) {
    if !crate::viewport::valid_pane(rect) {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let clip = painter.clip_rect();
    if !clip.is_positive() || !clip.is_finite() {
        return;
    }
    let scale = painter.pixels_per_point();
    let px = scale.recip();
    let mut tracks = Vec::with_capacity(cells.len());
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
            let motion = cell
                .forecast_rings
                .last()
                .and_then(|ring| project(rect, camera, (ring.lat, ring.lon)))
                .map_or(Vec2::ZERO, |end| end - center);
            draw_cone(&painter, polygon, center, motion, intensity(cell.max_dbz));
        }
        tracks.push((cell, center));
    }
    let mut badges = Vec::new();
    let mut occupied = Vec::new();
    for &(cell, center) in &tracks {
        draw_track(
            &painter,
            rect,
            camera,
            cell,
            center,
            &mut badges,
            &mut occupied,
        );
        if clip.contains(center) {
            occupied.push(Rect::from_center_size(center, Vec2::splat(12.0)));
        }
    }

    // Strongest first if space is limited. Emit all leader lines underneath
    // every tag, then give the remaining space to secondary time annotations.
    tracks.retain(|&(_, center)| clip.contains(center));
    tracks.sort_by(|a, b| b.0.max_dbz.total_cmp(&a.0.max_dbz).then(a.0.id.cmp(b.0.id)));
    let mut tags = Vec::with_capacity(tracks.len());
    for &(cell, center) in &tracks {
        let text = painter.layout_job(storm_tag(cell));
        // Leave 13 points before the readout for the severity bar and 7 after.
        let padding = (clip.shrink(BADGE_INSET).height() - text.size().y).clamp(5.0, 8.0);
        let size = text.size() + vec2(20.0, padding);
        let east = cell.motion_dir_deg.to_radians().sin() > 0.0;
        if let Some(tag) = tag_position(&painter, center, size, east, &occupied) {
            let line = [center, tag.clamp(center)];
            let color = intensity(cell.max_dbz);
            painter.line_segment(line, Stroke::new(3.0 * px, HALO));
            painter.line_segment(line, Stroke::new(px, color));
            occupied.push(tag);
            tags.push((tag, text, color, cell.is_severe()));
        }
    }
    for (cell, center) in tracks.into_iter().rev() {
        painter.circle(center, 4.0, intensity(cell.max_dbz), Stroke::new(1.5, HALO));
    }
    for (tag, text, color, severe) in tags {
        draw_tag_face(&painter, tag, color, severe);
        painter.galley(
            tag.center() + vec2(3.0, 0.0) - text.size() * 0.5,
            text,
            TEXT,
        );
    }
    draw_lead_badges(&painter, badges, &mut occupied);
}

fn draw_lead_badges(painter: &Painter, badges: Vec<LeadBadge>, occupied: &mut Vec<Rect>) {
    let mut labeled_fixes: Vec<(Pos2, u32)> = Vec::new();
    for LeadBadge {
        fix,
        normal,
        minutes,
        color,
    } in badges
    {
        if labeled_fixes
            .iter()
            .any(|&(other, time)| time == minutes && fix.distance(other) < 10.0)
        {
            continue;
        }
        let text = painter.layout_no_wrap(
            format!("+{minutes}m"),
            FontId::monospace(10.0),
            color.lerp_to_gamma(TEXT, 0.5),
        );
        let size = text.size() + vec2(9.0, 4.0);
        // Try either side of the track first. Project the badge half-size
        // onto its normal so even a diagonal track clears the nearest corner.
        let side = normal * (normal.abs().dot(size * 0.5) + 5.0);
        let x = Vec2::RIGHT * (size.x * 0.5 + 5.0);
        let y = Vec2::UP * (size.y * 0.5 + 5.0);
        for offset in [side, -side, y, -y, x, -x, x + y, y - x, x - y, -x - y] {
            if let Some(tick) = storm_badge_rect(painter, fix + offset, size, occupied)
                && !tick.expand(3.0).contains(fix)
            {
                occupied.push(tick);
                labeled_fixes.push((fix, minutes));
                draw_badge(painter, tick, text, color);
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
        static RINGS: std::sync::LazyLock<[ForecastConeRing; 4]> = std::sync::LazyLock::new(|| {
            [15, 30, 45, 60].map(|lead_minutes| {
                let (lat, lon) = ll(
                    400.0 + 4.0 * lead_minutes as f64,
                    250.0 - 3.0 * lead_minutes as f64,
                );
                ForecastConeRing {
                    lead_minutes,
                    lat,
                    lon,
                    radius_km: lead_minutes as f32 * 0.5,
                }
            })
        });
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
            forecast_rings: RINGS.as_slice(),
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
            (ColdFront, "CF", COBALT),
            (OutflowBoundary, "OFB", SKY),
            (ConvergenceLine, "CONV", EMERALD),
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
            assert!(shapes.iter().any(|s| matches!(s, Shape::Rect(r)
                if r.fill == BADGE_GLASS && r.corner_radius == egui::CornerRadius::same(5)
                    && r.stroke == Stroke::new(0.8, color.gamma_multiply_u8(175)))));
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
                    let (glow, rest) = paths.split_at(paths.len() / 3);
                    let (halo, ink) = rest.split_at(glow.len());
                    assert_eq!(glow.len(), ink.len());
                    assert_eq!(glow[0].points, ink[0].points);
                    assert!(glow[0].stroke.width > halo[0].stroke.width);
                    assert_eq!(halo[0].points, ink[0].points);
                    assert_eq!(
                        halo[0].stroke,
                        Stroke::new(halo[0].stroke.width, HALO).into()
                    );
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
                                    if h == points && bg.color == HALO && bg.width > stroke.width
                            )));
                            assert!(shapes.iter().any(|s| matches!(s,
                                Shape::LineSegment { points: h, stroke: glow }
                                    if h == points && glow.color == color.gamma_multiply_u8(48)
                                        && glow.width > stroke.width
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
                Shape::Rect(r) if r.fill == BADGE_GLASS => Some(r.rect),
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
    fn visible_runs_split_at_gaps_and_flush_the_last_segment() {
        let clip = Rect::from_min_size(Pos2::ZERO, Vec2::splat(10.0));
        let a = Pos2::new(1.0, 2.0);
        let b = Pos2::new(4.0, 2.0);
        let outside = Pos2::new(12.0, 2.0);
        let edge = Pos2::new(10.0, 2.0);
        let mut runs = visible_runs(
            clip,
            [Some(a), Some(b), None, Some(a), Some(outside), Some(b)],
        );
        assert_eq!(runs.next().unwrap(), [a, b]);
        assert_eq!(runs.next().unwrap(), [a, edge]);
        assert_eq!(runs.next().unwrap(), [edge, b]);
        assert!(runs.next().is_none());
    }

    #[test]
    fn invalid_panes_are_rejected_before_clip_intersection() {
        let cam = MercatorCamera::default();
        let shapes = render(pane(), 1.0, |p| {
            for view in [
                Rect::NAN,
                Rect::EVERYTHING,
                Rect::NOTHING,
                Rect::from_min_max(pos2(-f32::MAX, 0.0), pos2(f32::MAX, 600.0)),
                Rect::from_min_max(pos2(f32::NAN, 0.0), pos2(800.0, 600.0)),
            ] {
                let front = BoundaryOverlayItem {
                    style: BoundaryStyle::ColdFront,
                    points_lat_lon: &[ll(20.0, 30.0), ll(600.0, 250.0)],
                };
                draw_mesoscale_boundaries(p, view, &cam, &[front]);
                draw_storm_forecast_cones(p, view, &cam, &[cell("A1")]);
            }
        });
        assert!(shapes.is_empty());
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
        storm.forecast_rings = &[];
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
                .any(|s| matches!(s, Shape::LineSegment { stroke, .. } if stroke.color == CRIMSON))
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
            (64.0, CRIMSON, Intensifying, "^", CRIMSON),
            (60.0, CRIMSON, Steady, "=", EMERALD),
            (50.0, AMBER, Weakening, "v", SKY),
            (49.0, EMERALD, Steady, "=", EMERALD),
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
            let tag = format!("A1 · {dbz:.0} dBZ · NE 34kt {arrow}");
            assert_eq!(
                labels(&shapes),
                [tag.as_str(), "+15m", "+30m", "+45m", "+60m"]
            );
            assert!(shapes.iter().any(|s| matches!(s, Shape::Text(t)
                if t.galley.text() == tag && t.galley.job.sections.last().unwrap().format.color == arrow_color.lerp_to_gamma(TEXT, 0.3))));
            assert!(shapes.iter().any(|s| matches!(s, Shape::Mesh(fill)
                if fill.vertices.len() == 3
                    && fill.vertices[0].color == color.gamma_multiply_u8(24)
                    && fill.vertices[1..].iter().all(|v| v.color.a() < 8))));
            let spine: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Path(path) if path.points.len() == 5 => Some(path),
                    _ => None,
                })
                .collect();
            assert_eq!(spine.len(), 3);
            assert!(spine.windows(2).all(|pair| pair[0].points == pair[1].points
                && pair[0].stroke.width > pair[1].stroke.width));
            assert_eq!(spine[0].points[0], pane().center());
            for (p, ring) in spine[0].points[1..].iter().zip(storm.forecast_rings) {
                assert_eq!(Some(*p), project(pane(), &cam, (ring.lat, ring.lon)));
            }
            assert!(shapes.iter().filter(|s| matches!(s, Shape::LineSegment { points, stroke }
                if stroke.color == color && stroke.width == 0.5 && points[0].distance(points[1]) < 6.1)).count() > 25);
            let rings: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Circle(c) if c.stroke == Stroke::new(0.5, color) => {
                        Some((c.radius, c.fill.a()))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(rings.len(), 4);
            assert!(rings.windows(2).all(|r| r[0].0 < r[1].0 && r[0].1 > r[1].1));
            assert!(rings.iter().all(|&(_, alpha)| (1..=10).contains(&alpha)));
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
            let face = shapes
                .iter()
                .find_map(|s| match s {
                    Shape::Rect(r) if r.fill == Color32::from_rgba_unmultiplied(9, 13, 22, 226) => {
                        Some(r)
                    }
                    _ => None,
                })
                .unwrap();
            assert_eq!(face.corner_radius, egui::CornerRadius::same(6));
            assert_eq!(face.stroke, Stroke::new(0.5, SPECULAR));
            assert!(shapes.iter().any(|s| matches!(s, Shape::Rect(r)
                if r.fill == color && r.rect.width() == 1.5 && face.rect.contains_rect(r.rect)
                && r.rect.right() < face.rect.left() + 10.0)));
            assert!(shapes.iter().any(|s| matches!(s, Shape::Rect(r)
                if r.fill == color.gamma_multiply_u8(110) && r.blur_width > 0.0)));
            assert_eq!(
                shapes
                    .iter()
                    .filter(|s| matches!(s, Shape::Rect(r)
                if r.fill == BADGE_GLASS && r.corner_radius == egui::CornerRadius::same(5)
                && r.stroke.width == 0.5 && !r.rect.intersects(face.rect)))
                    .count(),
                4
            );
        }
    }

    #[test]
    fn severe_and_intensifying_tracks_get_a_forward_chevron_and_specular_edge() {
        for (dbz, trend, expected) in [
            (60.0, StormTrendArrow::Steady, true),
            (48.0, StormTrendArrow::Intensifying, true),
            (59.9, StormTrendArrow::Steady, false),
        ] {
            let storm = StormConeOverlayItem {
                max_dbz: dbz,
                trend,
                ..cell("A1")
            };
            let shapes = render(pane(), 1.25, |p| {
                draw_storm_forecast_cones(
                    p,
                    pane(),
                    &MercatorCamera::default(),
                    std::slice::from_ref(&storm),
                )
            });
            let wings: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Path(path) if path.points.len() == 3 && !path.closed => Some(path),
                    _ => None,
                })
                .collect();
            assert_eq!(wings.len(), if expected { 3 } else { 0 });
            for path in wings {
                let base = path.points[0].lerp(path.points[2], 0.5);
                let direction = (path.points[1] - base).normalized();
                assert!(direction.dot(vec2(0.8, -0.6)) > 0.999);
            }
            assert_eq!(
                shapes
                    .iter()
                    .any(|s| matches!(s, Shape::LineSegment { stroke, .. }
                if stroke.color == Color32::from_white_alpha(68))),
                expected
            );
        }
    }

    #[test]
    fn coincident_storm_tags_and_leads_stay_inset_and_disjoint_near_corners() {
        let clip = pane().shrink(17.25);
        for (x, y) in [(18., 18.), (782., 18.), (18., 482.), (782., 482.)] {
            let mut cells = [cell("A1"), cell("B2")];
            let mut rings = cells[0].forecast_rings.to_vec();
            for ring in &mut rings {
                let dx = 4.0 * f64::from(ring.lead_minutes);
                (ring.lat, ring.lon) = ll(if x < 400.0 { x + dx } else { x - dx }, y);
            }
            for storm in &mut cells {
                (storm.lat, storm.lon) = ll(x, y);
                storm.forecast_rings = &rings;
            }
            for scale in [1.0, 1.25, 2.0] {
                let shapes = render(clip, scale, |p| {
                    draw_storm_forecast_cones(
                        &p.with_clip_rect(clip),
                        pane(),
                        &MercatorCamera::default(),
                        &cells,
                    )
                });
                let mut faces = Vec::new();
                for shape in &shapes {
                    if let Shape::Rect(r) = shape
                        && (r.fill == OBSIDIAN || r.fill == BADGE_GLASS)
                    {
                        assert!(clip.shrink(4.0).contains_rect(r.rect));
                        assert!(
                            faces
                                .iter()
                                .all(|other| !r.rect.expand(2.0).intersects(*other))
                        );
                        faces.push(r.rect);
                    }
                    if let Shape::Text(t) = shape {
                        assert!(clip.contains_rect(t.visual_bounding_rect()));
                    }
                }
                assert_eq!(faces.len(), 6);
                assert_eq!(labels(&shapes).len(), faces.len());
            }
        }
    }

    #[test]
    fn lead_badges_switch_sides_to_clear_another_storm_tag() {
        let mut northbound = cell("A1");
        northbound.motion_dir_deg = 0.0;
        let mut rings = northbound.forecast_rings.to_vec();
        for ring in &mut rings {
            (ring.lat, ring.lon) = ll(400.0, 250.0 - 3.0 * ring.lead_minutes as f64);
        }
        northbound.forecast_rings = &rings;
        let mut neighbor = cell("B2");
        (neighbor.lat, neighbor.lon) = ll(390.0, 205.0);
        neighbor.forecast_rings = &[];
        let storms = [northbound, neighbor];
        for scale in [1.0, 1.25, 2.0] {
            let shapes = render(pane(), scale, |p| {
                draw_storm_forecast_cones(p, pane(), &MercatorCamera::default(), &storms);
            });
            let mut tags = Vec::new();
            let mut leads = Vec::new();
            for shape in &shapes {
                if let Shape::Rect(r) = shape {
                    if r.fill == OBSIDIAN {
                        tags.push(r.rect);
                    } else if r.fill == BADGE_GLASS {
                        leads.push(r.rect);
                    }
                }
            }
            assert_eq!(tags.len(), 2);
            assert_eq!(leads.len(), 4);
            let spine_x = pane().center().x;
            assert!(leads[0].left() > spine_x);
            assert!(leads[1..].iter().all(|r| r.right() < spine_x));
            for (i, badge) in leads.iter().enumerate() {
                assert!(pane().contains_rect(*badge));
                assert!(
                    tags.iter()
                        .chain(&leads[..i])
                        .all(|r| !r.intersects(*badge))
                );
            }
        }
    }

    #[test]
    fn crowded_edge_keeps_strongest_tag_and_both_centroids() {
        let clip = Rect::from_min_size(pane().min + vec2(0.0, 236.0), vec2(310.0, 28.0));
        let mut cells = [cell("B2"), cell("C3")];
        for (i, storm) in cells.iter_mut().enumerate() {
            (storm.lat, storm.lon) = ll(90.0 + i as f64 * 15.0, 250.0);
            storm.max_dbz = 45.0 + i as f32 * 20.0;
            storm.forecast_rings = &[];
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
            assert_eq!(labels(&shapes), ["C3 · 65 dBZ · NE 34kt ^"]);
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
                && r.fill == OBSIDIAN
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
        for time in ["+15m", "+30m", "+45m", "+60m"] {
            assert!(labels(&shapes).iter().filter(|&&s| s == time).count() <= 1);
        }
        for id in ids {
            assert!(labels(&shapes).iter().any(|s| s.starts_with(&id)));
        }
    }
}
