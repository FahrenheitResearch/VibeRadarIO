//! SPC map symbols and the linked point sounding inspector.

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use egui::emath::GuiRounding;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, pos2, vec2};
use rs_core::{MercatorCamera, MesoField, SoundingLevel, SoundingProfile};

use crate::overlays::{lat_lon_to_pos, rect_bounds};
use crate::theme::{
    ACCENT_AMBER as AMBER, ACCENT_CRIMSON as RED, ACCENT_CYAN, ACCENT_EMERALD as GREEN, BG_CANVAS,
    BORDER_SUBTLE, GLASS_PILL, GLASS_SPECULAR, TEXT_MUTED, TEXT_PRIMARY, card_frame,
    glass_window_frame, mono_readout,
};

const KT: f32 = 1.943_844;
const PINK: Color32 = Color32::from_rgb(255, 101, 210);
const BADGE_RADIUS: u8 = 4;
const MAP_HALO: Color32 = Color32::from_black_alpha(196);

/// A borrowed isoline in field units, with vertices in (latitude, longitude) order.
pub struct ContourLineRef<'a> {
    pub level: f32,
    pub points: &'a [(f64, f64)],
}

impl<'a> From<&'a (f32, Vec<(f64, f64)>)> for ContourLineRef<'a> {
    fn from(line: &'a (f32, Vec<(f64, f64)>)) -> Self {
        Self {
            level: line.0,
            points: &line.1,
        }
    }
}

fn contour_color(field: MesoField) -> Color32 {
    match field {
        MesoField::Mslp => TEXT_PRIMARY,
        MesoField::SbCape | MesoField::Cape03 => Color32::from_rgb(255, 229, 46),
        MesoField::MlCape => AMBER,
        MesoField::Srh01 | MesoField::Srh03 | MesoField::Stp | MesoField::Ehi => PINK,
        MesoField::Dewpoint2m | MesoField::Rh2m => GREEN,
        MesoField::Shear06 | MesoField::Wind10m => ACCENT_CYAN,
        MesoField::SbCin => Color32::from_rgb(132, 175, 255),
        MesoField::Uh25 | MesoField::Temp2m | MesoField::RelVort500 => RED,
        MesoField::Ecape => Color32::from_rgb(255, 248, 74),
        MesoField::Srh05 => AMBER,
        MesoField::EffectiveSrh => PINK,
        MesoField::StpEff => RED,
        MesoField::Scp => Color32::from_rgb(203, 151, 255),
        MesoField::Dcape => Color32::from_rgb(255, 143, 78),
        MesoField::Mfc => GREEN,
        MesoField::Frontogenesis => ACCENT_CYAN,
        MesoField::StreamwiseFrac => Color32::from_rgb(94, 255, 201),
        MesoField::Vppgf => Color32::from_rgb(255, 120, 248),
    }
}

fn contour_label(field: MesoField, level: f32) -> String {
    match field {
        MesoField::Stp | MesoField::StpEff | MesoField::Scp => format!("{level:.1}"),
        MesoField::Mfc | MesoField::Frontogenesis | MesoField::Vppgf => format!("{level:+.1}"),
        MesoField::StreamwiseFrac => format!("{level:.0}%"),
        _ => format!("{level:.0}"),
    }
}

// Classify each vertex once. Shared outside bits reject a segment, and two
// zero codes accept it without dividing by the segment's x and y spans.
fn outcode(rect: Rect, p: Pos2) -> u8 {
    u8::from(p.x < rect.min.x)
        | (u8::from(p.x > rect.max.x) << 1)
        | (u8::from(p.y < rect.min.y) << 2)
        | (u8::from(p.y > rect.max.y) << 3)
}

// Clip before measuring arc length, including when both endpoints are off screen.
fn clip_segment(rect: Rect, a: Pos2, b: Pos2) -> Option<(Pos2, Pos2)> {
    let d = b - a;
    let (mut start, mut end) = (0.0_f32, 1.0_f32);
    for i in 0..2 {
        if d[i] == 0.0 {
            if a[i] < rect.min[i] || a[i] > rect.max[i] {
                return None;
            }
        } else {
            let lo = (rect.min[i] - a[i]) / d[i];
            let hi = (rect.max[i] - a[i]) / d[i];
            start = start.max(lo.min(hi));
            end = end.min(lo.max(hi));
        }
    }
    (start < end).then(|| (a + d * start, if end == 1.0 { b } else { a + d * end }))
}

/// Paint haloed isolines, then place badges on top of all strokes in this layer.
pub fn draw_meso_contours(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    field: MesoField,
    contours: &[(f32, Vec<(f64, f64)>)],
) {
    let painter = painter.with_clip_rect(rect);
    let clip = painter.clip_rect();
    if contours.is_empty() || !clip.is_positive() {
        return;
    }
    let bounds = rect_bounds(rect, camera);
    let color = contour_color(field);
    let scale = painter.pixels_per_point();
    let pixel = scale.recip();
    let badge_clip = clip.intersect(rect.shrink(4.0));
    let mut labels = Vec::new();
    // Isolines arrive grouped by level. Reuse layout across disjoint runs,
    // but never hold font atlas coordinates beyond this paint pass.
    let mut last_label = None;
    for line in contours.iter().map(ContourLineRef::from) {
        if !line.level.is_finite() || line.points.len() < 2 {
            continue;
        }
        let mut path = Vec::new();
        let mut prev = None;
        let mut length = 0.0;
        let mut finish = |path: &mut Vec<Pos2>, length: f32| {
            if path.is_empty() {
                return;
            }
            let path = std::mem::take(path);
            if length >= 105.0 && badge_clip.is_positive() {
                let key = line.level.to_bits();
                if matches!(last_label, Some((level, _)) if level != key) {
                    last_label = None;
                }
                let (_, galley) = last_label.get_or_insert_with(|| {
                    let text = contour_label(field, line.level);
                    (
                        key,
                        painter.layout_no_wrap(text, FontId::monospace(12.0), color),
                    )
                });
                let size = galley.size() + vec2(10.0, 6.0);
                let interval = length / (length / 280.0).round().max(1.0);
                let mut next = interval * 0.5;
                for w in path.windows(2) {
                    let len = w[0].distance(w[1]);
                    while next <= len && len > 0.0 {
                        let badge = Rect::from_center_size(w[0].lerp(w[1], next / len), size)
                            .round_to_pixels(scale);
                        let halo = badge.expand(pixel);
                        let clearance = badge.expand(8.0);
                        if badge_clip.contains_rect(halo)
                            && !labels.iter().any(|(r, _)| clearance.intersects(*r))
                        {
                            labels.push((badge, galley.clone()));
                        }
                        next += interval;
                    }
                    next -= len;
                }
            }
            painter.extend([
                Shape::line(path.clone(), Stroke::new(3.8, BG_CANVAS)),
                Shape::line(path, Stroke::new(1.55, color)),
            ]);
        };
        for &(lat, lon) in line.points {
            let point = (lat.is_finite() && lon.is_finite())
                .then(|| lat_lon_to_pos(rect, &bounds, lat, lon))
                .filter(|p| p.is_finite())
                .map(|p| (p, outcode(clip, p)));
            if let (Some((a, ca)), Some((b, cb))) = (prev, point)
                && ca & cb == 0
                && let Some((from, to)) = if ca | cb == 0 {
                    Some((a, b))
                } else {
                    clip_segment(clip, a, b)
                }
            {
                if path.is_empty() {
                    if ca | cb == 0 {
                        path.reserve(line.points.len().min(64));
                    }
                    path.push(from);
                }
                length += from.distance(to);
                path.push(to);
            }
            if !matches!(point, Some((_, 0))) && !path.is_empty() {
                finish(&mut path, length);
                length = 0.0;
            }
            prev = point;
        }
        finish(&mut path, length);
    }
    let painter = painter.with_clip_rect(badge_clip);
    for (badge, galley) in labels {
        // Follow the rounded rim without darkening the translucent center.
        painter.rect_stroke(
            badge,
            BADGE_RADIUS,
            Stroke::new(pixel, MAP_HALO),
            StrokeKind::Outside,
        );
        painter.rect(
            badge,
            BADGE_RADIUS,
            GLASS_PILL,
            Stroke::new(pixel, color),
            StrokeKind::Inside,
        );
        let origin = (badge.center() - galley.size() * 0.5).round_to_pixels(scale);
        painter.galley(origin, galley, color);
    }
}

/// Draw (latitude, longitude, eastward m/s, northward m/s) winds on a north-up map.
pub fn draw_wind_barbs(
    painter: &Painter,
    rect: Rect,
    camera: &MercatorCamera,
    barbs: &[(f64, f64, f32, f32)],
) {
    let painter = painter.with_clip_rect(rect);
    let clip = painter.clip_rect();
    if barbs.is_empty() || !clip.is_positive() {
        return;
    }
    let bounds = rect_bounds(rect, camera);
    let ink = Stroke::new(1.6, TEXT_PRIMARY);
    // Centered strokes need one extra device pixel on each side of the ink.
    let pixel = painter.pixels_per_point().recip();
    let halo = Stroke::new(ink.width + 2.0 * pixel, Color32::from_black_alpha(180));
    let strokes = [halo, ink];
    for &(lat, lon, u, v) in barbs {
        if !lat.is_finite() || !lon.is_finite() {
            continue;
        }
        let origin = lat_lon_to_pos(rect, &bounds, lat, lon);
        if !clip.contains(origin) {
            continue;
        }
        let speed = u.hypot(v);
        let knots = speed * KT;
        if !knots.is_finite() {
            continue;
        }
        if knots < 3.0 {
            painter.extend(strokes.map(|stroke| Shape::circle_stroke(origin, 4.0, stroke)));
            continue;
        }
        let from = vec2(-u, v) / speed;
        let side = vec2(-from.y, from.x) * if lat < 0.0 { -1.0 } else { 1.0 };
        // A bounded count also protects the renderer from finite missing-data sentinels.
        let units = (knots / 5.0).round().min(80.0) as usize;
        let flags = units / 10;
        let ticks = units % 10;
        let length = (9.0 + 7.0 * flags as f32 + 4.0 * ticks.div_ceil(2) as f32).max(28.0);
        let tip = origin + from * length;
        let gap = if flags > 0 || units == 1 { 3.5 } else { 0.0 };
        let first_tick = tip - from * (7.0 * flags as f32 + gap);
        let tick = side * 10.0 + from * 4.0;
        // Submit the complete halo then the ink with one paint-list lock.
        painter.extend(strokes.into_iter().flat_map(|stroke| {
            let staff = Shape::line_segment([origin, tip], stroke);
            let pennants = (0..flags).map(move |i| {
                let at = tip - from * (7.0 * i as f32);
                Shape::convex_polygon(
                    vec![at, at + side * 10.0, at - from * 5.5],
                    stroke.color,
                    stroke,
                )
            });
            let feathers = (0..ticks.div_ceil(2)).map(move |i| {
                let at = first_tick - from * (4.0 * i as f32);
                let end = at + if i < ticks / 2 { tick } else { tick * 0.5 };
                Shape::line_segment([at, end], stroke)
            });
            std::iter::once(staff).chain(pennants).chain(feathers)
        }));
    }
}

const FREEZING: f32 = 273.15;
const KAPPA: f32 = 287.05 / 1004.0;

// dT/d(ln p) for a saturated pseudoadiabatic ascent (liquid water).
// https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.moist_lapse.html
fn moist_slope(k: f32, p: f32) -> f32 {
    let c = k - FREEZING;
    let e = 6.112 * (17.67 * c / (c + 243.5)).exp();
    let r = 0.622 * e / (p - e).max(0.1);
    let lv = 2.5e6;
    (287.05 * k + lv * r) / (1004.0 + lv * lv * r * 0.622 / (287.05 * k * k))
}

/// Pressure (hPa) and temperature (°C) along the surface parcel path.
/// Use Bolton's LCL temperature, then step in log pressure with the midpoint rule.
fn parcel_path(surface: &SoundingLevel) -> Vec<(f32, f32)> {
    let k = surface.t_c + FREEZING;
    let td = surface.td_c.min(surface.t_c) + FREEZING;
    if !surface.td_c.is_finite() || !(150.0..350.0).contains(&k) || td < 100.0 {
        return Vec::new();
    }
    let lcl_k = 56.0 + ((td - 56.0).recip() + (k / td).ln() / 800.0).recip();
    let lcl_p = surface.p_hpa * (lcl_k / k).powf(1.0 / KAPPA);
    let mut p = surface.p_hpa;
    let mut t = k;
    let mut path = vec![(p, surface.t_c)];
    while p > 100.0 {
        let mut next = (p * 0.99).max(100.0);
        if p > lcl_p {
            next = next.max(lcl_p);
            t = k * (next / surface.p_hpa).powf(KAPPA);
        } else {
            let step = (next / p).ln();
            let mid = t + 0.5 * step * moist_slope(t, p);
            t += step * moist_slope(mid, (p * next).sqrt());
        }
        path.push((next, t - FREEZING));
        p = next;
    }
    path
}

fn skew(plot: Rect, p: f32, t: f32) -> Pos2 {
    skew_at_height(plot, (1000.0 / p).log10(), t)
}

fn skew_at_height(plot: Rect, height: f32, t: f32) -> Pos2 {
    pos2(
        plot.left() + plot.width() * (t + 40.0 + 70.0 * height) / 90.0,
        plot.bottom() - plot.height() * height,
    )
}

fn skew_grid(painter: &Painter, plot: Rect) {
    // Every dry adiabat uses the same pressure samples, independent of the
    // sounding and viewport. Only the affine plot transform changes on resize.
    static SAMPLES: LazyLock<[(f32, f32); 49]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            let ratio = 10.0_f32.powf(-(i as f32) / 48.0);
            ((1000.0 / (1000.0 * ratio)).log10(), ratio.powf(KAPPA))
        })
    });
    let grid = painter.with_clip_rect(plot);
    for theta in (-40..=210).step_by(10) {
        let path = SAMPLES
            .iter()
            .map(|&(height, factor)| {
                let t = (theta as f32 + FREEZING) * factor - FREEZING;
                skew_at_height(plot, height, t)
            })
            .collect();
        grid.add(Shape::line(
            path,
            Stroke::new(0.8, Color32::from_rgb(68, 51, 49)),
        ));
    }
    for temp in (-110..=50).step_by(10) {
        let bottom = skew(plot, 1000.0, temp as f32);
        let color = if temp == 0 {
            Color32::from_rgb(50, 107, 147)
        } else {
            BORDER_SUBTLE
        };
        grid.line_segment(
            [bottom, skew(plot, 100.0, temp as f32)],
            Stroke::new(1.0, color),
        );
        if temp >= -40 {
            painter.text(
                bottom + vec2(0.0, 5.0),
                Align2::CENTER_TOP,
                temp,
                FontId::monospace(10.5),
                TEXT_MUTED,
            );
        }
    }
    for p in [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100] {
        let y = skew(plot, p as f32, 0.0).y;
        painter.line_segment(
            [pos2(plot.left(), y), pos2(plot.right(), y)],
            Stroke::new(1.0, BORDER_SUBTLE),
        );
        painter.text(
            pos2(plot.left() - 6.0, y),
            Align2::RIGHT_CENTER,
            p,
            FontId::monospace(10.5),
            TEXT_MUTED,
        );
    }
}

// The x distance between curves at fixed pressure is proportional to delta T.
// Split at crossings so a cooler parcel never shades the negative area.
fn shade_cape(mesh: &mut egui::Mesh, mut a: Pos2, mut b: Pos2, mut c: Pos2, mut d: Pos2) {
    let (lo, hi) = (b.x - a.x, d.x - c.x);
    if lo <= 0.0 && hi <= 0.0 {
        return;
    }
    if lo <= 0.0 {
        a = a.lerp(c, lo / (lo - hi));
        b = a;
    } else if hi <= 0.0 {
        c = a.lerp(c, lo / (lo - hi));
        d = c;
    }
    let idx = mesh.vertices.len() as u32;
    for pt in [a, b, c, d] {
        mesh.colored_vertex(pt, Color32::from_rgba_unmultiplied(255, 113, 74, 69));
    }
    mesh.add_triangle(idx, idx + 1, idx + 2);
    mesh.add_triangle(idx + 2, idx + 1, idx + 3);
}

// Only the three surface inputs affect ascent. Retain one immutable path
// per context across window moves, resizes and upper-level changes.
fn surface_parcel(ctx: &egui::Context, surface: &SoundingLevel) -> Arc<Vec<(f32, f32)>> {
    let key = [surface.p_hpa, surface.t_c, surface.td_c].map(f32::to_bits);
    let id = egui::Id::new("sounding_surface_parcel");
    if let Some((old, path)) = ctx.data(|d| d.get_temp::<([u32; 3], Arc<Vec<(f32, f32)>>)>(id))
        && old == key
    {
        return path;
    }
    let path = Arc::new(parcel_path(surface));
    ctx.data_mut(|d| d.insert_temp(id, (key, Arc::clone(&path))));
    path
}

fn draw_thermodynamics(
    painter: &Painter,
    plot: Rect,
    levels: &[SoundingLevel],
    profile: &SoundingProfile,
) {
    let Some(surface) = levels.first() else {
        return;
    };
    let painter = painter.with_clip_rect(plot);
    let parcel = surface_parcel(painter.ctx(), surface);
    let mut cape = egui::Mesh::default();
    if profile.sbcape > 0.0 {
        // Intersect each observed layer with the parcel samples, linearly
        // interpolating both traces in log pressure at the shared endpoints.
        for pair in levels.windows(2) {
            let [lo, hi] = [pair[0], pair[1]];
            if lo.p_hpa <= hi.p_hpa || !lo.t_c.is_finite() || !hi.t_c.is_finite() {
                continue;
            }
            let mut bottom = lo.p_hpa;
            if profile.lfc_m.is_finite() && profile.lfc_m > lo.z_agl_m {
                if profile.lfc_m >= hi.z_agl_m {
                    continue;
                }
                let f = (profile.lfc_m - lo.z_agl_m) / (hi.z_agl_m - lo.z_agl_m);
                bottom *= (hi.p_hpa / lo.p_hpa).powf(f);
            }
            let log_span = (hi.p_hpa / lo.p_hpa).ln();
            let start = parcel
                .partition_point(|&(p, _)| p > bottom)
                .saturating_sub(1);
            for step in parcel[start..].windows(2) {
                let ((p0, t0), (p1, t1)) = (step[0], step[1]);
                if p0 <= hi.p_hpa {
                    break;
                }
                let at = |p: f32| {
                    let f = (p / lo.p_hpa).ln() / log_span;
                    let g = (p / p0).ln() / (p1 / p0).ln();
                    let height = (1000.0 / p).log10();
                    (
                        skew_at_height(plot, height, egui::lerp(lo.t_c..=hi.t_c, f)),
                        skew_at_height(plot, height, egui::lerp(t0..=t1, g)),
                    )
                };
                let (a, b) = at(p0.min(bottom));
                let (c, d) = at(p1.max(hi.p_hpa));
                shade_cape(&mut cape, a, b, c, d);
            }
        }
    }
    if !cape.is_empty() {
        painter.add(Shape::mesh(cape));
    }
    let path: Vec<_> = parcel.iter().map(|&(p, t)| skew(plot, p, t)).collect();
    painter.extend(Shape::dashed_line(
        &path,
        Stroke::new(1.7, ACCENT_CYAN),
        6.0,
        4.0,
    ));
    for (dew, color) in [(true, GREEN), (false, RED)] {
        let value = |l: &SoundingLevel| if dew { l.td_c } else { l.t_c };
        for run in levels
            .split(|l| !value(l).is_finite())
            .filter(|r| r.len() >= 2)
        {
            let points = run.iter().map(|l| skew(plot, l.p_hpa, value(l))).collect();
            painter.add(Shape::line(points, Stroke::new(2.2, color)));
        }
    }
}

const LAYERS: [(f32, &str, Color32); 4] = [
    (1000.0, "0–1", RED),
    (3000.0, "1–3", GREEN),
    (6000.0, "3–6", AMBER),
    (f32::INFINITY, ">6 km", ACCENT_CYAN),
];

fn label(p: &Painter, pos: Pos2, anchor: Align2, text: impl ToString, color: Color32) {
    p.text(pos, anchor, text, FontId::monospace(11.0), color);
}

const HEADER_HEIGHT: f32 = 24.0;

fn card(p: &Painter, rect: Rect, title: &str, legend: &[(&str, Color32)]) {
    let scale = p.pixels_per_point();
    let rect = rect.round_to_pixels(scale);
    let mut frame = card_frame();
    frame.stroke.width = scale.recip();
    let (header, _) = rect.split_top_bottom_at_y(rect.top() + HEADER_HEIGHT);
    p.rect_filled(rect, frame.corner_radius, frame.fill);
    // Clip the sheen to the header so the plots have an even background.
    p.with_clip_rect(header)
        .rect_filled(rect, frame.corner_radius, Color32::from_white_alpha(12));
    p.hline(header.x_range(), header.bottom(), frame.stroke);
    p.rect_stroke(rect, frame.corner_radius, frame.stroke, StrokeKind::Inside);
    let y = header.center().y;
    p.text(
        pos2(rect.left() + 10.0, y),
        Align2::LEFT_CENTER,
        title,
        FontId::monospace(12.0),
        TEXT_PRIMARY,
    );
    let mut right = rect.right() - 10.0;
    for &(text, color) in legend.iter().rev() {
        let r = p.text(
            pos2(right, y),
            Align2::RIGHT_CENTER,
            text,
            FontId::monospace(11.0),
            color,
        );
        right = r.left() - 10.0;
    }
}

fn marker(p: &Painter, pos: Pos2, color: Color32) {
    if pos.is_finite() {
        p.circle(pos, 4.0, BG_CANVAS, Stroke::new(2.0, color));
    }
}

/// Link hover inspection on either plot to the nearest model level.
fn hodograph<'a>(
    p: &Painter,
    rect: Rect,
    plot: Rect,
    levels: &'a [SoundingLevel],
    rm: (f32, f32),
    hover: Option<Pos2>,
) -> Option<&'a SoundingLevel> {
    card(p, rect, "0–6 km HODOGRAPH", &LAYERS.map(|(_, s, c)| (s, c)));
    let area = Rect::from_min_max(rect.min + vec2(12.0, 32.0), rect.max - vec2(12.0, 10.0));
    let center = area.center();
    let radius = area.width().min(area.height()) * 0.5 - 8.0;
    let peak = levels
        .iter()
        .map(|l| l.u_mps.hypot(l.v_mps))
        .chain([rm.0.hypot(rm.1)])
        .filter(|s| s.is_finite())
        .fold(0.0, f32::max)
        * KT;
    let scale = radius / (peak / 10.0).ceil().max(6.0) / 10.0;
    let uv = |u: f32, v: f32| center + vec2(u, -v) * (scale * KT);
    let wind = |l: &SoundingLevel| uv(l.u_mps, l.v_mps);

    let stroke = Stroke::new(1.0, BORDER_SUBTLE);
    for axis in [vec2(radius, 0.0), vec2(0.0, radius)] {
        p.line_segment([center - axis, center + axis], stroke);
    }
    for speed in [20, 40, 60] {
        let r = scale * speed as f32;
        p.circle_stroke(center, r, stroke);
        label(
            p,
            center - vec2(r, 3.0),
            Align2::CENTER_BOTTOM,
            speed,
            TEXT_MUTED,
        );
    }
    label(p, area.left_bottom(), Align2::LEFT_BOTTOM, "kt", TEXT_MUTED);

    for w in levels.windows(2) {
        let (a, b) = (wind(&w[0]), wind(&w[1]));
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let (z, top) = (w[0].z_agl_m, w[1].z_agl_m);
        let mut start = a;
        for (limit, _, color) in LAYERS {
            if limit <= z {
                continue;
            }
            let end = if top <= limit {
                b
            } else {
                a.lerp(b, (limit - z) / (top - z))
            };
            p.line_segment([start, end], Stroke::new(2.6, color));
            if top <= limit {
                break;
            }
            marker(p, end, color);
            start = end;
        }
    }
    if let Some(l) = levels.first() {
        marker(p, wind(l), RED);
    }
    let target = uv(rm.0, rm.1);
    if target.is_finite() {
        for axis in [vec2(7.0, 0.0), vec2(0.0, 7.0)] {
            p.line_segment([target - axis, target + axis], Stroke::new(3.8, BG_CANVAS));
            p.line_segment(
                [target - axis, target + axis],
                Stroke::new(1.7, TEXT_PRIMARY),
            );
        }
        let offset = if target.x > center.x { -22.0 } else { 22.0 };
        let badge = Rect::from_center_size(target + vec2(offset, 0.0), vec2(24.0, 17.0));
        p.rect(
            badge,
            BADGE_RADIUS,
            GLASS_PILL,
            Stroke::new(p.pixels_per_point().recip(), GLASS_SPECULAR),
            StrokeKind::Inside,
        );
        label(p, badge.center(), Align2::CENTER_CENTER, "RM", TEXT_PRIMARY);
    }

    let cursor = hover?;
    let in_plot = plot.contains(cursor);
    if !in_plot && !area.contains(cursor) {
        return None;
    }
    let distance = |l: &SoundingLevel| {
        if in_plot {
            (skew(plot, l.p_hpa, 0.0).y - cursor.y).abs()
        } else {
            wind(l).distance_sq(cursor)
        }
    };
    let (nearest, selected) = levels
        .iter()
        .map(|l| (distance(l), l))
        .filter(|(d, _)| d.is_finite())
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    if !in_plot && nearest > 20.0 * 20.0 {
        return None;
    }
    marker(p, wind(selected), TEXT_PRIMARY);
    Some(selected)
}

fn value(n: f32, digits: usize, unit: &str) -> String {
    if n.is_finite() {
        format!("{n:.digits$}{unit}")
    } else {
        "—".to_owned()
    }
}

const ROW_HEIGHT: f32 = 23.0;
const PARAMETER_HEIGHT: f32 = HEADER_HEIGHT + 7.0 * ROW_HEIGHT + 10.0;
const PARAMETER_WIDTH: f32 = 378.0;
const MATRIX_WIDTH: f32 = 304.0;
const CARD_GAP: f32 = 8.0;
const ROW_STRIPE: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 9);
const READOUT_FILL: Color32 = Color32::from_black_alpha(72);

fn parameter_row(p: &Painter, rect: Rect, i: usize) -> Rect {
    let row = Rect::from_min_size(
        rect.min + vec2(5.0, HEADER_HEIGHT + 5.0 + i as f32 * ROW_HEIGHT),
        vec2(rect.width() - 10.0, ROW_HEIGHT),
    );
    if i.is_multiple_of(2) {
        p.rect_filled(row, BADGE_RADIUS, ROW_STRIPE);
    }
    row.shrink2(vec2(2.0, 1.0))
}

fn readout(p: &Painter, cell: Rect, code: &str, layer: &str, val: &str, color: Color32) {
    let (key, well) = cell.split_left_right_at_x(cell.right() - 92.0);
    let key_rect = p.text(
        key.left_center() + vec2(5.0, 0.0),
        Align2::LEFT_CENTER,
        code,
        FontId::monospace(12.0),
        TEXT_PRIMARY,
    );
    if !layer.is_empty() {
        p.text(
            key_rect.right_center() + vec2(7.0, 0.0),
            Align2::LEFT_CENTER,
            layer,
            FontId::monospace(10.5),
            TEXT_MUTED,
        );
    }
    p.rect_filled(well, BADGE_RADIUS, READOUT_FILL);
    p.with_clip_rect(well).text(
        well.right_center() - vec2(5.0, 0.0),
        Align2::RIGHT_CENTER,
        val,
        FontId::monospace(12.0),
        if val == "—" { TEXT_MUTED } else { color },
    );
}

// Report the right mover in the same meteorological "from" convention as the hover wind.
fn storm_motion((u, v): (f32, f32)) -> (String, String) {
    let speed = u.hypot(v) * KT;
    let direction = if !speed.is_finite() {
        "—".to_owned()
    } else if speed.round() == 0.0 {
        "CALM".to_owned()
    } else {
        let degrees = (-u).atan2(-v).to_degrees().round().rem_euclid(360.0) as u16;
        format!("{degrees:03}°")
    };
    (direction, value(speed, 0, " kt"))
}

fn parameters(p: &Painter, rect: Rect, s: &SoundingProfile) {
    card(
        p,
        rect,
        "SPC SEVERE PARAMETERS",
        &[("LAYERS IN km AGL", TEXT_MUTED)],
    );
    // Keep the layer descriptions beside their product codes. The two columns
    // share a fixed readout width so values stay aligned as the window resizes.
    let thermo = [
        ("SBCAPE", value(s.sbcape, 0, " J/kg"), AMBER),
        ("MLCAPE", value(s.mlcape, 0, " J/kg"), AMBER),
        ("SBCIN", value(s.sbcin, 0, " J/kg"), GREEN),
        ("LCL", value(s.lcl_m, 0, " m"), GREEN),
        ("LFC", value(s.lfc_m, 0, " m"), GREEN),
    ];
    let severe = [
        ("SRH01", "0-1 SRH", value(s.srh01, 0, " m²/s²"), AMBER),
        ("SRH03", "0-3 SRH", value(s.srh03, 0, " m²/s²"), AMBER),
        ("SHR06", "0-6 Shear", value(s.shear06_kt, 0, " kt"), AMBER),
        ("UH25", "2-5 UH", value(s.uh25, 0, " m²/s²"), RED),
        ("STP", "", value(s.stp, 1, ""), RED),
    ];
    for (i, ((code, val, color), (other, layer, reading, accent))) in
        thermo.into_iter().zip(severe).enumerate()
    {
        let r = parameter_row(p, rect, i);
        let (left, right) = r.split_left_right_at_x(r.left() + r.width() * 0.42);
        readout(p, left, code, "", &val, color);
        readout(p, right, other, layer, &reading, accent);
    }

    let (direction, speed) = storm_motion(s.bunkers_rm_uv);
    for (i, name, a, b) in [
        (
            5,
            "T2 / Td2",
            ("T2", value(s.t2_f, 1, " °F"), RED),
            ("TD2", value(s.td2_f, 1, " °F"), GREEN),
        ),
        (
            6,
            "Bunkers RM",
            ("FROM", direction, AMBER),
            ("SPD", speed, AMBER),
        ),
    ] {
        let r = parameter_row(p, rect, i);
        let (key, pair) = r.split_left_right_at_x(r.left() + 94.0);
        label(
            p,
            key.left_center() + vec2(5.0, 0.0),
            Align2::LEFT_CENTER,
            name,
            TEXT_PRIMARY,
        );
        let (left, right) = pair.split_left_right_at_x(pair.center().x);
        readout(p, left, a.0, "", &a.1, a.2);
        readout(p, right, b.0, "", &b.1, b.2);
    }
}

fn severe_matrix(p: &Painter, rect: Rect, s: &SoundingProfile) {
    card(
        p,
        rect,
        "SOTA SEVERE MATRIX",
        &[("POINT SOUNDING", ACCENT_CYAN)],
    );
    let ratio = if s.sbcape.is_finite() && s.sbcape > 0.0 {
        value(s.ecape / s.sbcape * 100.0, 0, "% of SBCAPE")
    } else {
        "—".to_owned()
    };
    let srh_color = if s.srh05 >= 150.0 { RED } else { ACCENT_CYAN };
    let angle_color = if (70.0..=110.0).contains(&s.critical_angle_deg) {
        GREEN
    } else {
        TEXT_PRIMARY
    };
    for (i, code, layer, reading, color) in [
        (
            0,
            "ECAPE",
            ratio.as_str(),
            value(s.ecape, 0, " J/kg"),
            AMBER,
        ),
        (1, "0-500m SRH", "", value(s.srh05, 0, " m2/s2"), srh_color),
        (
            2,
            "EFF SRH",
            "Inflow layer",
            value(s.esrh, 0, " m2/s2"),
            ACCENT_CYAN,
        ),
        (4, "DCAPE", "Downdraft", value(s.dcape, 0, " J/kg"), AMBER),
        (
            5,
            "STRMW%",
            "0-500m vorticity",
            value(s.streamwise_frac, 0, "%"),
            ACCENT_CYAN,
        ),
        (
            6,
            "CRIT ANG",
            "",
            value(s.critical_angle_deg, 0, " deg"),
            angle_color,
        ),
    ] {
        readout(p, parameter_row(p, rect, i), code, layer, &reading, color);
    }
    let row = parameter_row(p, rect, 3);
    let (left, right) = row.split_left_right_at_x(row.left() + row.width() * 0.55);
    readout(p, left, "STP-EFF", "", &value(s.stp_eff, 1, ""), RED);
    readout(p, right, "SCP", "", &value(s.scp, 1, ""), RED);
}

fn sounding_levels(levels: &[SoundingLevel]) -> Cow<'_, [SoundingLevel]> {
    let valid = |l: &SoundingLevel| l.z_agl_m.is_finite() && (1.0..=1100.0).contains(&l.p_hpa);
    let by_height = |a: &SoundingLevel, b: &SoundingLevel| a.z_agl_m.total_cmp(&b.z_agl_m);
    if levels.iter().all(valid) && levels.is_sorted_by(|a, b| !by_height(a, b).is_gt()) {
        return Cow::Borrowed(levels);
    }
    let mut sorted: Vec<_> = levels.iter().copied().filter(valid).collect();
    sorted.sort_by(by_height);
    Cow::Owned(sorted)
}

/// Floating live inspector. Hover a pressure or wind sample to inspect both charts.
pub fn draw_sounding_window(ctx: &egui::Context, open: &mut bool, profile: &SoundingProfile) {
    if !*open {
        return;
    }
    let title = mono_readout("ArWen Live Point Sounding & Hodograph", TEXT_PRIMARY).size(13.0);
    let mut frame = glass_window_frame();
    frame.stroke.width = ctx.pixels_per_point().recip();
    egui::Window::new(title)
        .open(open)
        .frame(frame)
        .default_size(vec2(852.0, 636.0))
        .min_size(vec2(330.0, 280.0))
        .scroll([true, true])
        .show(ctx, |ui| {
            let min_width = MATRIX_WIDTH + CARD_GAP + PARAMETER_WIDTH;
            let size = ui.available_size().max(vec2(min_width, 540.0));
            let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
            let p = &ui.painter_at(rect);
            let info = format!(
                "{:.3}°  {:+.3}°    {}",
                profile.lat,
                profile.lon,
                profile.timestamp_utc.format("%Y-%m-%d  %H:%M UTC")
            );
            let meta = p.text(
                rect.left_top(),
                Align2::LEFT_TOP,
                info,
                FontId::monospace(11.5),
                ACCENT_CYAN,
            );
            let source = Rect::from_min_max(pos2(meta.right() + 10.0, rect.top()), rect.max);
            label(
                &p.with_clip_rect(source),
                rect.right_top(),
                Align2::RIGHT_TOP,
                &profile.source_label,
                TEXT_MUTED,
            );

            let body = rect.shrink2(vec2(0.0, 23.0));
            let (mut left, right) =
                body.split_left_right_at_x(body.right() - (size.x * 0.42).max(PARAMETER_WIDTH));
            left.max.x -= CARD_GAP;
            let (mut top, bottom) = right.split_top_bottom_at_y(right.bottom() - PARAMETER_HEIGHT);
            let (mut left, matrix) = left.split_top_bottom_at_y(bottom.top());
            top.max.y -= CARD_GAP;
            left.max.y -= CARD_GAP;
            card(
                p,
                left,
                "SKEW-T LOG-P  hPa / °C",
                &[("T", RED), ("Td", GREEN), ("Parcel", ACCENT_CYAN)],
            );
            let plot = Rect::from_min_max(left.min + vec2(40.0, 38.0), left.max - vec2(14.0, 26.0));
            let levels = sounding_levels(&profile.levels);
            skew_grid(p, plot);
            draw_thermodynamics(p, plot, &levels, profile);
            severe_matrix(p, matrix, profile);
            parameters(p, bottom, profile);
            let selected = hodograph(
                p,
                top,
                plot,
                &levels,
                profile.bunkers_rm_uv,
                response.hover_pos(),
            );
            let footer = rect.left_bottom();
            if let Some(l) = selected {
                let t = skew(plot, l.p_hpa, l.t_c);
                let td = skew(plot, l.p_hpa, l.td_c);
                let chart = p.with_clip_rect(plot);
                chart.line_segment(
                    [pos2(plot.left(), t.y), pos2(plot.right(), t.y)],
                    Stroke::new(1.0, TEXT_MUTED),
                );
                marker(&chart, t, RED);
                marker(&chart, td, GREEN);
                let direction = (-l.u_mps).atan2(-l.v_mps).to_degrees().rem_euclid(360.0);
                let speed = l.u_mps.hypot(l.v_mps) * KT;
                let readout = format!(
                    "{:.0} hPa    {:.0} m AGL    T {}    Td {}    Wind {} / {}",
                    l.p_hpa,
                    l.z_agl_m,
                    value(l.t_c, 1, " °C"),
                    value(l.td_c, 1, " °C"),
                    if speed < 3.0 {
                        "CALM".to_owned()
                    } else {
                        value(direction, 0, "°")
                    },
                    value(speed, 0, " kt")
                );
                label(p, footer, Align2::LEFT_BOTTOM, readout, TEXT_PRIMARY);
            } else {
                let hint = if levels.is_empty() {
                    "No sounding levels available"
                } else {
                    "Hover either plot to inspect pressure, height, temperature and wind"
                };
                label(p, footer, Align2::LEFT_BOTTOM, hint, TEXT_MUTED);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALES: [f32; 5] = [1.0, 1.25, 1.5, 1.75, 2.0];

    fn frame(
        ctx: &egui::Context,
        pointer: Option<Pos2>,
        mut draw: impl FnMut(&mut egui::Ui),
    ) -> Vec<Shape> {
        let input = egui::RawInput {
            time: Some(ctx.input(|i| i.time) + 0.5),
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1200.0, 800.0))),
            events: pointer.into_iter().map(egui::Event::PointerMoved).collect(),
            ..Default::default()
        };
        let out = ctx.run_ui(input, &mut draw);
        let primitives = ctx.tessellate(out.shapes.clone(), out.pixels_per_point);
        for item in primitives {
            if let egui::epaint::Primitive::Mesh(mesh) = item.primitive {
                assert!(mesh.is_valid());
                assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()));
            }
        }
        out.shapes.into_iter().map(|s| s.shape).collect()
    }

    fn texts(shapes: &[Shape]) -> Vec<&str> {
        shapes
            .iter()
            .filter_map(|s| match s {
                Shape::Text(t) => Some(t.galley.text()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn clipped_contours_have_halos_and_nonoverlapping_badges() {
        let camera = MercatorCamera::default();
        let rect = Rect::from_min_size(pos2(20.0, 15.0), vec2(600.0, 360.0));
        let line = vec![
            (camera.center_lat, camera.center_lon - 5.0),
            (camera.center_lat, camera.center_lon + 5.0),
        ];
        let ctx = egui::Context::default();
        for (field, level, expected) in [
            (MesoField::Temp2m, 90.0, "90"),
            (MesoField::Dewpoint2m, 70.0, "70"),
            (MesoField::RelVort500, -20.0, "-20"),
            (MesoField::Mslp, 1008.0, "1008"),
            (MesoField::SbCape, 2500.0, "2500"),
            (MesoField::Srh01, 300.0, "300"),
            (MesoField::Stp, 4.0, "4.0"),
            (MesoField::Ecape, 1500.0, "1500"),
            (MesoField::Srh05, 150.0, "150"),
            (MesoField::EffectiveSrh, 250.0, "250"),
            (MesoField::StpEff, 2.5, "2.5"),
            (MesoField::Scp, 8.0, "8.0"),
            (MesoField::Dcape, 800.0, "800"),
            (MesoField::Mfc, -2.0, "-2.0"),
            (MesoField::Frontogenesis, 1.5, "+1.5"),
            (MesoField::StreamwiseFrac, 90.0, "90%"),
            (MesoField::Vppgf, 4.0, "+4.0"),
        ] {
            let contours = [(level, line.clone()), (level, line.clone())];
            let shapes = frame(&ctx, None, |ui| {
                draw_meso_contours(ui.painter(), rect, &camera, field, &contours)
            });
            assert_eq!(texts(&shapes), [expected, expected]);
            let paths: Vec<_> = shapes
                .iter()
                .filter_map(|s| {
                    if let Shape::Path(path) = s {
                        Some(path)
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(paths.len(), 4);
            assert!(paths[0].stroke.width > paths[1].stroke.width);
            assert_eq!(paths[0].points, paths[1].points);
            let badges: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Rect(r) if r.fill == GLASS_PILL => Some(r.rect),
                    _ => None,
                })
                .collect();
            assert_eq!(badges.len(), 2);
            assert!(!badges[0].intersects(badges[1]));
            assert!(
                badges
                    .iter()
                    .all(|b| rect.shrink(4.0).contains_rect(b.expand(1.0)))
            );
        }
    }

    #[test]
    fn contour_runs_stop_at_missing_points_and_skip_outside_segments() {
        let camera = MercatorCamera::default();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(300.0, 200.0));
        let at = |x| camera.screen_to_lat_lon(x, 100.0, 300.0, 200.0);
        let points = vec![
            at(-80.0),
            at(-20.0),
            at(30.0),
            at(70.0),
            (f64::NAN, 0.0),
            at(220.0),
            at(270.0),
            at(340.0),
            at(380.0),
        ];
        let contours = [(1008.0, points)];
        let shapes = frame(&egui::Context::default(), None, |ui| {
            draw_meso_contours(ui.painter(), rect, &camera, MesoField::Mslp, &contours);
        });
        let mut paths = shapes.iter().filter_map(|shape| match shape {
            Shape::Path(path) if path.stroke.width == 1.55 => Some(&path.points),
            _ => None,
        });
        for expected in [[0.0, 30.0, 70.0], [220.0, 270.0, 300.0]] {
            let path = paths.next().unwrap();
            assert_eq!(path.len(), expected.len());
            for (p, x) in path.iter().zip(expected) {
                assert!(p.distance(pos2(x, 100.0)) < 0.01);
            }
        }
        assert!(paths.next().is_none());
        assert!(texts(&shapes).is_empty());
    }

    #[test]
    fn contour_badges_keep_their_halos_inside_the_pane_inset() {
        let camera = MercatorCamera::default();
        let rect = Rect::from_min_size(pos2(10.2, 20.3), vec2(300.0, 300.0));
        let point = |x, y| camera.screen_to_lat_lon(x, y, 300.0, 300.0);
        let contours = [
            (70.0, vec![point(0.0, 12.0), point(300.0, 12.0)]),
            (70.0, vec![point(0.0, 288.0), point(300.0, 288.0)]),
            (70.0, vec![point(15.0, 0.0), point(15.0, 300.0)]),
            (70.0, vec![point(285.0, 0.0), point(285.0, 300.0)]),
            (70.0, vec![point(0.0, 150.0), point(300.0, 150.0)]),
        ];
        let ctx = egui::Context::default();
        for scale in SCALES {
            ctx.set_pixels_per_point(scale);
            let out = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_meso_contours(
                    ui.painter(),
                    rect,
                    &camera,
                    MesoField::Dewpoint2m,
                    &contours,
                )
            });
            let mut paths = 0;
            let mut labels = 0;
            for item in out.shapes {
                match item.shape {
                    Shape::Path(_) => {
                        assert_eq!(item.clip_rect, rect);
                        paths += 1;
                    }
                    Shape::Rect(r) => {
                        assert_eq!(item.clip_rect, rect.shrink(4.0));
                        assert!(item.clip_rect.contains_rect(r.rect.expand(scale.recip())));
                    }
                    Shape::Text(_) => {
                        assert_eq!(item.clip_rect, rect.shrink(4.0));
                        labels += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(paths, 2 * contours.len());
            assert_eq!(labels, 1);
        }
    }

    #[test]
    fn contour_badges_have_rounded_glass_and_pixel_aligned_halos() {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(2.0);
        let camera = MercatorCamera::default();
        let rect = Rect::from_min_size(pos2(0.2, 0.3), vec2(300.0, 180.0));
        let line = vec![
            (camera.center_lat, camera.center_lon - 5.0),
            (camera.center_lat, camera.center_lon + 5.0),
        ];
        let contours = [(70.0, line)];
        let shapes = frame(&ctx, None, |ui| {
            draw_meso_contours(
                ui.painter(),
                rect,
                &camera,
                MesoField::Dewpoint2m,
                &contours,
            )
        });
        let mut rects = shapes.iter().filter_map(|s| match s {
            Shape::Rect(r) => Some(r),
            _ => None,
        });
        let halo = rects.next().unwrap();
        let badge = rects.next().unwrap();
        assert_eq!(badge.corner_radius, egui::CornerRadius::same(4));
        assert_eq!(badge.fill, GLASS_PILL);
        assert!(badge.fill.a() < 255);
        assert_eq!(badge.stroke, Stroke::new(0.5, GREEN));
        assert_eq!(badge.stroke_kind, StrokeKind::Inside);
        assert_eq!(badge.rect, badge.rect.round_to_pixels(2.0));
        assert_eq!(halo.rect, badge.rect);
        assert_eq!(halo.corner_radius, badge.corner_radius);
        assert_eq!(halo.stroke, Stroke::new(0.5, MAP_HALO));
        assert_eq!(halo.stroke_kind, StrokeKind::Outside);
        assert_eq!(halo.fill, Color32::TRANSPARENT);
    }

    #[test]
    fn calm_and_upwind_barbs_encode_five_ten_and_fifty_knots() {
        for scale in SCALES {
            check_wind_barbs(scale);
        }
    }

    fn check_wind_barbs(scale: f32) {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(scale);
        let camera = MercatorCamera::default();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(600.0, 400.0));
        let ink = Stroke::new(1.6, TEXT_PRIMARY);
        let outline = Stroke::new(ink.width + 2.0 / scale, Color32::from_black_alpha(180));
        for speed in [0.0, 2.9, 5.0, 15.0, 65.0, 115.0] {
            let barbs = [(camera.center_lat, camera.center_lon, speed / KT, 0.0)];
            let shapes = frame(&ctx, None, |ui| {
                draw_wind_barbs(ui.painter(), rect, &camera, &barbs)
            });
            let (halos, symbols) = shapes.split_at(shapes.len() / 2);
            assert_eq!(halos.len(), symbols.len());
            for (halo, symbol) in halos.iter().zip(symbols) {
                match (halo, symbol) {
                    (Shape::Circle(a), Shape::Circle(b)) => {
                        assert_eq!((a.center, a.radius), (b.center, b.radius));
                        assert_eq!((a.stroke, b.stroke), (outline, ink));
                    }
                    (
                        Shape::LineSegment {
                            points: a,
                            stroke: dark,
                        },
                        Shape::LineSegment {
                            points: b,
                            stroke: light,
                        },
                    ) => {
                        assert_eq!(a, b);
                        assert_eq!((*dark, *light), (outline, ink));
                    }
                    (Shape::Path(a), Shape::Path(b)) => {
                        assert_eq!(a.points, b.points);
                        assert_eq!((a.fill, b.fill), (outline.color, ink.color));
                        assert_eq!(a.stroke, egui::epaint::PathStroke::from(outline));
                        assert_eq!(b.stroke, egui::epaint::PathStroke::from(ink));
                    }
                    _ => panic!("wind symbol missing its matching halo"),
                }
            }
            let flags = shapes.iter().filter(|s| matches!(s, Shape::Path(path) if path.closed && path.points.len() == 3 && path.fill == TEXT_PRIMARY)).count();
            assert_eq!(flags, (speed / 50.0) as usize);
            let lines: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::LineSegment { points, stroke } if stroke.color == TEXT_PRIMARY => {
                        Some(*points)
                    }
                    _ => None,
                })
                .collect();
            if speed < 3.0 {
                assert!(lines.is_empty());
                assert_eq!(
                    shapes
                        .iter()
                        .filter(|s| matches!(s, Shape::Circle(_)))
                        .count(),
                    2
                );
            } else {
                assert_eq!(lines.len(), if speed == 5.0 { 2 } else { 3 });
                assert!(lines[0][0].distance(rect.center()) < 0.01);
                assert!(lines[0][1].x < lines[0][0].x);
                assert!(lines[1][1].y < lines[1][0].y);
                if speed >= 15.0 {
                    let length = |[a, b]: [Pos2; 2]| a.distance(b);
                    assert!((length(lines[1]) - length(lines[2]) * 2.0).abs() < 0.01);
                }
            }
        }
    }

    fn sounding() -> SoundingProfile {
        let levels = [
            (0.0, 1000.0, 30.0, 23.0, 2.0, 6.0),
            (1500.0, 850.0, 14.0, 11.0, 10.0, 8.0),
            (5400.0, 500.0, -15.0, -24.0, 20.0, 5.0),
            (9500.0, 300.0, -48.0, -53.0, 28.0, 4.0),
            (16000.0, 100.0, -66.0, -72.0, 35.0, 1.0),
        ]
        .into_iter()
        .map(|(z_agl_m, p_hpa, t_c, td_c, u_mps, v_mps)| SoundingLevel {
            z_agl_m,
            p_hpa,
            t_c,
            td_c,
            u_mps,
            v_mps,
        })
        .collect();
        SoundingProfile {
            lat: 35.33,
            lon: -97.28,
            timestamp_utc: chrono::DateTime::UNIX_EPOCH,
            source_label: "Test WRF".into(),
            levels,
            sbcape: 2500.0,
            sbcin: -25.0,
            mlcape: 2150.0,
            mlcin: -40.0,
            lcl_m: 875.0,
            lfc_m: 1000.0,
            srh01: 180.0,
            srh03: 300.0,
            shear06_kt: 50.0,
            stp: 4.0,
            uh25: 120.0,
            t2_f: 86.0,
            td2_f: 73.4,
            bunkers_rm_uv: (13.0, -2.0),
            ecape: 1800.0,
            srh05: 150.0,
            esrh: 225.0,
            stp_eff: 3.2,
            scp: 9.5,
            dcape: 960.0,
            streamwise_frac: 85.0,
            critical_angle_deg: 90.0,
        }
    }

    #[test]
    fn sounding_borrows_ordered_levels_and_refreshes_ascent_on_surface_changes() {
        let mut levels = sounding().levels;
        assert!(matches!(sounding_levels(&levels), Cow::Borrowed(_)));
        let ctx = egui::Context::default();
        let path = surface_parcel(&ctx, &levels[0]);
        levels[0].u_mps += 1.0;
        assert!(Arc::ptr_eq(&path, &surface_parcel(&ctx, &levels[0])));
        levels[0].td_c -= 5.0;
        let updated = surface_parcel(&ctx, &levels[0]);
        assert_ne!(path, updated);
        assert_eq!(*updated, parcel_path(&levels[0]));
        levels[1].p_hpa = f32::NAN;
        levels.reverse();
        let sorted = sounding_levels(&levels);
        assert_eq!(sorted.len(), levels.len() - 1);
        assert!(sorted.is_sorted_by(|a, b| a.z_agl_m <= b.z_agl_m));
    }

    #[test]
    fn right_mover_uses_wind_from_direction_and_knots() {
        assert_eq!(storm_motion((13.0, -2.0)), ("279°".into(), "26 kt".into()));
        assert_eq!(storm_motion((0.0, -10.0)), ("000°".into(), "19 kt".into()));
        assert_eq!(storm_motion((0.0, 0.0)), ("CALM".into(), "0 kt".into()));
        assert_eq!(storm_motion((f32::NAN, 1.0)), ("—".into(), "—".into()));
    }

    #[test]
    fn severe_matrix_handles_missing_cape_and_inclusive_highlights() {
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(MATRIX_WIDTH, PARAMETER_HEIGHT));
        let mut profile = sounding();
        for (cape, srh, srh_color, angle, angle_color) in [
            (0.0, 149.0, ACCENT_CYAN, 69.0, TEXT_PRIMARY),
            (f32::NAN, 150.0, RED, 70.0, GREEN),
            (-1.0, 151.0, RED, 110.0, GREEN),
            (f32::INFINITY, 250.0, RED, 111.0, TEXT_PRIMARY),
        ] {
            profile.sbcape = cape;
            profile.srh05 = srh;
            profile.critical_angle_deg = angle;
            let shapes = frame(&ctx, None, |ui| severe_matrix(ui.painter(), rect, &profile));
            let labels = texts(&shapes);
            assert!(labels.contains(&"—"));
            assert!(!labels.iter().any(|s| s.contains("of SBCAPE")));
            for (text, color) in [
                (format!("{srh:.0} m2/s2"), srh_color),
                (format!("{angle:.0} deg"), angle_color),
            ] {
                assert!(
                    shapes.iter().any(|shape| matches!(shape,
                        Shape::Text(t) if t.galley.text() == text && t.fallback_color == color
                    )),
                    "{text}"
                );
            }
        }
    }

    #[test]
    fn compact_table_keeps_labels_and_readings_separate() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(PARAMETER_WIDTH, PARAMETER_HEIGHT));
        let mut profile = sounding();
        profile.srh03 = -1234.0;
        profile.lfc_m = f32::NAN;
        for scale in [1.0, 1.25, 2.0] {
            ctx.set_pixels_per_point(scale);
            let matrix = Rect::from_min_size(
                rect.right_top() + vec2(CARD_GAP, 0.0),
                vec2(MATRIX_WIDTH, PARAMETER_HEIGHT),
            );
            let shapes = frame(&ctx, None, |ui| {
                parameters(ui.painter(), rect, &profile);
                severe_matrix(ui.painter(), matrix, &profile);
            });
            let labels = texts(&shapes);
            for name in [
                "SRH01",
                "SRH03",
                "SHR06",
                "T2",
                "TD2",
                "Bunkers RM",
                "279°",
                "26 kt",
                "—",
            ] {
                assert!(labels.contains(&name), "missing {name}");
            }
            let wells: Vec<_> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Rect(r) if r.fill == READOUT_FILL => Some(r.rect),
                    _ => None,
                })
                .collect();
            assert_eq!(wells.len(), 22);
            let mut bounds = Vec::new();
            for shape in &shapes {
                if let Shape::Text(t) = shape {
                    let r = Rect::from_min_size(t.pos, t.galley.size());
                    assert!(rect.contains_rect(r) || matrix.contains_rect(r));
                    assert!(
                        bounds.iter().all(|prev| !r.intersects(*prev)),
                        "overlap at {}",
                        t.galley.text()
                    );
                    assert!(
                        wells.iter().all(|w| !w.intersects(r) || w.contains_rect(r)),
                        "clipped {}",
                        t.galley.text()
                    );
                    bounds.push(r);
                }
            }
        }
    }

    #[test]
    fn parcel_follows_dry_then_moist_ascent_and_fill_stops_at_crossings() {
        let path = parcel_path(&sounding().levels[0]);
        let dry = |p: f32| 303.15 * (p / 1000.0).powf(KAPPA) - FREEZING;
        assert!((path[5].1 - dry(path[5].0)).abs() < 0.01);
        assert_eq!(path.last().unwrap().0, 100.0);
        assert!(path.windows(2).all(|w| w[0].0 > w[1].0 && w[0].1 >= w[1].1));
        let &(p, t) = path.iter().find(|(p, _)| *p <= 500.0).unwrap();
        assert!(t > dry(p) + 20.0 && (-10.0..5.0).contains(&t));
        let mut mesh = egui::Mesh::default();
        shade_cape(
            &mut mesh,
            pos2(1.0, 0.0),
            pos2(0.0, 0.0),
            pos2(1.0, 2.0),
            pos2(2.0, 2.0),
        );
        assert_eq!(mesh.vertices[0].pos, pos2(1.0, 1.0));
        assert!(mesh.vertices.iter().all(|v| v.pos.y >= 1.0));
    }

    #[test]
    fn sounding_glass_uses_single_pixel_rims_and_alternating_rows() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let profile = sounding();
        let mut open = true;
        let mut show = |_: &mut egui::Ui| draw_sounding_window(&ctx, &mut open, &profile);
        let window = glass_window_frame();
        let panel = card_frame();
        for scale in SCALES {
            ctx.set_pixels_per_point(scale);
            frame(&ctx, None, &mut show);
            let shapes = frame(&ctx, None, &mut show);
            let rim = |frame: egui::Frame| Stroke::new(scale.recip(), frame.stroke.color);
            // Window frames group the shadow and surface together.
            assert!(shapes.iter().any(|s| matches!(s, Shape::Vec(parts)
                if parts.iter().any(|part| matches!(part, Shape::Rect(r)
                    if r.corner_radius == window.corner_radius && r.fill == window.fill
                        && r.stroke == rim(window))))));
            let panels = shapes.iter().filter(|s| {
                matches!(s, Shape::Rect(r)
                    if r.corner_radius == panel.corner_radius && r.stroke == rim(panel)
                        && r.stroke_kind == StrokeKind::Inside
                        && r.rect == r.rect.round_to_pixels(scale))
            });
            assert_eq!(panels.count(), 4);
            let stripes = shapes
                .iter()
                .filter(|s| matches!(s, Shape::Rect(r) if r.fill == ROW_STRIPE));
            assert_eq!(stripes.count(), 8);
        }
    }

    #[test]
    fn sounding_window_paints_curves_layers_parameters_and_linked_hover() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut profile = sounding();
        let mut open = true;
        let mut show = |_: &mut egui::Ui| draw_sounding_window(&ctx, &mut open, &profile);
        frame(&ctx, None, &mut show); // Window sizing pass.
        let shapes = frame(&ctx, None, &mut show);
        let labels = texts(&shapes);
        for name in [
            "1000",
            "100",
            "RM",
            "SBCAPE",
            "MLCAPE",
            "SBCIN",
            "LCL",
            "LFC",
            "0-1 SRH",
            "0-3 SRH",
            "0-6 Shear",
            "STP",
            "2-5 UH",
            "T2 / Td2",
            "2500 J/kg",
            "4.0",
            "SOTA SEVERE MATRIX",
            "ECAPE",
            "1800 J/kg",
            "72% of SBCAPE",
            "0-500m SRH",
            "150 m2/s2",
            "EFF SRH",
            "225 m2/s2",
            "STP-EFF",
            "3.2",
            "SCP",
            "9.5",
            "DCAPE",
            "960 J/kg",
            "STRMW%",
            "85%",
            "CRIT ANG",
            "90 deg",
        ] {
            assert!(labels.contains(&name), "missing {name} in {labels:?}");
        }
        assert_eq!(
            shapes
                .iter()
                .filter(|s| matches!(s, Shape::Circle(c) if c.radius > 10.0))
                .count(),
            3
        );
        for (_, _, color) in LAYERS {
            assert!(shapes.iter().any(|s| matches!(s, Shape::LineSegment {stroke, ..} if stroke.color == color && stroke.width == 2.6)));
        }
        let curves: Vec<_> = shapes
            .iter()
            .filter_map(|s| match s {
                Shape::Path(path) if path.stroke.width == 2.2 => Some(path),
                _ => None,
            })
            .collect();
        assert_eq!(curves.len(), 2);
        assert!(
            shapes
                .iter()
                .any(|s| matches!(s, Shape::Mesh(m) if !m.is_empty()))
        );
        assert!(shapes.iter().filter(|s| matches!(s, Shape::LineSegment {stroke, ..} if stroke.color == ACCENT_CYAN && stroke.width == 1.7)).count() > 10);
        let hover = frame(&ctx, Some(curves[1].points[2]), &mut show);
        assert!(
            texts(&hover)
                .iter()
                .any(|t| t.contains("500 hPa") && t.contains("5400 m AGL"))
        );
        profile.levels.clear();
        let empty = frame(&ctx, None, |_| {
            draw_sounding_window(&ctx, &mut open, &profile)
        });
        assert!(texts(&empty).contains(&"No sounding levels available"));
        open = false;
        let closed = frame(&ctx, None, |_| {
            draw_sounding_window(&ctx, &mut open, &profile)
        });
        assert!(texts(&closed).is_empty());
    }
}
