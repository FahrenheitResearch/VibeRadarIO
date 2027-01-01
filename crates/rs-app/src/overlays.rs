//! RadarScope Pro vector overlays, interactive radar site pins, NWS warnings,
//! storm detection markers, distance/bearing ruler, synchronized crosshairs,
//! and multi-product live cursor inspector.

use std::sync::{Arc, LazyLock};

use egui::cache::{ComputerMut, FrameCache};
use egui::emath::GuiRounding;
use egui::epaint::{Mesh, PathShape, Shape};
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Vec2, pos2, vec2};
use rs_core::colortable::sample_stops;
use rs_core::{
    CrossSectionLine, CursorProbe, DetectionKind, DetectionMarker, GateSample, MercatorCamera,
    MpingCategory, MpingReport, Product, RotationTrackPoint, ViewportBounds, destination_lat_lon,
    haversine_bearing_km, lat_lon_to_merc_norm, merc_norm_to_lat_lon, range_folded_color,
};
use rs_ingest::{SiteNetwork, all_radar_sites};
use rs_map::{
    AlertKind, DecodedVectorTile, LabelKind, PolylineKind, VectorLabel, WeatherAlert,
    visible_cities, visible_us_segments,
};

use crate::state::RulerState;
use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_VIOLET, ACCENT_WARN_FFW, ACCENT_WARN_SMW, ACCENT_WARN_SVR,
    ACCENT_WARN_TOR, BG_CANVAS, BG_PANEL, BG_SURFACE, GLASS_PILL, GLASS_SPECULAR, TEXT_MUTED,
    TEXT_PRIMARY,
};

const KM_TO_MI: f64 = 0.621_371_192_237;
const KM_TO_NM: f64 = 0.539_956_803_456;
const M_TO_FT: f64 = 3.280_839_895_013;

const BEVEL_LIGHT: Color32 = Color32::from_rgb(0x33, 0x45, 0x5C);
const BEVEL_DARK: Color32 = Color32::from_rgb(0x05, 0x08, 0x0D);
const LABEL_INK: Color32 = Color32::from_rgb(0xC6, 0xD8, 0xEB);

/// Keep all four edges one physical pixel wide, including at fractional UI scales.
pub(super) fn draw_beveled_rect(painter: &egui::Painter, rect: Rect, fill: Color32) {
    let scale = painter.pixels_per_point();
    let px = 1.0 / scale;
    let rect = rect.round_to_pixels(scale);
    painter.rect_filled(rect, CornerRadius::same(1), fill);
    let edge = rect.shrink(px * 0.5);
    let light = Stroke::new(px, BEVEL_LIGHT);
    let dark = Stroke::new(px, BEVEL_DARK);
    painter.hline(edge.x_range(), edge.top(), light);
    painter.vline(edge.left(), edge.y_range(), light);
    painter.hline(edge.x_range(), edge.bottom(), dark);
    painter.vline(edge.right(), edge.y_range(), dark);
}

/// Project normalized Web Mercator `(mx, my)` into screen coordinates inside `rect`.
#[inline]
pub(crate) fn merc_to_screen(rect: Rect, bounds: &ViewportBounds, mx: f64, my: f64) -> Pos2 {
    let x = rect.left() + ((mx - bounds.mx_min) * bounds.world_px) as f32;
    let y = rect.top() + ((my - bounds.my_min) * bounds.world_px) as f32;
    pos2(x, y)
}

/// Project WGS84 `(lat, lon)` into screen coordinates inside `rect`.
#[inline]
pub(crate) fn lat_lon_to_pos(rect: Rect, bounds: &ViewportBounds, lat: f64, lon: f64) -> Pos2 {
    let (mx, my) = lat_lon_to_merc_norm(lat, lon);
    merc_to_screen(rect, bounds, mx, my)
}

/// Compute `ViewportBounds` for a screen `Rect` safely (clamping dimensions >= 1.0).
#[inline]
pub(crate) fn rect_bounds(rect: Rect, camera: &MercatorCamera) -> ViewportBounds {
    camera.viewport_bounds(
        f64::from(rect.width().max(1.0)),
        f64::from(rect.height().max(1.0)),
    )
}

/// Maximum vertices per water polygon ring before uniform decimation keeps ear-clipping < 0.5 ms.
const MAX_WATER_RING_VERTS: usize = 160;

// Underlay and overlay run sequentially. Drain each layer in painter order and
// retain the backing storage for the next pane without holding the context lock.
#[derive(Clone, Default)]
struct VectorBuffers {
    points: Vec<Pos2>,
    indices: Vec<usize>,
    layers: [Vec<Shape>; 8],
}

impl VectorBuffers {
    fn take(painter: &egui::Painter) -> Self {
        painter
            .ctx()
            .data_mut(|data| std::mem::take(data.get_temp_mut_or_default::<Self>(egui::Id::NULL)))
    }

    fn paint(mut self, painter: &egui::Painter) {
        for layer in &mut self.layers {
            if !layer.is_empty() {
                painter.extend(layer.drain(..));
            }
        }
        painter.ctx().data_mut(|data| {
            *data.get_temp_mut_or_default::<Self>(egui::Id::NULL) = self;
        });
    }
}

/// Draw dark-mode OpenFreeMap vector tile underlay **under** the radar sweep:
/// water polygons (ear-clipped), waterways, roads (secondary/trunk/motorway), and base borders.
pub fn draw_vector_basemap_underlay(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    tiles: &[Arc<DecodedVectorTile>],
) {
    if rect.width() < 2.0 || rect.height() < 2.0 || tiles.is_empty() {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let cull_rect = rect.expand(32.0);

    let water_fill = Color32::from_rgb(0x05, 0x09, 0x11);
    let water_stroke = Stroke::new(0.85, Color32::from_rgb(0x12, 0x20, 0x36));
    let waterway_stroke = Stroke::new(1.0, Color32::from_rgb(0x0C, 0x1B, 0x2E));
    let secondary_stroke = Stroke::new(0.8, Color32::from_rgb(0x17, 0x22, 0x33));
    let trunk_stroke = Stroke::new(1.1, Color32::from_rgb(0x1E, 0x2C, 0x42));
    let motorway_stroke = Stroke::new(1.6, Color32::from_rgb(0x2C, 0x40, 0x5C));
    let county_stroke = Stroke::new(0.8, Color32::from_rgb(0x1B, 0x28, 0x3C));
    let state_stroke = Stroke::new(1.15, Color32::from_rgb(0x2E, 0x43, 0x61));
    let country_stroke = Stroke::new(1.4, Color32::from_rgb(0x3A, 0x54, 0x78));

    let show_secondary = camera.zoom >= 8.5;
    let show_counties = camera.zoom >= 6.0;

    let mut buffers = VectorBuffers::take(&painter);
    let scratch = &mut buffers.points;
    let [
        water_shapes,
        waterway_shapes,
        secondary_shapes,
        trunk_shapes,
        motorway_shapes,
        county_shapes,
        state_shapes,
        country_shapes,
    ] = &mut buffers.layers;

    for tile in tiles {
        // 1. Water polygons (ear-clipped dark navy-slate fill + subtle shoreline stroke)
        for poly in &tile.water_polys {
            if project_polygon_ring(
                &poly.ring,
                rect,
                &bounds,
                cull_rect,
                MAX_WATER_RING_VERTS,
                scratch,
            ) && let Some(mesh) =
                triangulate_polygon_mesh(scratch, water_fill, &mut buffers.indices)
            {
                water_shapes.push(Shape::mesh(mesh));
                water_shapes.push(Shape::Path(PathShape::closed_line(
                    scratch.clone(),
                    water_stroke,
                )));
            }
        }

        // 2. Waterways
        for line in &tile.waterways {
            if project_polyline(&line.points, rect, &bounds, cull_rect, 2.25, scratch) {
                waterway_shapes.push(Shape::Path(PathShape::line(
                    scratch.clone(),
                    waterway_stroke,
                )));
            }
        }

        // 3. Roads (bucketed by hierarchy so Motorways paint cleanly over Trunk & Secondary)
        for road in &tile.roads {
            let (layer, stroke, min_seg_sq) = match road.kind {
                PolylineKind::SecondaryRoad if show_secondary => {
                    (&mut *secondary_shapes, secondary_stroke, 2.25)
                }
                PolylineKind::TrunkPrimary => (&mut *trunk_shapes, trunk_stroke, 2.25),
                PolylineKind::Motorway => (&mut *motorway_shapes, motorway_stroke, 2.0),
                _ => continue,
            };
            if project_polyline(&road.points, rect, &bounds, cull_rect, min_seg_sq, scratch) {
                layer.push(Shape::line(scratch.clone(), stroke));
            }
        }

        // 4. Base County, State & Country borders under radar
        for border in &tile.boundaries {
            let (layer, stroke, min_seg_sq) = match border.kind {
                PolylineKind::CountyBorder if show_counties => {
                    (&mut *county_shapes, county_stroke, 2.25)
                }
                PolylineKind::StateBorder => (&mut *state_shapes, state_stroke, 2.0),
                PolylineKind::CountryBorder => (&mut *country_shapes, country_stroke, 2.0),
                _ => continue,
            };
            if project_polyline(
                &border.points,
                rect,
                &bounds,
                cull_rect,
                min_seg_sq,
                scratch,
            ) {
                layer.push(Shape::line(scratch.clone(), stroke));
            }
        }
    }

    buffers.paint(&painter);
}

/// Draw crisp RadarScope Pro geographic context **on top of** the radar sweep:
/// interstate tracelines, county/state/country borders, collision-culled city/town/state/country
/// labels with dark 1px halos, and compact highway shields (`I 35`, `I 40`, `US 77`).
pub fn draw_vector_basemap_overlay(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    tiles: &[Arc<DecodedVectorTile>],
    draw_borders: bool,
    draw_labels: bool,
) {
    if rect.width() < 2.0
        || rect.height() < 2.0
        || tiles.is_empty()
        || (!draw_borders && !draw_labels)
    {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let cull_rect = rect.expand(32.0);

    if draw_borders {
        let motorway_over = Stroke::new(1.0, Color32::from_rgba_unmultiplied(180, 195, 220, 70));
        let county_over = Stroke::new(0.8, Color32::from_rgba_unmultiplied(130, 160, 200, 75));
        let state_over = Stroke::new(1.25, Color32::from_rgba_unmultiplied(165, 195, 235, 150));
        let country_over = Stroke::new(1.6, Color32::from_rgba_unmultiplied(190, 215, 245, 185));

        let show_counties = camera.zoom >= 6.5;
        let mut buffers = VectorBuffers::take(&painter);
        let scratch = &mut buffers.points;
        let [
            ..,
            motorway_shapes,
            county_shapes,
            state_shapes,
            country_shapes,
        ] = &mut buffers.layers;

        for tile in tiles {
            for road in &tile.roads {
                if road.kind == PolylineKind::Motorway
                    && project_polyline(&road.points, rect, &bounds, cull_rect, 2.0, scratch)
                {
                    motorway_shapes
                        .push(Shape::Path(PathShape::line(scratch.clone(), motorway_over)));
                }
            }

            for border in &tile.boundaries {
                let (layer, stroke, min_seg_sq) = match border.kind {
                    PolylineKind::CountyBorder if show_counties => {
                        (&mut *county_shapes, county_over, 2.25)
                    }
                    PolylineKind::StateBorder => (&mut *state_shapes, state_over, 2.0),
                    PolylineKind::CountryBorder => (&mut *country_shapes, country_over, 2.0),
                    _ => continue,
                };
                if project_polyline(
                    &border.points,
                    rect,
                    &bounds,
                    cull_rect,
                    min_seg_sq,
                    scratch,
                ) {
                    layer.push(Shape::line(scratch.clone(), stroke));
                }
            }
        }

        buffers.paint(&painter);
    }

    if draw_labels {
        draw_vector_labels(&painter, rect, &bounds, camera.zoom, tiles);
    }
}

// Cache the Unicode transformation across frames, leaving font atlas and DPI
// invalidation to egui. The layout API takes ownership of the resulting string.
#[derive(Default)]
struct RegionName;

impl ComputerMut<(LabelKind, &str), String> for RegionName {
    fn compute(&mut self, (kind, text): (LabelKind, &str)) -> String {
        if kind == LabelKind::State {
            format_spaced_uppercase(text)
        } else {
            text.to_uppercase()
        }
    }
}

fn draw_vector_labels(
    painter: &egui::Painter,
    rect: Rect,
    bounds: &ViewportBounds,
    zoom: f64,
    tiles: &[Arc<DecodedVectorTile>],
) {
    let available = tiles.iter().map(|tile| tile.labels.len()).sum::<usize>();
    let mut candidates: Vec<(&VectorLabel, Pos2)> = Vec::with_capacity(available.min(256));
    let mut shields = 0;
    let label_bounds = label_bounds(painter);

    for tile in tiles {
        for label in &tile.labels {
            let visible = match label.kind {
                LabelKind::Country => zoom < 6.0,
                LabelKind::State => (3.5..8.5).contains(&zoom),
                LabelKind::City => true,
                LabelKind::Town => zoom >= 7.0,
                LabelKind::HighwayShield => zoom >= 6.5,
            };
            if !visible || label.text.is_empty() {
                continue;
            }
            let pos = merc_to_screen(rect, bounds, f64::from(label.mx), f64::from(label.my));
            if pos.x.is_finite() && pos.y.is_finite() && label_bounds.contains(pos) {
                candidates.push((label, pos));
                shields += usize::from(label.kind == LabelKind::HighwayShield);
            }
        }
    }

    if candidates.is_empty() {
        return;
    }

    // Priority order: major cities -> states -> countries -> highway shields -> towns
    // Equal keys have identical text, position and styling, so ties need no stable sort.
    candidates.sort_unstable_by(|(a, _), (b, _)| {
        label_kind_priority(a.kind)
            .cmp(&label_kind_priority(b.kind))
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.text.cmp(&b.text))
            .then_with(|| a.mx.total_cmp(&b.mx))
            .then_with(|| a.my.total_cmp(&b.my))
    });

    let country_fg = Color32::from_rgba_unmultiplied(150, 175, 208, 175);
    let state_fg = Color32::from_rgba_unmultiplied(145, 172, 208, 170);
    let city_fg = Color32::from_rgb(0xEE, 0xF4, 0xFC);
    let town_fg = Color32::from_rgb(0xCB, 0xD8, 0xEA);
    let city_dot_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(6, 10, 16, 235));
    let shield_fill = Color32::from_rgba_unmultiplied(0x14, 0x21, 0x36, 238);
    let shield_fg = Color32::from_rgb(0xDC, 0xE8, 0xF8);

    let country_font = FontId::proportional(11.5);
    let state_font = FontId::proportional(10.0);
    let major_city_font = FontId::proportional(11.5);
    let city_font = FontId::proportional(10.8);
    let town_font = FontId::proportional(10.0);
    let shield_font = FontId::monospace(9.5);

    let mut placed_shields = Vec::with_capacity(shields.min(48));
    let mut placed_places = Vec::with_capacity((candidates.len() - shields).min(64));

    with_place_rects(painter, |placed_rects| {
        for (label, pos) in candidates {
            let (placed, distance) = match label.kind {
                LabelKind::Country => (&mut placed_places, 140.0),
                LabelKind::State => (&mut placed_places, 120.0),
                LabelKind::City => (&mut placed_places, 70.0),
                LabelKind::Town => (&mut placed_places, 55.0),
                LabelKind::HighwayShield => (&mut placed_shields, 110.0),
            };
            if is_near_duplicate(placed, &label.text, pos, distance * distance) {
                continue;
            }
            match label.kind {
                LabelKind::Country | LabelKind::State => {
                    let (font, fg, gap) = if label.kind == LabelKind::Country {
                        (&country_font, country_fg, 6.0)
                    } else {
                        (&state_font, state_fg, 5.0)
                    };
                    let text = painter.ctx().memory_mut(|mem| {
                        mem.caches
                            .cache::<FrameCache<String, RegionName>>()
                            .get((label.kind, label.text.as_str()))
                            .clone()
                    });
                    let name = MapLabel::new(
                        painter.layout_no_wrap(text, font.clone(), fg),
                        Vec2::ZERO,
                        true,
                    );
                    let Some(rect) =
                        fit_label(painter, Rect::from_center_size(pos, name.size()), false)
                    else {
                        continue;
                    };
                    if !reserve_label(placed_rects, rect, gap) {
                        continue;
                    }
                    name.paint(painter, rect);
                }
                LabelKind::City | LabelKind::Town => {
                    // The dot is part of the footprint, so a covered center can
                    // never pass placement. Avoid constructing a layout for it.
                    if placed_rects.iter().any(|r| r.contains(pos)) {
                        continue;
                    }
                    let (font, fg, radius, dot, stroke) = if label.kind == LabelKind::Town {
                        (
                            &town_font,
                            town_fg,
                            1.4,
                            Color32::from_rgba_unmultiplied(180, 200, 224, 210),
                            Stroke::NONE,
                        )
                    } else if label.rank <= 4 {
                        (&major_city_font, city_fg, 2.4, city_fg, city_dot_stroke)
                    } else {
                        (&city_font, city_fg, 2.0, city_fg, city_dot_stroke)
                    };
                    let galley = painter.layout_no_wrap(label.text.clone(), font.clone(), fg);
                    if !draw_place_name(painter, placed_rects, pos, galley, radius, dot, stroke) {
                        continue;
                    }
                }
                LabelKind::HighwayShield => {
                    let galley =
                        painter.layout_no_wrap(label.text.clone(), shield_font.clone(), shield_fg);
                    let shield = MapLabel::new(galley, vec2(4.0, 1.5), false);
                    let Some(rect) =
                        fit_label(painter, Rect::from_center_size(pos, shield.size()), false)
                    else {
                        continue;
                    };
                    if !reserve_label(placed_rects, rect, 4.0) {
                        continue;
                    }
                    draw_beveled_rect(painter, rect, shield_fill);
                    shield.paint(painter, rect);
                }
            }
            placed.push((&label.text, pos));
        }
    });
}

#[inline]
fn label_kind_priority(kind: LabelKind) -> u8 {
    match kind {
        LabelKind::City => 0,
        LabelKind::State => 1,
        LabelKind::Country => 2,
        LabelKind::HighwayShield => 3,
        LabelKind::Town => 4,
    }
}

#[inline]
fn is_near_duplicate(placed: &[(&str, Pos2)], text: &str, pos: Pos2, min_dist_sq: f32) -> bool {
    placed
        .iter()
        .any(|&(prev, prev_pos)| prev == text && prev_pos.distance_sq(pos) < min_dist_sq)
}

fn format_spaced_uppercase(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() > 14 {
        return trimmed.to_uppercase();
    }
    let mut out = String::with_capacity(trimmed.len() * 2);
    for (idx, ch) in trimmed.chars().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        for up in ch.to_uppercase() {
            out.push(up);
        }
    }
    out
}

/// Project a normalized Mercator polyline into `out` with screen-space AABB culling and
/// subpixel vertex decimation (`min_seg_sq`). Returns `true` when at least 2 visible vertices remain.
fn project_polyline(
    points: &[(f32, f32)],
    rect: Rect,
    bounds: &ViewportBounds,
    cull_rect: Rect,
    min_seg_sq: f32,
    out: &mut Vec<Pos2>,
) -> bool {
    out.clear();
    if points.len() < 2 {
        return false;
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let last_idx = points.len() - 1;

    for (idx, &(mx, my)) in points.iter().enumerate() {
        let p = merc_to_screen(rect, bounds, f64::from(mx), f64::from(my));
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        if idx != 0
            && idx != last_idx
            && let Some(&prev) = out.last()
            && prev.distance_sq(p) < min_seg_sq
        {
            continue;
        }
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
        out.push(p);
    }

    if out.len() < 2 {
        return false;
    }
    !(max_x < cull_rect.left()
        || min_x > cull_rect.right()
        || max_y < cull_rect.top()
        || min_y > cull_rect.bottom())
}

/// Project a normalized Mercator polygon ring into `out`, culling off-screen / tiny rings and
/// gracefully capping vertex count to `max_verts` so ear-clipping stays ultra-fast.
fn project_polygon_ring(
    ring: &[(f32, f32)],
    rect: Rect,
    bounds: &ViewportBounds,
    cull_rect: Rect,
    max_verts: usize,
    out: &mut Vec<Pos2>,
) -> bool {
    out.clear();
    if ring.len() < 3 {
        return false;
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for &(mx, my) in ring {
        let p = merc_to_screen(rect, bounds, f64::from(mx), f64::from(my));
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        if let Some(&prev) = out.last()
            && prev.distance_sq(p) < 2.25
        {
            continue;
        }
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
        out.push(p);
    }

    // Drop redundant closing vertex if nearly identical to first vertex
    if out.len() >= 4
        && let (Some(&first), Some(&last)) = (out.first(), out.last())
        && first.distance_sq(last) < 0.25
    {
        out.pop();
    }

    if out.len() < 3 {
        return false;
    }
    if max_x < cull_rect.left()
        || min_x > cull_rect.right()
        || max_y < cull_rect.top()
        || min_y > cull_rect.bottom()
    {
        return false;
    }
    // Skip subpixel degenerate rings
    if (max_x - min_x) < 1.5 && (max_y - min_y) < 1.5 {
        return false;
    }

    // Cap per-polygon vertex count gracefully so ear-clipping stays < 0.5 ms
    if out.len() > max_verts && max_verts >= 3 {
        let n = out.len();
        let step = n as f64 / max_verts as f64;
        // step > 1, so each source is at or ahead of its destination.
        for i in 0..max_verts {
            let idx = ((i as f64) * step).floor() as usize;
            out[i] = out[idx.min(n - 1)];
        }
        out.truncate(max_verts);
    }

    out.len() >= 3
}

/// Draw dark-mode US Census state boundary vector segments clipped to `rect`.
pub fn draw_us_states(painter: &egui::Painter, rect: Rect, camera: &MercatorCamera) {
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(110, 136, 175, 110));

    painter.extend(visible_us_segments(&bounds).filter_map(|seg| {
        let p1 = merc_to_screen(rect, &bounds, f64::from(seg.mx1), f64::from(seg.my1));
        let p2 = merc_to_screen(rect, &bounds, f64::from(seg.mx2), f64::from(seg.my2));
        (p1.is_finite() && p2.is_finite()).then(|| Shape::line_segment([p1, p2], stroke))
    }));
}

const RINGS_KM: [(f64, &str); 4] = [
    (50.0, "50 km"),
    (100.0, "100 km"),
    (150.0, "150 km"),
    (200.0, "200 km"),
];
const RING_VERTICES: usize = 128;
type MercatorRings = [[(f64, f64); RING_VERTICES]; RINGS_KM.len()];

// Only the site changes the geodesics. Keep full precision through the
// Mercator projection so that panning and zooming need just a screen transform.
#[derive(Default)]
struct RingBuilder;

impl ComputerMut<[u64; 2], Arc<MercatorRings>> for RingBuilder {
    fn compute(&mut self, site: [u64; 2]) -> Arc<MercatorRings> {
        let [lat, lon] = site.map(f64::from_bits);
        Arc::new(RINGS_KM.map(|(radius_km, _)| {
            std::array::from_fn(|i| {
                let bearing = (i as f64) * (360.0 / RING_VERTICES as f64);
                let (lat, lon) = destination_lat_lon(lat, lon, radius_km, bearing);
                lat_lon_to_merc_norm(lat, lon)
            })
        }))
    }
}

/// Draw concentric geodesic range rings at 50 km intervals, cardinal spokes,
/// crisp distance labels, and a radar site crosshair dot.
pub fn draw_range_rings(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    site_lat: f64,
    site_lon: f64,
) {
    if rect.width() < 2.0 || rect.height() < 2.0 || !site_lat.is_finite() || !site_lon.is_finite() {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let center = lat_lon_to_pos(rect, &bounds, site_lat, site_lon);

    type RingCache = FrameCache<Arc<MercatorRings>, RingBuilder>;
    let site = [site_lat.to_bits(), site_lon.to_bits()];
    let rings = painter
        .ctx()
        .memory_mut(|mem| Arc::clone(mem.caches.cache::<RingCache>().get(site)));
    let grid = Stroke::new(
        painter.pixels_per_point().recip(),
        Color32::from_rgba_unmultiplied(148, 163, 184, 34),
    );
    let mut spokes = [center; 4];
    let mut occupied = Vec::with_capacity(RINGS_KM.len());
    for (ring, (_, label)) in rings.iter().zip(RINGS_KM) {
        let pts: Vec<_> = ring
            .iter()
            .map(|&(mx, my)| merc_to_screen(rect, &bounds, mx, my))
            .collect();

        // Follow the same projected cardinal crossings as the geodesic rings.
        for (i, previous) in spokes.iter_mut().enumerate() {
            let crossing = pts[i * RING_VERTICES / 4];
            painter.line_segment([*previous, crossing], grid);
            *previous = crossing;
        }
        let north = pts[0];
        painter.add(Shape::closed_line(pts, grid));

        // Keep the distance beside its north crossing, with room between close rings.
        if center.distance(north) >= 22.0 && rect.contains(north) {
            draw_map_tag(
                &painter,
                Rect::from_center_size(north, Vec2::splat(4.0)),
                &[Vec2::RIGHT, Vec2::LEFT],
                label,
                MapTag::Range,
                &mut occupied,
            );
        }
    }

    // Radar site crosshair dot at center
    if rect.expand(12.0).contains(center) {
        let tick = 6.5;
        let cross_stroke = Stroke::new(1.2, Color32::from_rgba_unmultiplied(34, 211, 238, 195));
        painter.line_segment(
            [
                pos2(center.x - tick, center.y),
                pos2(center.x - 2.5, center.y),
            ],
            cross_stroke,
        );
        painter.line_segment(
            [
                pos2(center.x + 2.5, center.y),
                pos2(center.x + tick, center.y),
            ],
            cross_stroke,
        );
        painter.line_segment(
            [
                pos2(center.x, center.y - tick),
                pos2(center.x, center.y - 2.5),
            ],
            cross_stroke,
        );
        painter.line_segment(
            [
                pos2(center.x, center.y + 2.5),
                pos2(center.x, center.y + tick),
            ],
            cross_stroke,
        );
        painter.circle_filled(center, 3.0, BG_CANVAS);
        painter.circle_filled(center, 2.0, ACCENT_CYAN);
    }
}

/// Draw curated major US and world city labels with dark halo for crisp contrast over radar data.
pub fn draw_cities(painter: &egui::Painter, rect: Rect, camera: &MercatorCamera) {
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);

    let font = FontId::proportional(11.0);
    let text_color = Color32::from_rgba_unmultiplied(216, 228, 244, 220);
    let dot_fill = Color32::from_rgba_unmultiplied(195, 212, 235, 215);
    let dot_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(7, 11, 18, 220));

    with_place_rects(&painter, |placed_rects| {
        for city in visible_cities(&bounds, camera.zoom) {
            let pt = lat_lon_to_pos(rect, &bounds, city.lat, city.lon);
            if !rect.contains(pt) {
                continue;
            }
            let galley = painter.layout_no_wrap(city.name.to_owned(), font.clone(), text_color);
            draw_place_name(
                &painter,
                placed_rects,
                pt,
                galley,
                2.1,
                dot_fill,
                dot_stroke,
            );
        }
    });
}

/// Draw warnings over the radar with a light wash and a stronger halo on selection.
pub fn draw_nws_warnings(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    alerts: &[WeatherAlert],
    selected_id: Option<&str>,
) {
    if rect.width() < 2.0 || rect.height() < 2.0 || alerts.is_empty() {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);

    // Viewport geographic AABB for fast alert rejection
    let (max_lat, min_lon) = merc_norm_to_lat_lon(bounds.mx_min, bounds.my_min);
    let (min_lat, max_lon) = merc_norm_to_lat_lon(bounds.mx_max, bounds.my_max);

    let mut tags = Vec::new();
    let mut indices = Vec::new();
    let mut draw_single = |alert: &WeatherAlert, is_selected: bool| {
        let (a_min_lat, a_min_lon, a_max_lat, a_max_lon) = alert.bbox;
        if a_max_lat < min_lat || a_min_lat > max_lat || a_max_lon < min_lon || a_min_lon > max_lon
        {
            return;
        }

        let (color, wash_alpha) = match alert.kind {
            AlertKind::TornadoWarning => (ACCENT_WARN_TOR, 22),
            AlertKind::SevereThunderstormWarning => (ACCENT_WARN_SVR, 18),
            AlertKind::FlashFloodWarning => (ACCENT_WARN_FFW, 16),
            AlertKind::SpecialMarineWarning => (ACCENT_WARN_SMW, 14),
            AlertKind::TornadoWatch | AlertKind::SevereThunderstormWatch | AlertKind::Other => {
                let [r, g, b, a] = alert.kind.stroke_rgba();
                (Color32::from_rgba_unmultiplied(r, g, b, a), 12)
            }
        };
        let warning = alert.kind.severity_rank() >= 3;
        let fill_color = color.gamma_multiply_u8(wash_alpha);
        let outline = Stroke::new(if warning { 1.8 } else { 1.5 }, color);
        let halo = if is_selected {
            Stroke::new(6.0, color.gamma_multiply_u8(116))
        } else {
            Stroke::new(4.0, color.gamma_multiply_u8(56))
        };

        for ring in &alert.polygons {
            if ring.len() < 3 {
                continue;
            }
            let mut pts: Vec<Pos2> = ring
                .iter()
                .map(|&(lat, lon)| lat_lon_to_pos(rect, &bounds, lat, lon))
                .collect();

            // Strip duplicate closing vertex so ear-clipping / closed_line stay clean
            if pts.len() >= 4
                && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
                && first.distance_sq(last) < 0.25
            {
                pts.pop();
            }
            if pts.len() < 3 {
                continue;
            }

            // Fill polygon accurately (handles both convex and concave NWS warning polygons)
            if let Some(mesh) = triangulate_polygon_mesh(&pts, fill_color, &mut indices) {
                painter.add(Shape::mesh(mesh));
            }

            if warning || is_selected {
                painter.add(Shape::closed_line(pts.clone(), halo));
            }

            let poly_rect = Rect::from_points(&pts);
            painter.add(Shape::closed_line(pts, outline));

            let short = alert_short_tag(alert.kind);
            if poly_rect.width() >= 46.0
                && poly_rect.height() >= 26.0
                && !short.is_empty()
                && (is_selected || warning)
                && (rect.contains(poly_rect.center())
                    || (is_selected && rect.intersects(poly_rect)))
            {
                tags.push((poly_rect.center(), short, color.to_opaque(), is_selected));
            }
        }
    };

    // Draw non-selected alerts first (preserving ascending severity order), then selected on top
    for alert in alerts {
        let is_selected = selected_id.is_some_and(|id| id == alert.id);
        if !is_selected {
            draw_single(alert, false);
        }
    }
    if let Some(sel_id) = selected_id {
        for alert in alerts {
            if alert.id == sel_id {
                draw_single(alert, true);
            }
        }
    }

    // Place the selected and most severe tags first, above all polygon fills.
    let mut occupied = Vec::with_capacity(tags.len());
    for (center, short, color, selected) in tags.into_iter().rev() {
        draw_map_tag(
            &painter,
            Rect::from_center_size(center, Vec2::ZERO),
            &[Vec2::ZERO],
            short,
            MapTag::Warning { color, selected },
            &mut occupied,
        );
    }
}

/// Draw interactive pins for visible global radar sites (WSR-88D cyan circle, TDWR amber diamond,
/// Research emerald square, International violet dot) with pulsing ring on `current_site_id`
/// and hover tooltip. Returns hovered `site_id` when pointer is within 9 px.
pub fn draw_radar_sites(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    current_site_id: &str,
    hover_pos: Option<Pos2>,
) -> Option<String> {
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return None;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let expanded = rect.expand(16.0);
    let valid_hover = hover_pos.filter(|p| rect.contains(*p));
    let time_s = painter.ctx().input(|i| i.time);

    let mut hovered_site: Option<(&rs_ingest::SiteInfo, Pos2, f32)> = None;
    let mut active_site_draw: Option<(&rs_ingest::SiteInfo, Pos2)> = None;
    let show_site_codes = camera.zoom >= 5.6;
    let mut site_labels = Vec::new();

    const HIT_RADIUS_PX: f32 = 9.0;
    let hit_radius_sq = HIT_RADIUS_PX * HIT_RADIUS_PX;

    // The catalog is immutable and shared by every pane.
    static SITES: LazyLock<Vec<(&rs_ingest::SiteInfo, f64, f64)>> = LazyLock::new(|| {
        all_radar_sites()
            .iter()
            .map(|site| {
                let (mx, my) = lat_lon_to_merc_norm(site.lat, site.lon);
                (site, mx, my)
            })
            .collect()
    });
    for &(site, mx, my) in SITES.iter() {
        let pos = merc_to_screen(rect, &bounds, mx, my);
        if !expanded.contains(pos) {
            continue;
        }

        // Hit-test pointer within 9 px
        if let Some(hp) = valid_hover {
            let d2 = pos.distance_sq(hp);
            if d2 <= hit_radius_sq
                && hovered_site
                    .as_ref()
                    .is_none_or(|(_, _, best_d2)| d2 < *best_d2)
            {
                hovered_site = Some((site, pos, d2));
            }
        }

        if site.id.eq_ignore_ascii_case(current_site_id) {
            active_site_draw = Some((site, pos));
            continue;
        }

        draw_site_pin(&painter, pos, &site.network, false);
        if show_site_codes {
            let pin = Rect::from_center_size(pos, Vec2::splat(10.0));
            site_labels.push((pin, site.code.as_str()));
        }
    }

    with_place_rects(&painter, |placed_rects| {
        placed_rects.extend(site_labels.iter().map(|(pin, _)| *pin));
        // Draw currently active radar site on top with bright pulsing beacon ring
        if let Some((site, pos)) = active_site_draw {
            let phase = ((time_s * 1.6).sin() * 0.5 + 0.5) as f32;
            let pulse_r = 7.5 + phase * 6.5;
            let pulse_alpha = ((1.0 - phase * 0.72) * 210.0) as u8;
            painter.circle_stroke(
                pos,
                pulse_r,
                Stroke::new(
                    1.6,
                    Color32::from_rgba_unmultiplied(
                        ACCENT_CYAN.r(),
                        ACCENT_CYAN.g(),
                        ACCENT_CYAN.b(),
                        pulse_alpha,
                    ),
                ),
            );
            painter.circle_stroke(pos, 6.2, Stroke::new(1.5, Color32::WHITE));

            draw_site_pin(&painter, pos, &site.network, true);
            let beacon = Rect::from_center_size(pos, Vec2::splat(28.0));
            placed_rects.push(beacon);
            draw_map_tag(
                &painter,
                beacon,
                // A city and nearby research sites can block all four sides at KTLX.
                &[
                    Vec2::DOWN,
                    Vec2::UP,
                    Vec2::RIGHT,
                    Vec2::LEFT,
                    Vec2::DOWN * 1.5,
                    Vec2::UP * 1.5,
                    Vec2::RIGHT * 1.5,
                    Vec2::LEFT * 1.5,
                ],
                &site.code,
                MapTag::Site { active: true },
                placed_rects,
            );
        }

        // Reserve every pin and the active code before placing nearby station labels.
        for (pin, code) in site_labels {
            draw_map_tag(
                &painter,
                pin,
                &[Vec2::RIGHT, Vec2::LEFT],
                code,
                MapTag::Site { active: false },
                placed_rects,
            );
        }
    });
    if let Some((site, pos, _)) = hovered_site {
        painter.circle_stroke(pos, 8.0, Stroke::new(1.8, Color32::WHITE));

        let title = if site.name.is_empty() {
            site.code.clone()
        } else {
            format!("{}  ·  {}", site.code, site.name)
        };
        let subtitle = format!(
            "{}  ·  {}  (Click to switch)",
            site.network.label(),
            site.country
        );

        draw_hover_card(&painter, pos, title, subtitle);

        return Some(site.id.clone());
    }

    None
}

/// Lay out both rows before clamping the card, including wrapped report descriptions.
fn draw_hover_card(painter: &egui::Painter, pos: Pos2, title: String, subtitle: String) {
    let pad = vec2(6.0, 4.0);
    let bounds = label_bounds(painter);
    let width = (bounds.width() - 2.0 * pad.x).min(360.0);
    if width <= 0.0 {
        return;
    }
    let title = MapLabel::new(
        painter.layout(title, FontId::monospace(11.0), TEXT_PRIMARY, width),
        Vec2::ZERO,
        false,
    );
    let sub = MapLabel::new(
        painter.layout(subtitle, FontId::monospace(10.0), LABEL_INK, width),
        Vec2::ZERO,
        false,
    );
    let size = vec2(
        title.size().x.max(sub.size().x),
        title.size().y + 2.0 + sub.size().y,
    ) + pad * 2.0;
    let mut min = pos + vec2(12.0, -size.y - 8.0);
    if min.x + size.x > bounds.right() {
        min.x = pos.x - size.x - 12.0;
    }
    if min.y < bounds.top() {
        min.y = pos.y + 14.0;
    }
    let Some(card) = fit_label(painter, Rect::from_min_size(min, size), true) else {
        return;
    };
    let first = Rect::from_min_size(card.min + pad, title.size());
    let second = Rect::from_min_size(first.left_bottom() + vec2(0.0, 2.0), sub.size());
    draw_beveled_rect(painter, card, BG_PANEL);
    title.paint(painter, first);
    sub.paint(painter, second);
}

/// Center all three strokes on the same radius. Egui paints circle strokes outwards.
fn draw_glowing_ring(painter: &egui::Painter, pos: Pos2, radius: f32, color: Color32) {
    for stroke in [
        Stroke::new(3.2, BG_CANVAS.gamma_multiply_u8(180)),
        Stroke::new(5.5, color.gamma_multiply_u8(60)),
        Stroke::new(1.6, color),
    ] {
        painter.circle_stroke(pos, radius - stroke.width * 0.5, stroke);
    }
}

/// Draw storm signatures with distinct open reticles and collision-checked badges.
pub fn draw_detections(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    markers: &[DetectionMarker],
) {
    if rect.width() < 2.0 || rect.height() < 2.0 || markers.is_empty() {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let cull_rect = rect.expand(17.0);
    let mut tags = Vec::with_capacity(markers.len());
    let mut occupied = Vec::with_capacity(markers.len() * 2);
    let px = 1.0 / painter.pixels_per_point();

    for marker in markers {
        if !marker.lat.is_finite() || !marker.lon.is_finite() {
            continue;
        }
        let pos = lat_lon_to_pos(rect, &bounds, marker.lat, marker.lon);
        if !cull_rect.contains(pos) {
            continue;
        }

        // Keep the reflectivity visible through the center of each symbol.
        let (text, color) = match marker.kind {
            DetectionKind::Tds => {
                draw_glowing_ring(&painter, pos, 13.0, ACCENT_WARN_TOR);
                let tick = Stroke::new(px, TEXT_PRIMARY);
                for dir in [Vec2::UP, Vec2::DOWN, Vec2::LEFT, Vec2::RIGHT] {
                    painter.line_segment([pos + dir * 9.0, pos + dir * 16.0], tick);
                }
                ("TDS", ACCENT_WARN_TOR)
            }
            DetectionKind::Mesocyclone => {
                draw_glowing_ring(&painter, pos, 9.5, ACCENT_AMBER);
                painter.circle_stroke(pos, 6.0, Stroke::new(px, Color32::from_rgb(255, 219, 112)));
                ("MESO", ACCENT_AMBER)
            }
            DetectionKind::HailCore => {
                draw_glowing_ring(&painter, pos, 11.0, ACCENT_VIOLET);
                painter.add(Shape::closed_line(
                    vec![
                        pos + vec2(0.0, -6.0),
                        pos + vec2(5.2, 3.0),
                        pos + vec2(-5.2, 3.0),
                    ],
                    Stroke::new(1.4, ACCENT_VIOLET.lerp_to_gamma(TEXT_PRIMARY, 0.5)),
                ));
                ("HAIL", ACCENT_VIOLET)
            }
        };
        // Use the full reticle footprint for coincident signatures of different kinds.
        let target = Rect::from_center_size(pos, Vec2::splat(32.0));
        occupied.push(target);
        tags.push((target, text, color));
    }

    for (target, text, color) in tags {
        draw_map_tag(
            &painter,
            target,
            &[Vec2::UP, Vec2::DOWN, Vec2::RIGHT, Vec2::LEFT],
            text,
            MapTag::Signature(color),
            &mut occupied,
        );
    }
}

/// Match peaks across successive scans, never connecting separate cells within one scan.
pub fn draw_rotation_tracks(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    tracks: &[RotationTrackPoint],
    frame_index: usize,
) {
    let bounds = rect_bounds(rect, camera);
    // The ring is chronological. Never reveal future rotation during replay.
    let end = tracks.partition_point(|p| p.frame_index <= frame_index);
    let recent = tracks[..end]
        .chunk_by(|a, b| a.frame_index == b.frame_index)
        .rev()
        .take(12);
    let mut newer: &[RotationTrackPoint] = &[];
    for (age, scan) in recent.enumerate() {
        let fade = 1.0 - age as f32 / 14.0;
        for point in scan {
            let pos = lat_lon_to_pos(rect, &bounds, point.lat, point.lon);
            if !rect.expand(18.0).contains(pos) {
                continue;
            }
            let color = if point.shear_1e3 >= 12.0 {
                Color32::from_rgb(255, 64, 198)
            } else {
                Color32::from_rgb(255, 178, 53)
            };
            let radius = (point.shear_1e3 * 0.32).clamp(3.0, 6.0);
            painter.circle_filled(pos, radius * 1.7, color.gamma_multiply(0.08 * fade));
            painter.circle_filled(pos, radius, color.gamma_multiply(0.18 * fade));

            let lon_scale = point.lat.to_radians().cos();
            let nearest = newer
                .iter()
                .map(|p| {
                    let dx = (p.lon - point.lon) * lon_scale;
                    let dy = p.lat - point.lat;
                    (dx * dx + dy * dy, p)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            // Avoid drawing spurious long tracks between unrelated storms.
            if let Some((distance_sq, p)) = nearest
                && distance_sq < (18.0_f64 / 111.0).powi(2)
            {
                let start = lat_lon_to_pos(rect, &bounds, p.lat, p.lon);
                painter.line_segment(
                    [start, pos],
                    Stroke::new(1.5, color.gamma_multiply(0.72 * fade)),
                );
            }
            painter.circle_filled(pos, 1.6, color.gamma_multiply(fade));
        }
        newer = scan;
    }
}

pub fn draw_mping_reports(
    painter: &egui::Painter,
    response: &egui::Response,
    camera: &MercatorCamera,
    reports: &[MpingReport],
) {
    let rect = response.rect;
    let painter = &painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let mut hovered = None;
    let hover_pos = response.hover_pos();
    let cull_rect = rect.expand(10.0);
    for report in reports {
        let pos = lat_lon_to_pos(rect, &bounds, report.lat, report.lon);
        if !cull_rect.contains(pos) {
            continue;
        }
        let (letter, color) = match report.category {
            MpingCategory::Tornado => ("T", Color32::from_rgb(255, 78, 88)),
            MpingCategory::Hail => ("H", ACCENT_CYAN),
            MpingCategory::WindDamage => ("W", Color32::YELLOW),
            MpingCategory::Flooding => ("F", Color32::from_rgb(58, 230, 138)),
            MpingCategory::WinterPrecip => ("S", Color32::LIGHT_BLUE),
            MpingCategory::Other => ("•", Color32::WHITE),
        };
        let hit = hover_pos.is_some_and(|p| pos.distance_sq(p) <= 100.0);
        if hit {
            hovered = Some((report, pos));
        }
        painter.circle(
            pos,
            if hit { 10.0 } else { 8.0 },
            BG_CANVAS,
            Stroke::new(1.5, color),
        );
        draw_bounded_text(
            painter,
            pos,
            Align2::CENTER_CENTER,
            letter,
            FontId::monospace(12.0),
            color,
        );
    }
    if let Some((report, pos)) = hovered {
        let time = report
            .time_utc
            .map(|t| t.format(" · %Y-%m-%d %H:%M UTC").to_string())
            .unwrap_or_default();
        draw_hover_card(
            painter,
            pos,
            format!("mPING{time}"),
            report.description.clone(),
        );
    }
}

pub fn draw_rhi_baseline(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    line: CrossSectionLine,
) {
    let painter = &painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let a = lat_lon_to_pos(rect, &bounds, line.start_lat, line.start_lon);
    let b = lat_lon_to_pos(rect, &bounds, line.end_lat, line.end_lon);
    let amber = Color32::from_rgb(255, 190, 62);
    // Limit dash generation to the visible area even when zooming far into a long section.
    let delta = b - a;
    let length = delta.length();
    if length > 0.5 {
        let dir = delta / length;
        let center = (rect.center() - a).dot(dir);
        let span = rect.size().length() * 0.5;
        let start = a + dir * (center - span).clamp(0.0, length);
        let end = a + dir * (center + span).clamp(0.0, length);
        painter.line_segment([start, end], Stroke::new(4.0, BG_CANVAS));
        draw_dashed_line(
            painter,
            start,
            end,
            10.0,
            6.0,
            Stroke::new(2.2, ACCENT_CYAN),
        );
    }
    for (pos, letter, color) in [(a, "A", ACCENT_CYAN), (b, "B", amber)] {
        painter.circle(pos, 10.0, color, Stroke::new(1.5, BG_CANVAS));
        draw_bounded_text(
            painter,
            pos,
            Align2::CENTER_CENTER,
            letter,
            FontId::monospace(13.0),
            BG_CANVAS,
        );
    }
}

/// Draw the great-circle ruler with a midpoint distance and bearing readout.
pub fn draw_ruler(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    ruler: &RulerState,
) {
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let Some((lat1, lon1)) = ruler.start else {
        return;
    };

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let p1 = lat_lon_to_pos(rect, &bounds, lat1, lon1);
    let draw_anchor = |pt| {
        painter.circle_filled(pt, 5.5, BG_CANVAS);
        draw_glowing_ring(&painter, pt, 5.5, ACCENT_CYAN);
        painter.circle_filled(pt, 1.6, TEXT_PRIMARY);
    };
    let Some((lat2, lon2)) = ruler.end else {
        draw_anchor(p1);
        return;
    };
    let p2 = lat_lon_to_pos(rect, &bounds, lat2, lon2);

    painter.line_segment(
        [p1, p2],
        Stroke::new(5.0, ACCENT_CYAN.gamma_multiply_u8(52)),
    );
    painter.line_segment([p1, p2], Stroke::new(1.8, ACCENT_CYAN));
    draw_anchor(p1);
    draw_anchor(p2);

    let (dist_km, bearing_deg) = haversine_bearing_km(lat1, lon1, lat2, lon2);
    let dist_mi = dist_km * KM_TO_MI;
    let bearing = bearing_deg.round() as u16 % 360;
    let text = format!("{dist_km:.1} km · {dist_mi:.1} mi · {bearing:03}°");
    let galley = painter.layout_no_wrap(text, FontId::monospace(11.0), TEXT_PRIMARY);
    let pad = vec2(10.0, 4.0);
    let label = MapLabel::new(galley, pad, false);
    let size = label.size();

    // For short measurements, sit just beyond the endpoints. For longer lines,
    // project half the pill onto the normal to leave a clear gap at any bearing.
    let mid = p1.lerp(p2, 0.5);
    let delta = p2 - p1;
    let normal = delta.normalized().rot90();
    let clearance = normal.abs().dot(size * 0.5) + 12.0;
    let above = Vec2::UP * ((size.y + delta.y.abs()) * 0.5 + 12.0);
    let offset = if delta == Vec2::ZERO || above.length() <= clearance {
        above
    } else {
        normal * clearance
    };
    let candidate = |center| fit_label(&painter, Rect::from_center_size(center, size), true);
    let Some(pill) = [offset, -offset, above, -above]
        .into_iter()
        .filter_map(|shift| candidate(mid + shift))
        .find(|pill| {
            let clearance = pill.expand(9.0);
            !clearance.contains(p1) && !clearance.contains(p2)
        })
        .or_else(|| candidate(mid))
    else {
        return;
    };
    draw_glass_pill(&painter, pill, ACCENT_CYAN.gamma_multiply_u8(144));
    label.paint(&painter, pill);
}

/// Draw a subtle synchronized crosshair across ALL panes in Single/Dual/Quad layouts.
pub fn draw_crosshair(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    hover_lat_lon: (f64, f64),
) {
    let (lat, lon) = hover_lat_lon;
    if rect.width() < 2.0 || rect.height() < 2.0 || !lat.is_finite() || !lon.is_finite() {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let pos = lat_lon_to_pos(rect, &bounds, lat, lon);
    if !rect.contains(pos) {
        return;
    }

    let gap = 9.0;
    let hairline = Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 236, 255, 42));
    // Full-pane faint guide lines with a clean gap around cursor
    painter.line_segment(
        [
            pos2(rect.left(), pos.y),
            pos2((pos.x - gap).max(rect.left()), pos.y),
        ],
        hairline,
    );
    painter.line_segment(
        [
            pos2((pos.x + gap).min(rect.right()), pos.y),
            pos2(rect.right(), pos.y),
        ],
        hairline,
    );
    painter.line_segment(
        [
            pos2(pos.x, rect.top()),
            pos2(pos.x, (pos.y - gap).max(rect.top())),
        ],
        hairline,
    );
    painter.line_segment(
        [
            pos2(pos.x, (pos.y + gap).min(rect.bottom())),
            pos2(pos.x, rect.bottom()),
        ],
        hairline,
    );

    // Crisp cyan reticle brackets near cursor
    let reticle = Stroke::new(1.25, Color32::from_rgba_unmultiplied(34, 211, 238, 185));
    painter.line_segment(
        [pos2(pos.x - 10.0, pos.y), pos2(pos.x - 3.5, pos.y)],
        reticle,
    );
    painter.line_segment(
        [pos2(pos.x + 3.5, pos.y), pos2(pos.x + 10.0, pos.y)],
        reticle,
    );
    painter.line_segment(
        [pos2(pos.x, pos.y - 10.0), pos2(pos.x, pos.y - 3.5)],
        reticle,
    );
    painter.line_segment(
        [pos2(pos.x, pos.y + 3.5), pos2(pos.x, pos.y + 10.0)],
        reticle,
    );
    painter.circle_filled(pos, 1.5, ACCENT_CYAN);
}

/// Draw a compact multi-product Data Inspector card in the top-right corner
/// of the active pane showing Lat/Lon, Range/Azimuth, 4/3-Earth Beam Height (ft & km AGL),
/// and color-coded live values for `REF`, `VEL`, `SRV`, `CC`, `ZDR`, and `SW`.
pub fn draw_cursor_inspector(
    painter: &egui::Painter,
    _ui: &mut egui::Ui,
    rect: Rect,
    probe: &CursorProbe,
) {
    if rect.width() < 245.0 || rect.height() < 150.0 {
        return;
    }

    let painter = &painter.with_clip_rect(rect);

    let card_w = 228.0_f32.min(rect.width() - 20.0);
    let card_h = 134.0;
    let margin = 10.0;
    let card_rect = Rect::from_min_size(
        pos2(rect.right() - card_w - margin, rect.top() + margin),
        vec2(card_w, card_h),
    );

    let Some(card_rect) = fit_label(painter, card_rect, true) else {
        return;
    };
    draw_beveled_rect(painter, card_rect, BG_PANEL);

    let inner = card_rect.shrink2(vec2(9.0, 7.0));
    let mut y = inner.top();

    // Header row: INSPECTOR + Lat/Lon
    let hdr_font = FontId::monospace(11.0);
    let mono_sm = FontId::monospace(10.0);
    let mono_val = FontId::monospace(10.5);

    draw_bounded_text(
        painter,
        pos2(inner.left(), y),
        Align2::LEFT_TOP,
        "INSPECTOR",
        hdr_font,
        ACCENT_CYAN,
    );
    let lat_ns = if probe.lat >= 0.0 { 'N' } else { 'S' };
    let lon_ew = if probe.lon >= 0.0 { 'E' } else { 'W' };
    draw_bounded_text(
        painter,
        pos2(inner.right(), y),
        Align2::RIGHT_TOP,
        format!(
            "{:.3}°{lat_ns} {:.3}°{lon_ew}",
            probe.lat.abs(),
            probe.lon.abs()
        ),
        mono_sm.clone(),
        TEXT_PRIMARY,
    );
    y += 15.0;

    // Range & Azimuth row
    let range_nm = probe.range_km * KM_TO_NM;
    draw_bounded_text(
        painter,
        pos2(inner.left(), y),
        Align2::LEFT_TOP,
        format!("RNG {:.1} km ({range_nm:.1} nm)", probe.range_km),
        mono_sm.clone(),
        LABEL_INK,
    );
    draw_bounded_text(
        painter,
        pos2(inner.right(), y),
        Align2::RIGHT_TOP,
        format!("AZ {:05.1}°", probe.azimuth_deg),
        mono_sm.clone(),
        LABEL_INK,
    );
    y += 14.0;

    // 4/3-Earth Beam Height row (ft & km AGL + tilt)
    let beam_km = probe.beam_agl_m * 0.001;
    let beam_ft = probe.beam_agl_m * M_TO_FT;
    draw_bounded_text(
        painter,
        pos2(inner.left(), y),
        Align2::LEFT_TOP,
        format!("BEAM {:.0} ft ({beam_km:.2} km) AGL", beam_ft.max(0.0)),
        mono_sm.clone(),
        LABEL_INK,
    );
    draw_bounded_text(
        painter,
        pos2(inner.right(), y),
        Align2::RIGHT_TOP,
        format!("{:.1}°", probe.elevation_deg),
        mono_sm,
        ACCENT_CYAN,
    );
    y += 16.0;

    // Divider line
    painter.line_segment(
        [pos2(inner.left(), y), pos2(inner.right(), y)],
        Stroke::new(1.0 / painter.pixels_per_point(), BEVEL_LIGHT),
    );
    y += 6.0;

    // 2-column × 3-row multi-product readout grid
    let rows: [(&str, Product, GateSample, &str, Product, GateSample); 3] = [
        (
            "REF",
            Product::Reflectivity,
            probe.ref_dbz,
            "VEL",
            Product::Velocity,
            probe.vel_mps,
        ),
        (
            "SRV",
            Product::StormRelativeVelocity,
            probe.srv_mps,
            "CC",
            Product::CorrelationCoefficient,
            probe.cc,
        ),
        (
            "ZDR",
            Product::DifferentialReflectivity,
            probe.zdr_db,
            "SW",
            Product::SpectrumWidth,
            probe.sw_mps,
        ),
    ];

    let col_gap = 4.0;
    let col_w = (inner.width() - col_gap) * 0.5;
    let row_h = 22.0;

    for (code_l, prod_l, samp_l, code_r, prod_r, samp_r) in rows {
        let left_cell = Rect::from_min_size(pos2(inner.left(), y), vec2(col_w, row_h - 3.0));
        let right_cell = Rect::from_min_size(
            pos2(inner.left() + col_w + col_gap, y),
            vec2(col_w, row_h - 3.0),
        );
        draw_probe_cell(painter, left_cell, code_l, prod_l, samp_l, &mono_val);
        draw_probe_cell(painter, right_cell, code_r, prod_r, samp_r, &mono_val);
        y += row_h;
    }
}

fn draw_probe_cell(
    painter: &egui::Painter,
    cell: Rect,
    code: &str,
    product: Product,
    sample: GateSample,
    font: &FontId,
) {
    draw_beveled_rect(painter, cell, BG_SURFACE);

    let (swatch, val_text, val_color) = format_gate_sample(product, sample);
    let cy = cell.center().y;

    let swatch_rect = Rect::from_center_size(pos2(cell.left() + 6.0, cy), vec2(4.0, 11.0));
    painter.rect_filled(swatch_rect, 0, swatch);

    // Product short code
    draw_bounded_text(
        painter,
        pos2(cell.left() + 13.0, cy),
        Align2::LEFT_CENTER,
        code,
        FontId::monospace(9.5),
        LABEL_INK,
    );

    // Value right-aligned
    draw_bounded_text(
        painter,
        pos2(cell.right() - 5.0, cy),
        Align2::RIGHT_CENTER,
        val_text,
        font.clone(),
        val_color,
    );
}

fn format_gate_sample(product: Product, sample: GateSample) -> (Color32, String, Color32) {
    match sample {
        GateSample::NoData => (Color32::from_rgb(56, 68, 86), "--".to_owned(), TEXT_MUTED),
        GateSample::RangeFolded => {
            let [r, g, b, _] = range_folded_color();
            let c = Color32::from_rgb(r, g, b);
            (c, "RF".to_owned(), Color32::from_rgb(198, 138, 255))
        }
        GateSample::Value(v) => {
            let [r, g, b, _] = sample_stops(product, v);
            let swatch = Color32::from_rgb(r, g, b);
            // Lift dark swatches slightly so text stays razor-readable on obsidian cards
            let text_col = Color32::from_rgb(
                r.saturating_add(38).max(156),
                g.saturating_add(38).max(156),
                b.saturating_add(38).max(156),
            );
            let text = match product {
                Product::Reflectivity | Product::CompositeReflectivity => format!("{v:.1}"),
                Product::Velocity | Product::StormRelativeVelocity => format!("{v:+.1}"),
                Product::CorrelationCoefficient => format!("{v:.2}"),
                Product::DifferentialReflectivity => format!("{v:+.1}"),
                Product::SpectrumWidth => format!("{v:.1}"),
                Product::DifferentialPhase => format!("{v:.0}°"),
                Product::AzimuthalShear => format!("{v:+.1}"),
                Product::EchoTops | Product::Vil => format!("{v:.0}"),
                Product::Mesh => format!("{v:.2}\""),
            };
            (swatch, text, text_col)
        }
    }
}

fn alert_short_tag(kind: AlertKind) -> &'static str {
    match kind {
        AlertKind::TornadoWarning => "TOR",
        AlertKind::SevereThunderstormWarning => "SVR",
        AlertKind::FlashFloodWarning => "FFW",
        AlertKind::SpecialMarineWarning => "SMW",
        AlertKind::TornadoWatch => "TOA",
        AlertKind::SevereThunderstormWatch => "SVA",
        AlertKind::Other => "",
    }
}

// Text is snapped by egui during tessellation. Snap the usable area inward and
// measure both logical advance and ink overhang before making placement decisions.
fn label_bounds(painter: &egui::Painter) -> Rect {
    let clip = painter.clip_rect().shrink(4.0);
    let scale = painter.pixels_per_point();
    Rect::from_min_max(
        (clip.min * scale).ceil() / scale,
        (clip.max * scale).floor() / scale,
    )
}

fn fit_label(painter: &egui::Painter, rect: Rect, clamp: bool) -> Option<Rect> {
    let bounds = label_bounds(painter);
    if !rect.is_finite()
        || !rect.is_positive()
        || rect.width() > bounds.width()
        || rect.height() > bounds.height()
    {
        return None;
    }
    let min = if clamp {
        rect.min
            .clamp(bounds.min, (bounds.max - rect.size()).max(bounds.min))
    } else {
        rect.min
    };
    let placed = Rect::from_min_size(min, rect.size()).round_to_pixels(painter.pixels_per_point());
    bounds.contains_rect(placed).then_some(placed)
}

struct MapLabel {
    galley: Arc<egui::Galley>,
    bounds: Rect,
    halo: bool,
}

impl MapLabel {
    fn new(galley: Arc<egui::Galley>, pad: Vec2, halo: bool) -> Self {
        let scale = galley.pixels_per_point;
        let pad = if halo {
            pad.max(Vec2::splat(scale.recip()))
        } else {
            pad
        };
        let bounds = galley.rect.union(galley.mesh_bounds).expand2(pad);
        let bounds = Rect::from_min_max(
            (bounds.min * scale).floor() / scale,
            (bounds.max * scale).ceil() / scale,
        );
        Self {
            galley,
            bounds,
            halo,
        }
    }

    fn size(&self) -> Vec2 {
        self.bounds.size()
    }

    fn paint(self, painter: &egui::Painter, rect: Rect) {
        let pos = rect.min - self.bounds.min.to_vec2();
        if self.halo {
            let px = painter.pixels_per_point().recip();
            let halo = Color32::from_rgba_unmultiplied(4, 7, 12, 190);
            for dir in [Vec2::LEFT, Vec2::RIGHT, Vec2::UP, Vec2::DOWN] {
                painter.galley_with_override_text_color(pos + dir * px, self.galley.clone(), halo);
            }
        }
        painter.galley(pos, self.galley, TEXT_PRIMARY);
    }

    fn paint_place(self, painter: &egui::Painter, rect: Rect) {
        painter.rect_filled(
            rect,
            rect.height() * 0.5,
            Color32::from_rgba_unmultiplied(8, 12, 20, 175),
        );
        self.paint(painter, rect);
    }
}

fn draw_bounded_text(
    painter: &egui::Painter,
    pos: Pos2,
    align: Align2,
    text: impl Into<String>,
    font: FontId,
    color: Color32,
) {
    let label = MapLabel::new(
        painter.layout_no_wrap(text.into(), font, color),
        Vec2::ZERO,
        false,
    );
    if let Some(rect) = fit_label(painter, align.anchor_size(pos, label.size()), false) {
        label.paint(painter, rect);
    }
}

// The viewport draws place names and station codes in separate calls. Keep
// reservations only for this paint pass, without holding egui's lock while drawing.
#[derive(Clone, Default)]
struct PlacePass {
    pass: u64,
    active: usize,
    panes: Vec<(Rect, Vec<Rect>)>,
}

fn with_place_rects(painter: &egui::Painter, draw: impl FnOnce(&mut Vec<Rect>)) {
    let ctx = painter.ctx();
    let id = egui::Id::new(("map_place_labels", ctx.viewport_id(), painter.layer_id()));
    let mut state =
        ctx.data_mut(|data| std::mem::take(data.get_temp_mut_or_default::<PlacePass>(id)));
    let pass = ctx.cumulative_pass_nr();
    if state.pass != pass {
        state.pass = pass;
        state.active = 0;
    }
    let pane = painter.clip_rect();
    // Only the active prefix belongs to this pass. Reuse the remaining
    // allocations even if the panes moved or changed size since the last pass.
    let index = state.panes[..state.active]
        .iter()
        .position(|(rect, _)| *rect == pane)
        .unwrap_or_else(|| {
            let index = state.active;
            if index == state.panes.len() {
                state.panes.push((pane, Vec::with_capacity(96)));
            } else {
                state.panes[index].0 = pane;
                state.panes[index].1.clear();
            }
            state.active += 1;
            index
        });
    draw(&mut state.panes[index].1);
    ctx.data_mut(|data| *data.get_temp_mut_or_default::<PlacePass>(id) = state);
}

fn reserve_label(placed_rects: &mut Vec<Rect>, rect: Rect, gap: f32) -> bool {
    if placed_rects.iter().any(|other| other.intersects(rect)) {
        return false;
    }
    placed_rects.push(rect.expand(gap));
    true
}

fn draw_place_name(
    painter: &egui::Painter,
    placed_rects: &mut Vec<Rect>,
    pos: Pos2,
    galley: Arc<egui::Galley>,
    radius: f32,
    fill: Color32,
    stroke: Stroke,
) -> bool {
    let label = MapLabel::new(galley, vec2(5.0, 2.0), true);
    let dot = Rect::from_center_size(pos, Vec2::splat(2.0 * (radius + stroke.width)));
    let anchor = pos2(dot.right() + 1.5, pos.y);
    let Some(pill) = fit_label(
        painter,
        Align2::LEFT_CENTER.anchor_size(anchor, label.size()),
        false,
    ) else {
        return false;
    };
    let footprint = dot.union(pill);
    if !label_bounds(painter).contains_rect(footprint)
        || !reserve_label(placed_rects, footprint, 2.0)
    {
        return false;
    }
    painter.circle(pos, radius, fill, stroke);
    label.paint_place(painter, pill);
    true
}

fn draw_site_pin(painter: &egui::Painter, pos: Pos2, network: &SiteNetwork, active: bool) {
    let px = 1.0 / painter.pixels_per_point();
    let radius = if active { 4.5 } else { 3.5 };
    match network {
        SiteNetwork::Research => {
            let square = Rect::from_center_size(pos, Vec2::splat(2.0 * radius + px));
            draw_beveled_rect(painter, square, Color32::from_rgb(52, 211, 153));
        }
        SiteNetwork::Tdwr => {
            let r = radius + 1.0;
            let top = pos - vec2(0.0, r);
            let right = pos + vec2(r, 0.0);
            let bottom = pos + vec2(0.0, r);
            let left = pos - vec2(r, 0.0);
            painter.add(Shape::convex_polygon(
                vec![top, right, bottom, left],
                Color32::from_rgb(251, 191, 36),
                Stroke::new(px, BEVEL_DARK),
            ));
            painter.line_segment([left, top], Stroke::new(px, BEVEL_LIGHT));
        }
        SiteNetwork::Wsr88d | SiteNetwork::International { .. } => {
            let color = if matches!(network, SiteNetwork::Wsr88d) {
                ACCENT_CYAN
            } else {
                Color32::from_rgb(167, 139, 250)
            };
            let offset = Vec2::splat(px * 0.5);
            painter.circle_filled(pos - offset, radius, BEVEL_LIGHT);
            painter.circle_filled(pos + offset, radius, BEVEL_DARK);
            painter.circle_filled(pos, radius - px * 0.5, color);
        }
    }
}

fn draw_glass_pill(painter: &egui::Painter, rect: Rect, rim: Color32) {
    let scale = painter.pixels_per_point();
    painter.rect(
        rect.round_to_pixels(scale),
        rect.height() * 0.5,
        GLASS_PILL,
        Stroke::new(scale.recip(), rim),
        egui::StrokeKind::Inside,
    );
}

enum MapTag {
    Site { active: bool },
    Range,
    Warning { color: Color32, selected: bool },
    Signature(Color32),
}

/// Try the preferred sides in order. Never clip a tag or paint it over another target.
fn draw_map_tag(
    painter: &egui::Painter,
    target: Rect,
    directions: &[Vec2],
    text: &str,
    style: MapTag,
    occupied: &mut Vec<Rect>,
) {
    let (font_size, pad, fg, rim) = match style {
        MapTag::Site { active } => (
            10.0,
            vec2(5.0, 2.0),
            if active { ACCENT_CYAN } else { LABEL_INK },
            None,
        ),
        MapTag::Range => (10.0, vec2(6.0, 2.0), LABEL_INK, Some(GLASS_SPECULAR)),
        MapTag::Warning { color, .. } => (
            11.5,
            vec2(8.0, 3.0),
            color.lerp_to_gamma(TEXT_PRIMARY, 0.4),
            Some(color.gamma_multiply_u8(210)),
        ),
        MapTag::Signature(color) => (
            10.0,
            vec2(6.0, 2.0),
            color.lerp_to_gamma(TEXT_PRIMARY, 0.35),
            Some(color.gamma_multiply_u8(156)),
        ),
    };
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::monospace(font_size), fg);
    let label = MapLabel::new(galley, pad, rim.is_none());
    let size = label.size();
    let offset = (target.size() + size) * 0.5 + Vec2::splat(2.0);
    let selected = matches!(
        style,
        MapTag::Site { active: true } | MapTag::Warning { selected: true, .. }
    );
    for &direction in directions {
        let candidate = Rect::from_center_size(target.center() + direction * offset, size);
        let Some(rect) = fit_label(painter, candidate, selected) else {
            continue;
        };
        if !reserve_label(occupied, rect, 1.0) {
            continue;
        }
        if let Some(rim) = rim {
            draw_glass_pill(painter, rect, rim);
            label.paint(painter, rect);
        } else {
            label.paint_place(painter, rect);
        }
        return;
    }
}

fn draw_dashed_line(
    painter: &egui::Painter,
    p1: Pos2,
    p2: Pos2,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    let delta: Vec2 = p2 - p1;
    let total_len = delta.length();
    if !total_len.is_finite() || total_len < 0.5 {
        return;
    }
    let dir = delta / total_len;
    let step = (dash_len + gap_len).max(1.0);
    let mut dist = 0.0;
    painter.extend(std::iter::from_fn(|| {
        if dist >= total_len {
            return None;
        }
        let seg_end = (dist + dash_len).min(total_len);
        let shape = Shape::line_segment([p1 + dir * dist, p1 + dir * seg_end], stroke);
        dist += step;
        Some(shape)
    }));
}

/// Triangulate an arbitrary simple 2D polygon (convex or concave) using ear-clipping
/// into a solid-colored `egui::Mesh` so NWS warning polygons never suffer fan-fill artifacts.
fn triangulate_polygon_mesh(
    pts: &[Pos2],
    color: Color32,
    indices: &mut Vec<usize>,
) -> Option<Mesh> {
    let n = pts.len();
    if n < 3 || color.a() == 0 {
        return None;
    }

    // Signed area in screen space (positive = clockwise in y-down coords)
    let mut area2 = 0.0_f32;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a.x * b.y - b.x * a.y;
    }
    if !area2.is_finite() || area2.abs() < 1e-3 {
        return None;
    }
    let orient = if area2 > 0.0 { 1.0_f32 } else { -1.0_f32 };

    let mut mesh = Mesh::default();
    mesh.reserve_vertices(n);
    mesh.reserve_triangles(n - 2);
    for &p in pts {
        mesh.colored_vertex(p, color);
    }

    if n == 3 {
        mesh.add_triangle(0, 1, 2);
        return Some(mesh);
    }

    indices.clear();
    indices.extend(0..n);
    let mut guard = n * n;

    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let len = indices.len();
        let mut clipped = false;

        for i in 0..len {
            let prev = indices[(i + len - 1) % len];
            let curr = indices[i];
            let next = indices[(i + 1) % len];
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];

            if cross_2d(a, b, c) * orient <= 1e-4 {
                continue;
            }

            let any_inside = indices.iter().copied().any(|idx| {
                idx != prev && idx != curr && idx != next && point_in_tri(pts[idx], a, b, c, orient)
            });
            if !any_inside {
                mesh.add_triangle(prev as u32, curr as u32, next as u32);
                indices.remove(i);
                clipped = true;
                break;
            }
        }

        if !clipped {
            // Degenerate or self-intersecting fallback: fan remaining vertices cleanly
            for i in 1..(indices.len() - 1) {
                mesh.add_triangle(indices[0] as u32, indices[i] as u32, indices[i + 1] as u32);
            }
            return Some(mesh);
        }
    }

    if indices.len() == 3 {
        mesh.add_triangle(indices[0] as u32, indices[1] as u32, indices[2] as u32);
    }

    Some(mesh)
}

#[inline]
fn cross_2d(a: Pos2, b: Pos2, c: Pos2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[inline]
fn point_in_tri(p: Pos2, a: Pos2, b: Pos2, c: Pos2, orient: f32) -> bool {
    let c1 = cross_2d(a, b, p) * orient;
    let c2 = cross_2d(b, c, p) * orient;
    let c3 = cross_2d(c, a, p) * orient;
    c1 >= -1e-4 && c2 >= -1e-4 && c3 >= -1e-4
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_labels_inside(out: &egui::FullOutput, pane: Rect) {
        for shape in &out.shapes {
            let bounds = pane.intersect(shape.clip_rect).shrink(4.0);
            match &shape.shape {
                Shape::Text(text) => {
                    let rect = Rect::from_min_size(text.pos, text.galley.size())
                        .union(text.visual_bounding_rect());
                    assert!(
                        bounds.contains_rect(rect),
                        "{} at {rect:?} outside {bounds:?}",
                        text.galley.text()
                    );
                }
                Shape::Rect(pill)
                    if pill.fill == GLASS_PILL
                        || pill.fill == Color32::from_rgba_unmultiplied(8, 12, 20, 175) =>
                {
                    assert!(
                        bounds.contains_rect(pill.rect),
                        "{:?} outside {bounds:?}",
                        pill.rect
                    );
                }
                _ => {}
            }
        }
    }

    fn assert_disjoint_place_pills(out: &egui::FullOutput) -> Vec<Rect> {
        let mut pills = Vec::new();
        for shape in &out.shapes {
            if let Shape::Rect(pill) = &shape.shape
                && pill.fill == Color32::from_rgba_unmultiplied(8, 12, 20, 175)
            {
                assert!(pills.iter().all(|&other| !pill.rect.intersects(other)));
                pills.push(pill.rect);
            }
        }
        pills
    }

    fn has_label(out: &egui::FullOutput, name: &str) -> bool {
        out.shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == name))
    }

    #[test]
    fn default_ktlx_shreveport_is_whole_or_culled_at_pane_edge() {
        let camera = MercatorCamera::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1920.0, 1080.0));
        let city = visible_cities(&rect_bounds(screen, &camera), camera.zoom)
            .find(|city| city.name == "Shreveport")
            .unwrap();
        let ctx = egui::Context::default();
        // At full width the city fits. Narrow the pane at the same zoom until
        // the anchor is still visible but only 24 points remain for the name.
        let dx = lat_lon_to_pos(screen, &rect_bounds(screen, &camera), city.lat, city.lon).x
            - screen.center().x;
        let narrow =
            Rect::from_center_size(screen.center(), vec2(2.0 * (dx + 24.0), screen.height()));
        for (pane, visible) in [(screen, true), (narrow, false)] {
            let pos = lat_lon_to_pos(pane, &rect_bounds(pane, &camera), city.lat, city.lon);
            assert!(pane.shrink(4.0).contains(pos));
            let out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| {
                    draw_cities(ui.painter(), pane, &camera);
                },
            );
            assert_labels_inside(&out, pane);
            assert_eq!(has_label(&out, city.name), visible);
        }
    }

    #[test]
    fn greedy_city_and_site_placement_is_shared_and_resets_each_pass() {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(1.25);
        let site = rs_ingest::find_site("KTLX").unwrap();
        let camera = MercatorCamera {
            center_lat: site.lat,
            center_lon: site.lon,
            zoom: 11.0,
        };
        let pane = Rect::from_min_size(pos2(30.0, 50.0), vec2(360.0, 220.0));
        // Two coincident cities compete for the active site's preferred (south) slot.
        let (mx, my) = lat_lon_to_merc_norm(site.lat, site.lon);
        let city = |name: &str, rank| VectorLabel {
            mx: (mx - 22.0 / camera.world_px()) as f32,
            my: (my + 24.0 / camera.world_px()) as f32,
            text: name.to_owned(),
            kind: LabelKind::City,
            rank,
        };
        let mut previous = None;
        for reverse in [false, true] {
            let mut labels = vec![city("Minor", 8), city("Norman", 1)];
            if reverse {
                labels.reverse();
            }
            let tile = Arc::new(DecodedVectorTile {
                labels,
                ..Default::default()
            });
            let out = ctx.run_ui(Default::default(), |ui| {
                draw_vector_basemap_overlay(
                    ui.painter(),
                    pane,
                    &camera,
                    std::slice::from_ref(&tile),
                    false,
                    true,
                );
                draw_radar_sites(ui.painter(), pane, &camera, "KTLX", None);
            });
            assert_labels_inside(&out, pane);
            assert!(has_label(&out, "Norman") && has_label(&out, "KTLX"));
            assert!(!has_label(&out, "Minor"));
            let pills = assert_disjoint_place_pills(&out);
            for name in ["Norman", "KTLX"] {
                let glyphs: Vec<_> = out
                    .shapes
                    .iter()
                    .filter_map(|s| match &s.shape {
                        Shape::Text(t) if t.galley.text() == name => Some(t),
                        _ => None,
                    })
                    .collect();
                assert_eq!(glyphs.len(), 5);
                assert!(pills.iter().any(|pill| {
                    glyphs
                        .iter()
                        .all(|t| pill.contains_rect(t.visual_bounding_rect()))
                }));
                for halo in &glyphs[..4] {
                    assert!(
                        (halo.pos.distance(glyphs[4].pos) * out.pixels_per_point - 1.0).abs()
                            < 0.001
                    );
                }
            }
            if let Some(previous) = previous {
                assert_eq!(pills, previous);
            }
            previous = Some(pills);
        }
    }

    #[test]
    fn map_labels_stay_inside_across_zoom_and_display_sizes() {
        let ctx = egui::Context::default();
        for (w, h) in [
            (960, 640),
            (1280, 720),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
        ] {
            let pane = Rect::from_min_size(pos2(23.5, 41.5), vec2(w as f32, h as f32));
            for zoom in [
                MercatorCamera::MIN_ZOOM,
                5.6,
                7.2,
                9.0,
                MercatorCamera::MAX_ZOOM,
            ] {
                let camera = MercatorCamera {
                    zoom,
                    ..Default::default()
                };
                let out = ctx.run_ui(Default::default(), |ui| {
                    draw_cities(ui.painter(), pane, &camera);
                    draw_range_rings(
                        ui.painter(),
                        pane,
                        &camera,
                        camera.center_lat,
                        camera.center_lon,
                    );
                    draw_radar_sites(ui.painter(), pane, &camera, "KTLX", Some(pane.center()));
                });
                assert_labels_inside(&out, pane);
                assert!(
                    has_label(&out, "KTLX"),
                    "missing active code at zoom {zoom}"
                );
                assert_disjoint_place_pills(&out);
            }
        }
    }

    #[test]
    fn swipe_clip_culls_partial_vector_labels_and_endpoint_letters() {
        let ctx = egui::Context::default();
        let camera = MercatorCamera::default();
        let pane = Rect::from_min_size(pos2(17.0, 19.0), vec2(640.0, 360.0));
        let (mx, my) = lat_lon_to_merc_norm(camera.center_lat, camera.center_lon);
        let tile = Arc::new(DecodedVectorTile {
            labels: vec![VectorLabel {
                mx: mx as f32,
                my: my as f32,
                kind: LabelKind::City,
                text: "Norman".to_owned(),
                rank: 2,
            }],
            ..Default::default()
        });
        let line = CrossSectionLine {
            start_lat: camera.center_lat,
            start_lon: camera.center_lon,
            end_lat: camera.center_lat,
            end_lon: camera.center_lon - 1.0,
        };
        let mut swipe = pane;
        swipe.max.x = pane.center().x + 6.0;
        for (clip, visible) in [(pane, true), (swipe, false)] {
            let out = ctx.run_ui(Default::default(), |ui| {
                let painter = ui.painter().with_clip_rect(clip);
                draw_vector_basemap_overlay(
                    &painter,
                    pane,
                    &camera,
                    std::slice::from_ref(&tile),
                    false,
                    true,
                );
                draw_rhi_baseline(&painter, pane, &camera, line);
            });
            assert_labels_inside(&out, clip);
            assert_eq!(has_label(&out, "Norman"), visible);
            assert_eq!(has_label(&out, "A"), visible);
            assert!(has_label(&out, "B"));
        }
    }

    #[test]
    fn edge_ruler_and_selected_warning_clamp_but_tiny_panes_skip_text() {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(1.25);
        let camera = MercatorCamera::default();
        for (size, fits) in [(vec2(300.0, 160.0), true), (vec2(30.0, 20.0), false)] {
            let pane = Rect::from_min_size(pos2(34.5, 21.5), size);
            let corner = camera.screen_to_lat_lon(1.0, 1.0, size.x.into(), size.y.into());
            let ruler = RulerState {
                active: true,
                start: Some(corner),
                end: Some(destination_lat_lon(corner.0, corner.1, 1.0, 90.0)),
            };
            let out = ctx.run_ui(Default::default(), |ui| {
                let painter = ui.painter().with_clip_rect(pane);
                draw_ruler(&painter, pane, &camera, &ruler);
                let target = Rect::from_center_size(pane.max, Vec2::ZERO);
                for (selected, text) in [(false, "SVR"), (true, "TOR")] {
                    draw_map_tag(
                        &painter,
                        target,
                        &[Vec2::ZERO],
                        text,
                        MapTag::Warning {
                            color: ACCENT_WARN_TOR,
                            selected,
                        },
                        &mut Vec::new(),
                    );
                }
            });
            assert_labels_inside(&out, pane);
            assert!(!has_label(&out, "SVR"));
            assert_eq!(has_label(&out, "TOR"), fits);
            assert_eq!(
                out.shapes
                    .iter()
                    .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text().contains(" km"))),
                fits
            );
        }
    }

    #[test]
    fn bevel_edges_are_one_device_pixel_at_fractional_scale() {
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(1.25);
        let rect = Rect::from_min_size(pos2(11.2, 10.4), vec2(40.0, 16.0));
        let out = ctx.run_ui(Default::default(), |ui| {
            draw_beveled_rect(ui.painter(), rect, BG_PANEL);
        });
        assert_eq!(out.pixels_per_point, 1.25);
        let mut edges = 0;
        for shape in out.shapes {
            if let Shape::LineSegment { points, stroke } = shape.shape {
                assert_eq!(stroke.width * out.pixels_per_point, 1.0);
                let midpoint = points[0].lerp(points[1], 0.5);
                let lit = if points[0].x == points[1].x {
                    midpoint.x < rect.center().x
                } else {
                    midpoint.y < rect.center().y
                };
                assert_eq!(stroke.color, if lit { BEVEL_LIGHT } else { BEVEL_DARK });
                edges += 1;
            }
        }
        assert_eq!(edges, 4);
    }

    #[test]
    fn warning_washes_stay_translucent_beneath_tinted_outlines() {
        let camera = MercatorCamera::default();
        let (lat, lon) = (camera.center_lat, camera.center_lon);
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(360.0, 240.0));
        let ctx = egui::Context::default();
        for (kind, color, tag) in [
            (
                AlertKind::TornadoWarning,
                Color32::from_rgb(244, 63, 94),
                "TOR",
            ),
            (AlertKind::SevereThunderstormWarning, ACCENT_WARN_SVR, "SVR"),
            (AlertKind::FlashFloodWarning, ACCENT_WARN_FFW, "FFW"),
            (AlertKind::SpecialMarineWarning, ACCENT_WARN_SMW, "SMW"),
        ] {
            let alert = WeatherAlert {
                id: "test".into(),
                kind,
                event: String::new(),
                headline: String::new(),
                area_desc: String::new(),
                description: String::new(),
                expires_utc: None,
                polygons: vec![vec![
                    (lat - 0.5, lon - 0.5),
                    (lat - 0.5, lon + 0.5),
                    (lat + 0.5, lon + 0.5),
                    (lat + 0.5, lon - 0.5),
                    (lat - 0.5, lon - 0.5),
                ]],
                bbox: (lat - 0.5, lon - 0.5, lat + 0.5, lon + 0.5),
            };
            let out = ctx.run_ui(Default::default(), |ui| {
                draw_nws_warnings(
                    ui.painter(),
                    rect,
                    &camera,
                    std::slice::from_ref(&alert),
                    None,
                );
            });
            let mut strokes = Vec::new();
            for shape in &out.shapes {
                if let Shape::Path(path) = &shape.shape {
                    assert!(path.closed);
                    assert_eq!(path.points.len(), 4);
                    strokes.push(path.stroke.clone());
                }
            }
            assert_eq!(
                strokes,
                [
                    Stroke::new(4.0, color.gamma_multiply_u8(56)).into(),
                    Stroke::new(1.8, color).into(),
                ]
            );
            assert!(out.shapes.iter().any(|s| matches!(&s.shape, Shape::Mesh(m)
                if m.vertices.len() == 4 && m.vertices.iter().all(|v| (14..=22).contains(&v.color.a())))));
            assert!(
                out.shapes
                    .iter()
                    .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == tag))
            );
        }
    }

    #[test]
    fn cached_rings_match_direct_projection_across_zoom_and_site_changes() {
        let ctx = egui::Context::default();
        let mut camera = MercatorCamera::default();
        let rect = Rect::from_min_size(pos2(21.0, 13.0), vec2(830.0, 600.0));
        for (zoom, lat, lon) in [(7.2, 35.3, -97.2), (9.0, 35.3, -97.2), (9.0, 35.5, -97.1)] {
            camera.zoom = zoom;
            let bounds = rect_bounds(rect, &camera);
            let out = ctx.run_ui(Default::default(), |ui| {
                draw_range_rings(ui.painter(), rect, &camera, lat, lon);
            });
            let mut paths = out.shapes.iter().filter_map(|s| match &s.shape {
                Shape::Path(path) => Some(path),
                _ => None,
            });
            for (radius, _) in RINGS_KM {
                let path = paths.next().unwrap();
                assert_eq!(path.points.len(), RING_VERTICES);
                for (i, &point) in path.points.iter().enumerate() {
                    let bearing = i as f64 * (360.0 / RING_VERTICES as f64);
                    let (lat, lon) = destination_lat_lon(lat, lon, radius, bearing);
                    assert_eq!(point, lat_lon_to_pos(rect, &bounds, lat, lon));
                }
            }
        }
    }

    #[test]
    fn range_rings_use_one_device_pixel_and_four_distances() {
        let camera = MercatorCamera::default();
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(1.25);
        let out = ctx.run_ui(Default::default(), |ui| {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(600.0));
            draw_range_rings(
                ui.painter(),
                rect,
                &camera,
                camera.center_lat,
                camera.center_lon,
            );
        });
        let mut labels = Vec::new();
        let mut rings = 0;
        for s in &out.shapes {
            match &s.shape {
                Shape::Path(path) => {
                    assert_eq!(path.stroke.width * out.pixels_per_point, 1.0);
                    assert_eq!(
                        path.stroke.color,
                        egui::epaint::ColorMode::Solid(Color32::from_rgba_unmultiplied(
                            148, 163, 184, 34
                        ))
                    );
                    rings += 1;
                }
                Shape::Text(text) => labels.push(text.galley.text()),
                _ => {}
            }
        }
        assert_eq!(rings, 4);
        assert_eq!(labels, ["50 km", "100 km", "150 km", "200 km"]);
    }

    #[test]
    fn ruler_shows_distance_and_wrapped_bearing_in_a_glass_pill() {
        let camera = MercatorCamera::default();
        let (lat, lon) = (camera.center_lat, camera.center_lon);
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(300.0, 160.0));
        for (bearing, expected) in [
            (214.0, "24.8 km · 15.4 mi · 214°"),
            (359.9, "24.8 km · 15.4 mi · 000°"),
        ] {
            let ruler = RulerState {
                active: true,
                start: Some((lat, lon)),
                end: Some(destination_lat_lon(lat, lon, 24.8, bearing)),
            };
            let out = ctx.run_ui(Default::default(), |ui| {
                draw_ruler(ui.painter(), rect, &camera, &ruler);
            });
            assert!(
                out.shapes
                    .iter()
                    .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == expected))
            );
            assert!(out.shapes.iter().any(|s| matches!(&s.shape, Shape::Rect(pill)
                if pill.fill == GLASS_PILL && pill.corner_radius.nw > 0 && rect.contains_rect(pill.rect))));
        }
    }

    #[test]
    fn coincident_storm_signatures_keep_separate_labels() {
        let camera = MercatorCamera::default();
        use DetectionKind::{HailCore, Mesocyclone, Tds};
        let markers = [Tds, Mesocyclone, HailCore].map(|kind| DetectionMarker {
            kind,
            lat: camera.center_lat,
            lon: camera.center_lon,
            strength: 1.0,
            ref_dbz: 70.0,
            cc: 0.7,
            shear_1e3: 20.0,
        });
        let ctx = egui::Context::default();
        let out = ctx.run_ui(Default::default(), |ui| {
            let rect = Rect::from_min_size(egui::Pos2::ZERO, vec2(240.0, 180.0));
            draw_detections(ui.painter(), rect, &camera, &markers);
        });
        let mut labels = Vec::new();
        let mut bounds = Vec::new();
        for shape in &out.shapes {
            if let Shape::Text(text) = &shape.shape {
                let rect = Rect::from_min_size(text.pos, text.galley.size());
                assert!(bounds.iter().all(|&other| !rect.intersects(other)));
                bounds.push(rect);
                labels.push(text.galley.text());
            }
        }
        assert_eq!(labels, ["TDS", "MESO", "HAIL"]);
    }

    #[test]
    fn storm_overlays_show_mping_categories_and_exclude_future_rotation() {
        use MpingCategory::{Flooding, Hail, Tornado, WindDamage};

        let camera = MercatorCamera::default();
        let reports = [Tornado, Hail, WindDamage, Flooding].map(|category| MpingReport {
            category,
            id: format!("{category:?}"),
            lat: camera.center_lat,
            lon: camera.center_lon,
            description: format!("{category:?}"),
            time_utc: None,
        });
        let points = [1, 2, 3].map(|frame_index| RotationTrackPoint {
            lat: camera.center_lat,
            lon: camera.center_lon + frame_index as f64 * 0.01,
            shear_1e3: 14.0,
            ref_dbz: 45.0,
            frame_index,
        });
        let ctx = egui::Context::default();
        let out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let (rect, response) = ui.allocate_exact_size(vec2(600.0, 400.0), egui::Sense::hover());
            draw_rotation_tracks(ui.painter(), rect, &camera, &points, 2);
            draw_mping_reports(ui.painter(), &response, &camera, &reports);
        });
        let icons: Vec<_> = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(text) => Some(text.galley.text()),
                _ => None,
            })
            .collect();
        assert_eq!(icons, ["T", "H", "W", "F"]);
        assert_eq!(
            out.shapes
                .iter()
                .filter(|s| matches!(s.shape, Shape::LineSegment { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn ear_clipping_handles_concave_polygon() {
        // Concave L-shape / dart polygon
        let pts = [
            pos2(0.0, 0.0),
            pos2(100.0, 0.0),
            pos2(100.0, 100.0),
            pos2(50.0, 40.0), // reflex vertex
            pos2(0.0, 100.0),
        ];
        let mesh = triangulate_polygon_mesh(
            &pts,
            Color32::from_rgba_unmultiplied(255, 0, 0, 60),
            &mut Vec::new(),
        )
        .expect("concave polygon must triangulate");
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.indices.len(), 3 * 3);
    }

    #[test]
    fn merc_projection_matches_camera_center() {
        let cam = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 7.5,
        };
        let rect = Rect::from_min_size(pos2(100.0, 50.0), vec2(800.0, 600.0));
        let bounds = rect_bounds(rect, &cam);
        let p = lat_lon_to_pos(rect, &bounds, cam.center_lat, cam.center_lon);
        assert!((p.x - rect.center().x).abs() < 0.01);
        assert!((p.y - rect.center().y).abs() < 0.01);
    }

    #[test]
    fn region_names_keep_unicode_spacing_and_kind_across_frames() {
        let ctx = egui::Context::default();
        let camera = MercatorCamera {
            zoom: 5.0,
            ..Default::default()
        };
        let (mx, my) = lat_lon_to_merc_norm(camera.center_lat, camera.center_lon);
        let label = |kind, dx| VectorLabel {
            kind,
            mx: mx as f32 + dx,
            my: my as f32,
            text: "Straße".into(),
            rank: 1,
        };
        let tiles = [Arc::new(DecodedVectorTile {
            labels: vec![
                label(LabelKind::Country, -0.02),
                label(LabelKind::State, 0.02),
            ],
            ..Default::default()
        })];
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 400.0));
        for _ in 0..2 {
            let out = ctx.run_ui(Default::default(), |ui| {
                draw_vector_basemap_overlay(ui.painter(), rect, &camera, &tiles, false, true);
            });
            assert!(has_label(&out, "STRASSE"));
            assert!(has_label(&out, "S T R A SS E"));
        }
    }

    #[test]
    fn vector_basemap_underlay_and_overlay_render_cleanly() {
        use rs_map::{VectorPolygon, VectorPolyline};

        let cam = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 9.0,
        };
        let (cx, cy) = lat_lon_to_merc_norm(cam.center_lat, cam.center_lon);
        let (cx32, cy32) = (cx as f32, cy as f32);

        // Build a 300-vertex circular lake to test vertex capping + ear-clipping
        let mut ring = Vec::with_capacity(300);
        for i in 0..300 {
            let theta = (i as f32) * std::f32::consts::TAU / 300.0;
            ring.push((cx32 + theta.cos() * 0.001, cy32 + theta.sin() * 0.001));
        }

        let tile = Arc::new(DecodedVectorTile {
            water_polys: vec![VectorPolygon { ring }],
            waterways: vec![VectorPolyline {
                points: vec![(cx32 - 0.002, cy32), (cx32 + 0.002, cy32 + 0.001)],
                kind: PolylineKind::Waterway,
            }],
            boundaries: vec![
                VectorPolyline {
                    points: vec![(cx32 - 0.003, cy32 - 0.001), (cx32 + 0.003, cy32 - 0.001)],
                    kind: PolylineKind::CountyBorder,
                },
                VectorPolyline {
                    points: vec![(cx32 - 0.003, cy32 + 0.001), (cx32 + 0.003, cy32 + 0.001)],
                    kind: PolylineKind::StateBorder,
                },
                VectorPolyline {
                    points: vec![(cx32 - 0.003, cy32 + 0.002), (cx32 + 0.003, cy32 + 0.002)],
                    kind: PolylineKind::CountryBorder,
                },
            ],
            roads: vec![
                VectorPolyline {
                    points: vec![(cx32 - 0.002, cy32 - 0.002), (cx32 + 0.002, cy32 + 0.002)],
                    kind: PolylineKind::Motorway,
                },
                VectorPolyline {
                    points: vec![(cx32 - 0.002, cy32 + 0.002), (cx32 + 0.002, cy32 - 0.002)],
                    kind: PolylineKind::TrunkPrimary,
                },
                VectorPolyline {
                    points: vec![(cx32, cy32 - 0.002), (cx32, cy32 + 0.002)],
                    kind: PolylineKind::SecondaryRoad,
                },
            ],
            labels: vec![
                VectorLabel {
                    mx: cx32,
                    my: cy32,
                    text: "Oklahoma City".to_owned(),
                    kind: LabelKind::City,
                    rank: 2,
                },
                VectorLabel {
                    mx: cx32 + 0.001,
                    my: cy32 + 0.0005,
                    text: "Moore".to_owned(),
                    kind: LabelKind::Town,
                    rank: 8,
                },
                VectorLabel {
                    mx: cx32 - 0.001,
                    my: cy32 - 0.0005,
                    text: "I 35".to_owned(),
                    kind: LabelKind::HighwayShield,
                    rank: 1,
                },
            ],
        });

        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))),
            ..Default::default()
        };
        let frame = || {
            ctx.run_ui(raw_input.clone(), |ui| {
                let rect = ui.available_rect_before_wrap();
                let painter = ui.painter();
                let tiles = std::slice::from_ref(&tile);
                draw_vector_basemap_underlay(painter, rect, &cam, tiles);
                draw_vector_basemap_overlay(painter, rect, &cam, tiles, true, true);
            })
        };
        let out = frame();
        assert!(!out.shapes.is_empty());
        assert_eq!(out.shapes, frame().shapes);
    }
}
