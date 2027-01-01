//! RadarScope Pro vector overlays, interactive radar site pins, NWS warnings,
//! storm detection markers, distance/bearing ruler, synchronized crosshairs,
//! and multi-product live cursor inspector.

use std::sync::Arc;

use egui::epaint::{Mesh, PathShape, Shape};
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2, pos2, vec2,
};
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
use crate::theme::{ACCENT_CYAN, BG_CANVAS, BG_PANEL, BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY};

const KM_TO_MI: f64 = 0.621_371_192_237;
const KM_TO_NM: f64 = 0.539_956_803_456;
const M_TO_FT: f64 = 3.280_839_895_013;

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

    let mut scratch: Vec<Pos2> = Vec::with_capacity(256);
    let mut water_shapes: Vec<Shape> = Vec::with_capacity(64);
    let mut waterway_shapes: Vec<Shape> = Vec::with_capacity(64);
    let mut secondary_shapes: Vec<Shape> = Vec::with_capacity(128);
    let mut trunk_shapes: Vec<Shape> = Vec::with_capacity(128);
    let mut motorway_shapes: Vec<Shape> = Vec::with_capacity(128);
    let mut county_shapes: Vec<Shape> = Vec::with_capacity(64);
    let mut state_shapes: Vec<Shape> = Vec::with_capacity(64);
    let mut country_shapes: Vec<Shape> = Vec::with_capacity(32);

    for tile in tiles {
        // 1. Water polygons (ear-clipped dark navy-slate fill + subtle shoreline stroke)
        for poly in &tile.water_polys {
            if project_polygon_ring(
                &poly.ring,
                rect,
                &bounds,
                cull_rect,
                MAX_WATER_RING_VERTS,
                &mut scratch,
            ) {
                if let Some(mesh) = triangulate_polygon_mesh(&scratch, water_fill) {
                    water_shapes.push(Shape::mesh(mesh));
                    water_shapes.push(Shape::Path(PathShape::closed_line(
                        scratch.clone(),
                        water_stroke,
                    )));
                }
            }
        }

        // 2. Waterways
        for line in &tile.waterways {
            if project_polyline(&line.points, rect, &bounds, cull_rect, 2.25, &mut scratch) {
                waterway_shapes.push(Shape::Path(PathShape::line(
                    scratch.clone(),
                    waterway_stroke,
                )));
            }
        }

        // 3. Roads (bucketed by hierarchy so Motorways paint cleanly over Trunk & Secondary)
        for road in &tile.roads {
            match road.kind {
                PolylineKind::SecondaryRoad => {
                    if show_secondary
                        && project_polyline(
                            &road.points,
                            rect,
                            &bounds,
                            cull_rect,
                            2.25,
                            &mut scratch,
                        )
                    {
                        secondary_shapes.push(Shape::Path(PathShape::line(
                            scratch.clone(),
                            secondary_stroke,
                        )));
                    }
                }
                PolylineKind::TrunkPrimary => {
                    if project_polyline(
                        &road.points,
                        rect,
                        &bounds,
                        cull_rect,
                        2.25,
                        &mut scratch,
                    ) {
                        trunk_shapes.push(Shape::Path(PathShape::line(
                            scratch.clone(),
                            trunk_stroke,
                        )));
                    }
                }
                PolylineKind::Motorway => {
                    if project_polyline(
                        &road.points,
                        rect,
                        &bounds,
                        cull_rect,
                        2.0,
                        &mut scratch,
                    ) {
                        motorway_shapes.push(Shape::Path(PathShape::line(
                            scratch.clone(),
                            motorway_stroke,
                        )));
                    }
                }
                _ => {}
            }
        }

        // 4. Base County, State & Country borders under radar
        for border in &tile.boundaries {
            match border.kind {
                PolylineKind::CountyBorder => {
                    if show_counties
                        && project_polyline(
                            &border.points,
                            rect,
                            &bounds,
                            cull_rect,
                            2.25,
                            &mut scratch,
                        )
                    {
                        county_shapes.push(Shape::Path(PathShape::line(
                            scratch.clone(),
                            county_stroke,
                        )));
                    }
                }
                PolylineKind::StateBorder => {
                    if project_polyline(
                        &border.points,
                        rect,
                        &bounds,
                        cull_rect,
                        2.0,
                        &mut scratch,
                    ) {
                        state_shapes.push(Shape::Path(PathShape::line(
                            scratch.clone(),
                            state_stroke,
                        )));
                    }
                }
                PolylineKind::CountryBorder => {
                    if project_polyline(
                        &border.points,
                        rect,
                        &bounds,
                        cull_rect,
                        2.0,
                        &mut scratch,
                    ) {
                        country_shapes.push(Shape::Path(PathShape::line(
                            scratch.clone(),
                            country_stroke,
                        )));
                    }
                }
                _ => {}
            }
        }
    }

    // Emit in strict painter's order (water -> waterways -> roads -> borders)
    painter.extend(water_shapes);
    painter.extend(waterway_shapes);
    painter.extend(secondary_shapes);
    painter.extend(trunk_shapes);
    painter.extend(motorway_shapes);
    painter.extend(county_shapes);
    painter.extend(state_shapes);
    painter.extend(country_shapes);
}

/// Draw crisp RadarScope Pro geographic context **on top of** the radar sweep:
/// interstate tracelines, county/state/country borders, collision-culled city/town/state/country
/// labels with dark 1px halos, and sleek highway shield badge pills (`I 35`, `I 40`, `US 77`).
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
        let mut scratch: Vec<Pos2> = Vec::with_capacity(256);
        let mut motorway_shapes: Vec<Shape> = Vec::with_capacity(128);
        let mut county_shapes: Vec<Shape> = Vec::with_capacity(64);
        let mut state_shapes: Vec<Shape> = Vec::with_capacity(64);
        let mut country_shapes: Vec<Shape> = Vec::with_capacity(32);

        for tile in tiles {
            for road in &tile.roads {
                if road.kind == PolylineKind::Motorway
                    && project_polyline(
                        &road.points,
                        rect,
                        &bounds,
                        cull_rect,
                        2.0,
                        &mut scratch,
                    )
                {
                    motorway_shapes.push(Shape::Path(PathShape::line(
                        scratch.clone(),
                        motorway_over,
                    )));
                }
            }

            for border in &tile.boundaries {
                match border.kind {
                    PolylineKind::CountyBorder => {
                        if show_counties
                            && project_polyline(
                                &border.points,
                                rect,
                                &bounds,
                                cull_rect,
                                2.25,
                                &mut scratch,
                            )
                        {
                            county_shapes.push(Shape::Path(PathShape::line(
                                scratch.clone(),
                                county_over,
                            )));
                        }
                    }
                    PolylineKind::StateBorder => {
                        if project_polyline(
                            &border.points,
                            rect,
                            &bounds,
                            cull_rect,
                            2.0,
                            &mut scratch,
                        ) {
                            state_shapes.push(Shape::Path(PathShape::line(
                                scratch.clone(),
                                state_over,
                            )));
                        }
                    }
                    PolylineKind::CountryBorder => {
                        if project_polyline(
                            &border.points,
                            rect,
                            &bounds,
                            cull_rect,
                            2.0,
                            &mut scratch,
                        ) {
                            country_shapes.push(Shape::Path(PathShape::line(
                                scratch.clone(),
                                country_over,
                            )));
                        }
                    }
                    _ => {}
                }
            }
        }

        painter.extend(motorway_shapes);
        painter.extend(county_shapes);
        painter.extend(state_shapes);
        painter.extend(country_shapes);
    }

    if draw_labels {
        draw_vector_labels(&painter, rect, &bounds, camera.zoom, tiles);
    }
}

fn draw_vector_labels(
    painter: &egui::Painter,
    rect: Rect,
    bounds: &ViewportBounds,
    zoom: f64,
    tiles: &[Arc<DecodedVectorTile>],
) {
    let mut candidates: Vec<(&VectorLabel, Pos2)> = Vec::with_capacity(128);
    let label_bounds = rect.shrink(6.0);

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
            }
        }
    }

    if candidates.is_empty() {
        return;
    }

    // Priority order: major cities -> states -> countries -> highway shields -> towns
    candidates.sort_by(|(a, _), (b, _)| {
        label_kind_priority(a.kind)
            .cmp(&label_kind_priority(b.kind))
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.text.cmp(&b.text))
    });

    let halo_strong = Color32::from_rgba_unmultiplied(6, 10, 16, 235);
    let halo_subtle = Color32::from_rgba_unmultiplied(6, 10, 16, 200);
    let country_fg = Color32::from_rgba_unmultiplied(150, 175, 208, 175);
    let state_fg = Color32::from_rgba_unmultiplied(145, 172, 208, 170);
    let city_fg = Color32::from_rgb(0xEE, 0xF4, 0xFC);
    let town_fg = Color32::from_rgb(0xCB, 0xD8, 0xEA);
    let city_dot_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(6, 10, 16, 235));
    let shield_fill = Color32::from_rgba_unmultiplied(0x14, 0x21, 0x36, 238);
    let shield_stroke = Stroke::new(1.0, Color32::from_rgb(0x4B, 0x6B, 0x99));
    let shield_fg = Color32::from_rgb(0xDC, 0xE8, 0xF8);

    let country_font = FontId::proportional(11.5);
    let state_font = FontId::proportional(10.0);
    let major_city_font = FontId::proportional(11.5);
    let city_font = FontId::proportional(10.8);
    let town_font = FontId::proportional(10.0);
    let shield_font = FontId::monospace(9.5);

    let mut occupied: Vec<Rect> = Vec::with_capacity(96);
    let mut placed_shields: Vec<(&str, Pos2)> = Vec::with_capacity(48);
    let mut placed_places: Vec<(&str, Pos2)> = Vec::with_capacity(64);

    for (label, pos) in candidates {
        match label.kind {
            LabelKind::Country => {
                if is_near_duplicate(&placed_places, &label.text, pos, 140.0 * 140.0) {
                    continue;
                }
                let upper = label.text.to_uppercase();
                let galley = painter.layout_no_wrap(upper.clone(), country_font.clone(), country_fg);
                let text_pos = pos2(pos.x - galley.size().x * 0.5, pos.y - galley.size().y * 0.5);
                let occ = Rect::from_min_size(text_pos, galley.size()).expand(6.0);
                if occupied.iter().any(|r| r.intersects(occ)) {
                    continue;
                }
                occupied.push(occ);
                placed_places.push((&label.text, pos));
                draw_halo_text(painter, text_pos, &upper, &country_font, country_fg, halo_subtle);
            }

            LabelKind::State => {
                if is_near_duplicate(&placed_places, &label.text, pos, 120.0 * 120.0) {
                    continue;
                }
                let spaced = format_spaced_uppercase(&label.text);
                let galley = painter.layout_no_wrap(spaced.clone(), state_font.clone(), state_fg);
                let text_pos = pos2(pos.x - galley.size().x * 0.5, pos.y - galley.size().y * 0.5);
                let occ = Rect::from_min_size(text_pos, galley.size()).expand(5.0);
                if occupied.iter().any(|r| r.intersects(occ)) {
                    continue;
                }
                occupied.push(occ);
                placed_places.push((&label.text, pos));
                draw_halo_text(painter, text_pos, &spaced, &state_font, state_fg, halo_subtle);
            }

            LabelKind::City => {
                if is_near_duplicate(&placed_places, &label.text, pos, 70.0 * 70.0) {
                    continue;
                }
                let font = if label.rank <= 4 {
                    &major_city_font
                } else {
                    &city_font
                };
                let galley = painter.layout_no_wrap(label.text.clone(), font.clone(), city_fg);
                let text_pos = pos2(pos.x + 5.5, pos.y - galley.size().y * 0.5);
                let occ = Rect::from_min_size(
                    pos2(pos.x - 3.0, text_pos.y),
                    vec2(galley.size().x + 10.0, galley.size().y),
                )
                .expand(3.0);
                if occupied.iter().any(|r| r.intersects(occ)) {
                    continue;
                }
                occupied.push(occ);
                placed_places.push((&label.text, pos));
                let dot_r = if label.rank <= 4 { 2.4 } else { 2.0 };
                painter.circle(pos, dot_r, city_fg, city_dot_stroke);
                draw_halo_text(painter, text_pos, &label.text, font, city_fg, halo_strong);
            }

            LabelKind::Town => {
                if is_near_duplicate(&placed_places, &label.text, pos, 55.0 * 55.0) {
                    continue;
                }
                let galley = painter.layout_no_wrap(label.text.clone(), town_font.clone(), town_fg);
                let text_pos = pos2(pos.x + 4.5, pos.y - galley.size().y * 0.5);
                let occ = Rect::from_min_size(
                    pos2(pos.x - 2.0, text_pos.y),
                    vec2(galley.size().x + 8.0, galley.size().y),
                )
                .expand(2.5);
                if occupied.iter().any(|r| r.intersects(occ)) {
                    continue;
                }
                occupied.push(occ);
                placed_places.push((&label.text, pos));
                painter.circle_filled(pos, 1.4, Color32::from_rgba_unmultiplied(180, 200, 224, 210));
                draw_halo_text(painter, text_pos, &label.text, &town_font, town_fg, halo_strong);
            }

            LabelKind::HighwayShield => {
                // Keep identical highway shields (e.g. I 35) comfortably spaced along a route
                if is_near_duplicate(&placed_shields, &label.text, pos, 110.0 * 110.0) {
                    continue;
                }
                let galley =
                    painter.layout_no_wrap(label.text.clone(), shield_font.clone(), shield_fg);
                let pad = vec2(4.0, 1.5);
                let pill_size = galley.size() + pad * 2.0;
                let pill_rect = Rect::from_center_size(pos, pill_size);
                let occ = pill_rect.expand(4.0);
                if occupied.iter().any(|r| r.intersects(occ)) {
                    continue;
                }
                occupied.push(occ);
                placed_shields.push((&label.text, pos));
                painter.rect(
                    pill_rect,
                    CornerRadius::same(3),
                    shield_fill,
                    shield_stroke,
                    StrokeKind::Inside,
                );
                painter.galley(pill_rect.min + pad, galley, shield_fg);
            }
        }
    }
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
        let mut decimated = Vec::with_capacity(max_verts);
        for i in 0..max_verts {
            let idx = ((i as f64) * step).floor() as usize;
            decimated.push(out[idx.min(n - 1)]);
        }
        *out = decimated;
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

    let mut shapes = Vec::with_capacity(512);
    for seg in visible_us_segments(&bounds) {
        let p1 = merc_to_screen(rect, &bounds, f64::from(seg.mx1), f64::from(seg.my1));
        let p2 = merc_to_screen(rect, &bounds, f64::from(seg.mx2), f64::from(seg.my2));
        if p1.x.is_finite() && p1.y.is_finite() && p2.x.is_finite() && p2.y.is_finite() {
            shapes.push(Shape::line_segment([p1, p2], stroke));
        }
    }
    painter.extend(shapes);
}

/// Draw concentric geodesic range rings (50, 100, 150, 230, 300 km), cardinal spokes,
/// crisp distance labels, and a radar site crosshair dot.
pub fn draw_range_rings(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    site_lat: f64,
    site_lon: f64,
) {
    if rect.width() < 2.0
        || rect.height() < 2.0
        || !site_lat.is_finite()
        || !site_lon.is_finite()
    {
        return;
    }

    let painter = painter.with_clip_rect(rect);
    let bounds = rect_bounds(rect, camera);
    let center = lat_lon_to_pos(rect, &bounds, site_lat, site_lon);

    const RINGS_KM: &[f64] = &[50.0, 100.0, 150.0, 230.0, 300.0];
    const RING_VERTICES: usize = 64;

    // Subtle cardinal radial spokes (N/E/S/W) extending to 300 km
    let spoke_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(115, 155, 195, 44));
    for &bearing in &[0.0_f64, 90.0, 180.0, 270.0] {
        let (end_lat, end_lon) = destination_lat_lon(site_lat, site_lon, 300.0, bearing);
        let end_pos = lat_lon_to_pos(rect, &bounds, end_lat, end_lon);
        painter.line_segment([center, end_pos], spoke_stroke);
    }

    // Concentric 64-vertex geodesic range rings
    let label_font = FontId::monospace(9.5);
    let label_bg = Color32::from_rgba_unmultiplied(BG_CANVAS.r(), BG_CANVAS.g(), BG_CANVAS.b(), 185);
    let label_fg = Color32::from_rgba_unmultiplied(178, 206, 232, 210);

    for &radius_km in RINGS_KM {
        let mut pts = Vec::with_capacity(RING_VERTICES);
        for i in 0..RING_VERTICES {
            let bearing = (i as f64) * (360.0 / RING_VERTICES as f64);
            let (lat, lon) = destination_lat_lon(site_lat, site_lon, radius_km, bearing);
            pts.push(lat_lon_to_pos(rect, &bounds, lat, lon));
        }

        let is_primary = (radius_km - 230.0).abs() < 0.5;
        let stroke = if is_primary {
            Stroke::new(1.15, Color32::from_rgba_unmultiplied(120, 185, 225, 96))
        } else {
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(115, 155, 195, 62))
        };
        painter.add(Shape::Path(PathShape::closed_line(pts, stroke)));

        // Label placed cleanly along the north spoke (0 deg) when the ring has enough screen radius
        let (n_lat, n_lon) = destination_lat_lon(site_lat, site_lon, radius_km, 0.0);
        let north_pt = lat_lon_to_pos(rect, &bounds, n_lat, n_lon);
        let screen_r = center.distance(north_pt);
        if screen_r >= 22.0 && rect.expand(20.0).contains(north_pt) {
            let label = format!("{radius_km:.0} km");
            let galley = painter.layout_no_wrap(label, label_font.clone(), label_fg);
            let pad = vec2(4.0, 1.5);
            let badge_pos = pos2(north_pt.x + 4.0, north_pt.y - galley.size().y * 0.5);
            let bg_rect = Rect::from_min_size(badge_pos - pad, galley.size() + pad * 2.0);
            painter.rect_filled(bg_rect, CornerRadius::same(3), label_bg);
            painter.galley(badge_pos, galley, label_fg);
        }
    }

    // Radar site crosshair dot at center
    if rect.expand(12.0).contains(center) {
        let tick = 6.5;
        let cross_stroke = Stroke::new(1.2, Color32::from_rgba_unmultiplied(34, 211, 238, 195));
        painter.line_segment(
            [pos2(center.x - tick, center.y), pos2(center.x - 2.5, center.y)],
            cross_stroke,
        );
        painter.line_segment(
            [pos2(center.x + 2.5, center.y), pos2(center.x + tick, center.y)],
            cross_stroke,
        );
        painter.line_segment(
            [pos2(center.x, center.y - tick), pos2(center.x, center.y - 2.5)],
            cross_stroke,
        );
        painter.line_segment(
            [pos2(center.x, center.y + 2.5), pos2(center.x, center.y + tick)],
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
    let halo_color = Color32::from_rgba_unmultiplied(7, 11, 18, 215);
    let text_color = Color32::from_rgba_unmultiplied(216, 228, 244, 220);
    let dot_fill = Color32::from_rgba_unmultiplied(195, 212, 235, 215);
    let dot_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(7, 11, 18, 220));

    let mut occupied: Vec<Rect> = Vec::with_capacity(48);

    for city in visible_cities(&bounds, camera.zoom) {
        let pt = lat_lon_to_pos(rect, &bounds, city.lat, city.lon);
        if !rect.contains(pt) {
            continue;
        }

        let galley = painter.layout_no_wrap(city.name.to_owned(), font.clone(), text_color);
        let text_pos = pos2(pt.x + 5.5, pt.y - galley.size().y * 0.5);
        let label_rect = Rect::from_min_size(text_pos, galley.size()).expand(3.0);

        if occupied.iter().any(|r| r.intersects(label_rect)) {
            continue;
        }
        occupied.push(label_rect);

        painter.circle(pt, 2.1, dot_fill, dot_stroke);
        draw_halo_text(&painter, text_pos, city.name, &font, text_color, halo_color);
    }
}

/// Draw active NWS warning/watch polygons with translucent fills, vivid RadarScope borders,
/// and thickened highlight outline when selected.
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

    let draw_single = |alert: &WeatherAlert, is_selected: bool| {
        let (a_min_lat, a_min_lon, a_max_lat, a_max_lon) = alert.bbox;
        if a_max_lat < min_lat || a_min_lat > max_lat || a_max_lon < min_lon || a_min_lon > max_lon
        {
            return;
        }

        let [sr, sg, sb, sa] = alert.kind.stroke_rgba();
        let [fr, fg, fb, fa] = alert.kind.fill_rgba();
        let stroke_color = Color32::from_rgba_unmultiplied(sr, sg, sb, sa);
        let fill_alpha = if is_selected {
            fa.saturating_add(36).min(125)
        } else {
            fa
        };
        let fill_color = Color32::from_rgba_unmultiplied(fr, fg, fb, fill_alpha);

        let base_width = match alert.kind {
            AlertKind::TornadoWarning => 2.4,
            AlertKind::SevereThunderstormWarning | AlertKind::FlashFloodWarning => 2.0,
            AlertKind::SpecialMarineWarning => 1.8,
            AlertKind::TornadoWatch | AlertKind::SevereThunderstormWatch | AlertKind::Other => 1.5,
        };
        let stroke_width = if is_selected {
            base_width + 1.4
        } else {
            base_width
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
            if let Some(mesh) = triangulate_polygon_mesh(&pts, fill_color) {
                painter.add(Shape::mesh(mesh));
            }

            // Selected glow halo
            if is_selected {
                let glow = Color32::from_rgba_unmultiplied(255, 255, 255, 110);
                painter.add(Shape::Path(PathShape::closed_line(
                    pts.clone(),
                    Stroke::new(stroke_width + 2.6, glow),
                )));
            }

            // Vivid warning perimeter outline
            painter.add(Shape::Path(PathShape::closed_line(
                pts.clone(),
                Stroke::new(stroke_width, stroke_color),
            )));

            // Optional compact warning tag pill when polygon is reasonably large on screen
            let poly_rect = Rect::from_points(&pts);
            if poly_rect.width() >= 46.0 && poly_rect.height() >= 26.0 {
                let short = alert_short_tag(alert.kind);
                if !short.is_empty() && (is_selected || alert.kind.severity_rank() >= 3) {
                    let center = poly_rect.center();
                    if rect.contains(center) {
                        let bg = Color32::from_rgba_unmultiplied(sr, sg, sb, 210);
                        let fg = if matches!(
                            alert.kind,
                            AlertKind::SevereThunderstormWarning
                                | AlertKind::SevereThunderstormWatch
                        ) {
                            Color32::from_rgb(16, 20, 28)
                        } else {
                            Color32::WHITE
                        };
                        draw_pill_label(&painter, center, short, bg, fg, 9.5);
                    }
                }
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
    let mut occupied_labels: Vec<Rect> = Vec::with_capacity(64);
    let show_site_codes = camera.zoom >= 5.6;
    let code_font = FontId::monospace(9.5);

    const HIT_RADIUS_PX: f32 = 9.0;
    let hit_radius_sq = HIT_RADIUS_PX * HIT_RADIUS_PX;

    let dark_outline = Stroke::new(1.2, BG_CANVAS);
    let tdwr_amber = Color32::from_rgb(251, 191, 36);
    let intl_violet = Color32::from_rgb(167, 139, 250);
    let research_emerald = Color32::from_rgb(52, 211, 153);

    for site in all_radar_sites() {
        let pos = lat_lon_to_pos(rect, &bounds, site.lat, site.lon);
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

        match &site.network {
            SiteNetwork::Wsr88d => {
                painter.circle(pos, 3.6, ACCENT_CYAN, dark_outline);
            }
            SiteNetwork::Tdwr => {
                draw_diamond(&painter, pos, 4.4, tdwr_amber, dark_outline);
            }
            SiteNetwork::Research => {
                let sq = Rect::from_center_size(pos, vec2(6.5, 6.5));
                painter.rect(
                    sq,
                    CornerRadius::same(1),
                    research_emerald,
                    dark_outline,
                    StrokeKind::Outside,
                );
            }
            SiteNetwork::International { .. } => {
                painter.circle(pos, 3.1, intl_violet, dark_outline);
            }
        }

        if show_site_codes {
            let galley = painter.layout_no_wrap(
                site.code.clone(),
                code_font.clone(),
                Color32::from_rgba_unmultiplied(190, 210, 232, 200),
            );
            let label_pos = pos2(pos.x + 6.0, pos.y - galley.size().y * 0.5);
            let label_rect = Rect::from_min_size(label_pos, galley.size()).expand(2.0);
            if !occupied_labels.iter().any(|r| r.intersects(label_rect)) {
                occupied_labels.push(label_rect);
                draw_halo_text(
                    &painter,
                    label_pos,
                    &site.code,
                    &code_font,
                    Color32::from_rgba_unmultiplied(196, 216, 236, 205),
                    Color32::from_rgba_unmultiplied(7, 11, 18, 210),
                );
            }
        }
    }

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

        match &site.network {
            SiteNetwork::Tdwr => {
                draw_diamond(&painter, pos, 5.2, tdwr_amber, dark_outline);
            }
            SiteNetwork::International { .. } => {
                painter.circle(pos, 4.4, intl_violet, dark_outline);
            }
            SiteNetwork::Research => {
                let sq = Rect::from_center_size(pos, vec2(7.5, 7.5));
                painter.rect(
                    sq,
                    CornerRadius::same(1),
                    research_emerald,
                    dark_outline,
                    StrokeKind::Outside,
                );
            }
            SiteNetwork::Wsr88d => {
                painter.circle(pos, 4.4, ACCENT_CYAN, dark_outline);
            }
        }

        // Active site code pill directly underneath
        draw_pill_label(
            &painter,
            pos2(pos.x, pos.y + 14.5),
            &site.code,
            Color32::from_rgba_unmultiplied(14, 24, 38, 232),
            ACCENT_CYAN,
            10.0,
        );
    }

    // Draw hover highlight + obsidian tooltip
    if let Some((site, pos, _)) = hovered_site {
        painter.circle_stroke(pos, 8.0, Stroke::new(1.8, Color32::WHITE));

        let title = if site.name.is_empty() {
            site.code.clone()
        } else {
            format!("{}  ·  {}", site.code, site.name)
        };
        let subtitle = format!("{}  ·  {}  (Click to switch)", site.network.label(), site.country);

        let title_font = FontId::proportional(11.5);
        let sub_font = FontId::proportional(10.0);
        let title_galley = painter.layout_no_wrap(title, title_font, TEXT_PRIMARY);
        let sub_galley = painter.layout_no_wrap(subtitle, sub_font, TEXT_MUTED);

        let pad = vec2(8.0, 5.0);
        let box_w = title_galley.size().x.max(sub_galley.size().x) + pad.x * 2.0;
        let box_h = title_galley.size().y + sub_galley.size().y + 2.0 + pad.y * 2.0;

        let mut tip_min = pos2(pos.x + 12.0, pos.y - box_h - 8.0);
        if tip_min.x + box_w > rect.right() - 6.0 {
            tip_min.x = (pos.x - box_w - 12.0).max(rect.left() + 6.0);
        }
        if tip_min.y < rect.top() + 6.0 {
            tip_min.y = (pos.y + 14.0).min(rect.bottom() - box_h - 6.0);
        }

        let tip_rect = Rect::from_min_size(tip_min, vec2(box_w, box_h));
        painter.rect(
            tip_rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(BG_PANEL.r(), BG_PANEL.g(), BG_PANEL.b(), 242),
            Stroke::new(1.0, ACCENT_CYAN),
            StrokeKind::Inside,
        );
        let t_pos = tip_rect.min + pad;
        let s_pos = pos2(t_pos.x, t_pos.y + title_galley.size().y + 2.0);
        painter.galley(t_pos, title_galley, TEXT_PRIMARY);
        painter.galley(s_pos, sub_galley, TEXT_MUTED);

        return Some(site.id.clone());
    }

    None
}

/// Draw RadarScope-style GPU/CPU storm signature detection markers (`TDS`, `MESO`, `HAIL 65+`).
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
    let cull_rect = rect.expand(48.0);

    for marker in markers {
        if !marker.lat.is_finite() || !marker.lon.is_finite() {
            continue;
        }
        let pos = lat_lon_to_pos(rect, &bounds, marker.lat, marker.lon);
        if !cull_rect.contains(pos) {
            continue;
        }

        match marker.kind {
            DetectionKind::Tds => {
                let magenta = Color32::from_rgb(255, 32, 138);
                let crimson = Color32::from_rgb(255, 46, 76);
                let halo = Color32::from_rgba_unmultiplied(255, 32, 138, 52);

                painter.circle_filled(pos, 14.0, halo);
                painter.circle_stroke(pos, 13.0, Stroke::new(2.2, magenta));
                painter.circle_stroke(pos, 7.0, Stroke::new(1.8, crimson));
                // Target reticle ticks
                let tick_stroke = Stroke::new(1.6, Color32::WHITE);
                painter.line_segment([pos2(pos.x - 16.0, pos.y), pos2(pos.x - 10.0, pos.y)], tick_stroke);
                painter.line_segment([pos2(pos.x + 10.0, pos.y), pos2(pos.x + 16.0, pos.y)], tick_stroke);
                painter.line_segment([pos2(pos.x, pos.y - 16.0), pos2(pos.x, pos.y - 10.0)], tick_stroke);
                painter.line_segment([pos2(pos.x, pos.y + 10.0), pos2(pos.x, pos.y + 16.0)], tick_stroke);

                draw_pill_label(
                    &painter,
                    pos2(pos.x, pos.y - 22.0),
                    "TDS",
                    Color32::from_rgba_unmultiplied(218, 22, 92, 240),
                    Color32::WHITE,
                    10.0,
                );
            }
            DetectionKind::Mesocyclone => {
                let yellow = Color32::from_rgb(250, 204, 21);
                let orange = Color32::from_rgb(249, 115, 22);
                let fill = Color32::from_rgba_unmultiplied(250, 204, 21, 36);

                painter.circle_filled(pos, 11.0, fill);
                painter.circle_stroke(pos, 11.0, Stroke::new(2.4, orange));
                painter.circle_stroke(pos, 8.2, Stroke::new(1.5, yellow));

                draw_pill_label(
                    &painter,
                    pos2(pos.x, pos.y - 20.0),
                    "MESO",
                    Color32::from_rgba_unmultiplied(180, 92, 8, 235),
                    Color32::from_rgb(255, 245, 190),
                    9.5,
                );
            }
            DetectionKind::HailCore => {
                let cyan = Color32::from_rgb(34, 211, 238);
                let fill = Color32::from_rgba_unmultiplied(34, 211, 238, 65);
                let r = 10.0;
                let tri = vec![
                    pos2(pos.x, pos.y - r),
                    pos2(pos.x + r * 0.9, pos.y + r * 0.72),
                    pos2(pos.x - r * 0.9, pos.y + r * 0.72),
                ];
                painter.add(Shape::Path(PathShape::convex_polygon(
                    tri.clone(),
                    fill,
                    Stroke::new(2.0, Color32::WHITE),
                )));
                painter.add(Shape::Path(PathShape::closed_line(
                    tri,
                    Stroke::new(1.1, cyan),
                )));

                draw_pill_label(
                    &painter,
                    pos2(pos.x, pos.y - 19.0),
                    "HAIL 65+",
                    Color32::from_rgba_unmultiplied(12, 68, 92, 235),
                    Color32::from_rgb(225, 250, 255),
                    9.5,
                );
            }
        }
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
    let bounds = rect_bounds(rect, camera);
    let mut hovered = None;
    for report in reports {
        let pos = lat_lon_to_pos(rect, &bounds, report.lat, report.lon);
        if !rect.expand(10.0).contains(pos) {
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
        let hit = response
            .hover_pos()
            .is_some_and(|p| pos.distance_sq(p) <= 100.0);
        if hit {
            hovered = Some(report);
        }
        painter.circle(
            pos,
            if hit { 10.0 } else { 8.0 },
            BG_CANVAS,
            Stroke::new(1.5, color),
        );
        painter.text(
            pos,
            Align2::CENTER_CENTER,
            letter,
            FontId::monospace(12.0),
            color,
        );
    }
    if let Some(report) = hovered {
        let time = report
            .time_utc
            .map(|t| t.format(" · %Y-%m-%d %H:%M UTC").to_string())
            .unwrap_or_default();
        response
            .clone()
            .on_hover_text(format!("mPING{time}\n{}", report.description));
    }
}

pub fn draw_rhi_baseline(
    painter: &egui::Painter,
    rect: Rect,
    camera: &MercatorCamera,
    line: CrossSectionLine,
) {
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
        painter.text(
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

    if let Some((lat2, lon2)) = ruler.end {
        let p2 = lat_lon_to_pos(rect, &bounds, lat2, lon2);

        // Dark contrast shadow underlay + crisp dashed cyan measurement line
        draw_dashed_line(
            &painter,
            p1,
            p2,
            8.0,
            5.0,
            Stroke::new(3.4, Color32::from_rgba_unmultiplied(7, 11, 18, 190)),
        );
        draw_dashed_line(
            &painter,
            p1,
            p2,
            8.0,
            5.0,
            Stroke::new(1.8, ACCENT_CYAN),
        );

        // Endpoint anchors
        for pt in [p1, p2] {
            painter.circle_filled(pt, 5.2, BG_CANVAS);
            painter.circle_filled(pt, 3.4, ACCENT_CYAN);
            painter.circle_stroke(pt, 5.2, Stroke::new(1.2, Color32::WHITE));
        }

        // Live midpoint readout pill
        let (dist_km, bearing_deg) = haversine_bearing_km(lat1, lon1, lat2, lon2);
        let dist_mi = dist_km * KM_TO_MI;
        let dist_nm = dist_km * KM_TO_NM;
        let text = format!("{dist_km:.1} km  /  {dist_mi:.1} mi  /  {dist_nm:.1} nm  ·  {bearing_deg:05.1}°");

        let font = FontId::monospace(10.5);
        let galley = painter.layout_no_wrap(text, font, TEXT_PRIMARY);
        let pad = vec2(8.0, 4.0);
        let size = galley.size() + pad * 2.0;

        let mid = pos2((p1.x + p2.x) * 0.5, (p1.y + p2.y) * 0.5 - size.y * 0.5 - 10.0);
        let clamped_x = (mid.x - size.x * 0.5)
            .clamp(rect.left() + 8.0, (rect.right() - size.x - 8.0).max(rect.left() + 8.0));
        let clamped_y = mid
            .y
            .clamp(rect.top() + 8.0, (rect.bottom() - size.y - 8.0).max(rect.top() + 8.0));
        let pill_rect = Rect::from_min_size(pos2(clamped_x, clamped_y), size);

        painter.rect(
            pill_rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(BG_PANEL.r(), BG_PANEL.g(), BG_PANEL.b(), 238),
            Stroke::new(1.2, ACCENT_CYAN),
            StrokeKind::Inside,
        );
        painter.galley(pill_rect.min + pad, galley, TEXT_PRIMARY);
    } else {
        // Only start anchor placed so far
        painter.circle_filled(p1, 5.2, BG_CANVAS);
        painter.circle_filled(p1, 3.4, ACCENT_CYAN);
        painter.circle_stroke(p1, 5.2, Stroke::new(1.2, Color32::WHITE));
    }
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
    painter.line_segment([pos2(rect.left(), pos.y), pos2((pos.x - gap).max(rect.left()), pos.y)], hairline);
    painter.line_segment([pos2((pos.x + gap).min(rect.right()), pos.y), pos2(rect.right(), pos.y)], hairline);
    painter.line_segment([pos2(pos.x, rect.top()), pos2(pos.x, (pos.y - gap).max(rect.top()))], hairline);
    painter.line_segment([pos2(pos.x, (pos.y + gap).min(rect.bottom())), pos2(pos.x, rect.bottom())], hairline);

    // Crisp cyan reticle brackets near cursor
    let reticle = Stroke::new(1.25, Color32::from_rgba_unmultiplied(34, 211, 238, 185));
    painter.line_segment([pos2(pos.x - 10.0, pos.y), pos2(pos.x - 3.5, pos.y)], reticle);
    painter.line_segment([pos2(pos.x + 3.5, pos.y), pos2(pos.x + 10.0, pos.y)], reticle);
    painter.line_segment([pos2(pos.x, pos.y - 10.0), pos2(pos.x, pos.y - 3.5)], reticle);
    painter.line_segment([pos2(pos.x, pos.y + 3.5), pos2(pos.x, pos.y + 10.0)], reticle);
    painter.circle_filled(pos, 1.5, ACCENT_CYAN);
}

/// Draw a compact obsidian floating multi-product Data Inspector card in the top-right corner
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

    let painter = painter.with_clip_rect(rect);

    let card_w = 228.0_f32.min(rect.width() - 20.0);
    let card_h = 134.0;
    let margin = 10.0;
    let card_rect = Rect::from_min_size(
        pos2(rect.right() - card_w - margin, rect.top() + margin),
        vec2(card_w, card_h),
    );

    // Obsidian translucent backdrop + crisp hairline border
    painter.rect(
        card_rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(BG_PANEL.r(), BG_PANEL.g(), BG_PANEL.b(), 232),
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let inner = card_rect.shrink2(vec2(9.0, 7.0));
    let mut y = inner.top();

    // Header row: INSPECTOR + Lat/Lon
    let hdr_font = FontId::proportional(10.0);
    let mono_sm = FontId::monospace(10.0);
    let mono_val = FontId::monospace(10.5);

    painter.text(
        pos2(inner.left(), y),
        Align2::LEFT_TOP,
        "INSPECTOR",
        hdr_font,
        ACCENT_CYAN,
    );
    let lat_ns = if probe.lat >= 0.0 { 'N' } else { 'S' };
    let lon_ew = if probe.lon >= 0.0 { 'E' } else { 'W' };
    painter.text(
        pos2(inner.right(), y),
        Align2::RIGHT_TOP,
        format!("{:.3}°{lat_ns} {:.3}°{lon_ew}", probe.lat.abs(), probe.lon.abs()),
        mono_sm.clone(),
        TEXT_PRIMARY,
    );
    y += 15.0;

    // Range & Azimuth row
    let range_nm = probe.range_km * KM_TO_NM;
    painter.text(
        pos2(inner.left(), y),
        Align2::LEFT_TOP,
        format!("RNG {:.1} km ({range_nm:.1} nm)", probe.range_km),
        mono_sm.clone(),
        TEXT_MUTED,
    );
    painter.text(
        pos2(inner.right(), y),
        Align2::RIGHT_TOP,
        format!("AZ {:05.1}°", probe.azimuth_deg),
        mono_sm.clone(),
        TEXT_MUTED,
    );
    y += 13.5;

    // 4/3-Earth Beam Height row (ft & km AGL + tilt)
    let beam_km = probe.beam_agl_m * 0.001;
    let beam_ft = probe.beam_agl_m * M_TO_FT;
    painter.text(
        pos2(inner.left(), y),
        Align2::LEFT_TOP,
        format!("BEAM {:.0} ft ({beam_km:.2} km) AGL", beam_ft.max(0.0)),
        mono_sm.clone(),
        TEXT_MUTED,
    );
    painter.text(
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
        Stroke::new(1.0, BORDER_SUBTLE),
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

    let col_gap = 8.0;
    let col_w = (inner.width() - col_gap) * 0.5;
    let row_h = 22.0;

    for (code_l, prod_l, samp_l, code_r, prod_r, samp_r) in rows {
        let left_cell = Rect::from_min_size(pos2(inner.left(), y), vec2(col_w, row_h - 3.0));
        let right_cell =
            Rect::from_min_size(pos2(inner.left() + col_w + col_gap, y), vec2(col_w, row_h - 3.0));
        draw_probe_cell(&painter, left_cell, code_l, prod_l, samp_l, &mono_val);
        draw_probe_cell(&painter, right_cell, code_r, prod_r, samp_r, &mono_val);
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
    let cell_bg = Color32::from_rgba_unmultiplied(BG_SURFACE.r(), BG_SURFACE.g(), BG_SURFACE.b(), 210);
    painter.rect_filled(cell, CornerRadius::same(4), cell_bg);

    let (swatch, val_text, val_color) = format_gate_sample(product, sample);
    let cy = cell.center().y;

    // Color swatch dot
    painter.circle_filled(pos2(cell.left() + 6.5, cy), 3.0, swatch);

    // Product short code
    painter.text(
        pos2(cell.left() + 13.0, cy),
        Align2::LEFT_CENTER,
        code,
        FontId::monospace(9.5),
        TEXT_MUTED,
    );

    // Value right-aligned
    painter.text(
        pos2(cell.right() - 5.0, cy),
        Align2::RIGHT_CENTER,
        val_text,
        font.clone(),
        val_color,
    );
}

fn format_gate_sample(product: Product, sample: GateSample) -> (Color32, String, Color32) {
    match sample {
        GateSample::NoData => (
            Color32::from_rgb(56, 68, 86),
            "--".to_owned(),
            TEXT_MUTED,
        ),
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
                r.saturating_add(38).max(115),
                g.saturating_add(38).max(115),
                b.saturating_add(38).max(115),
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

fn draw_halo_text(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    font: &FontId,
    fg: Color32,
    halo: Color32,
) {
    let offsets = [vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(0.0, -1.0), vec2(0.0, 1.0)];
    for off in offsets {
        painter.text(pos + off, Align2::LEFT_TOP, text, font.clone(), halo);
    }
    painter.text(pos, Align2::LEFT_TOP, text, font.clone(), fg);
}

fn draw_diamond(painter: &egui::Painter, center: Pos2, radius: f32, fill: Color32, stroke: Stroke) {
    let pts = vec![
        pos2(center.x, center.y - radius),
        pos2(center.x + radius, center.y),
        pos2(center.x, center.y + radius),
        pos2(center.x - radius, center.y),
    ];
    painter.add(Shape::Path(PathShape::convex_polygon(pts, fill, stroke)));
}

fn draw_pill_label(
    painter: &egui::Painter,
    center: Pos2,
    text: &str,
    bg: Color32,
    fg: Color32,
    font_size: f32,
) {
    let font = FontId::monospace(font_size);
    let galley = painter.layout_no_wrap(text.to_owned(), font, fg);
    let pad = vec2(5.0, 1.8);
    let size = galley.size() + pad * 2.0;
    let rect = Rect::from_center_size(center, size);
    let border = Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 110);
    painter.rect(
        rect,
        CornerRadius::same(4),
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    painter.galley(rect.min + pad, galley, fg);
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
    let mut shapes = Vec::new();
    while dist < total_len {
        let seg_end = (dist + dash_len).min(total_len);
        shapes.push(Shape::line_segment([p1 + dir * dist, p1 + dir * seg_end], stroke));
        dist += step;
    }
    painter.extend(shapes);
}

/// Triangulate an arbitrary simple 2D polygon (convex or concave) using ear-clipping
/// into a solid-colored `egui::Mesh` so NWS warning polygons never suffer fan-fill artifacts.
fn triangulate_polygon_mesh(pts: &[Pos2], color: Color32) -> Option<Mesh> {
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
    for &p in pts {
        mesh.colored_vertex(p, color);
    }

    if n == 3 {
        mesh.add_triangle(0, 1, 2);
        return Some(mesh);
    }

    let mut indices: Vec<usize> = (0..n).collect();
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
        let mesh = triangulate_polygon_mesh(&pts, Color32::from_rgba_unmultiplied(255, 0, 0, 60))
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
        let out = ctx.run_ui(raw_input, |ui| {
            let rect = ui.available_rect_before_wrap();
            let painter = ui.painter();
            let tiles = vec![Arc::clone(&tile)];
            draw_vector_basemap_underlay(painter, rect, &cam, &tiles);
            draw_vector_basemap_overlay(painter, rect, &cam, &tiles, true, true);
        });
        assert!(!out.shapes.is_empty());
    }
}
