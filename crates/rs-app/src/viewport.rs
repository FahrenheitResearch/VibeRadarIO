//! Synchronized 1 / 2 / 4-pane RadarScope Pro slippy-map viewport, LRU GPU basemap tile
//! texture cache, zero-swim radar compositing, vector overlays, and mouse/touch interaction.

use std::collections::HashMap;

use egui::{
    Button, Color32, ColorImage, ComboBox, CornerRadius, CursorIcon, FontId, Frame, Margin,
    PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions,
    UiBuilder, Vec2, pos2, vec2,
};
use rs_core::{
    CompactFrame, CrossSectionLine, DetectionMarker, MercatorCamera, MpingReport, Product,
    RotationTrackPoint, ViewportBounds,
};
use rs_map::{
    BasemapStyle, TileKey, TileManager, VectorTileManager, WeatherAlert, hit_test_alerts,
};

use crate::colorbar::draw_colorbar_strip;
use crate::overlays::{
    draw_cities, draw_crosshair, draw_cursor_inspector, draw_detections, draw_mping_reports,
    draw_nws_warnings, draw_radar_sites, draw_range_rings, draw_rhi_baseline, draw_rotation_tracks,
    draw_ruler, draw_us_states, draw_vector_basemap_overlay, draw_vector_basemap_underlay,
    merc_to_screen, rect_bounds,
};
use crate::state::{PaneLayout, UiCommand, UiState};
use crate::theme::{
    ACCENT_CYAN, BG_ACTIVE, BG_CANVAS, BG_PANEL, BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY,
};

const MAX_GPU_TILE_TEXTURES: usize = 320;
const PANE_DIVIDER_PX: f32 = 2.0;
const UV_FULL: Rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));

/// Per-pane render payload supplied by the main application engine each frame.
#[derive(Clone, Copy, Debug)]
pub struct PaneViewData {
    pub pane_index: usize,
    #[allow(dead_code)]
    pub product: Product,
    pub radar_texture: Option<egui::TextureId>,
    /// Exact `ViewportBounds` used when `radar_texture` was rendered so panning/zooming
    /// stays 100% locked to the basemap with zero swimming.
    pub radar_rect_bounds: Option<ViewportBounds>,
    pub sweep_tilt_deg: Option<f32>,
    pub sweep_nyquist_mps: Option<f32>,
}

/// Complete scene input passed into [`draw_multi_pane_viewport`] by `main.rs`.
pub struct PaneRenderInput<'a> {
    pub panes: &'a [PaneViewData],
    pub meso_fill: Option<(egui::TextureId, ViewportBounds)>,
    pub meso_contours: &'a [(f32, Vec<(f64, f64)>)],
    pub meso_contour_field: Option<rs_core::MesoField>,
    pub meso_barbs: &'a [(f64, f64, f32, f32)],
    pub basemap_style: BasemapStyle,
    pub tile_manager: &'a TileManager,
    pub vector_tile_manager: &'a VectorTileManager,
    pub alerts: &'a [WeatherAlert],
    pub detections: &'a [DetectionMarker],
    pub rotation_tracks: &'a [RotationTrackPoint],
    pub mping_reports: &'a [MpingReport],
    pub current_frame: Option<&'a CompactFrame>,
    pub site_lat_lon: (f64, f64),
}

/// GPU-side LRU cache of uploaded `egui::TextureHandle` slippy-map basemap tiles (capped at 320).
pub struct TileTextureCache {
    textures: HashMap<TileKey, (TextureHandle, u64)>,
    tick: u64,
}

impl Default for TileTextureCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TileTextureCache {
    /// Create an empty tile texture cache.
    pub fn new() -> Self {
        Self {
            textures: HashMap::with_capacity(MAX_GPU_TILE_TEXTURES),
            tick: 0,
        }
    }

    /// Number of basemap tile textures currently uploaded to GPU memory.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.textures.len()
    }

    /// Returns `true` if no tile textures are currently uploaded.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }

    /// Drop all uploaded basemap tile textures.
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.textures.clear();
    }

    /// Paint visible slippy-map basemap tiles clipped to `rect`, uploading newly decoded tiles
    /// on demand and using cached parent-zoom fallbacks while tiles stream in asynchronously.
    pub fn draw_basemap_tiles(
        &mut self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        rect: Rect,
        camera: &MercatorCamera,
        style: BasemapStyle,
        tile_manager: &TileManager,
    ) {
        if !style.is_raster_mode() || rect.width() < 2.0 || rect.height() < 2.0 {
            return;
        }

        let painter = painter.with_clip_rect(rect);
        let bounds = rect_bounds(rect, camera);
        let visible = TileManager::visible_tiles(&bounds, camera.zoom, style);

        for (key, mx0, my0, mx1, my1) in visible {
            let p0 = merc_to_screen(rect, &bounds, mx0, my0);
            let p1 = merc_to_screen(rect, &bounds, mx1, my1);
            // Tiny +0.4 px overlap eliminates HiDPI subpixel tile seams while staying smooth during pan
            let tile_rect = Rect::from_min_max(p0, pos2(p1.x + 0.4, p1.y + 0.4));

            if let Some(tex_id) = self.get_or_upload(ctx, key, tile_manager) {
                painter.image(tex_id, tile_rect, UV_FULL, Color32::WHITE);
            } else if let Some((parent_tex_id, uv)) = self.find_cached_ancestor(key) {
                painter.image(parent_tex_id, tile_rect, uv, Color32::WHITE);
            }
        }
    }

    fn get_or_upload(
        &mut self,
        ctx: &egui::Context,
        key: TileKey,
        tile_manager: &TileManager,
    ) -> Option<egui::TextureId> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;

        if let Some((handle, last_used)) = self.textures.get_mut(&key) {
            *last_used = now;
            return Some(handle.id());
        }

        let decoded = tile_manager.get_or_request(key)?;
        let w = decoded.width as usize;
        let h = decoded.height as usize;
        let expected_len = w.checked_mul(h)?.checked_mul(4)?;
        if w == 0 || h == 0 || decoded.rgba.len() != expected_len {
            return None;
        }

        if self.textures.len() >= MAX_GPU_TILE_TEXTURES
            && let Some((&evict_key, _)) = self.textures.iter().min_by_key(|(_, (_, ts))| *ts)
        {
            self.textures.remove(&evict_key);
        }

        let image = ColorImage::from_rgba_unmultiplied([w, h], &decoded.rgba);
        let name = format!("rs_tile_{}_{}_{}_{}", key.style.slug(), key.z, key.x, key.y);
        let handle = ctx.load_texture(name, image, TextureOptions::LINEAR);
        let tex_id = handle.id();
        self.textures.insert(key, (handle, now));
        Some(tex_id)
    }

    /// Look up up to 3 parent zoom levels already resident on GPU to cover tiles still downloading.
    fn find_cached_ancestor(&mut self, key: TileKey) -> Option<(egui::TextureId, Rect)> {
        let mut cur_z = key.z;
        let mut shift: u32 = 0;

        for _ in 0..3 {
            if cur_z <= 2 {
                break;
            }
            cur_z -= 1;
            shift += 1;
            let px = key.x >> shift;
            let py = key.y >> shift;
            let ancestor = TileKey {
                style: key.style,
                z: cur_z,
                x: px,
                y: py,
            };
            if let Some((handle, last_used)) = self.textures.get_mut(&ancestor) {
                self.tick = self.tick.wrapping_add(1);
                *last_used = self.tick;
                let denom = (1u32 << shift) as f32;
                let sub_x = (key.x - (px << shift)) as f32 / denom;
                let sub_y = (key.y - (py << shift)) as f32 / denom;
                let step = 1.0 / denom;
                let uv = Rect::from_min_max(pos2(sub_x, sub_y), pos2(sub_x + step, sub_y + step));
                return Some((handle.id(), uv));
            }
        }
        None
    }
}

/// Compute non-overlapping screen rects for `Single`, `Dual`, or `Quad` pane layouts
/// separated by crisp `PANE_DIVIDER_PX` obsidian dividers.
pub fn compute_pane_rects(total_rect: Rect, layout: PaneLayout) -> Vec<Rect> {
    let w = total_rect.width().max(1.0);
    let h = total_rect.height().max(1.0);

    match layout {
        PaneLayout::Single => vec![total_rect],
        PaneLayout::Dual => {
            let half_w = ((w - PANE_DIVIDER_PX) * 0.5).max(1.0);
            let left = Rect::from_min_size(total_rect.min, vec2(half_w, h));
            let right_x = total_rect.left() + half_w + PANE_DIVIDER_PX;
            let right = Rect::from_min_max(pos2(right_x, total_rect.top()), total_rect.max);
            vec![left, right]
        }
        PaneLayout::Quad => {
            let half_w = ((w - PANE_DIVIDER_PX) * 0.5).max(1.0);
            let half_h = ((h - PANE_DIVIDER_PX) * 0.5).max(1.0);
            let x1 = total_rect.left() + half_w + PANE_DIVIDER_PX;
            let y1 = total_rect.top() + half_h + PANE_DIVIDER_PX;

            let tl = Rect::from_min_size(total_rect.min, vec2(half_w, half_h));
            let tr = Rect::from_min_max(
                pos2(x1, total_rect.top()),
                pos2(total_rect.right(), total_rect.top() + half_h),
            );
            let bl = Rect::from_min_max(
                pos2(total_rect.left(), y1),
                pos2(total_rect.left() + half_w, total_rect.bottom()),
            );
            let br = Rect::from_min_max(pos2(x1, y1), total_rect.max);
            vec![tl, tr, bl, br]
        }
    }
}

/// Render the synchronized 1 / 2 / 4-pane RadarScope Pro slippy-map viewport.
///
/// Returns `Vec<(pane_index, (width_px, height_px))>` so the CUDA/CPU renderer can size each
/// visible pane texture cleanly, and pushes user-triggered actions into `commands`.
pub fn draw_multi_pane_viewport(
    ui: &mut egui::Ui,
    state: &mut UiState,
    tile_cache: &mut TileTextureCache,
    input: &PaneRenderInput<'_>,
    commands: &mut Vec<UiCommand>,
) -> Vec<(usize, (u32, u32))> {
    let available = ui.available_rect_before_wrap();
    let total_rect = Rect::from_min_size(
        available.min,
        vec2(available.width().max(1.0), available.height().max(1.0)),
    );
    ui.allocate_rect(total_rect, Sense::hover());

    // Paint obsidian divider/canvas backdrop across entire viewport area
    ui.painter().rect_filled(total_rect, 0.0, BG_CANVAS);

    let pane_rects = compute_pane_rects(total_rect, state.layout);
    let visible_count = pane_rects.len();
    if state.active_pane >= visible_count {
        state.active_pane = 0;
    }

    // Draw crisp 2px obsidian divider lines between panes in Dual / Quad layouts
    if visible_count > 1 {
        let div_color = Color32::from_rgb(0x16, 0x20, 0x33);
        let top_left = pane_rects[0];
        let v_div = Rect::from_min_max(
            pos2(top_left.right(), total_rect.top()),
            pos2(top_left.right() + PANE_DIVIDER_PX, total_rect.bottom()),
        );
        ui.painter().rect_filled(v_div, 0.0, div_color);

        if visible_count == 4 {
            let h_div = Rect::from_min_max(
                pos2(total_rect.left(), top_left.bottom()),
                pos2(total_rect.right(), top_left.bottom() + PANE_DIVIDER_PX),
            );
            ui.painter().rect_filled(h_div, 0.0, div_color);
        }
    }

    let mut desired_sizes = Vec::with_capacity(visible_count);
    for (pane_idx, &pane_rect) in pane_rects.iter().enumerate() {
        let pw = pane_rect.width().round().max(1.0) as u32;
        let ph = pane_rect.height().round().max(1.0) as u32;
        desired_sizes.push((pane_idx, (pw, ph)));
    }

    // Pass 1: Process canvas pointer interactions across panes so shared camera & hover_lat_lon
    // are 100% synchronized across ALL panes on this exact frame!
    let mut pane_responses = Vec::with_capacity(visible_count);
    let mut any_pane_hovered = false;
    let mut pane_hover_pos: [Option<Pos2>; 4] = [None; 4];

    for (pane_idx, &pane_rect) in pane_rects.iter().enumerate() {
        let pane_id = ui.id().with(("rs_viewport_pane", pane_idx));
        let resp = ui.interact(pane_rect, pane_id, Sense::click_and_drag());

        let w = f64::from(pane_rect.width().max(1.0));
        let h = f64::from(pane_rect.height().max(1.0));

        if resp.hovered() || resp.dragged() {
            if let Some(pos) = resp
                .hover_pos()
                .or_else(|| ui.ctx().pointer_interact_pos())
                .filter(|p| pane_rect.contains(*p))
            {
                any_pane_hovered = true;
                pane_hover_pos[pane_idx] = Some(pos);
                let sx = f64::from(pos.x - pane_rect.left());
                let sy = f64::from(pos.y - pane_rect.top());
                state.hover_lat_lon = Some(state.camera.screen_to_lat_lon(sx, sy, w, h));

                // Smooth cursor-anchored scroll-wheel & trackpad pinch zoom
                if resp.hovered() {
                    let (scroll_y, pinch_zoom) = ui.ctx().input(|i| {
                        let sy_delta = i.smooth_scroll_delta.y;
                        let pinch = i.zoom_delta();
                        (sy_delta, pinch)
                    });
                    if scroll_y.abs() > 0.01 {
                        let delta_zoom = f64::from(scroll_y) * 0.0045;
                        state.camera.zoom_at_screen_point(delta_zoom, sx, sy, w, h);
                    }
                    if (pinch_zoom - 1.0).abs() > 0.001 {
                        let delta_zoom = f64::from(pinch_zoom.ln()) / std::f64::consts::LN_2;
                        state.camera.zoom_at_screen_point(delta_zoom, sx, sy, w, h);
                    }
                }
            }
        }

        if state.rhi_drawing {
            let released = resp.drag_stopped_by(PointerButton::Primary);
            if resp.dragged_by(PointerButton::Primary) || released {
                state.active_pane = pane_idx;
                state.rhi_open = true;
                let project = |pos: Pos2| {
                    let offset = pane_rect.clamp(pos) - pane_rect.min;
                    state
                        .camera
                        .screen_to_lat_lon(offset.x.into(), offset.y.into(), w, h)
                };
                if let Some(pos) = ui.ctx().pointer_interact_pos() {
                    let (end_lat, end_lon) = project(pos);
                    if let Some(origin) = ui.input(|i| i.pointer.press_origin()) {
                        let (start_lat, start_lon) = project(origin);
                        state.rhi_line = Some(CrossSectionLine {
                            start_lat,
                            start_lon,
                            end_lat,
                            end_lon,
                        });
                    } else if let Some(line) = &mut state.rhi_line {
                        line.end_lat = end_lat;
                        line.end_lon = end_lon;
                    }
                }
                if released {
                    state.rhi_drawing = false;
                }
            }
            pane_responses.push(resp);
            continue;
        }

        // Left-drag: pan camera smoothly, or drag ruler endpoints when ruler tool is active
        if resp.drag_started_by(PointerButton::Primary) {
            state.active_pane = pane_idx;
            if state.ruler.active
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let sx = f64::from(pos.x - pane_rect.left());
                let sy = f64::from(pos.y - pane_rect.top());
                let ll = state.camera.screen_to_lat_lon(sx, sy, w, h);
                state.ruler.start = Some(ll);
                state.ruler.end = Some(ll);
            }
        }

        if resp.dragged_by(PointerButton::Primary) {
            state.active_pane = pane_idx;
            if state.ruler.active {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let sx = f64::from(pos.x - pane_rect.left());
                    let sy = f64::from(pos.y - pane_rect.top());
                    let ll = state.camera.screen_to_lat_lon(sx, sy, w, h);
                    if state.ruler.start.is_none() {
                        state.ruler.start = Some(ll);
                    }
                    state.ruler.end = Some(ll);
                }
            } else {
                let delta: Vec2 = resp.drag_delta();
                if delta != Vec2::ZERO {
                    state
                        .camera
                        .pan_by_pixels(f64::from(delta.x), f64::from(delta.y));
                }
            }
        }

        // Double-click zooms in smoothly anchored at exact cursor coordinate
        if resp.double_clicked_by(PointerButton::Primary)
            && !state.ruler.active
            && !state.meso.sounding_click_mode
        {
            state.active_pane = pane_idx;
            if let Some(pos) = resp.interact_pointer_pos() {
                let sx = f64::from(pos.x - pane_rect.left());
                let sy = f64::from(pos.y - pane_rect.top());
                state.camera.zoom_at_screen_point(1.0, sx, sy, w, h);
            }
        }

        // Right-click clears an active ruler measurement cleanly
        if resp.clicked_by(PointerButton::Secondary) && state.ruler.active {
            state.ruler.clear();
        }

        pane_responses.push(resp);
    }

    if !any_pane_hovered {
        state.hover_lat_lon = None;
    }

    // Precompute multi-product CursorProbe once per frame for the active pane inspector
    let active_probe = if state.overlays.show_inspector {
        state.hover_lat_lon.and_then(|(lat, lon)| {
            input
                .current_frame
                .map(|frame| frame.probe(lat, lon, state.target_tilt_deg, state.storm_motion))
        })
    } else {
        None
    };

    // Pass 2: Paint every pane in exact RadarScope layering order + handle site/warning click targets
    let ctx = ui.ctx().clone();
    let (site_lat, site_lon) = input.site_lat_lon;

    for (pane_idx, &pane_rect) in pane_rects.iter().enumerate() {
        let resp = &pane_responses[pane_idx];
        let pane_data = input
            .panes
            .iter()
            .find(|p| p.pane_index == pane_idx)
            .copied()
            .unwrap_or(PaneViewData {
                pane_index: pane_idx,
                product: state.pane_products[pane_idx.min(3)],
                radar_texture: None,
                radar_rect_bounds: None,
                sweep_tilt_deg: None,
                sweep_nyquist_mps: None,
            });

        let pane_painter = ui.painter().with_clip_rect(pane_rect);
        pane_painter.rect_filled(pane_rect, 0.0, BG_CANVAS);

        let bounds = rect_bounds(pane_rect, &state.camera);
        let use_vector_tiles =
            state.overlays.show_basemap && input.basemap_style.is_vector_tile_mode();
        let vector_tiles = if use_vector_tiles {
            VectorTileManager::visible_vector_tiles(&bounds, state.camera.zoom)
                .into_iter()
                .filter_map(|k| input.vector_tile_manager.get_or_request(k))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let has_vector_tiles = use_vector_tiles && !vector_tiles.is_empty();

        // 1. Basemap underlay (under radar sweep)
        if state.overlays.show_basemap {
            if input.basemap_style.is_vector_tile_mode() {
                if !vector_tiles.is_empty() {
                    draw_vector_basemap_underlay(
                        &pane_painter,
                        pane_rect,
                        &state.camera,
                        &vector_tiles,
                    );
                }
            } else if input.basemap_style.is_raster_mode() {
                tile_cache.draw_basemap_tiles(
                    &ctx,
                    &pane_painter,
                    pane_rect,
                    &state.camera,
                    input.basemap_style,
                    input.tile_manager,
                );
            }
        }

        if let Some((texture, bounds)) = input.meso_fill {
            let dest = radar_destination_rect(pane_rect, &state.camera, Some(bounds));
            pane_painter.image(texture, dest, UV_FULL, Color32::WHITE);
        }

        // 2. Polar-to-Mercator radar texture locked via exact `radar_rect_bounds` (zero swimming!)
        if let Some(tex_id) = pane_data.radar_texture {
            let dest_rect =
                radar_destination_rect(pane_rect, &state.camera, pane_data.radar_rect_bounds);
            pane_painter.image(tex_id, dest_rect, UV_FULL, Color32::WHITE);
        }

        // 3. Vector borders/highways/labels ON TOP of radar sweep (or embedded US Census states
        //    fallback when in raster/VectorOnly mode or while vector tiles stream in)
        if has_vector_tiles {
            draw_vector_basemap_overlay(
                &pane_painter,
                pane_rect,
                &state.camera,
                &vector_tiles,
                state.overlays.show_us_states,
                state.overlays.show_cities,
            );
        } else if state.overlays.show_us_states {
            draw_us_states(&pane_painter, pane_rect, &state.camera);
        }

        // 4. Geodesic range rings + site crosshair
        if state.overlays.show_range_rings {
            draw_range_rings(&pane_painter, pane_rect, &state.camera, site_lat, site_lon);
        }

        if let Some(field) = input.meso_contour_field {
            crate::meso_overlay::draw_meso_contours(
                &pane_painter,
                pane_rect,
                &state.camera,
                field,
                input.meso_contours,
            );
        }
        if !input.meso_barbs.is_empty() {
            crate::meso_overlay::draw_wind_barbs(
                &pane_painter,
                pane_rect,
                &state.camera,
                input.meso_barbs,
            );
        }

        // 5. NWS active warnings & watches
        if state.overlays.show_warnings {
            draw_nws_warnings(
                &pane_painter,
                pane_rect,
                &state.camera,
                input.alerts,
                state.selected_alert_id.as_deref(),
            );
        }

        // 6. Curated city labels (fallback when vector tile overlay labels aren't active)
        if !has_vector_tiles && state.overlays.show_cities {
            draw_cities(&pane_painter, pane_rect, &state.camera);
        }

        if state.overlays.show_rotation_tracks {
            draw_rotation_tracks(
                &pane_painter,
                pane_rect,
                &state.camera,
                input.rotation_tracks,
                state.current_frame_idx,
            );
        }

        // 7. Storm signature detection markers (TDS / MESO / HAIL 65+)
        if state.overlays.show_detections {
            draw_detections(&pane_painter, pane_rect, &state.camera, input.detections);
        }

        // 8. Interactive global radar site pins (returns hovered site ID if within 9 px)
        let hovered_site_id = if state.overlays.show_sites {
            draw_radar_sites(
                &pane_painter,
                pane_rect,
                &state.camera,
                &state.current_site_id,
                pane_hover_pos[pane_idx],
            )
        } else {
            None
        };

        if state.overlays.show_mping {
            draw_mping_reports(&pane_painter, resp, &state.camera, input.mping_reports);
        }
        if state.rhi_open
            && let Some(line) = state.rhi_line
        {
            draw_rhi_baseline(&pane_painter, pane_rect, &state.camera, line);
        }

        // 9. Great-circle distance & bearing ruler
        if state.ruler.start.is_some() {
            draw_ruler(&pane_painter, pane_rect, &state.camera, &state.ruler);
        }

        // 10. Synchronized crosshairs across ALL panes
        if let Some(hover_ll) = state.hover_lat_lon {
            draw_crosshair(&pane_painter, pane_rect, &state.camera, hover_ll);
        }

        // Contextual pointer cursor feedback
        if resp.dragged_by(PointerButton::Primary) {
            ctx.set_cursor_icon(
                if state.ruler.active || state.rhi_drawing || state.meso.sounding_click_mode {
                    CursorIcon::Crosshair
                } else {
                    CursorIcon::Grabbing
                },
            );
        } else if resp.hovered() {
            if state.ruler.active || state.rhi_drawing || state.meso.sounding_click_mode {
                ctx.set_cursor_icon(CursorIcon::Crosshair);
            } else if hovered_site_id.is_some() {
                ctx.set_cursor_icon(CursorIcon::PointingHand);
            }
        }

        // Single primary click on canvas (site switch, ruler point placement, or NWS alert selection)
        if !state.rhi_drawing && resp.clicked_by(PointerButton::Primary) && !resp.double_clicked() {
            state.active_pane = pane_idx;
            if let Some(pos) = resp.interact_pointer_pos() {
                let w = f64::from(pane_rect.width().max(1.0));
                let h = f64::from(pane_rect.height().max(1.0));
                let sx = f64::from(pos.x - pane_rect.left());
                let sy = f64::from(pos.y - pane_rect.top());
                let (lat, lon) = state.camera.screen_to_lat_lon(sx, sy, w, h);

                if state.meso.sounding_click_mode {
                    commands.push(UiCommand::ProbeSoundingAt(lat, lon));
                } else if state.ruler.active {
                    if state.ruler.start.is_none() || state.ruler.end.is_some() {
                        state.ruler.start = Some((lat, lon));
                        state.ruler.end = None;
                    } else {
                        state.ruler.end = Some((lat, lon));
                    }
                } else if let Some(site_id) = hovered_site_id {
                    commands.push(UiCommand::SelectSite(site_id));
                } else if state.overlays.show_warnings {
                    state.selected_alert_id = hit_test_alerts(input.alerts, lat, lon).map(|a| a.id);
                }
            }
        }

        // 11. Active pane cyan border highlight (subtle hairline border on inactive panes)
        let is_active = pane_idx == state.active_pane;
        if visible_count > 1 {
            let border = if is_active {
                Stroke::new(1.6, ACCENT_CYAN)
            } else {
                Stroke::new(1.0, BORDER_SUBTLE)
            };
            pane_painter.rect_stroke(pane_rect, 0.0, border, StrokeKind::Inside);
        } else {
            pane_painter.rect_stroke(
                pane_rect,
                0.0,
                Stroke::new(1.0, BORDER_SUBTLE),
                StrokeKind::Inside,
            );
        }

        // 12. Top-left floating product selector pill + tilt & Nyquist metadata
        draw_pane_header_pill(ui, pane_rect, pane_idx, is_active, &pane_data, state);

        // 13. Bottom-left floating RadarScope 256-step colorbar strip
        if state.overlays.show_colorbar && pane_rect.width() >= 170.0 && pane_rect.height() >= 90.0
        {
            let cb_w = (pane_rect.width() - 20.0).clamp(150.0, 290.0);
            let cb_h = 34.0;
            let cb_rect = Rect::from_min_size(
                pos2(pane_rect.left() + 10.0, pane_rect.bottom() - cb_h - 10.0),
                vec2(cb_w, cb_h),
            );
            ui.scope_builder(
                UiBuilder::new()
                    .max_rect(cb_rect)
                    .id_salt(("pane_colorbar", pane_idx)),
                |ui| {
                    ui.set_clip_rect(pane_rect);
                    let arwen_palette = input
                        .current_frame
                        .is_some_and(|frame| frame.is_arwen_model());
                    draw_colorbar_strip(
                        ui,
                        state.pane_products[pane_idx.min(3)],
                        arwen_palette,
                        cb_w,
                        cb_h,
                    );
                },
            );
        }

        // 14. Top-right floating multi-product Data Inspector on the active pane
        if is_active && let Some(ref probe) = active_probe {
            draw_cursor_inspector(&pane_painter, ui, pane_rect, probe);
        }
    }

    desired_sizes
}

/// Project the radar texture's rendered `ViewportBounds` into the current camera's screen `Rect`
/// so panning and zooming stay 100% geographically locked with zero swimming.
pub(crate) fn radar_destination_rect(
    pane_rect: Rect,
    camera: &MercatorCamera,
    rendered_bounds: Option<ViewportBounds>,
) -> Rect {
    let Some(rb) = rendered_bounds else {
        return pane_rect;
    };
    if !rb.mx_min.is_finite()
        || !rb.mx_max.is_finite()
        || !rb.my_min.is_finite()
        || !rb.my_max.is_finite()
        || rb.mx_max <= rb.mx_min
        || rb.my_max <= rb.my_min
    {
        return pane_rect;
    }

    let cur = rect_bounds(pane_rect, camera);
    let p0 = merc_to_screen(pane_rect, &cur, rb.mx_min, rb.my_min);
    let p1 = merc_to_screen(pane_rect, &cur, rb.mx_max, rb.my_max);
    Rect::from_min_max(p0, p1)
}

/// Top-left floating obsidian HUD capsule inside each pane:
/// Product selector with tilt or volume metadata.
fn draw_pane_header_pill(
    ui: &mut egui::Ui,
    pane_rect: Rect,
    pane_idx: usize,
    is_active: bool,
    pane_data: &PaneViewData,
    state: &mut UiState,
) {
    if pane_rect.width() < 120.0 || pane_rect.height() < 60.0 {
        return;
    }

    let margin = 10.0;
    let max_w = (pane_rect.width() - margin * 2.0).max(80.0);
    let pill_area = Rect::from_min_size(
        pos2(pane_rect.left() + margin, pane_rect.top() + margin),
        vec2(max_w, 34.0),
    );

    let slot = pane_idx.min(state.pane_products.len() - 1);
    let current_product = state.pane_products[slot];
    let tilt_deg = pane_data.sweep_tilt_deg.unwrap_or(state.target_tilt_deg);

    // Inline 12-product pills when the pane is wide enough (Single / wide Dual); dropdown when compact (Quad)
    let use_inline_pills = pane_rect.width() >= 670.0;

    let border_col = if is_active {
        Color32::from_rgba_unmultiplied(ACCENT_CYAN.r(), ACCENT_CYAN.g(), ACCENT_CYAN.b(), 165)
    } else {
        BORDER_SUBTLE
    };

    ui.scope_builder(
        UiBuilder::new()
            .max_rect(pill_area)
            .id_salt(("pane_header_hud", pane_idx)),
        |ui| {
            ui.set_clip_rect(pane_rect);
            Frame::new()
                .fill(Color32::from_rgba_unmultiplied(
                    BG_PANEL.r(),
                    BG_PANEL.g(),
                    BG_PANEL.b(),
                    232,
                ))
                .stroke(Stroke::new(1.0, border_col))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;

                        if use_inline_pills {
                            for &prod in Product::ALL {
                                let selected = prod == current_product;
                                let btn_fill = if selected { BG_ACTIVE } else { BG_SURFACE };
                                let btn_stroke = if selected {
                                    Stroke::new(1.0, ACCENT_CYAN)
                                } else {
                                    Stroke::new(1.0, Color32::TRANSPARENT)
                                };
                                let fg = if selected { ACCENT_CYAN } else { TEXT_MUTED };
                                let resp = ui
                                    .add(
                                        Button::new(
                                            RichText::new(prod.short_code())
                                                .font(FontId::monospace(10.5))
                                                .strong()
                                                .color(fg),
                                        )
                                        .fill(btn_fill)
                                        .stroke(btn_stroke)
                                        .corner_radius(CornerRadius::same(4))
                                        .min_size(vec2(30.0, 20.0)),
                                    )
                                    .on_hover_text(prod.display_name());
                                if resp.clicked() {
                                    state.pane_products[slot] = prod;
                                    state.active_pane = pane_idx;
                                }
                            }
                        } else {
                            let mut selected_prod = current_product;
                            ComboBox::from_id_salt(("pane_prod_combo", pane_idx))
                                .width(64.0)
                                .selected_text(
                                    RichText::new(selected_prod.short_code())
                                        .font(FontId::monospace(11.0))
                                        .strong()
                                        .color(ACCENT_CYAN),
                                )
                                .show_ui(ui, |ui| {
                                    for &prod in Product::ALL {
                                        let label = format!(
                                            "{:<4} {}",
                                            prod.short_code(),
                                            prod.display_name()
                                        );
                                        if ui
                                            .selectable_value(&mut selected_prod, prod, label)
                                            .clicked()
                                        {
                                            state.active_pane = pane_idx;
                                        }
                                    }
                                });
                            if selected_prod != current_product {
                                state.pane_products[slot] = selected_prod;
                                state.active_pane = pane_idx;
                            }
                        }

                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(if current_product.is_multi_tilt_derived() {
                                "All tilts".to_owned()
                            } else {
                                format!("{tilt_deg:.1}°")
                            })
                            .font(FontId::monospace(10.5))
                            .strong()
                            .color(TEXT_PRIMARY),
                        );

                        if let Some(nyq) = pane_data.sweep_nyquist_mps
                            && nyq > 0.1
                            && (current_product.is_velocity()
                                || current_product == Product::AzimuthalShear)
                        {
                            ui.label(
                                RichText::new(format!("±{nyq:.0}"))
                                    .font(FontId::monospace(9.5))
                                    .color(TEXT_MUTED),
                            )
                            .on_hover_text(format!("Nyquist velocity: ±{nyq:.1} m/s"));
                        }
                    });
                });
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pane_layout_rects_partition_cleanly_without_overlap() {
        let total = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 800.0));

        let single = compute_pane_rects(total, PaneLayout::Single);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], total);

        let dual = compute_pane_rects(total, PaneLayout::Dual);
        assert_eq!(dual.len(), 2);
        assert!(!dual[0].intersects(dual[1]));
        assert!((dual[0].width() - dual[1].width()).abs() < 1.0);
        assert!((dual[1].left() - dual[0].right() - PANE_DIVIDER_PX).abs() < 1e-3);

        let quad = compute_pane_rects(total, PaneLayout::Quad);
        assert_eq!(quad.len(), 4);
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(
                    !quad[i].intersects(quad[j]),
                    "quad panes {i} and {j} overlap"
                );
            }
        }
    }

    #[test]
    fn radar_destination_rect_locks_to_camera_without_swim() {
        let pane = Rect::from_min_size(pos2(50.0, 40.0), vec2(800.0, 600.0));
        let mut cam = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 7.5,
        };
        let rendered_bounds = rect_bounds(pane, &cam);

        // Unmoved camera: destination rect must match pane rect exactly
        let r0 = radar_destination_rect(pane, &cam, Some(rendered_bounds));
        assert!((r0.left() - pane.left()).abs() < 0.05);
        assert!((r0.top() - pane.top()).abs() < 0.05);
        assert!((r0.right() - pane.right()).abs() < 0.05);
        assert!((r0.bottom() - pane.bottom()).abs() < 0.05);

        // Pan camera right by +120 px, down by +60 px: rendered radar rect must shift by exact (+120, +60)
        cam.pan_by_pixels(120.0, 60.0);
        let r1 = radar_destination_rect(pane, &cam, Some(rendered_bounds));
        assert!((r1.left() - (pane.left() + 120.0)).abs() < 0.5);
        assert!((r1.top() - (pane.top() + 60.0)).abs() < 0.5);
        assert!((r1.width() - pane.width()).abs() < 0.5);
        assert!((r1.height() - pane.height()).abs() < 0.5);
    }
}
