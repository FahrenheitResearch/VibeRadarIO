//! Synchronized 1 / 2 / 4-pane RadarScope Pro slippy-map viewport, LRU GPU basemap tile
//! texture cache, zero-swim radar compositing, vector overlays, and mouse/touch interaction.

use std::collections::HashMap;

use egui::emath::GuiRounding;
use egui::text::{LayoutJob, TextFormat, TextWrapping};
use egui::{
    Button, Color32, ColorImage, ComboBox, CursorIcon, FontId, Frame, Margin, PointerButton, Pos2,
    Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, UiBuilder, Vec2,
    pos2, vec2,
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
use crate::state::{CompareMode, PaneLayout, UiCommand, UiState};
use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_TOR, BG_ACTIVE, BG_CANVAS, BG_PANEL,
    BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, draw_bevel_rect,
};

const MAX_GPU_TILE_TEXTURES: usize = 320;
const PANE_DIVIDER_PX: f32 = 2.0;
const SWIPE_GRIP_SIZE: Vec2 = vec2(108.0, 26.0);
const COMPARE_HEADER_BOTTOM: f32 = 38.0;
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
    pub obs_frame: Option<&'a CompactFrame>,
    pub sim_frame: Option<&'a CompactFrame>,
    pub compare_delta_min: Option<f64>,
    pub obs_count: usize,
    pub sim_count: usize,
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

fn map_rects(rect: Rect, state: &UiState) -> Vec<Rect> {
    let layout = match state.compare_mode {
        CompareMode::Off => state.layout,
        CompareMode::SideBySide => PaneLayout::Dual,
        CompareMode::Swipe => PaneLayout::Single,
    };
    compute_pane_rects(rect, layout)
}

pub fn pane_sizes(rect: Rect, state: &UiState) -> Vec<(usize, (u32, u32))> {
    let maps = map_rects(rect, state);
    (0..state.pane_count())
        .map(|idx| {
            let r = maps.get(idx).unwrap_or(&maps[0]);
            (
                idx,
                (
                    r.width().round().max(1.0) as u32,
                    r.height().round().max(1.0) as u32,
                ),
            )
        })
        .collect()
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

    let swipe = state.compare_mode == CompareMode::Swipe;
    state.compare_swipe_pos = state.compare_swipe_pos.clamp(0.05, 0.95);
    let mut split_x = total_rect.left() + total_rect.width() * state.compare_swipe_pos;
    let pane_rects = map_rects(total_rect, state);
    let visible_count = pane_rects.len();
    if state.active_pane >= state.pane_count() {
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

    // Pass 1: Process canvas pointer interactions across panes so shared camera & hover_lat_lon
    // are 100% synchronized across ALL panes on this exact frame!
    let mut pane_responses = Vec::with_capacity(visible_count);
    let mut any_pane_hovered = false;
    let mut pane_hover_pos: [Option<Pos2>; 4] = [None; 4];

    for (pane_idx, &pane_rect) in pane_rects.iter().enumerate() {
        let pane_id = ui.id().with(("rs_viewport_pane", pane_idx));
        let resp = ui.interact(pane_rect, pane_id, Sense::click_and_drag());
        // Register after the canvas so the divider wins hit-testing and captures
        // the whole drag, including motion outside its initial 28-point strip.
        if swipe {
            let strip = Rect::from_center_size(
                pos2(split_x, pane_rect.center().y),
                vec2(28.0, pane_rect.height()),
            );
            let grip = swipe_grip_rect(pane_rect, split_x);
            let handle = ui
                .interact(strip, ui.id().with("compare_divider"), Sense::drag())
                .union(ui.interact(grip, ui.id().with("compare_grip"), Sense::drag()))
                .on_hover_cursor(CursorIcon::ResizeHorizontal);
            if handle.dragged_by(PointerButton::Primary)
                || handle.drag_stopped_by(PointerButton::Primary)
            {
                if let Some(pos) = ui.ctx().pointer_interact_pos() {
                    state.compare_swipe_pos =
                        ((pos.x - pane_rect.left()) / pane_rect.width()).clamp(0.05, 0.95);
                    split_x = pane_rect.left() + pane_rect.width() * state.compare_swipe_pos;
                }
                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                pane_responses.push(resp);
                continue;
            }
        }
        let target = if swipe {
            usize::from(resp.interact_pointer_pos().is_some_and(|p| p.x >= split_x))
        } else {
            pane_idx
        };

        let w = f64::from(pane_rect.width().max(1.0));
        let h = f64::from(pane_rect.height().max(1.0));

        if (resp.hovered() || resp.dragged())
            && let Some(pos) = resp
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

        if state.rhi_drawing {
            let released = resp.drag_stopped_by(PointerButton::Primary);
            if resp.dragged_by(PointerButton::Primary) || released {
                state.active_pane = target;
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
            state.active_pane = target;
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
            state.active_pane = target;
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
            state.active_pane = target;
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

    let hovered_side = if swipe {
        usize::from(pane_hover_pos[0].is_some_and(|p| p.x >= split_x))
    } else {
        pane_hover_pos
            .iter()
            .position(Option::is_some)
            .unwrap_or(state.active_pane)
    };
    let compare_frames = [input.obs_frame, input.sim_frame];
    let probe_frame = if state.comparing() {
        compare_frames[hovered_side]
    } else {
        input.current_frame
    };
    let active_probe = if state.overlays.show_inspector {
        state.hover_lat_lon.and_then(|(lat, lon)| {
            probe_frame
                .map(|frame| frame.probe(lat, lon, state.target_tilt_deg, state.storm_motion))
        })
    } else {
        None
    };

    // Pass 2: Paint every pane in exact RadarScope layering order + handle site/warning click targets
    let ctx = ui.ctx().clone();
    let mut left = total_rect;
    left.max.x = split_x;
    let mut right = total_rect;
    right.min.x = split_x;
    let mut inspector_area = None;

    for (pane_idx, &pane_rect) in pane_rects.iter().enumerate() {
        let resp = &pane_responses[pane_idx];
        let data_for = |pane_idx: usize| {
            input
                .panes
                .iter()
                .find(|p| p.pane_index == pane_idx)
                .copied()
                .unwrap_or(PaneViewData {
                    pane_index: pane_idx,
                    product: state.pane_product(pane_idx),
                    radar_texture: None,
                    radar_rect_bounds: None,
                    sweep_tilt_deg: None,
                    sweep_nyquist_mps: None,
                })
        };
        let pane_data = data_for(pane_idx);
        let show_meso = state.meso.enabled && (!state.comparing() || swipe || pane_idx == 1);
        let meso_painter = ui
            .painter()
            .with_clip_rect(if swipe { right } else { pane_rect });
        let plot_only = show_meso && state.meso.plot_only && input.meso_fill.is_some();
        let (site_lat, site_lon) = if state.comparing() {
            compare_frames[pane_idx]
                .map(|f| (f.site_lat, f.site_lon))
                .unwrap_or(input.site_lat_lon)
        } else {
            input.site_lat_lon
        };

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

        if show_meso && let Some((texture, bounds)) = input.meso_fill {
            let dest = radar_destination_rect(pane_rect, &state.camera, Some(bounds));
            meso_painter.image(texture, dest, UV_FULL, Color32::WHITE);
        }

        // 2. Polar-to-Mercator radar texture locked via exact `radar_rect_bounds` (zero swimming!)
        let draw_radar = |data: PaneViewData, clip: Rect| {
            if let Some(tex_id) = data.radar_texture {
                let dest = radar_destination_rect(pane_rect, &state.camera, data.radar_rect_bounds);
                pane_painter
                    .with_clip_rect(clip)
                    .image(tex_id, dest, UV_FULL, Color32::WHITE);
            }
        };
        if swipe {
            draw_radar(pane_data, left);
            if !plot_only {
                draw_radar(data_for(1), right);
            }
        } else if !plot_only {
            draw_radar(pane_data, pane_rect);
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

        if show_meso && let Some(field) = input.meso_contour_field {
            crate::meso_overlay::draw_meso_contours(
                &meso_painter,
                pane_rect,
                &state.camera,
                field,
                input.meso_contours,
            );
        }
        if show_meso && !input.meso_barbs.is_empty() {
            crate::meso_overlay::draw_wind_barbs(
                &meso_painter,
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

        // Track and detection data belong to the timeline frame only.
        let timeline_side = usize::from(input.sim_frame.is_some());
        let show_signatures = !state.comparing() || swipe || pane_idx == timeline_side;
        let signature_painter = pane_painter.with_clip_rect(if swipe {
            [left, right][timeline_side]
        } else {
            pane_rect
        });
        if show_signatures && state.overlays.show_rotation_tracks {
            draw_rotation_tracks(
                &signature_painter,
                pane_rect,
                &state.camera,
                input.rotation_tracks,
                state.current_frame_idx,
            );
        }

        // 7. Storm signature detection markers (TDS / MESO / HAIL 65+)
        if show_signatures && state.overlays.show_detections {
            draw_detections(
                &signature_painter,
                pane_rect,
                &state.camera,
                input.detections,
            );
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
            state.active_pane = if swipe { hovered_side } else { pane_idx };
            if let Some(pos) = resp.interact_pointer_pos() {
                let w = f64::from(pane_rect.width().max(1.0));
                let h = f64::from(pane_rect.height().max(1.0));
                let sx = f64::from(pos.x - pane_rect.left());
                let sy = f64::from(pos.y - pane_rect.top());
                let (lat, lon) = state.camera.screen_to_lat_lon(sx, sy, w, h);

                if state.meso.sounding_click_mode {
                    if !state.comparing() || hovered_side == 1 {
                        commands.push(UiCommand::ProbeSoundingAt(lat, lon));
                    }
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

        if swipe {
            draw_divider(&pane_painter, total_rect, split_x);
        }
        if state.comparing() {
            let sides = if swipe { 0..2 } else { pane_idx..pane_idx + 1 };
            for side in sides {
                // Keep badges and legends anchored to the viewport corners as
                // the curtain moves. Only the missing-data prompt follows it.
                let hud = if swipe {
                    let mut area = pane_rect;
                    if side == 0 {
                        area.max.x = pane_rect.center().x;
                    } else {
                        area.min.x = pane_rect.center().x;
                    }
                    area
                } else {
                    pane_rect
                };
                draw_compare_header(ui, hud, side, input, state);
                if compare_frames[side].is_none() {
                    let area = if swipe {
                        [left, right][side]
                    } else {
                        pane_rect
                    };
                    let grip = swipe.then(|| swipe_grip_rect(pane_rect, split_x));
                    draw_missing_prompt(ui, area, side, grip, state, commands);
                }
                draw_legends(ui, hud, side, state, input, side == 1 && plot_only);
            }
        } else {
            draw_pane_header(ui, pane_rect, pane_idx, is_active, &pane_data, state);
            draw_legends(ui, pane_rect, pane_idx, state, input, plot_only);
        }

        let inspect = if state.comparing() {
            swipe || pane_idx == hovered_side
        } else {
            is_active
        };
        if inspect {
            inspector_area = Some(pane_rect);
        }
    }

    // One shared readout across both panes, above the map and below both selectors.
    let mut inspector_top = total_rect.top();
    if state.comparing() {
        inspector_top += COMPARE_HEADER_BOTTOM + 2.0;
        if let Some(rep) = &state.verify_report {
            let mut area = total_rect.shrink2(vec2(8.0, 0.0));
            area.min.y = inspector_top + 2.0;
            if swipe {
                area.max.y = swipe_grip_rect(total_rect, split_x).top() - 4.0;
            }
            if compare_frames.iter().any(Option::is_none) {
                // Missing-data buttons can sit immediately above the grip.
                area.max.y = area
                    .bottom()
                    .min(total_rect.center().y - if swipe { 66.0 } else { 28.0 });
            }
            if let Some(strip) = draw_verification_strip(ui.painter(), area, rep) {
                inspector_top = strip.bottom();
            }
        }
    }
    if let (Some(mut area), Some(probe)) = (inspector_area, active_probe.as_ref()) {
        area.min.y = area.top().max(inspector_top);
        draw_cursor_inspector(&ui.painter_at(area), ui, area, probe);
    }

    pane_sizes(total_rect, state)
}

fn verification_color(score: f32) -> Color32 {
    if score >= 0.50 {
        ACCENT_PHOSPHOR
    } else if score >= 0.25 {
        ACCENT_AMBER
    } else {
        ACCENT_WARN_TOR
    }
}

fn draw_verification_strip(
    painter: &egui::Painter,
    area: Rect,
    rep: &rs_arwen::storm_verify::PairVerificationReport,
) -> Option<Rect> {
    let scores = rep.scores_35dbz;
    let fss25 = rep.fss_35dbz_25km.fss;
    let layout = |separator: &str| {
        let mut job = LayoutJob::default();
        let mut append = |text: &str, color| {
            job.append(
                text,
                0.0,
                TextFormat::simple(FontId::monospace(11.0), color),
            );
        };
        append("OBS | SIM VERIFY | ", ACCENT_CYAN);
        append(
            &format!("CSI35 {:.2}", scores.csi),
            verification_color(scores.csi),
        );
        append(
            &format!(" | POD {:.2} | FAR {:.2}", scores.pod, scores.far),
            TEXT_PRIMARY,
        );
        append(separator, TEXT_MUTED);
        append(
            &format!("FSS 10/25/50km {:.2}/", rep.fss_35dbz_10km.fss),
            TEXT_PRIMARY,
        );
        append(&format!("{fss25:.2}"), verification_color(fss25));
        append(
            &format!(
                "/{:.2} | RMSE {:.1}dBZ | r {:.2} | Δt {:+.1}m",
                rep.fss_35dbz_50km.fss, rep.dbz_rmse, rep.pearson_r, rep.delta_minutes
            ),
            TEXT_PRIMARY,
        );
        painter.layout_job(job)
    };
    let padding = vec2(12.0, 6.0);
    let mut galley = layout(" | ");
    if galley.size().x + padding.x > area.width() {
        galley = layout("\n");
    }
    let size = galley.size() + padding;
    if size.x > area.width() || size.y > area.height() {
        return None;
    }
    let scale = painter.pixels_per_point();
    let rect = Rect::from_min_size(area.center_top() - vec2(size.x * 0.5, 0.0), size)
        .round_to_pixels(scale);
    draw_bevel_rect(painter, rect, BG_CANVAS, true);
    painter.galley(
        (rect.min + padding * 0.5).round_to_pixels(scale),
        galley,
        TEXT_PRIMARY,
    );
    Some(rect)
}

fn swipe_grip_rect(area: Rect, split_x: f32) -> Rect {
    // Keep the entire grip reachable at either end of the curtain's travel.
    let travel = (area.width() - SWIPE_GRIP_SIZE.x).max(0.0) * 0.5;
    let mut center = area.center();
    center.x = split_x.clamp(center.x - travel, center.x + travel);
    Rect::from_center_size(center, SWIPE_GRIP_SIZE.min(area.size()))
}

fn draw_divider(painter: &egui::Painter, total_rect: Rect, split_x: f32) {
    let scale = painter.pixels_per_point();
    painter.vline(
        split_x.round_to_pixel_center(scale),
        total_rect.y_range(),
        Stroke::new(1.0 / scale, ACCENT_CYAN),
    );

    let grip = swipe_grip_rect(total_rect, split_x);
    draw_bevel_rect(painter, grip, BG_SURFACE, false);
    let mut label = LayoutJob::default();
    for (text, color) in [
        ("OBS <", ACCENT_PHOSPHOR),
        (" | ", ACCENT_CYAN),
        ("> SIM", ACCENT_AMBER),
    ] {
        label.append(
            text,
            0.0,
            TextFormat::simple(FontId::monospace(12.0), color),
        );
    }
    let galley = painter.layout_job(label);
    let pos = (grip.center() - galley.size() * 0.5).round_to_pixels(scale);
    painter
        .with_clip_rect(grip)
        .galley(pos, galley, ACCENT_CYAN);
}

fn draw_header_bevel(painter: &egui::Painter, rect: Rect, active: bool) {
    draw_bevel_rect(painter, rect, Color32::TRANSPARENT, false);
    if active {
        let mut stripe = rect.shrink(2.0);
        stripe.set_width(2.0);
        painter.rect_filled(
            stripe.round_to_pixels(painter.pixels_per_point()),
            0,
            ACCENT_CYAN,
        );
    }
}

fn compare_accent(side: usize) -> Color32 {
    if side == 0 {
        ACCENT_PHOSPHOR
    } else {
        ACCENT_AMBER
    }
}

fn draw_compare_header(
    ui: &mut egui::Ui,
    area: Rect,
    side: usize,
    input: &PaneRenderInput<'_>,
    state: &mut UiState,
) {
    use Product::*;
    if area.width() < 145.0 || area.height() < 60.0 {
        return;
    }
    let sim = side == 1;
    let frame = if sim {
        input.sim_frame
    } else {
        input.obs_frame
    };
    let time = frame.map_or_else(
        || "--:--Z".into(),
        |f| f.timestamp_utc.format("%H:%MZ").to_string(),
    );
    let (label, products, count): (_, &[Product], _) = if sim {
        let delta = input
            .compare_delta_min
            .map_or_else(String::new, |d| format!(" · Δ{d:+.0}m"));
        (
            format!("SIM · ArWen · {time}{delta}"),
            &[
                CompositeReflectivity,
                Reflectivity,
                Velocity,
                EchoTops,
                Vil,
                Mesh,
            ],
            input.sim_count,
        )
    } else {
        let site = frame.map_or("NEXRAD", |f| f.site_id.as_str());
        (
            format!("OBS · {site} · {time}"),
            &[
                Reflectivity,
                Velocity,
                CorrelationCoefficient,
                DifferentialReflectivity,
                CompositeReflectivity,
            ],
            input.obs_count,
        )
    };
    let accent = compare_accent(side);
    // Reserve the selector and padding before fitting the telemetry in narrow panes.
    let combo_size = vec2(64.0, 22.0);
    let combo_offset = combo_size.x + 5.0;
    let label_start = 9.0;
    let reserved = label_start + 7.0 + combo_offset;
    let max_width = area.width() - 16.0;
    let mut job = LayoutJob::simple_singleline(label, FontId::monospace(12.0), accent);
    job.wrap = TextWrapping::truncate_at_width(max_width - reserved);
    let galley = ui.painter().layout_job(job);
    let width = (galley.size().x.ceil() + reserved).min(max_width);
    let right = sim && state.compare_mode == CompareMode::Swipe;
    let x = if right {
        area.right() - 8.0 - width
    } else {
        area.left() + 8.0
    };
    let rect = Rect::from_min_size(
        pos2(x, area.top() + 8.0),
        vec2(width, COMPARE_HEADER_BOTTOM - 8.0),
    );
    ui.painter().rect_filled(rect, 0, BG_PANEL);
    draw_header_bevel(ui.painter(), rect, state.active_pane == side);
    let combo_rect = Rect::from_min_size(
        pos2(rect.right() - combo_offset, rect.top() + 4.0),
        combo_size,
    );
    let mut text_rect = rect.shrink(4.0);
    text_rect.min.x = rect.left() + label_start;
    text_rect.max.x = combo_rect.left() - 5.0;
    let text_pos = pos2(text_rect.left(), rect.center().y - galley.size().y * 0.5)
        .round_to_pixels(ui.painter().pixels_per_point());
    let badge = ui
        .interact(
            text_rect,
            ui.id().with(("compare_label", side)),
            Sense::click(),
        )
        .on_hover_ui(|ui| {
            if galley.elided {
                ui.label(RichText::new(galley.text()).monospace().color(accent));
            }
            if let Some(f) = frame {
                ui.label(format!(
                    "{} · {} UTC",
                    f.site_id,
                    f.timestamp_utc.format("%Y-%m-%d %H:%M:%S")
                ));
            }
            ui.label(format!("{count} scans loaded"));
        });
    if badge.clicked() {
        state.active_pane = side;
    }
    ui.painter()
        .with_clip_rect(text_rect)
        .galley(text_pos, galley, accent);

    let mut child = ui.new_child(
        UiBuilder::new()
            .id_salt(("compare_product", side))
            .layout(egui::Layout::left_to_right(egui::Align::Center))
            .max_rect(combo_rect),
    );
    let selected = state.pane_product(side);
    let combo = ComboBox::from_id_salt("product")
        .width(combo_size.x)
        .selected_text(
            RichText::new(selected.short_code())
                .monospace()
                .color(accent),
        )
        .show_ui(&mut child, |ui| {
            for &product in products {
                if ui
                    .selectable_label(
                        product == selected,
                        RichText::new(product.short_code()).monospace(),
                    )
                    .on_hover_text(product.display_name())
                    .clicked()
                {
                    state.active_pane = side;
                    state.set_active_product(product);
                }
            }
        });
    draw_bevel_rect(
        ui.painter(),
        combo.response.rect,
        Color32::TRANSPARENT,
        true,
    );
}

fn draw_missing_prompt(
    ui: &mut egui::Ui,
    area: Rect,
    side: usize,
    grip: Option<Rect>,
    state: &mut UiState,
    commands: &mut Vec<UiCommand>,
) {
    if area.width() < 170.0 || area.height() < 140.0 {
        return;
    }
    let (reason, action) = if side == 0 {
        ("No matching OBS radar", "Fetch Matching NEXRAD")
    } else {
        ("No ArWen frames yet", "Open ArWen Studio")
    };
    let mut rect = Rect::from_center_size(area.center(), vec2(166.0, 48.0));
    // Fit the action between the header and the grip on narrow curtains.
    if let Some(grip) = grip.filter(|g| g.expand(4.0).intersects(rect)) {
        rect.max.y = grip.top() - 2.0;
        rect.min.y = (rect.bottom() - 48.0).max(area.top() + 40.0);
    }
    let label = if rect.height() < 36.0 {
        action.to_owned()
    } else {
        format!("{reason}\n{action}")
    };
    let prompt = ui
        .put(
            rect,
            Button::new(
                RichText::new(label)
                    .monospace()
                    .size(12.0)
                    .color(compare_accent(side)),
            )
            .small()
            .fill(BG_PANEL)
            .stroke(Stroke::NONE)
            .corner_radius(1),
        )
        .on_hover_text(reason);
    draw_bevel_rect(
        ui.painter(),
        prompt.rect,
        Color32::TRANSPARENT,
        prompt.is_pointer_button_down_on(),
    );
    if prompt.clicked() {
        if side == 0 {
            commands.push(UiCommand::FetchMatchingObsForSim);
        } else {
            state.arwen_modal_open = true;
        }
    }
}

fn draw_legends(
    ui: &mut egui::Ui,
    area: Rect,
    idx: usize,
    state: &UiState,
    input: &PaneRenderInput<'_>,
    plot_only: bool,
) {
    if !state.overlays.show_colorbar || area.width() < 170.0 || area.height() < 90.0 {
        return;
    }
    let sim = state.comparing() && idx == 1;
    let swipe_right = sim && state.compare_mode == CompareMode::Swipe;
    let field = state
        .meso
        .fill_field
        .filter(|_| state.meso.enabled && input.meso_fill.is_some() && (!state.comparing() || sim));
    let both = !plot_only && field.is_some();
    let stack = both && (area.width() < 340.0 || swipe_right);
    let w = if both && !stack {
        ((area.width() - 30.0) / 2.0).min(290.0)
    } else {
        (area.width() - 20.0).min(290.0)
    };
    let h = 34.0;
    let mut strip = |field: Option<rs_core::MesoField>| {
        let right = swipe_right || (both && field.is_some());
        let x = if right {
            area.right() - w - 10.0
        } else {
            area.left() + 10.0
        };
        let y = area.bottom()
            - h
            - 10.0
            - if stack && field.is_some() {
                h + 4.0
            } else {
                0.0
            };
        let rect = Rect::from_min_size(pos2(x, y), vec2(w, h));
        let mut child = ui.new_child(UiBuilder::new().max_rect(rect).id_salt((
            "legend",
            idx,
            field.is_some(),
        )));
        child.shrink_clip_rect(area);
        if let Some(field) = field {
            crate::colorbar::draw_meso_colorbar_strip(&mut child, field, w, h);
        } else {
            let arwen = sim
                || (!state.comparing()
                    && input
                        .current_frame
                        .is_some_and(CompactFrame::is_arwen_model));
            draw_colorbar_strip(&mut child, state.pane_product(idx), arwen, w, h);
        }
    };
    if !plot_only {
        strip(None);
    }
    if field.is_some() {
        strip(field);
    }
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

/// Beveled product selector with tilt or volume metadata.
fn draw_pane_header(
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
    let header_area = Rect::from_min_size(
        pos2(pane_rect.left() + margin, pane_rect.top() + margin),
        vec2(max_w, 34.0),
    );

    let slot = pane_idx.min(state.pane_products.len() - 1);
    let current_product = state.pane_products[slot];
    let tilt_deg = pane_data.sweep_tilt_deg.unwrap_or(state.target_tilt_deg);

    let use_inline_buttons = pane_rect.width() >= 670.0;

    ui.scope_builder(
        UiBuilder::new()
            .max_rect(header_area)
            .id_salt(("pane_header_hud", pane_idx)),
        |ui| {
            ui.set_clip_rect(pane_rect);
            let header = Frame::new()
                .fill(BG_PANEL)
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;

                        if use_inline_buttons {
                            for &prod in Product::ALL {
                                let selected = prod == current_product;
                                let btn_fill = if selected { BG_ACTIVE } else { BG_SURFACE };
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
                                        .stroke(Stroke::NONE)
                                        .corner_radius(1)
                                        .min_size(vec2(30.0, 20.0)),
                                    )
                                    .on_hover_text(prod.display_name());
                                draw_bevel_rect(
                                    ui.painter(),
                                    resp.rect,
                                    Color32::TRANSPARENT,
                                    selected || resp.is_pointer_button_down_on(),
                                );
                                if resp.clicked() {
                                    state.pane_products[slot] = prod;
                                    state.active_pane = pane_idx;
                                }
                            }
                        } else {
                            let mut selected_prod = current_product;
                            let combo = ComboBox::from_id_salt(("pane_prod_combo", pane_idx))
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
                            draw_bevel_rect(
                                ui.painter(),
                                combo.response.rect,
                                Color32::TRANSPARENT,
                                true,
                            );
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
            draw_header_bevel(ui.painter(), header.response.rect, is_active);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_strip_fits_below_headers_and_highlights_independent_scores() {
        use rs_arwen::storm_verify::{ContingencyScores, FssScore, PairVerificationReport};
        let ctx = egui::Context::default();
        let rep = PairVerificationReport {
            scores_35dbz: ContingencyScores {
                csi: 0.50,
                pod: 0.75,
                far: 0.10,
                ..Default::default()
            },
            fss_35dbz_25km: FssScore {
                fss: 0.25,
                ..Default::default()
            },
            dbz_rmse: 3.2,
            pearson_r: 0.84,
            delta_minutes: -2.5,
            ..Default::default()
        };
        assert_eq!(verification_color(0.24), ACCENT_WARN_TOR);
        for width in [540.0, 960.0] {
            let area = Rect::from_min_size(pos2(8.0, 42.0), vec2(width, 80.0));
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                let strip = draw_verification_strip(ui.painter(), area, &rep).unwrap();
                assert!(area.contains_rect(strip));
                assert!((strip.center().x - area.center().x).abs() <= 0.5);
            });
            let text = output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some(&t.galley),
                    _ => None,
                })
                .unwrap();
            assert_eq!(text.rows.len(), if width == 540.0 { 2 } else { 1 });
            assert_eq!(
                text.text().replace('\n', " | "),
                "OBS | SIM VERIFY | CSI35 0.50 | POD 0.75 | FAR 0.10 | FSS 10/25/50km 0.00/0.25/0.00 | RMSE 3.2dBZ | r 0.84 | Δt -2.5m"
            );
            for (value, color) in [("CSI35 0.50", ACCENT_PHOSPHOR), ("0.25", ACCENT_AMBER)] {
                assert!(
                    text.job
                        .sections
                        .iter()
                        .any(|section| &text.text()[section.byte_range.clone()] == value
                            && section.format.color == color)
                );
            }
        }
    }

    #[test]
    fn swipe_divider_is_one_device_pixel_and_grip_stays_on_screen() {
        let ctx = egui::Context::default();
        let area = Rect::from_min_size(pos2(10.0, 12.0), vec2(400.0, 240.0));
        for scale in [1.0, 1.5, 2.0] {
            ctx.set_pixels_per_point(scale);
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_divider(ui.painter(), area, 30.1);
            });
            let line = egui::Shape::vline(
                30.0 + 0.5 / scale,
                area.y_range(),
                (1.0 / scale, ACCENT_CYAN),
            );
            assert!(output.shapes.iter().any(|s| s.shape == line));
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                egui::Shape::Text(t) if t.galley.text() == "OBS < | > SIM"
                    && t.galley.size().x <= s.clip_rect.width()
                    && area.contains_rect(s.clip_rect)
            )));
        }
        for x in [30.0, 210.0, 390.0] {
            let grip = swipe_grip_rect(area, x);
            assert!(area.contains_rect(grip));
            assert!(grip.contains(pos2(x, area.center().y)));
        }
    }

    #[test]
    fn missing_data_action_clears_the_grip_on_narrow_curtains() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut state = UiState {
            compare_mode: CompareMode::Swipe,
            ..Default::default()
        };
        for height in [140.0, 240.0] {
            let area = Rect::from_min_size(Pos2::ZERO, vec2(180.0, height));
            let grip = Rect::from_center_size(area.right_center(), SWIPE_GRIP_SIZE);
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_missing_prompt(ui, area, 0, Some(grip), &mut state, &mut Vec::new());
            });
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                egui::Shape::Rect(r) if r.fill == BG_PANEL
                    && r.rect.top() > 38.0 && !r.rect.intersects(grip)
            )));
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                egui::Shape::Text(t) if t.galley.text().contains("Fetch Matching NEXRAD")
            )));
        }
    }

    #[test]
    fn comparison_clips_radar_and_model_layers_and_owns_divider_drags() {
        use egui::{Event, TextureId, epaint::Shape};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 540.0));
        let mut state = UiState {
            layout: PaneLayout::Quad,
            ..Default::default()
        };
        state.overlays.show_basemap = false;
        state.overlays.show_colorbar = true;
        state.meso.enabled = true;
        state.meso.fill_field = Some(rs_core::MesoField::Temp2m);
        let mut cache = TileTextureCache::new();
        let folder = rs_ingest::default_cache_dir().join("tiles");
        let tiles = TileManager::new(folder.clone());
        let vectors = VectorTileManager::new(folder);
        let frame = CompactFrame {
            id: 1,
            site_id: "KTLX".into(),
            site_lat: 35.33,
            site_lon: -97.28,
            site_elev_m: 370.0,
            timestamp_utc: "2024-05-21T18:00:00Z".parse().unwrap(),
            source_label: "AWS".into(),
            vcp: None,
            sweeps: vec![],
        };
        let sim = CompactFrame {
            id: 2,
            source_label: "ArWen".into(),
            timestamp_utc: frame.timestamp_utc + chrono::Duration::minutes(2),
            ..frame.clone()
        };
        let panes = [0, 1].map(|idx| PaneViewData {
            pane_index: idx,
            product: Product::Reflectivity,
            radar_texture: Some(TextureId::User(idx as u64)),
            radar_rect_bounds: None,
            sweep_tilt_deg: None,
            sweep_nyquist_mps: None,
        });
        let mut tick = |state: &mut UiState, events| {
            let raw = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut sizes = Vec::new();
            let out = ctx.run_ui(raw, |ui| {
                let input = PaneRenderInput {
                    panes: &panes,
                    meso_fill: Some((TextureId::User(2), state.camera.viewport_bounds(960., 540.))),
                    meso_contours: &[],
                    meso_contour_field: None,
                    meso_barbs: &[],
                    basemap_style: BasemapStyle::VectorOnly,
                    tile_manager: &tiles,
                    vector_tile_manager: &vectors,
                    alerts: &[],
                    detections: &[],
                    rotation_tracks: &[],
                    mping_reports: &[],
                    current_frame: Some(&sim),
                    obs_frame: Some(&frame),
                    sim_frame: Some(&sim),
                    compare_delta_min: Some(2.0),
                    obs_count: 1,
                    sim_count: 1,
                    site_lat_lon: (35.33, -97.28),
                };
                sizes = draw_multi_pane_viewport(ui, state, &mut cache, &input, &mut Vec::new());
            });
            let mut clips = [Vec::new(), Vec::new(), Vec::new()];
            let mut labels = Vec::new();
            for shape in out.shapes {
                match shape.shape {
                    Shape::Mesh(mesh) => {
                        if let TextureId::User(id) = mesh.texture_id {
                            clips[id as usize].push(shape.clip_rect);
                        }
                    }
                    Shape::Text(t) => {
                        let label = t.galley.text();
                        let accent = match label {
                            "OBS · KTLX · 18:00Z" => Some(ACCENT_PHOSPHOR),
                            "SIM · ArWen · 18:02Z · Δ+2m" => Some(ACCENT_AMBER),
                            _ => None,
                        };
                        if let Some(accent) = accent {
                            let format = &t.galley.job.sections[0].format;
                            assert_eq!(format.color, accent);
                            assert_eq!(format.font_id.family, egui::FontFamily::Monospace);
                            assert!(!t.galley.elided);
                        }
                        labels.push(label.to_owned());
                    }
                    _ => {}
                }
            }
            (sizes, clips, labels)
        };
        state.toggle_compare_mode();
        state.verify_report = Some(Default::default());
        let (sizes, clips, labels) = tick(&mut state, vec![]);
        let strip_count = |labels: &[String]| labels.iter().filter(|s| s.contains("CSI35")).count();
        assert_eq!(strip_count(&labels), 1);
        assert_eq!(sizes, [(0, (479, 540)), (1, (479, 540))]);
        assert!(labels.iter().any(|s| s == "OBS · KTLX · 18:00Z"));
        assert!(labels.iter().any(|s| s == "SIM · ArWen · 18:02Z · Δ+2m"));
        assert_eq!(clips[0][0].right(), 479.);
        assert_eq!(clips[1][0].left(), 481.);
        assert_eq!(clips[2], clips[1]);
        state.compare_mode = CompareMode::Swipe;
        let (sizes, clips, labels) = tick(&mut state, vec![]);
        assert_eq!(strip_count(&labels), 1);
        assert_eq!(sizes, [(0, (960, 540)), (1, (960, 540))]);
        assert_eq!(clips[0][0].right(), 480.);
        assert_eq!(clips[1][0].left(), 480.);
        assert_eq!(clips[2], clips[1]);
        let camera = state.camera;
        let press = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let start = pos2(489., 270.);
        let end = pos2(720., 270.);
        tick(
            &mut state,
            vec![Event::PointerMoved(start), press(start, true)],
        );
        tick(&mut state, vec![Event::PointerMoved(end)]);
        tick(&mut state, vec![press(end, false)]);
        assert_eq!(state.camera, camera);
        assert_eq!(state.compare_swipe_pos, 0.75);
        state.meso.plot_only = true;
        let (_, clips, labels) = tick(&mut state, vec![]);
        assert_eq!(clips[0][0].right(), 720.);
        assert!(clips[1].is_empty());
        assert_eq!(clips[2][0].left(), 720.);
        assert!(labels.iter().any(|s| s == "TMP"));

        // The outer end of the grip is well outside the narrow vertical drag strip.
        let edge = pos2(768., 270.);
        let middle = screen.center();
        tick(
            &mut state,
            vec![Event::PointerMoved(edge), press(edge, true)],
        );
        tick(&mut state, vec![Event::PointerMoved(middle)]);
        tick(&mut state, vec![press(middle, false)]);
        assert_eq!(state.compare_swipe_pos, 0.5);
        assert_eq!(state.camera, camera);

        state.toggle_compare_mode();
        assert_eq!(state.layout, PaneLayout::Quad);
        state.layout = PaneLayout::Single;
        state.verify_report = Some(Default::default());
        let (_, clips, labels) = tick(&mut state, vec![]);
        assert_eq!(strip_count(&labels), 0);
        assert!(clips[0].is_empty());
        assert_eq!(clips[2], [screen]);
    }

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
