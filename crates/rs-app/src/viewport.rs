//! Synchronized 1 / 2 / 4-pane RadarScope Pro slippy-map viewport, LRU GPU basemap tile
//! texture cache, zero-swim radar compositing, vector overlays, and mouse/touch interaction.

use std::collections::HashMap;

use egui::emath::GuiRounding;
use egui::text::{LayoutJob, TextFormat, TextWrapping};
use egui::{
    Button, Color32, ColorImage, ComboBox, CursorIcon, FontId, Margin, PointerButton, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, UiBuilder, Vec2, pos2,
    vec2,
};
use rs_core::{
    CompactFrame, CrossSectionLine, DetectionMarker, MercatorCamera, MpingReport, Product,
    RotationTrackPoint, ViewportBounds,
};
use rs_map::{
    BasemapStyle, DecodedVectorTile, TileKey, TileManager, VectorTileKey, VectorTileManager,
    WeatherAlert, hit_test_alerts,
};

use crate::colorbar::draw_colorbar_strip;
use crate::cursor_probe::{draw_cursor_probe, sample_cursor_probe};
use crate::dualpol_hud::{Tds3DBadge, ZdrColBadge, draw_dualpol_map_badges};
use crate::layout_engine::HudSlotRects;
use crate::onboarding::EmptyStateAction;
use crate::overlays::{
    draw_cities, draw_crosshair, draw_cursor_inspector, draw_detections, draw_mping_reports,
    draw_nws_warnings, draw_radar_sites, draw_range_rings, draw_rhi_baseline, draw_rotation_tracks,
    draw_ruler, draw_us_states, draw_vector_basemap_overlay, draw_vector_basemap_underlay,
    merc_to_screen, rect_bounds,
};
use crate::state::{CompareMode, PaneLayout, UiCommand, UiState};
use crate::tactical_overlays::{
    BoundaryOverlayItem, BoundaryStyle, StormConeOverlayItem, StormTrendArrow,
    draw_mesoscale_boundaries, draw_storm_forecast_cones,
};
use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_TOR, BG_CANVAS, BG_PANEL,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
};
use crate::ui_kit::{badge_pill, glass_frame, paint_glass_panel, paint_pulse_dot};

const MAX_GPU_TILE_TEXTURES: usize = 320;
// Keep the renderer's two-point gutter. The visible divider is one physical pixel.
const PANE_DIVIDER_PX: f32 = 2.0;
const ZOOM_BUTTON: f32 = 32.0;
const SCALE_WIDTH: f32 = 154.0;
const SWIPE_GRIP_SIZE: Vec2 = vec2(124.0, 34.0);
const SWIPE_DRAG_WIDTH: f32 = 28.0;
const COMMAND_CLEARANCE: f32 = 62.0;
const TIMELINE_CLEARANCE: f32 = 88.0;
const HEADER_HEIGHT: f32 = 30.0;
const UV_FULL: Rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));

/// Per-pane render payload supplied by the main application engine each frame.
#[derive(Clone, Copy, Debug)]
pub struct PaneViewData {
    pub pane_index: usize,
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

impl PaneRenderInput<'_> {
    fn pane(&self, idx: usize, state: &UiState) -> PaneViewData {
        // Texture uploads can lag a layout switch. Never borrow a different pane's product.
        self.panes
            .iter()
            .find(|p| p.pane_index == idx)
            .copied()
            .unwrap_or(PaneViewData {
                pane_index: idx,
                product: state.pane_product(idx),
                radar_texture: None,
                radar_rect_bounds: None,
                sweep_tilt_deg: None,
                sweep_nyquist_mps: None,
            })
    }
}

/// Tile coverage depends on the view, while tile availability can change every frame.
/// Keep only the keys and geographic extents across frames so downloads appear promptly.
#[derive(Default)]
struct TileCoverage {
    view: Option<(ViewportBounds, f64, BasemapStyle)>,
    raster: Vec<(TileKey, f64, f64, f64, f64)>,
    vector: Vec<VectorTileKey>,
}

impl TileCoverage {
    fn update(&mut self, bounds: ViewportBounds, zoom: f64, style: BasemapStyle) {
        let view = (bounds, zoom, style);
        if self.view == Some(view) {
            return;
        }
        self.raster.clear();
        self.vector.clear();
        if style.is_raster_mode() {
            self.raster = TileManager::visible_tiles(&bounds, zoom, style);
        } else if style.is_vector_tile_mode() {
            self.vector = VectorTileManager::visible_vector_tiles(&bounds, zoom);
        }
        self.view = Some(view);
    }
}

/// GPU-side LRU cache of uploaded `egui::TextureHandle` slippy-map basemap tiles (capped at 320).
pub struct TileTextureCache {
    textures: HashMap<TileKey, (TextureHandle, u64)>,
    tick: u64,
    coverage: TileCoverage,
    vector_scratch: Vec<std::sync::Arc<DecodedVectorTile>>,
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
            coverage: TileCoverage::default(),
            vector_scratch: Vec::new(),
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
        self.coverage = TileCoverage::default();
        self.vector_scratch.clear();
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
        if !style.is_raster_mode() || !valid_pane(rect) || rect.width() < 2.0 || rect.height() < 2.0
        {
            return;
        }

        let painter = painter.with_clip_rect(rect);
        let bounds = rect_bounds(rect, camera);
        self.coverage.update(bounds, camera.zoom, style);

        for i in 0..self.coverage.raster.len() {
            let (key, mx0, my0, mx1, my1) = self.coverage.raster[i];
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

/// Keep pane coordinates in the range where f32 resolves individual points.
/// This also rules out overflow in rect sizes, midpoints and pixel snapping.
pub(crate) fn valid_pane(rect: Rect) -> bool {
    const LIMIT: f32 = (1 << f32::MANTISSA_DIGITS) as f32;
    rect.is_positive()
        && rect.min.x >= -LIMIT
        && rect.min.y >= -LIMIT
        && rect.max.x <= LIMIT
        && rect.max.y <= LIMIT
}

const MAX_PANES: usize = PaneLayout::Quad.pane_count();

/// Both layout and paint run every frame. Keep their short lists inline.
#[derive(Default)]
pub struct PaneList<T> {
    items: [T; MAX_PANES],
    len: usize,
}

impl<T> std::ops::Deref for PaneList<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.items[..self.len]
    }
}

/// Compute non-overlapping screen rects for `Single`, `Dual`, or `Quad` pane layouts
/// separated by crisp `PANE_DIVIDER_PX` obsidian dividers.
pub fn compute_pane_rects(total_rect: Rect, layout: PaneLayout) -> PaneList<Rect> {
    let w = total_rect.width();
    let h = total_rect.height();
    let split_min = PANE_DIVIDER_PX + 2.0;
    if !valid_pane(total_rect)
        || w < 1.0
        || h < 1.0
        || (layout != PaneLayout::Single && w < split_min)
        || (layout == PaneLayout::Quad && h < split_min)
    {
        return PaneList {
            items: [Rect::ZERO; MAX_PANES],
            len: 0,
        };
    }

    let items = match layout {
        PaneLayout::Single => [total_rect; MAX_PANES],
        PaneLayout::Dual => {
            let half_w = ((w - PANE_DIVIDER_PX) * 0.5).max(1.0);
            let left = Rect::from_min_size(total_rect.min, vec2(half_w, h));
            let right_x = total_rect.left() + half_w + PANE_DIVIDER_PX;
            let right = Rect::from_min_max(pos2(right_x, total_rect.top()), total_rect.max);
            [left, right, Rect::ZERO, Rect::ZERO]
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
            [tl, tr, bl, br]
        }
    };
    PaneList {
        items,
        len: layout.pane_count(),
    }
}

fn map_rects(rect: Rect, state: &UiState) -> PaneList<Rect> {
    let layout = match state.compare_mode {
        CompareMode::Off => state.layout,
        CompareMode::SideBySide => PaneLayout::Dual,
        CompareMode::Swipe => PaneLayout::Single,
    };
    compute_pane_rects(rect, layout)
}

pub fn pane_sizes(rect: Rect, state: &UiState) -> PaneList<(usize, (u32, u32))> {
    let maps = map_rects(rect, state);
    texture_sizes(&maps, state)
}

fn texture_sizes(maps: &[Rect], state: &UiState) -> PaneList<(usize, (u32, u32))> {
    // The engine needs a slot for each source even while minimized. Swipe renders
    // both textures against the same full map, independent of curtain position.
    let len = state.pane_count();
    let mut items = [(0, (1, 1)); MAX_PANES];
    for (idx, slot) in items[..len].iter_mut().enumerate() {
        let map_idx = if state.compare_mode == CompareMode::Swipe {
            0
        } else {
            idx
        };
        let size = maps.get(map_idx).map_or((1, 1), |r| {
            (
                r.width().round().max(1.0) as u32,
                r.height().round().max(1.0) as u32,
            )
        });
        *slot = (idx, size);
    }
    PaneList { items, len }
}

fn boundary_item(boundary: &rs_arwen::MesoscaleBoundary) -> BoundaryOverlayItem<'_> {
    use rs_arwen::BoundaryKind;
    BoundaryOverlayItem {
        style: match boundary.kind {
            BoundaryKind::Dryline => BoundaryStyle::Dryline,
            BoundaryKind::OutflowBoundary => BoundaryStyle::OutflowBoundary,
            BoundaryKind::ColdFront => BoundaryStyle::ColdFront,
            BoundaryKind::ConvergenceLine => BoundaryStyle::ConvergenceLine,
        },
        points_lat_lon: &boundary.points_lat_lon,
    }
}

fn storm_item(cell: &rs_arwen::TrackedStormCell) -> StormConeOverlayItem<'_> {
    use rs_arwen::CellTrend;
    StormConeOverlayItem {
        id: &cell.id,
        lat: cell.lat,
        lon: cell.lon,
        max_dbz: cell.max_dbz,
        motion_dir_deg: cell.motion_dir_deg,
        motion_speed_kt: cell.motion_speed_kt,
        trend: match cell.trend {
            CellTrend::Intensifying => StormTrendArrow::Intensifying,
            CellTrend::Steady => StormTrendArrow::Steady,
            CellTrend::Weakening => StormTrendArrow::Weakening,
        },
        history_lat_lon: &cell.history_lat_lon,
        cone_polygon_lat_lon: &cell.cone_polygon_lat_lon,
        forecast_rings: &cell.forecast_rings,
    }
}

fn dualpol_badges(report: &rs_arwen::DualPolNowcastReport) -> (Vec<ZdrColBadge>, Vec<Tds3DBadge>) {
    let columns = report
        .zdr_columns
        .iter()
        .map(|c| ZdrColBadge {
            lat: c.lat,
            lon: c.lon,
            depth_above_0c_km: c.max_height_above_0c_km,
            peak_zdr_db: c.peak_zdr_db,
            tilts: c.tilts_detected,
        })
        .collect();
    let debris = report
        .tds_3d
        .iter()
        .map(|d| Tds3DBadge {
            lat: d.lat,
            lon: d.lon,
            debris_top_km: d.debris_top_km_agl,
            min_cc: d.min_cc,
            delta_vr_mps: d.max_delta_vr_mps,
            tilts: d.tilts_detected,
        })
        .collect();
    (columns, debris)
}

fn camera_fly_to_id() -> egui::Id {
    egui::Id::new("rs_viewport_camera_fly_to")
}

/// Start or redirect the shared map camera's flight from its current position.
pub fn request_camera_fly_to(ctx: &egui::Context, lat: f64, lon: f64, target_zoom: f64) {
    if !lat.is_finite() || !lon.is_finite() || !target_zoom.is_finite() {
        return;
    }
    let mut target = MercatorCamera::default();
    target.focus_site(lat, lon, target_zoom);
    ctx.data_mut(|data| data.insert_temp(camera_fly_to_id(), target));
    ctx.request_repaint();
}

fn cancel_camera_fly_to(ctx: &egui::Context) {
    ctx.data_mut(|data| data.remove::<MercatorCamera>(camera_fly_to_id()));
}

fn step_camera_fly_to(ctx: &egui::Context, camera: &mut MercatorCamera) {
    let Some(target) = ctx.data(|data| data.get_temp::<MercatorCamera>(camera_fly_to_id())) else {
        return;
    };
    // Extra layout passes share the same frame time.
    if ctx.current_pass_index() != 0 {
        return;
    }
    let dt = ctx.input(|i| f64::from(i.stable_dt).clamp(0.0, 0.05));
    let ease = 1.0 - (-12.0 * dt).exp();
    camera.center_lat += (target.center_lat - camera.center_lat) * ease;
    camera.center_lon += (target.center_lon - camera.center_lon) * ease;
    camera.zoom += (target.zoom - camera.zoom) * ease;
    if (target.center_lat - camera.center_lat).abs() <= 1e-4
        && (target.center_lon - camera.center_lon).abs() <= 1e-4
        && (target.zoom - camera.zoom).abs() <= 0.01
    {
        *camera = target;
        cancel_camera_fly_to(ctx);
    } else {
        ctx.request_repaint();
    }
}

/// Render the synchronized 1 / 2 / 4-pane RadarScope Pro slippy-map viewport.
///
/// Returns `(pane_index, (width_px, height_px))` entries so the CUDA/CPU renderer can size each
/// visible pane texture cleanly, and pushes user-triggered actions into `commands`.
pub fn draw_multi_pane_viewport(
    ui: &mut egui::Ui,
    state: &mut UiState,
    tile_cache: &mut TileTextureCache,
    input: &PaneRenderInput<'_>,
    commands: &mut Vec<UiCommand>,
) -> PaneList<(usize, (u32, u32))> {
    let total_rect = ui.available_rect_before_wrap();
    let pane_rects = map_rects(total_rect, state);
    let sizes = texture_sizes(&pane_rects, state);
    state.hover_lat_lon = None;
    let Some(&top_left) = pane_rects.first() else {
        return sizes;
    };
    ui.allocate_rect(total_rect, Sense::hover());

    // Paint obsidian divider/canvas backdrop across entire viewport area
    ui.painter().rect_filled(total_rect, 0.0, BG_CANVAS);

    let swipe = state.compare_mode == CompareMode::Swipe;
    let mut divider_highlighted = false;
    state.compare_swipe_pos = if state.compare_swipe_pos.is_finite() {
        state.compare_swipe_pos.clamp(0.05, 0.95)
    } else {
        0.5
    };
    let mut split_x = total_rect.left() + total_rect.width() * state.compare_swipe_pos;
    let visible_count = pane_rects.len();
    if state.active_pane >= state.pane_count() {
        state.active_pane = 0;
    }
    // The engine analyzed the focused frame before this pass accepts new clicks.
    let dualpol_side = state.active_pane;

    // Pass 1: Process canvas pointer interactions across panes so shared camera & hover_lat_lon
    // are 100% synchronized across ALL panes on this exact frame!
    let mut pane_responses = [const { None }; MAX_PANES];
    let mut hover = None;
    let mut manual_navigation = false;
    let probe_enabled = state.cursor_probe_enabled
        && !state.rhi_drawing
        && !state.ruler.active
        && !ui.input(|i| i.pointer.any_down());

    for (pane_idx, &pane_rect) in pane_rects.iter().enumerate() {
        let pane_id = ui.id().with(("rs_viewport_pane", pane_idx));
        let resp = pane_responses[pane_idx].insert(ui.interact(
            pane_rect,
            pane_id,
            Sense::click_and_drag(),
        ));
        manual_navigation |= resp.dragged() || resp.drag_stopped();
        // Register after the canvas so the divider wins hit-testing and captures
        // the whole drag, including motion outside its initial 28-point strip.
        if swipe {
            let strip = Rect::from_center_size(
                pos2(split_x, pane_rect.center().y),
                vec2(SWIPE_DRAG_WIDTH, pane_rect.height()),
            );
            let grip = swipe_grip_rect(pane_rect, split_x);
            let handle = ui
                .interact(strip, ui.id().with("compare_divider"), Sense::drag())
                .union(ui.interact(grip, ui.id().with("compare_grip"), Sense::drag()))
                .on_hover_cursor(CursorIcon::ResizeHorizontal);
            divider_highlighted = handle.hovered() || handle.dragged();
            if handle.dragged_by(PointerButton::Primary)
                || handle.drag_stopped_by(PointerButton::Primary)
            {
                manual_navigation = true;
                if let Some(pos) = ui.ctx().pointer_interact_pos().filter(|p| p.is_finite()) {
                    state.compare_swipe_pos =
                        ((pos.x - pane_rect.left()) / pane_rect.width()).clamp(0.05, 0.95);
                    split_x = pane_rect.left() + pane_rect.width() * state.compare_swipe_pos;
                }
                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                continue;
            }
            if handle.hovered() {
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

        // The interaction position survives PointerGone for one pass. Hover must clear now.
        if (resp.hovered() || resp.dragged())
            && let Some(pos) = resp
                .hover_pos()
                .or_else(|| ui.ctx().pointer_hover_pos())
                .filter(|p| pane_rect.contains(*p))
        {
            hover = Some((pane_idx, pos));
            let sx = f64::from(pos.x - pane_rect.left());
            let sy = f64::from(pos.y - pane_rect.top());

            // Smooth cursor-anchored scroll-wheel & trackpad pinch zoom
            if resp.hovered() {
                let (scroll, pinch_zoom) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
                manual_navigation |= scroll != Vec2::ZERO || (pinch_zoom - 1.0).abs() > 0.001;
                if scroll.y.abs() > 0.01 {
                    let delta_zoom = f64::from(scroll.y) * 0.0045;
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
            manual_navigation = true;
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
    }

    if manual_navigation {
        cancel_camera_fly_to(ui.ctx());
    } else {
        step_camera_fly_to(ui.ctx(), &mut state.camera);
    }

    // Unproject once, after this frame's pan and zoom, in full map coordinates.
    let hovered_side = hover.map_or(state.active_pane, |(idx, pos)| {
        if swipe {
            usize::from(pos.x >= split_x)
        } else {
            idx
        }
    });
    if let Some((idx, pos)) = hover
        && let Some(rect) = pane_rects.get(idx)
    {
        let offset = pos - rect.min;
        state.hover_lat_lon = Some(state.camera.screen_to_lat_lon(
            offset.x.into(),
            offset.y.into(),
            rect.width().into(),
            rect.height().into(),
        ));
    }
    let compare_frames = [input.obs_frame, input.sim_frame];
    let probe_frame = if state.comparing() {
        compare_frames.get(hovered_side).copied().flatten()
    } else {
        input.current_frame
    };

    // Pass 2: Paint every pane in exact RadarScope layering order + handle site/warning click targets
    let ctx = ui.ctx();
    let mut left = total_rect;
    left.max.x = split_x;
    let mut right = total_rect;
    right.min.x = split_x;

    let active_tactical_raster: Option<(egui::TextureId, ViewportBounds)> = ui.ctx().data(|d| {
        let id = egui::Id::new("active_tactical_raster");
        // The optional snapshot takes precedence over a cached texture pair.
        d.get_temp::<Option<_>>(id)
            .unwrap_or_else(|| d.get_temp(id))
    });

    // Build the overlay data once, even in Quad.
    let report = &state.dualpol_report;
    let has_badges = !report.zdr_columns.is_empty() || !report.tds_3d.is_empty();
    let badges = (state.show_dualpol_badges && has_badges).then(|| dualpol_badges(report));
    let boundaries = if state.show_boundaries && !state.detected_boundaries.is_empty() {
        state
            .detected_boundaries
            .iter()
            .map(boundary_item)
            .collect()
    } else {
        Vec::new()
    };
    let storms = if state.show_storm_cones && !state.tracked_cells.is_empty() {
        state.tracked_cells.iter().map(storm_item).collect()
    } else {
        Vec::new()
    };
    // Synchronized panes of equal size share one set of decoded tiles for this pass.
    let use_vector_tiles = state.overlays.show_basemap && input.basemap_style.is_vector_tile_mode();
    let mut vector_size = None;
    let mut vector_tiles = std::mem::take(&mut tile_cache.vector_scratch);
    for (pane_idx, (&pane_rect, resp)) in pane_rects
        .iter()
        .zip(pane_responses.iter().flatten())
        .enumerate()
    {
        let pane_data = input.pane(pane_idx, state);
        let model_side = !state.comparing() || swipe || pane_idx == 1;
        let show_meso = state.meso.enabled && model_side;
        let meso_painter = ui
            .painter()
            .with_clip_rect(if swipe { right } else { pane_rect });
        let plot_only = show_meso && state.meso.plot_only && input.meso_fill.is_some();
        let (site_lat, site_lon) = if state.comparing() {
            compare_frames
                .get(pane_idx)
                .copied()
                .flatten()
                .map(|f| (f.site_lat, f.site_lon))
                .unwrap_or(input.site_lat_lon)
        } else {
            input.site_lat_lon
        };

        let pane_painter = ui.painter().with_clip_rect(pane_rect);
        pane_painter.rect_filled(pane_rect, 0.0, BG_CANVAS);

        if use_vector_tiles && vector_size != Some(pane_rect.size()) {
            vector_size = Some(pane_rect.size());
            let bounds = rect_bounds(pane_rect, &state.camera);
            tile_cache
                .coverage
                .update(bounds, state.camera.zoom, input.basemap_style);
            vector_tiles.clear();
            vector_tiles.extend(
                tile_cache
                    .coverage
                    .vector
                    .iter()
                    .filter_map(|&k| input.vector_tile_manager.get_or_request(k)),
            );
        }
        let has_vector_tiles = !vector_tiles.is_empty();

        // 1. Basemap underlay (under radar sweep)
        if has_vector_tiles {
            draw_vector_basemap_underlay(&pane_painter, pane_rect, &state.camera, &vector_tiles);
        } else if state.overlays.show_basemap && input.basemap_style.is_raster_mode() {
            tile_cache.draw_basemap_tiles(
                ctx,
                &pane_painter,
                pane_rect,
                &state.camera,
                input.basemap_style,
                input.tile_manager,
            );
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
                draw_radar(input.pane(1, state), right);
            }
        } else if !plot_only {
            draw_radar(pane_data, pane_rect);
        }

        // Model overlays share the meso clip, even when the meso fill is disabled.
        // Project against the full pane so moving the curtain never scales the grid.
        if model_side
            && state.active_tactical_layer.is_some()
            && let Some((tex_id, bounds)) = active_tactical_raster
        {
            let dest = radar_destination_rect(pane_rect, &state.camera, Some(bounds));
            meso_painter.image(tex_id, dest, UV_FULL, Color32::from_white_alpha(200));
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

        // Analysis and tracks follow the timeline. Never project SIM cells onto OBS.
        let timeline_side = usize::from(input.sim_frame.is_some());
        let show_signatures = !state.comparing() || swipe || pane_idx == timeline_side;
        let signature_painter = pane_painter.with_clip_rect(if swipe {
            if timeline_side == 0 { left } else { right }
        } else {
            pane_rect
        });
        if show_signatures && !boundaries.is_empty() {
            draw_mesoscale_boundaries(&signature_painter, pane_rect, &state.camera, &boundaries);
        }
        if show_signatures && !storms.is_empty() {
            draw_storm_forecast_cones(&signature_painter, pane_rect, &state.camera, &storms);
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

        if (!state.comparing() || swipe || pane_idx == dualpol_side)
            && let Some((zdr_badges, tds_badges)) = &badges
        {
            let clip = if swipe {
                [left, right][dualpol_side]
            } else {
                pane_rect
            };
            draw_dualpol_map_badges(
                &pane_painter.with_clip_rect(clip),
                pane_rect,
                &state.camera,
                zdr_badges,
                tds_badges,
                ui.input(|i| i.time),
            );
        }

        // 8. Interactive global radar site pins (returns hovered site ID if within 9 px)
        let hovered_site_id = if state.overlays.show_sites {
            draw_radar_sites(
                &pane_painter,
                pane_rect,
                &state.camera,
                &state.current_site_id,
                hover
                    .filter(|(idx, _)| *idx == pane_idx)
                    .map(|(_, pos)| pos),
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

        // Swipe has two sources but only one map. Only separate maps mirror the cursor.
        if let Some(hover_ll) = state.hover_lat_lon {
            if visible_count > 1 && pane_idx != hovered_side {
                draw_sibling_reticle(&pane_painter, pane_rect, state.camera, hover_ll);
            } else {
                draw_crosshair(&pane_painter, pane_rect, &state.camera, hover_ll);
            }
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

        if visible_count == 1 {
            pane_painter.rect_stroke(
                pane_rect,
                0.0,
                Stroke::new(1.0, BORDER_SUBTLE),
                StrokeKind::Inside,
            );
        }

        if swipe {
            draw_divider(&pane_painter, total_rect, split_x, divider_highlighted);
        }
    }

    // Reuse the buffer without pinning decoded tiles outside the manager's LRU.
    vector_tiles.clear();
    tile_cache.vector_scratch = vector_tiles;

    // Paint after click handling so the focus accent moves on the same frame.
    if visible_count > 1 {
        draw_pane_dividers(ui.painter(), total_rect, &pane_rects, state.active_pane);
    }

    // Full-bleed maps extend beneath the floating controls. Inset only the HUD.
    let hud_slots: Option<HudSlotRects> = ui
        .ctx()
        .data(|d| d.get_temp(egui::Id::new("hud_slot_rects")));
    let mut header_top = total_rect.top() + COMMAND_CLEARANCE;
    if let Some(slots) = hud_slots {
        header_top = slots.top_left_command.bottom() + 8.0;
        if let Some(sim) = slots.top_center_sim {
            header_top = header_top.max(sim.bottom() + 8.0);
        }
    }
    let grip = swipe.then(|| swipe_grip_rect(total_rect, split_x));
    if state.comparing()
        && let Some(rep) = &state.verify_report
    {
        let area = match hud_slots {
            Some(slots) => slots.verify_strip,
            None => {
                let mut area = total_rect.shrink2(vec2(8.0, 0.0));
                area.min.y = header_top;
                area.max.y = total_rect.center().y - HEADER_HEIGHT - 12.0;
                if swipe {
                    area.max.y -= SWIPE_GRIP_SIZE.y * 0.5;
                }
                Some(area)
            }
        };
        if let Some(area) = area {
            let mut available = area.intersect(total_rect);
            if let Some(grip) = grip.filter(|g| g.intersects(available)) {
                available.max.y = grip.top() - 4.0;
            }
            if let Some(strip) = draw_verification_strip(ui, available, rep, commands) {
                let reserved = if hud_slots.is_some() { area } else { strip };
                header_top = header_top.max(reserved.bottom() + 8.0);
            }
        }
    }

    if let Some(layer) = state.active_tactical_layer
        && let Some((pill, close)) =
            draw_tactical_layer_pill(ui, total_rect, header_top, hud_slots, grip, layer)
    {
        header_top = pill.bottom() + 8.0;
        if close {
            state.active_tactical_layer = None;
            ui.ctx().request_repaint();
        }
    }

    let (rail, hud_bottom, scale_bar, zoom_pill, toasts) = if let Some(slots) = hud_slots {
        (
            Some(slots.product_rail),
            slots.bottom_timeline.top(),
            Some(slots.scale_bar_rect()),
            Some(slots.zoom_pill_rect()),
            slots.toast_region(),
        )
    } else {
        // Without solver data, use last frame's chrome measurements.
        let (rail, transport, toasts) = ui.ctx().memory(|m| {
            let mut toasts = Rect::NOTHING;
            for slot in 0..4usize {
                let id = egui::Id::new(("system_toast", slot));
                if m.areas()
                    .is_visible(&egui::LayerId::new(egui::Order::Foreground, id))
                    && let Some(rect) = m.area_rect(id)
                {
                    toasts = toasts.union(rect);
                }
            }
            (
                m.area_rect(egui::Id::new("hud_product_rail")),
                m.area_rect(egui::Id::new("hud_transport")),
                toasts,
            )
        });
        let bottom_clearance = TIMELINE_CLEARANCE
            + if state.loading_progress.is_some() {
                28.0
            } else {
                0.0
            };
        let transport = transport.unwrap_or_else(|| {
            // Before the first chrome pass, reserve the centered filmstrip's maximum width.
            let screen = ui.ctx().content_rect();
            Rect::from_center_size(
                screen.center_bottom() - vec2(0.0, bottom_clearance * 0.5),
                vec2(740.0, bottom_clearance),
            )
        });
        let hud_bottom = (total_rect.bottom() - bottom_clearance).min(transport.top());
        let mut available = top_left;
        available.min.x += 84.0;
        if let Some(rail) = rail {
            available.min.x = available.left().max(rail.right() + 8.0);
        }
        available.min.y = header_top + HEADER_HEIGHT + 10.0;
        let navigation = navigation_rect(available, hud_bottom, transport, toasts);
        let zoom = navigation
            .map(|nav| Rect::from_min_max(nav.right_top() - vec2(3.0 * ZOOM_BUTTON, 0.0), nav.max));
        let scale = navigation.zip(zoom).and_then(|(nav, zoom)| {
            (nav.width() > zoom.width() + 8.0)
                .then(|| Rect::from_min_max(nav.min, zoom.left_bottom() - vec2(8.0, 0.0)))
        });
        (rail, hud_bottom, scale, zoom, toasts)
    };
    let empty_sim = state.comparing() && input.sim_count == 0 && input.sim_frame.is_none();
    let needs_space = state.active_tactical_layer.is_some() || empty_sim;
    let mut occupied = Vec::new();
    for &(idx, _) in sizes.iter() {
        let map_idx = if swipe { 0 } else { idx };
        let Some(&pane_rect) = pane_rects.get(map_idx) else {
            continue;
        };
        let mut hud = pane_rect;
        // Keep the badges and legends anchored while the curtain moves.
        if swipe {
            if idx == 0 {
                hud.max.x = pane_rect.center().x;
            } else {
                hud.min.x = pane_rect.center().x;
            }
        }
        hud.min.y = (hud.top() + 10.0).max(header_top);
        hud.max.y = hud.bottom().min(hud_bottom);
        if let Some(rail) = rail
            && rail.intersects(hud)
            && (rail.top() < hud.top() + 38.0 || rail.bottom() > hud.bottom() - 84.0)
        {
            hud.min.x = hud.left().max(rail.right());
        }
        if state.comparing() {
            draw_compare_header(ui, hud, idx, input, state);
            if idx == 0 && input.obs_frame.is_none() {
                let area = if swipe { left } else { pane_rect };
                let prompt = draw_missing_obs_prompt(ui, area, grip, commands);
                if needs_space {
                    occupied.push(prompt);
                }
            }
        } else {
            let data = input.pane(idx, state);
            draw_pane_header(ui, hud, idx, idx == state.active_pane, &data, state);
        }
        let plot_only = state.meso.enabled
            && state.meso.plot_only
            && input.meso_fill.is_some()
            && (!state.comparing() || idx == 1);
        for nav in [scale_bar, zoom_pill].into_iter().flatten() {
            if nav.intersects(hud) {
                hud.max.y = nav.top();
            }
        }
        let legends = draw_legends(ui, hud, idx, state, input, plot_only);
        if needs_space {
            occupied.push(legends);
        }
    }

    if needs_space {
        occupied.extend([rail, scale_bar, zoom_pill, grip].into_iter().flatten());
        occupied.push(toasts);
        if let Some(slots) = hud_slots {
            occupied.extend(slots.meso_dock);
            occupied.extend(slots.right_inspector);
            occupied.extend(slots.verify_strip);
        }
        // The headers and radar legends are fixed in Swipe. These overlays follow
        // the visible pane instead, leaving the divider's drag strip accessible.
        let content = |idx: usize| {
            let pane = if swipe {
                if idx == 0 {
                    left.with_max_x(split_x - SWIPE_DRAG_WIDTH * 0.5)
                } else {
                    right.with_min_x(split_x + SWIPE_DRAG_WIDTH * 0.5)
                }
            } else {
                pane_rects[idx]
            };
            let header_height = if state.comparing() {
                HEADER_HEIGHT
            } else {
                34.0
            };
            let top = (pane.top() + 10.0).max(header_top) + header_height;
            pane.with_min_y(top)
                .with_max_y(pane.bottom().min(hud_bottom))
        };
        if let Some(layer) = state.active_tactical_layer
            && let Some(legend_rect) = tactical_legend_rect(content(state.active_pane), &occupied)
        {
            crate::colorbar::draw_tactical_layer_colorbar(ui, legend_rect, layer);
            occupied.push(legend_rect);
        }
        if empty_sim {
            draw_empty_sim_card(ui, content(1), &occupied, state, commands);
        }
    }

    if let Some(scale) = scale_bar {
        draw_scale_bar(ui.painter(), scale, state.camera);
    }
    if let Some(zoom) = zoom_pill {
        draw_zoom_pill(ui, zoom, &mut state.camera, commands);
    }

    if probe_enabled
        && let Some((idx, pos)) = hover
        && let Some(resp) = &pane_responses[idx]
        && resp.hovered()
        && !resp.dragged()
        && !resp.drag_stopped()
        && let Some((lat, lon)) = state.hover_lat_lon
    {
        let product = input.pane(hovered_side, state).product;
        let active_meso_grid: Option<std::sync::Arc<rs_core::MesoGrid2D>> = ui
            .ctx()
            .data(|d| d.get_temp(egui::Id::new("active_meso_grid_probe")));
        let mut sample = sample_cursor_probe(
            lat,
            lon,
            probe_frame,
            product,
            state.target_tilt_deg,
            active_meso_grid.as_deref(),
            state.meso.fill_field,
        );
        // meso_grid_from_barnes zero-fills unavailable vertical diagnostics.
        // Never present those placeholders as measured storm conditions.
        if active_meso_grid
            .as_ref()
            .is_some_and(|g| g.source_label.starts_with("Barnes ASOS/METAR"))
            && [
                sample.sota_ecape,
                sample.sota_srh500,
                sample.sota_stp_eff,
                sample.sota_vppgf,
            ] == [Some(0.0); 4]
        {
            use rs_core::MesoField::{Ecape, Srh05, StpEff, Vppgf};
            sample.sota_ecape = None;
            sample.sota_srh500 = None;
            sample.sota_stp_eff = None;
            sample.sota_vppgf = None;
            if matches!(state.meso.fill_field, Some(Ecape | Srh05 | StpEff | Vppgf)) {
                sample.meso_primary_value = None;
            }
        }
        sample.dualpol = Some(&state.dualpol_report);
        draw_cursor_probe(ui.painter(), resp.rect, pos, &sample);
    }
    // Keep the detailed inspector available without sampling a second time on every hover.
    let inspector_idx = match state.compare_mode {
        CompareMode::Swipe => 0,
        CompareMode::SideBySide => hovered_side,
        CompareMode::Off => state.active_pane,
    };
    if !state.cursor_probe_enabled
        && state.overlays.show_inspector
        && let Some((lat, lon)) = state.hover_lat_lon
        && let Some(frame) = probe_frame
        && let Some(mut area) = pane_rects.get(inspector_idx).copied()
    {
        let probe = frame.probe(lat, lon, state.target_tilt_deg, state.storm_motion);
        area.min.y = (area.top() + 10.0).max(header_top) + HEADER_HEIGHT;
        draw_cursor_inspector(&ui.painter_at(area), ui, area, &probe);
    }

    sizes
}

fn draw_sibling_reticle(
    pane_painter: &egui::Painter,
    rect: Rect,
    camera: MercatorCamera,
    (lat, lon): (f64, f64),
) {
    let (x, y) = camera.lat_lon_to_screen(lat, lon, rect.width().into(), rect.height().into());
    let center = rect.min + vec2(x, y);
    if !rect.contains(center) {
        return;
    }

    let sky = ACCENT_CYAN.gamma_multiply_u8(210);
    let halo = BG_CANVAS.gamma_multiply_u8(195);
    for dir in [Vec2::LEFT, Vec2::RIGHT, Vec2::UP, Vec2::DOWN] {
        let arm = [center + dir * 4.0, center + dir * 20.0];
        pane_painter.line_segment(arm, Stroke::new(3.0, halo));
        pane_painter.line_segment(arm, Stroke::new(1.0, sky));
    }
    pane_painter.circle_filled(center, 2.5, halo);
    pane_painter.circle_filled(center, 1.5, sky);
}

fn draw_pane_dividers(painter: &egui::Painter, area: Rect, panes: &[Rect], active: usize) {
    let scale = painter.pixels_per_point();
    let px = scale.recip();
    let glass = Stroke::new(px, ACCENT_CYAN.gamma_multiply_u8(108));
    let x = egui::lerp(panes[0].right()..=panes[1].left(), 0.5);
    painter.vline(x.round_to_pixel_center(scale), area.y_range(), glass);
    if let Some(lower) = panes.get(2) {
        let y = egui::lerp(panes[0].bottom()..=lower.top(), 0.5);
        painter.hline(area.x_range(), y.round_to_pixel_center(scale), glass);
    }
    if let Some(&pane) = panes.get(active) {
        let p = painter.with_clip_rect(pane);
        let y = pane.top().round_to_pixels(scale) + 0.5 * px;
        for (width, alpha) in [(10.0, 14), (4.0, 32), (px, 230)] {
            p.hline(
                pane.x_range(),
                y,
                Stroke::new(width, ACCENT_CYAN.gamma_multiply_u8(alpha)),
            );
        }
    }
}

/// One shared control for the model layer across all map panes.
fn draw_tactical_layer_pill(
    ui: &mut egui::Ui,
    viewport: Rect,
    top: f32,
    slots: Option<HudSlotRects>,
    grip: Option<Rect>,
    layer: rs_arwen::TacticalRasterLayer,
) -> Option<(Rect, bool)> {
    use rs_arwen::TacticalRasterLayer::*;
    let label = match layer {
        FlashDaDeltaDbz => "FlashDA ΔdBZ",
        FlashDaDeltaUpdraft => "FlashDA ΔW",
        FlashDaSpreadDbz => "4DEnVar σdBZ",
        ProbRefl45 => "P(≥45 dBZ)",
        ProbUh75 => "P(UH ≥75)",
        VortTilting => "Vorticity tilting",
        VortStretching => "Vorticity stretching",
        TornadogenesisIndex => "Vorticity TPI",
    };
    const HEIGHT: f32 = 28.0;
    let mut row = Rect::from_min_max(
        pos2(viewport.left() + 8.0, top),
        pos2(viewport.right() - 8.0, top + HEIGHT),
    );
    let mut bottom = viewport.bottom() - TIMELINE_CLEARANCE;
    if let Some(slots) = slots {
        bottom = slots
            .bottom_timeline
            .top()
            .min(slots.zoom_pill_rect().top())
            - 8.0;
        for left in [Some(slots.product_rail), slots.meso_dock]
            .into_iter()
            .flatten()
        {
            if left.intersects(row) {
                row.min.x = row.left().max(left.right() + 8.0);
            }
        }
        for right in [slots.right_inspector, Some(slots.toast_region())]
            .into_iter()
            .flatten()
        {
            if right.intersects(row) {
                row.max.x = row.right().min(right.left() - 8.0);
            }
        }
    }
    if row.bottom() > bottom {
        return None;
    }
    // A short map can put the swipe handle on the same row as the layer tag.
    if let Some(grip) = grip.filter(|g| g.expand(8.0).intersects(row)) {
        if grip.center().x >= row.center().x {
            row.max.x = grip.left() - 8.0;
        } else {
            row.min.x = grip.right() + 8.0;
        }
    }
    let padding = 14.0 + HEIGHT;
    let galley = [label, layer.code()]
        .into_iter()
        .map(|text| {
            ui.painter()
                .layout_no_wrap(text.into(), FontId::monospace(12.0), ACCENT_CYAN)
        })
        .find(|g| g.size().x + padding <= row.width())?;
    let rect = Rect::from_center_size(row.center(), vec2(galley.size().x + padding, HEIGHT))
        .round_to_pixels(ui.painter().pixels_per_point());
    let close = Rect::from_min_size(rect.right_top() - vec2(HEIGHT, 0.0), Vec2::splat(HEIGHT));
    let response = ui
        .interact(
            close,
            ui.id().with("clear_tactical_layer"),
            Sense::click_and_drag(),
        )
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(format!("Hide {}", layer.label()));
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Hide tactical layer")
    });
    let p = ui.painter();
    paint_glass_panel(p, rect, HEIGHT * 0.5, true);
    p.galley(
        rect.left_center() + vec2(12.0, -galley.size().y * 0.5),
        galley,
        ACCENT_CYAN,
    );
    if response.hovered() {
        p.circle_filled(close.center(), 10.0, ACCENT_CYAN.gamma_multiply_u8(48));
    }
    p.text(
        close.center(),
        egui::Align2::CENTER_CENTER,
        "×",
        FontId::proportional(17.0),
        TEXT_PRIMARY,
    );
    Some((rect, response.clicked()))
}

/// Prefer the bottom margin beside the transport. Lift the row as a unit on
/// narrow windows, reserving its footprint before positioning the legends.
fn navigation_rect(area: Rect, hud_bottom: f32, transport: Rect, toasts: Rect) -> Option<Rect> {
    let row = |bottom: f32, width: f32| {
        Rect::from_min_size(
            pos2(area.left(), bottom - 22.0 - ZOOM_BUTTON * 0.5),
            vec2(width, ZOOM_BUTTON),
        )
    };
    let zoom_width = 3.0 * ZOOM_BUTTON;
    let raised = hud_bottom.min(area.bottom());
    // Shorten the ruler before moving the controls above the timeline.
    let full = SCALE_WIDTH + 8.0 + zoom_width;
    let compact = 120.0 + 8.0 + zoom_width;
    [
        row(area.bottom(), full),
        row(area.bottom(), compact),
        row(raised, full),
        row(raised, compact),
        row(area.bottom(), zoom_width),
        row(raised, zoom_width),
    ]
    .into_iter()
    .find(|rect| {
        rect.top() >= area.top()
            && rect.right() + 8.0 <= area.right()
            && !rect.expand(8.0).intersects(toasts)
            && (rect.bottom() <= hud_bottom || !rect.expand(8.0).intersects(transport))
    })
}

/// Select the largest round distance that fits, including quarter-decade
/// radar ranges such as 25 and 250 km. Return the label and its exact span.
fn scale_step(km_per_point: f64, max_points: f32, metric: bool) -> (String, f32) {
    let km = km_per_point * f64::from(max_points);
    let (limit, unit) = match (metric, km) {
        (true, d) if d < 1.0 => (d * 1000.0, "m"),
        (true, d) => (d, "km"),
        (false, d) if d < 1.609344 => (d * 1000.0 / 0.3048, "ft"),
        (false, d) => (d / 1.609344, "mi"),
    };
    let decade = 10.0_f64.powf(limit.log10().floor());
    let value = [5.0, 2.5, 2.0, 1.0]
        .into_iter()
        .map(|step| step * decade)
        .find(|&n| n <= limit && n.fract() == 0.0)
        .unwrap_or(decade);
    (
        format!("{value:.0} {unit}"),
        max_points * (value / limit) as f32,
    )
}

fn draw_scale_bar(painter: &egui::Painter, rect: Rect, camera: MercatorCamera) {
    if rect.width() < 88.0 || rect.height() < 25.0 {
        return;
    }
    // Ground distance across one point at the shared camera latitude. Using
    // the radar geodesic keeps both scales consistent with the ruler tool.
    let lat = camera.center_lat;
    let km = rs_core::haversine_bearing_km(lat, 0.0, lat, 360.0 / camera.world_px()).0;
    if !km.is_finite() || km <= 0.0 {
        return;
    }
    paint_glass_panel(painter, rect, 12.0, false);
    let scale = painter.pixels_per_point();
    let x = (rect.left() + 11.0).round_to_pixel_center(scale);
    for (metric, dy, color) in [(true, -6.5, ACCENT_CYAN), (false, 6.5, TEXT_PRIMARY)] {
        let (label, span) = scale_step(km, rect.width() - 72.0, metric);
        let y = (rect.center().y + dy).round_to_pixel_center(scale);
        let end = (x + span).round_to_pixel_center(scale);
        let stroke = Stroke::new(scale.recip(), color);
        painter.hline(x..=end, y, stroke);
        for tx in [x, end] {
            painter.vline(tx, y - 3.0..=y + 3.0, stroke);
        }
        painter.text(
            pos2(rect.right() - 11.0, y),
            egui::Align2::RIGHT_CENTER,
            label,
            FontId::monospace(10.5),
            color,
        );
    }
}

fn draw_zoom_pill(
    ui: &mut egui::Ui,
    rect: Rect,
    camera: &mut MercatorCamera,
    commands: &mut Vec<UiCommand>,
) {
    let width = rect.width() / 3.0;
    if width < 16.0 || rect.height() < 16.0 {
        return;
    }
    paint_glass_panel(ui.painter(), rect, 14.0, true);
    let px = ui.painter().pixels_per_point().recip();
    for (idx, (label, hint, delta)) in [
        ("+", "Zoom in", 1.0),
        ("−", "Zoom out", -1.0),
        ("FIT", "Recenter on radar site", 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let button = Rect::from_min_size(
            rect.min + vec2(idx as f32 * width, 0.0),
            vec2(width, rect.height()),
        );
        let response = ui
            .interact(
                button,
                ui.id().with(("map_zoom", idx)),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(hint);
        response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, hint));
        if response.clicked() {
            cancel_camera_fly_to(ui.ctx());
            if delta == 0.0 {
                commands.push(UiCommand::RecenterOnSite);
            } else {
                camera.zoom =
                    (camera.zoom + delta).clamp(MercatorCamera::MIN_ZOOM, MercatorCamera::MAX_ZOOM);
            }
            ui.ctx().request_repaint();
        }
        let p = ui.painter();
        if idx > 0 {
            p.vline(
                button.left(),
                button.shrink(8.0).y_range(),
                Stroke::new(px, Color32::from_white_alpha(45)),
            );
        }
        if response.hovered() || response.is_pointer_button_down_on() {
            let alpha = if response.is_pointer_button_down_on() {
                55
            } else {
                28
            };
            p.rect_filled(
                button.shrink(3.0),
                10.0,
                ACCENT_CYAN.gamma_multiply_u8(alpha),
            );
        }
        let color = if response.hovered() || delta == 0.0 {
            ACCENT_CYAN
        } else {
            TEXT_PRIMARY
        };
        let font = if delta == 0.0 {
            FontId::monospace(11.0_f32.min(width * 0.45))
        } else {
            FontId::proportional(19.0_f32.min(rect.height() - 2.0))
        };
        p.text(
            button.center(),
            egui::Align2::CENTER_CENTER,
            label,
            font,
            color,
        );
    }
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

// Match badge_pill's font and horizontal padding, plus a gap to the next control.
fn compare_action_space(painter: &egui::Painter, label: &str) -> f32 {
    let text = painter.layout_no_wrap(label.into(), FontId::monospace(11.0), Color32::PLACEHOLDER);
    text.size().x.ceil() + 16.0 + 8.0
}

fn compare_action(
    ui: &mut egui::Ui,
    id: egui::Id,
    anchor: Pos2,
    label: &str,
    accent: Color32,
    hint: &str,
) -> bool {
    let rect = badge_pill(ui.painter(), anchor, label, accent);
    // Capture drags too, so a press on a pill cannot pan the map or move the curtain.
    let response = ui
        .interact(rect.expand(2.0), id, Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(hint);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, hint));
    response.clicked()
}

fn draw_verification_strip(
    ui: &mut egui::Ui,
    area: Rect,
    rep: &rs_arwen::storm_verify::PairVerificationReport,
    commands: &mut Vec<UiCommand>,
) -> Option<Rect> {
    let painter = ui.painter();
    let area = area.intersect(ui.clip_rect());
    let scores = rep.scores_35dbz;
    let fss25 = rep.fss_35dbz_25km.fss;
    let layout = |separator: &str, tail_separator: &str| {
        let mut job = LayoutJob::default();
        let mut append = |text: &str, color| {
            job.append(
                text,
                0.0,
                TextFormat::simple(FontId::monospace(11.0), color),
            );
        };
        append("OBS | SIM VERIFY", ACCENT_CYAN);
        append(" | ", TEXT_MUTED);
        append(
            &format!("CSI35 {:.2}", scores.csi),
            verification_color(scores.csi),
        );
        append(" | ", TEXT_MUTED);
        append(&format!("POD {:.2}", scores.pod), TEXT_PRIMARY);
        append(" | ", TEXT_MUTED);
        append(&format!("FAR {:.2}", scores.far), TEXT_PRIMARY);
        append(separator, TEXT_MUTED);
        append(
            &format!("FSS 10/25/50km {:.2}/", rep.fss_35dbz_10km.fss),
            TEXT_PRIMARY,
        );
        append(&format!("{fss25:.2}"), verification_color(fss25));
        append(&format!("/{:.2}", rep.fss_35dbz_50km.fss), TEXT_PRIMARY);
        append(tail_separator, TEXT_MUTED);
        append(&format!("RMSE {:.1}dBZ", rep.dbz_rmse), TEXT_PRIMARY);
        append(" | ", TEXT_MUTED);
        append(&format!("r {:.2}", rep.pearson_r), TEXT_PRIMARY);
        append(" | ", TEXT_MUTED);
        append(&format!("Δt {:+.1}m", rep.delta_minutes), ACCENT_CYAN);
        painter.layout_job(job)
    };
    let padding = vec2(32.0, 12.0);
    let mut galley = layout(" | ", " | ");
    if galley.size().x + padding.x > area.width() {
        galley = layout("\n", " | ");
    }
    if galley.size().x + padding.x > area.width() {
        galley = layout("\n", "\n");
    }
    // A narrow solver slot may have room for just the two highlighted scores.
    if galley.size().x + padding.x > area.width() || galley.size().y + padding.y > area.height() {
        let font = FontId::monospace(11.0);
        let mut compact = LayoutJob::simple_singleline(
            format!("CSI35 {:.2}", scores.csi),
            font.clone(),
            verification_color(scores.csi),
        );
        compact.append(" | ", 0.0, TextFormat::simple(font.clone(), TEXT_MUTED));
        compact.append(
            &format!("FSS25 {fss25:.2}"),
            0.0,
            TextFormat::simple(font, verification_color(fss25)),
        );
        galley = painter.layout_job(compact);
    }
    let mut size = galley.size() + padding;
    if size.x > area.width() || size.y > area.height() {
        return None;
    }
    // Keep the existing score detail and wrapping when the action cannot fit.
    let png_space = compare_action_space(painter, "PNG");
    let show_png = size.x + png_space <= area.width();
    if show_png {
        size.x += png_space;
    }
    let scale = painter.pixels_per_point();
    let rect = Rect::from_min_size(area.center_top() - vec2(size.x * 0.5, 0.0), size)
        .round_to_pixels(scale);
    paint_glass_panel(painter, rect, rect.height() * 0.5, true);
    paint_pulse_dot(
        painter,
        rect.left_center() + vec2(11.0, 0.0),
        2.5,
        ACCENT_CYAN,
        0.0,
    );
    painter.galley(
        (rect.min + vec2(21.0, padding.y * 0.5)).round_to_pixels(scale),
        galley,
        TEXT_PRIMARY,
    );
    if show_png
        && compare_action(
            ui,
            ui.id().with("verify_png"),
            rect.right_center() - vec2(png_space, 0.0),
            "PNG",
            ACCENT_CYAN,
            "Export verification snapshot as PNG",
        )
    {
        commands.push(UiCommand::ExportSnapshotPng);
    }
    Some(rect)
}

fn swipe_grip_rect(area: Rect, split_x: f32) -> Rect {
    Rect::from_center_size(pos2(split_x, area.center().y), SWIPE_GRIP_SIZE).intersect(area)
}

fn draw_divider(painter: &egui::Painter, total_rect: Rect, split_x: f32, highlighted: bool) {
    let scale = painter.pixels_per_point();
    let x = split_x.round_to_pixel_center(scale);
    let glow = [(24.0, 12), (16.0, 24)];
    let core = [(10.0, 18), (5.0, 48), (1.5, 255)];
    for (width, alpha) in glow.into_iter().filter(|_| highlighted).chain(core) {
        painter.vline(
            x,
            total_rect.y_range(),
            Stroke::new(width, ACCENT_CYAN.gamma_multiply_u8(alpha)),
        );
    }

    let grip = swipe_grip_rect(total_rect, split_x);
    if grip.height() < SWIPE_GRIP_SIZE.y || grip.width() < 34.0 {
        return;
    }
    let center = pos2(
        x.max(grip.left() + 17.0).min(grip.right() - 17.0),
        grip.center().y,
    );
    let handle = Rect::from_center_size(center, Vec2::splat(34.0));
    painter.circle_filled(center, 21.0, ACCENT_CYAN.gamma_multiply_u8(28));
    paint_glass_panel(painter, handle, 17.0, true);
    painter.circle_stroke(
        center,
        16.5,
        Stroke::new(1.0, ACCENT_CYAN.gamma_multiply_u8(160)),
    );
    for dir in [-1.0, 1.0] {
        let tip = center + vec2(dir * 9.0, 0.0);
        for dy in [-4.0, 4.0] {
            painter.line_segment(
                [tip, center + vec2(dir * 5.0, dy)],
                Stroke::new(1.5, ACCENT_CYAN),
            );
        }
    }
    let tags = painter.with_clip_rect(grip);
    if center.x - grip.left() >= 60.0 {
        badge_pill(&tags, center - vec2(60.0, 0.0), "OBS", ACCENT_PHOSPHOR);
    }
    if grip.right() - center.x >= 60.0 {
        badge_pill(&tags, center + vec2(23.0, 0.0), "SIM", ACCENT_AMBER);
    }
}

fn header_dot(painter: &egui::Painter, rect: Rect, accent: Color32, active: bool) {
    let dot = rect.left_center() + vec2(12.0, 0.0);
    if active {
        paint_pulse_dot(painter, dot, 3.0, accent, painter.ctx().input(|i| i.time));
    } else {
        painter.circle_stroke(dot, 3.0, Stroke::new(1.0, accent));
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
    if area.width() < 145.0 || area.height() < HEADER_HEIGHT {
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
    let label_start = 23.0;
    let reserved = label_start + 7.0 + combo_offset;
    let max_width = area.width() - 16.0;
    let mut job = LayoutJob::simple_singleline(label, FontId::monospace(12.0), accent);
    job.wrap = TextWrapping::truncate_at_width(max_width - reserved);
    let galley = ui.painter().layout_job(job);
    // Leave the full selector in place, even when the shortcut won't fit.
    let mut width = (galley.size().x.ceil() + reserved).min(max_width);
    // Reserve the widest code throughout the cycle to keep the controls stationary.
    let cycle_space = compare_action_space(ui.painter(), "Next VEL");
    let show_cycle = width + cycle_space <= max_width;
    if show_cycle {
        width += cycle_space;
    }
    let x = if sim {
        area.right() - 8.0 - width
    } else {
        area.left() + 8.0
    };
    let rect = Rect::from_min_size(pos2(x, area.top()), vec2(width, HEADER_HEIGHT));
    paint_glass_panel(ui.painter(), rect, 10.0, state.active_pane == side);
    header_dot(ui.painter(), rect, accent, state.active_pane == side);
    let combo_rect = Rect::from_min_size(
        pos2(rect.right() - combo_offset, rect.top() + 4.0),
        combo_size,
    );
    let cycle_anchor = combo_rect.left_center() - vec2(cycle_space, 0.0);
    let mut text_rect = rect.shrink(4.0);
    text_rect.min.x = rect.left() + label_start;
    text_rect.max.x = if show_cycle {
        cycle_anchor.x
    } else {
        combo_rect.left()
    } - 5.0;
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

    if show_cycle {
        let next = match (sim, state.pane_product(side)) {
            (_, Reflectivity) => Velocity,
            (false, Velocity) => CorrelationCoefficient,
            (false, CorrelationCoefficient) => DifferentialReflectivity,
            _ => Reflectivity,
        };
        if compare_action(
            ui,
            ui.id().with(("compare_cycle", side)),
            cycle_anchor,
            &format!("Next {}", next.short_code()),
            accent,
            next.display_name(),
        ) {
            state.active_pane = side;
            state.set_active_product(next);
            ui.ctx().request_repaint();
        }
    }

    let mut child = ui.new_child(
        UiBuilder::new()
            .id_salt(("compare_product", side))
            .layout(egui::Layout::left_to_right(egui::Align::Center))
            .max_rect(combo_rect),
    );
    let selected = state.pane_product(side);
    ComboBox::from_id_salt("product")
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
}

/// Keep both horizontal and vertical alternatives around each obstruction.
/// A narrow curtain can fit a card above the grip even when it cannot fit beside it.
fn overlay_spaces(area: Rect, occupied: &[Rect], min_size: Vec2) -> Vec<Rect> {
    let fits = |r: &Rect| r.width() >= min_size.x && r.height() >= min_size.y;
    let mut spaces = vec![area.shrink(8.0)];
    spaces.retain(fits);
    for obstacle in occupied {
        let block = obstacle.expand(8.0);
        for i in (0..spaces.len()).rev() {
            if spaces[i].intersects(block) {
                let r = spaces.swap_remove(i);
                spaces.extend(
                    [
                        r.with_max_x(block.left()),
                        r.with_min_x(block.right()),
                        r.with_max_y(block.top()),
                        r.with_min_y(block.bottom()),
                    ]
                    .into_iter()
                    .filter(fits),
                );
            }
        }
    }
    spaces
}

fn tactical_legend_rect(area: Rect, occupied: &[Rect]) -> Option<Rect> {
    // Prefer a full-width strip near the other legends, then compact it if needed.
    overlay_spaces(area, occupied, vec2(110.0, 26.0))
        .into_iter()
        .map(|r| {
            let size = r.size().min(vec2(290.0, 34.0));
            Rect::from_min_size(r.left_bottom() - vec2(0.0, size.y), size)
        })
        .max_by(|a, b| {
            a.area()
                .total_cmp(&b.area())
                .then_with(|| a.bottom().total_cmp(&b.bottom()))
        })
}

fn draw_empty_sim_card(
    ui: &mut egui::Ui,
    area: Rect,
    occupied: &[Rect],
    state: &mut UiState,
    commands: &mut Vec<UiCommand>,
) {
    // The shared card caps its text at 380 points, with 17 points of frame per side.
    let preferred = vec2(414.0, 240.0);
    let score = |r: &Rect| r.width().min(preferred.x) * r.height().min(preferred.y);
    let Some(slot) = overlay_spaces(area, occupied, vec2(140.0, 90.0))
        .into_iter()
        .max_by(|a, b| {
            score(a)
                .total_cmp(&score(b))
                .then_with(|| a.height().total_cmp(&b.height()))
        })
    else {
        return;
    };
    let card = |ui: &mut egui::Ui| {
        crate::onboarding::draw_empty_state_card(
            ui,
            "No ArWen / FlashDA Simulation Loaded",
            "Launch a 7-second FlashDA 5-min nowcast or start an ArWen GPU WRF run to compare live radar against model output.",
            "Launch FlashDA Nowcast",
            Some("Open ArWen Studio"),
        )
    };
    // Measure the wrapped title, body and buttons at their actual width. Keep
    // both actions reachable by scrolling when even the largest slot is short.
    let width = slot.width().min(preferred.x);
    let mut measure = ui.new_child(
        UiBuilder::new()
            .id_salt("measure_empty_sim")
            .max_rect(Rect::from_min_size(slot.min, vec2(width, slot.height())))
            .invisible(),
    );
    let _ = card(&mut measure);
    let height = measure.min_rect().height();
    let rect = Rect::from_center_size(slot.center(), vec2(width, height.min(slot.height())));
    let mut child = ui.new_child(UiBuilder::new().id_salt("empty_sim").max_rect(rect));
    child.shrink_clip_rect(slot.expand(4.0));
    let action = if height > slot.height() {
        egui::ScrollArea::vertical().show(&mut child, card).inner
    } else {
        card(&mut child)
    };
    match action {
        Some(EmptyStateAction::Primary) => commands.push(UiCommand::LaunchFlashDaNowcast),
        Some(EmptyStateAction::Secondary) => state.arwen_modal_open = true,
        None => {}
    }
}

fn draw_missing_obs_prompt(
    ui: &mut egui::Ui,
    area: Rect,
    grip: Option<Rect>,
    commands: &mut Vec<UiCommand>,
) -> Rect {
    if area.width() < 170.0 || area.height() < 140.0 {
        return Rect::NOTHING;
    }
    let (reason, action) = ("No matching OBS radar", "Fetch Matching NEXRAD");
    let mut rect = Rect::from_center_size(area.center(), vec2(166.0, 48.0));
    // On short curtains there may only be room for a button below the grip.
    if let Some(grip) = grip.filter(|g| g.expand(4.0).intersects(rect)) {
        if grip.top() - area.top() >= COMMAND_CLEARANCE + HEADER_HEIGHT + 56.0 {
            rect.max.y = grip.top() - 6.0;
            rect.min.y = rect.bottom() - 48.0;
        } else {
            rect.min.y = grip.bottom() + 6.0;
            rect.max.y = (rect.top() + 48.0).min(area.bottom() - 4.0);
        }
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
                    .color(compare_accent(0)),
            )
            .small()
            .fill(BG_PANEL)
            .stroke(Stroke::new(1.0, compare_accent(0).gamma_multiply_u8(90)))
            .corner_radius(10),
        )
        .on_hover_text(reason);
    if prompt.clicked() {
        commands.push(UiCommand::FetchMatchingObsForSim);
    }
    prompt.rect
}

fn draw_legends(
    ui: &mut egui::Ui,
    area: Rect,
    idx: usize,
    state: &UiState,
    input: &PaneRenderInput<'_>,
    plot_only: bool,
) -> Rect {
    if !state.overlays.show_colorbar || area.width() < 170.0 || area.height() < 90.0 {
        return Rect::NOTHING;
    }
    let sim = state.comparing() && idx == 1;
    let swipe_right = sim && state.compare_mode == CompareMode::Swipe;
    let field = state
        .meso
        .fill_field
        .filter(|_| state.meso.enabled && input.meso_fill.is_some() && (!state.comparing() || sim));
    let both = !plot_only && field.is_some();
    let stack = both && (area.width() < 340.0 || swipe_right);
    if stack && area.height() < HEADER_HEIGHT + 90.0 {
        return Rect::NOTHING;
    }
    let w = if both && !stack {
        ((area.width() - 30.0) / 2.0).min(290.0)
    } else {
        (area.width() - 20.0).min(290.0)
    };
    let h = 34.0;
    let mut occupied = Rect::NOTHING;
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
        occupied = occupied.union(rect);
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
    occupied
}

/// Project the radar texture's rendered `ViewportBounds` into the current camera's screen `Rect`
/// so panning and zooming stay 100% geographically locked with zero swimming.
pub(crate) fn radar_destination_rect(
    pane_rect: Rect,
    camera: &MercatorCamera,
    rendered_bounds: Option<ViewportBounds>,
) -> Rect {
    if !valid_pane(pane_rect) {
        return Rect::ZERO;
    }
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
    let dest = Rect::from_min_max(p0, p1);
    if dest.is_finite() && dest.size().is_finite() && dest.center().is_finite() {
        dest
    } else {
        pane_rect
    }
}

/// Floating product selector with tilt or volume metadata.
fn draw_pane_header(
    ui: &mut egui::Ui,
    pane_rect: Rect,
    pane_idx: usize,
    is_active: bool,
    pane_data: &PaneViewData,
    state: &mut UiState,
) {
    if pane_rect.width() < 120.0 || pane_rect.height() < 34.0 {
        return;
    }

    let margin = 10.0;
    let max_w = (pane_rect.width() - margin * 2.0).max(80.0);
    let header_area = Rect::from_min_size(
        pos2(pane_rect.left() + margin, pane_rect.top()),
        vec2(max_w, 34.0),
    );

    let current_product = state.pane_product(pane_idx);
    let tilt_deg = pane_data.sweep_tilt_deg.unwrap_or(state.target_tilt_deg);

    let use_inline_buttons = pane_rect.width() >= 670.0;

    ui.scope_builder(
        UiBuilder::new()
            .max_rect(header_area)
            .id_salt(("pane_header_hud", pane_idx)),
        |ui| {
            ui.shrink_clip_rect(pane_rect.expand(4.0));
            let header = glass_frame(10.0, is_active)
                .inner_margin(Margin {
                    left: 21,
                    right: 8,
                    top: 4,
                    bottom: 4,
                })
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;

                        if use_inline_buttons {
                            for &prod in Product::ALL {
                                let selected = prod == current_product;
                                let btn_fill = if selected {
                                    ACCENT_CYAN.gamma_multiply_u8(40)
                                } else {
                                    Color32::TRANSPARENT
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
                                        .stroke(if selected {
                                            Stroke::new(1.0, ACCENT_CYAN.gamma_multiply_u8(100))
                                        } else {
                                            Stroke::NONE
                                        })
                                        .corner_radius(7)
                                        .min_size(vec2(30.0, 20.0)),
                                    )
                                    .on_hover_text(prod.display_name());
                                if resp.clicked() {
                                    state.active_pane = pane_idx;
                                    state.set_active_product(prod);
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
                                state.active_pane = pane_idx;
                                state.set_active_product(selected_prod);
                            }
                        }

                        if ui.available_width() < 65.0 {
                            return;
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
            header_dot(ui.painter(), header.response.rect, ACCENT_CYAN, is_active);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_tracks_mercator_latitude_zoom_and_statute_distance() {
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(pos2(84.0, 100.0), vec2(SCALE_WIDTH, ZOOM_BUTTON));
        let labels = |center_lat, zoom| {
            let camera = MercatorCamera {
                center_lat,
                center_lon: -97.0,
                zoom,
            };
            let out = ctx.run_ui(Default::default(), |ui| {
                draw_scale_bar(ui.painter(), rect, camera)
            });
            out.shapes
                .into_iter()
                .filter_map(|s| match s.shape {
                    egui::epaint::Shape::Text(t) => Some(t.galley.text().to_owned()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(labels(0.0, 8.0), ["50 km", "25 mi"]);
        assert_eq!(labels(60.0, 8.0), labels(0.0, 9.0));
        assert_eq!(labels(0.0, 9.0), ["25 km", "10 mi"]);
        assert_eq!(labels(0.0, MercatorCamera::MAX_ZOOM), ["250 m", "1000 ft"]);
        for km in [10.0, 25.0, 50.0, 100.0, 250.0] {
            let (label, length) = scale_step(km / 80.0, 82.0, true);
            assert_eq!(label, format!("{km} km"));
            assert!((length - 80.0).abs() < 0.001);
        }
    }

    #[test]
    fn navigation_clears_transport_and_toasts_or_collapses() {
        let area = Rect::from_min_max(pos2(84., 102.), pos2(1600., 800.));
        let timeline = Rect::from_min_size(pos2(430., 720.), vec2(740., 66.));
        let nav = navigation_rect(area, 712., timeline, Rect::NOTHING).unwrap();
        assert_eq!(nav.left_center(), pos2(84., 778.));
        let stacked = timeline.translate(vec2(-290., 0.));
        let lifted = navigation_rect(area, 712., stacked, Rect::NOTHING).unwrap();
        assert!(lifted.bottom() < 712.);
        assert!(!lifted.intersects(stacked));
        let toast = Rect::from_min_max(pos2(216., 600.), pos2(528., 776.));
        let compact = navigation_rect(area, 712., stacked, toast).unwrap();
        assert!(!compact.intersects(toast));
        assert_eq!(compact.width(), ZOOM_BUTTON * 3.);
        assert!(navigation_rect(Rect::ZERO, 0., Rect::NOTHING, Rect::NOTHING).is_none());
    }

    #[test]
    fn zoom_pill_owns_clicks_clamps_zoom_and_dispatches_site_recenter() {
        use egui::Event;
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(pos2(84., 140.), vec2(3. * ZOOM_BUTTON, ZOOM_BUTTON));
        let mut camera = MercatorCamera::default();
        let mut commands = Vec::new();
        let mut tick = |camera: &mut MercatorCamera, events| {
            let _ = ctx.run_ui(
                egui::RawInput {
                    events,
                    ..Default::default()
                },
                |ui| {
                    let canvas =
                        ui.allocate_rect(ui.available_rect_before_wrap(), Sense::click_and_drag());
                    assert!(!canvas.clicked());
                    draw_zoom_pill(ui, rect, camera, &mut commands);
                },
            );
        };
        tick(&mut camera, vec![]);
        let click = |index: f32| {
            let pos = rect.left_center() + vec2((index + 0.5) * ZOOM_BUTTON, 0.);
            let button = |pressed| Event::PointerButton {
                pos,
                pressed,
                button: PointerButton::Primary,
                modifiers: egui::Modifiers::NONE,
            };
            vec![Event::PointerMoved(pos), button(true), button(false)]
        };
        let original = camera;
        tick(&mut camera, click(0.));
        assert_eq!(
            camera,
            MercatorCamera {
                zoom: original.zoom + 1.,
                ..original
            }
        );
        tick(&mut camera, click(1.));
        assert!((camera.zoom - original.zoom).abs() < 1e-9);
        camera.zoom = MercatorCamera::MAX_ZOOM;
        tick(&mut camera, click(0.));
        assert_eq!(camera.zoom, MercatorCamera::MAX_ZOOM);
        camera.zoom = MercatorCamera::MIN_ZOOM;
        tick(&mut camera, click(1.));
        assert_eq!(camera.zoom, MercatorCamera::MIN_ZOOM);
        tick(&mut camera, click(2.));
        assert!(matches!(&commands[..], [UiCommand::RecenterOnSite]));
    }

    #[test]
    fn verification_strip_fits_below_commands_and_highlights_independent_scores() {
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
        for (width, rows) in [(380.0, 3), (540.0, 2), (960.0, 1)] {
            let area = Rect::from_min_size(pos2(8.0, COMMAND_CLEARANCE), vec2(width, 80.0));
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                let strip = draw_verification_strip(ui, area, &rep, &mut Vec::new()).unwrap();
                assert!(area.contains_rect(strip));
                assert!(strip.top() >= COMMAND_CLEARANCE);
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
            assert_eq!(text.rows.len(), rows);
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
    fn compact_verification_and_layer_pill_fit_beside_swipe_grip() {
        let ctx = egui::Context::default();
        let pane = Rect::from_min_size(Pos2::ZERO, vec2(720., 480.));
        let grip = swipe_grip_rect(pane, pane.center().x);
        let area = Rect::from_center_size(pos2(360., 184.), vec2(320., 44.));
        let _ = ctx.run_ui(Default::default(), |ui| {
            let strip =
                draw_verification_strip(ui, area, &Default::default(), &mut Vec::new()).unwrap();
            assert!(area.contains_rect(strip));
            let (pill, _) = draw_tactical_layer_pill(
                ui,
                pane,
                area.bottom() + 8.,
                None,
                Some(grip),
                rs_arwen::TacticalRasterLayer::ProbUh75,
            )
            .unwrap();
            assert!(pane.contains_rect(pill));
            assert!(!pill.intersects(grip));
            assert!(!pill.intersects(area));
        });
    }

    #[test]
    fn pane_hairlines_are_one_physical_pixel_and_follow_focus() {
        let ctx = egui::Context::default();
        let area = Rect::from_min_size(Pos2::ZERO, vec2(800., 600.));
        for scale in [1.0, 1.5, 2.0] {
            ctx.set_pixels_per_point(scale);
            for layout in [PaneLayout::Dual, PaneLayout::Quad] {
                let panes = compute_pane_rects(area, layout);
                let active = panes.len() - 1;
                let out = ctx.run_ui(Default::default(), |ui| {
                    draw_pane_dividers(ui.painter(), area, &panes, active);
                });
                let hairlines: Vec<_> = out.shapes.iter().filter(|s| matches!(
                    &s.shape, egui::Shape::LineSegment { stroke, .. } if stroke.width == scale.recip()
                )).collect();
                assert_eq!(
                    hairlines.len(),
                    if layout == PaneLayout::Quad { 3 } else { 2 }
                );
                let focus = hairlines.last().unwrap();
                assert_eq!(focus.clip_rect, panes[active]);
                let egui::Shape::LineSegment { points, .. } = &focus.shape else {
                    unreachable!()
                };
                let expected_y = (panes[active].top() * scale).round() + 0.5;
                assert_eq!(points[0].y, points[1].y);
                assert!(
                    (points[0].y * scale - expected_y).abs() < 0.001,
                    "{points:?} at {scale}x"
                );
            }
        }
    }

    #[test]
    fn swipe_divider_has_luminous_core_and_grip_stays_on_screen() {
        let ctx = egui::Context::default();
        let area = Rect::from_min_size(pos2(10.0, 12.0), vec2(400.0, 240.0));
        for scale in [1.0, 1.5, 2.0] {
            ctx.set_pixels_per_point(scale);
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_divider(ui.painter(), area, 210.1, false);
            });
            let line = egui::Shape::vline(210.0 + 0.5 / scale, area.y_range(), (1.5, ACCENT_CYAN));
            assert!(output.shapes.iter().any(|s| s.shape == line));
            for tag in ["OBS", "SIM"] {
                assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                    egui::Shape::Text(t) if t.galley.text() == tag
                        && s.clip_rect.contains_rect(Rect::from_min_size(t.pos, t.galley.size()))
                        && area.contains_rect(s.clip_rect)
                )));
            }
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
        for height in [140.0, 240.0] {
            let area = Rect::from_min_size(Pos2::ZERO, vec2(180.0, height));
            let grip = Rect::from_center_size(area.right_center(), SWIPE_GRIP_SIZE);
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                draw_missing_obs_prompt(ui, area, Some(grip), &mut Vec::new());
            });
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                egui::Shape::Rect(r) if r.fill == BG_PANEL
                    && r.corner_radius.nw == 10
                    && r.rect.top() >= COMMAND_CLEARANCE && !r.rect.intersects(grip)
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
        // Give SIM a distinct site at the right-hand Swipe test position so a
        // correct product paired with the wrong frame still fails the range check.
        let (site_lat, site_lon) = state.camera.screen_to_lat_lon(760., 230., 960., 540.);
        let sim = CompactFrame {
            id: 2,
            site_lat,
            site_lon,
            source_label: "ArWen".into(),
            timestamp_utc: frame.timestamp_utc + chrono::Duration::minutes(2),
            ..frame.clone()
        };
        let panes = [0, 1].map(|idx| PaneViewData {
            pane_index: idx,
            product: if idx == 0 {
                Product::Reflectivity
            } else {
                Product::CompositeReflectivity
            },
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
            let mut sizes = PaneList::default();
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
                        if let TextureId::User(id) = mesh.texture_id
                            && let Some(group) = clips.get_mut(id as usize)
                        {
                            group.push(shape.clip_rect);
                        }
                    }
                    Shape::Text(t) => {
                        let label = t.galley.text();
                        if label.contains("CSI35") {
                            assert!(t.pos.y >= COMMAND_CLEARANCE);
                        }
                        if label == "TMP" {
                            assert!(
                                t.pos.y + t.galley.size().y <= screen.bottom() - TIMELINE_CLEARANCE
                            );
                        }
                        let accent = match label {
                            "OBS · KTLX · 18:00Z" => Some(ACCENT_PHOSPHOR),
                            "SIM · ArWen · 18:02Z · Δ+2m" => Some(ACCENT_AMBER),
                            _ => None,
                        };
                        if let Some(accent) = accent {
                            let format = &t.galley.job.sections.first().unwrap().format;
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
        assert_eq!(*sizes, [(0, (479, 540)), (1, (479, 540))]);
        assert!(labels.iter().any(|s| s == "OBS · KTLX · 18:00Z"));
        assert!(labels.iter().any(|s| s == "SIM · ArWen · 18:02Z · Δ+2m"));
        let [obs, sim, meso] = clips;
        assert_eq!(obs.first().unwrap().right(), 479.);
        assert_eq!(sim.first().unwrap().left(), 481.);
        assert_eq!(meso, sim);
        let obs_pos = pos2(220., 230.);
        let sim_pos = pos2(760., 230.);
        let hover = |pos| vec![Event::PointerMoved(pos)];
        let probe_code =
            |labels: &[String], code: &str| labels.iter().filter(|s| *s == code).count();
        let (_, _, obs_labels) = tick(&mut state, hover(obs_pos));
        let (_, _, sim_labels) = tick(&mut state, hover(sim_pos));
        assert_eq!(
            probe_code(&obs_labels, "REF"),
            probe_code(&sim_labels, "REF") + 1
        );
        assert_eq!(
            probe_code(&sim_labels, "CREF"),
            probe_code(&obs_labels, "CREF") + 1
        );
        state.compare_mode = CompareMode::Swipe;
        let (sizes, clips, labels) = tick(&mut state, vec![]);
        assert_eq!(strip_count(&labels), 1);
        assert_eq!(*sizes, [(0, (960, 540)), (1, (960, 540))]);
        let [obs, sim, meso] = clips;
        assert_eq!(obs.first().unwrap().right(), 480.);
        assert_eq!(sim.first().unwrap().left(), 480.);
        assert_eq!(meso, sim);
        let (_, _, obs_labels) = tick(&mut state, hover(obs_pos));
        let (_, _, sim_labels) = tick(&mut state, hover(sim_pos));
        assert_eq!(
            probe_code(&obs_labels, "REF"),
            probe_code(&sim_labels, "REF") + 1
        );
        assert_eq!(
            probe_code(&sim_labels, "CREF"),
            probe_code(&obs_labels, "CREF") + 1
        );
        assert_eq!(
            state.hover_lat_lon,
            Some(state.camera.screen_to_lat_lon(760., 230., 960., 540.))
        );
        assert!(sim_labels.iter().any(|s| s.starts_with("0.0 km · ")));
        assert!(!obs_labels.iter().any(|s| s.starts_with("0.0 km · ")));
        assert!(sim_labels.iter().any(|s| s == "No data"));

        // The live CPU grid can change independently of the map texture.
        let surface = rs_arwen::run_barnes_surface_analysis(
            &[],
            site_lat,
            site_lon,
            3,
            3,
            1000.,
            Default::default(),
        );
        let mut grid = rs_arwen::meso_grid_from_barnes(&surface, frame.timestamp_utc);
        grid.t2_f.fill(82.);
        grid.td2_f.fill(69.);
        let id = egui::Id::new("active_meso_grid_probe");
        ctx.data_mut(|d| d.insert_temp(id, std::sync::Arc::new(grid.clone())));
        let (_, _, surface_labels) = tick(&mut state, hover(sim_pos));
        assert!(surface_labels.iter().any(|s| s.starts_with("T2 82")));
        assert!(surface_labels.iter().any(|s| s.starts_with("Td2 69")));
        assert!(!surface_labels.iter().any(|s| s.starts_with("ECAPE ")));
        grid.source_label = "ArWen".into();
        grid.ecape.fill(1800.);
        grid.srh05.fill(135.);
        grid.stp_eff.fill(2.5);
        grid.vppgf.fill(6.);
        ctx.data_mut(|d| d.insert_temp(id, std::sync::Arc::new(grid)));
        let (_, _, model_labels) = tick(&mut state, hover(sim_pos));
        for reading in [
            "ECAPE 1800",
            "SRH500 135",
            "STP-E 2.5",
            "VPPGF +6.0",
            "T2 82",
            "Td2 69",
        ] {
            assert!(
                model_labels.iter().any(|s| s.starts_with(reading)),
                "{reading} absent from {model_labels:?}"
            );
        }
        ctx.data_mut(|d| d.remove::<std::sync::Arc<rs_core::MesoGrid2D>>(id));
        state.ruler.active = true;
        assert!(
            !tick(&mut state, hover(sim_pos))
                .2
                .iter()
                .any(|s| s == "No data")
        );
        state.ruler.active = false;
        state.rhi_drawing = true;
        assert!(
            !tick(&mut state, hover(obs_pos))
                .2
                .iter()
                .any(|s| s == "No data")
        );
        state.rhi_drawing = false;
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
        let (_, _, dragging) = tick(&mut state, vec![Event::PointerMoved(end)]);
        assert!(!dragging.iter().any(|s| s == "No data"));
        tick(&mut state, vec![press(end, false)]);
        assert_eq!(state.camera, camera);
        assert_eq!(state.compare_swipe_pos, 0.75);
        state.meso.plot_only = true;
        let (_, clips, labels) = tick(&mut state, vec![]);
        let [obs, sim, meso] = clips;
        assert_eq!(obs.first().unwrap().right(), 720.);
        assert!(sim.is_empty());
        assert_eq!(meso.first().unwrap().left(), 720.);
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
        let [obs, _, meso] = clips;
        assert!(obs.is_empty());
        assert_eq!(meso, [screen]);
    }

    fn empty_map<'a>(
        tiles: &'a TileManager,
        vectors: &'a VectorTileManager,
        site_lat_lon: (f64, f64),
    ) -> PaneRenderInput<'a> {
        PaneRenderInput {
            panes: &[],
            meso_fill: None,
            meso_contours: &[],
            meso_contour_field: None,
            meso_barbs: &[],
            basemap_style: BasemapStyle::VectorOnly,
            tile_manager: tiles,
            vector_tile_manager: vectors,
            alerts: &[],
            detections: &[],
            rotation_tracks: &[],
            mping_reports: &[],
            current_frame: None,
            obs_frame: None,
            sim_frame: None,
            compare_delta_min: None,
            obs_count: 0,
            sim_count: 0,
            site_lat_lon,
        }
    }

    fn map_frames(
        ctx: &egui::Context,
        screen: Rect,
    ) -> impl FnMut(&mut UiState, Vec<egui::Event>) -> egui::FullOutput {
        let mut render = map_frames_with_commands(ctx, screen);
        move |state, events| render(state, events).0
    }

    fn map_frames_with_commands(
        ctx: &egui::Context,
        screen: Rect,
    ) -> impl FnMut(&mut UiState, Vec<egui::Event>) -> (egui::FullOutput, Vec<UiCommand>) {
        let folder = rs_ingest::default_cache_dir().join("tiles");
        let tiles = TileManager::new(folder.clone());
        let vectors = VectorTileManager::new(folder);
        let mut cache = TileTextureCache::new();
        move |state, events| {
            state.overlays.show_basemap = false;
            let input = empty_map(&tiles, &vectors, (35.33, -97.28));
            let raw = egui::RawInput {
                screen_rect: Some(screen),
                predicted_dt: 1.0 / 60.0,
                events,
                ..Default::default()
            };
            let mut commands = Vec::new();
            let out = ctx.run_ui(raw, |ui| {
                draw_multi_pane_viewport(ui, state, &mut cache, &input, &mut commands);
            });
            (out, commands)
        }
    }

    #[test]
    fn cursor_probe_tracks_live_dualpol_even_with_map_badges_hidden() {
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960., 640.));
        let mut tick = map_frames(&ctx, screen);
        let mut state = UiState {
            show_dualpol_badges: false,
            cursor_probe_enabled: true,
            ..Default::default()
        };
        tick(&mut state, vec![]);
        tick(&mut state, vec![egui::Event::PointerMoved(screen.center())]);
        let (lat, lon) = state.hover_lat_lon.unwrap();
        state.dualpol_report.freezing_level_km_agl = 3.8;
        state
            .dualpol_report
            .zdr_columns
            .push(rs_arwen::ZdrColumnSignature {
                lat,
                lon,
                max_height_above_0c_km: 1.3,
                peak_zdr_db: 3.4,
                area_km2: 6.,
                tilts_detected: 3,
            });
        let (y, x) = rs_core::destination_lat_lon(lat, lon, 14., 90.);
        state.dualpol_report.tds_3d.push(rs_arwen::Tds3DSignature {
            lat: y,
            lon: x,
            debris_top_km_agl: 4.8,
            min_cc: 0.58,
            peak_ref_dbz: 56.,
            max_delta_vr_mps: 34.,
            tilts_detected: 3,
        });
        // Refresh the live report under a stationary pointer.
        let mut callouts = |state: &mut UiState| {
            tick(state, vec![])
                .shapes
                .into_iter()
                .filter_map(|s| {
                    let egui::Shape::Text(t) = s.shape else {
                        return None;
                    };
                    let label = t.galley.text();
                    (label.starts_with("TDS ") || label.starts_with("ZDR COL "))
                        .then(|| (label.to_owned(), t.galley.job.sections[0].format.color))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            callouts(&mut state),
            [(
                "TDS 4.8 km AGL · CC 0.58 · 14.0 km".into(),
                Color32::from_rgb(255, 101, 123)
            )]
        );
        state.dualpol_report.tds_3d.clear();
        assert_eq!(
            callouts(&mut state),
            [(
                "ZDR COL +3.4 dB · TOP 5.1 km".into(),
                Color32::from_rgb(255, 187, 80)
            )]
        );
        let column = &mut state.dualpol_report.zdr_columns[0];
        (column.lat, column.lon) = rs_core::destination_lat_lon(lat, lon, 14.1, 90.);
        assert!(callouts(&mut state).is_empty());
    }

    fn primary_button(pos: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        }
    }

    fn click_at(pos: Pos2) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            primary_button(pos, true),
            primary_button(pos, false),
        ]
    }

    #[test]
    fn swipe_glow_follows_hover_and_drag_capture() {
        use egui::Event::PointerMoved;
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960., 540.));
        let mut tick = map_frames(&ctx, screen);
        let mut state = UiState {
            compare_mode: CompareMode::Swipe,
            compare_swipe_pos: 0.5,
            ..Default::default()
        };
        let mut glowing = |events| {
            let out = tick(&mut state, events);
            let x = (screen.width() * state.compare_swipe_pos)
                .round_to_pixel_center(out.pixels_per_point);
            let halo = egui::Shape::vline(
                x,
                screen.y_range(),
                (24., ACCENT_CYAN.gamma_multiply_u8(12)),
            );
            out.shapes.iter().any(|s| s.shape == halo)
        };
        let start = screen.center();
        let end = start + vec2(180., 0.);
        assert!(!glowing(vec![]));
        assert!(glowing(vec![PointerMoved(start)]));
        assert!(glowing(vec![primary_button(start, true)]));
        assert!(glowing(vec![PointerMoved(end)]));
        assert_eq!(state.compare_swipe_pos, end.x / screen.width());
    }

    #[test]
    fn verification_png_click_exports_once_and_clears_swipe_grip() {
        use crate::layout_engine::{HudLayoutInput, solve_hud_layout};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960., 540.));
        let mut tick = map_frames_with_commands(&ctx, screen);
        let mut state = UiState {
            compare_mode: CompareMode::Swipe,
            compare_swipe_pos: 0.5,
            verify_report: Some(Default::default()),
            ..Default::default()
        };
        let mut slots = solve_hud_layout(HudLayoutInput {
            screen,
            rhi_dock_height: 0.,
            sim_island_active: true,
            compare_verify_active: true,
            meso_dock_open: false,
            right_inspector_open: false,
            toasts_count: 0,
        });
        let mut render = |state: &mut UiState, area, events| {
            slots.verify_strip = Some(area);
            ctx.data_mut(|d| d.insert_temp(egui::Id::new("hud_slot_rects"), slots));
            tick(state, events)
        };
        let area = Rect::from_center_size(pos2(480., 180.), vec2(320., 44.));
        let (out, commands) = render(&mut state, area, vec![]);
        assert!(commands.is_empty());
        let png = out
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == "PNG" => {
                    assert!(
                        s.clip_rect
                            .contains_rect(Rect::from_min_size(t.pos, t.galley.size()))
                    );
                    Some(s.clip_rect)
                }
                _ => None,
            })
            .unwrap();
        assert!(area.contains_rect(png));
        assert!(!png.intersects(swipe_grip_rect(screen, screen.center().x)));
        let (_, commands) = render(&mut state, area, click_at(png.center()));
        assert!(matches!(
            commands.as_slice(),
            [UiCommand::ExportSnapshotPng]
        ));
        assert_eq!(state.compare_swipe_pos, 0.5);

        // Keep the compact scores alone when even the small action won't fit.
        let narrow = Rect::from_center_size(area.center(), vec2(210., 44.));
        let (out, _) = render(&mut state, narrow, vec![]);
        assert!(out.shapes.iter().any(
            |s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text().contains("CSI35"))
        ));
        assert!(
            !out.shapes
                .iter()
                .any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text() == "PNG"))
        );
        let blocked = Rect::from_center_size(screen.center(), area.size());
        let (out, _) = render(&mut state, blocked, vec![]);
        assert!(
            !out.shapes
                .iter()
                .any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text() == "PNG"))
        );
    }

    #[test]
    fn compare_shortcuts_cycle_only_the_clicked_source() {
        use Product::*;
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1100., 640.));
        for compare_mode in [CompareMode::Swipe, CompareMode::SideBySide] {
            let ctx = egui::Context::default();
            let mut tick = map_frames(&ctx, screen);
            let mut state = UiState {
                compare_mode,
                ..Default::default()
            };
            for (side, next) in [
                (0, Velocity),
                (0, CorrelationCoefficient),
                (0, DifferentialReflectivity),
                (0, Reflectivity),
                (1, Reflectivity),
                (1, Velocity),
                (1, Reflectivity),
            ] {
                let other = state.pane_product(1 - side);
                let label = format!("Next {}", next.short_code());
                let out = tick(&mut state, vec![]);
                let pos = out
                    .shapes
                    .iter()
                    .find_map(|s| match &s.shape {
                        egui::Shape::Text(t)
                            if t.galley.text() == label
                                && (t.pos.x > screen.center().x) == (side == 1) =>
                        {
                            Some(s.clip_rect.center())
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("missing {label} for side {side}"));
                tick(&mut state, click_at(pos));
                assert_eq!(state.active_pane, side);
                assert_eq!(state.pane_product(side), next);
                assert_eq!(state.pane_product(1 - side), other);
            }
        }
    }

    #[test]
    fn hover_reticles_follow_only_sibling_maps_and_clear_on_exit() {
        use egui::{Event, epaint::Shape};
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 640.0));
        let ctx = egui::Context::default();
        let mut tick = map_frames(&ctx, screen);
        let sky = ACCENT_CYAN.gamma_multiply_u8(210);
        for (layout, compare_mode) in [
            (PaneLayout::Dual, CompareMode::Off),
            (PaneLayout::Quad, CompareMode::Off),
            (PaneLayout::Single, CompareMode::SideBySide),
            (PaneLayout::Quad, CompareMode::Swipe),
        ] {
            let mut state = UiState {
                layout,
                compare_mode,
                ..Default::default()
            };
            let panes = map_rects(screen, &state);
            state.active_pane = panes.len() - 1;
            tick(&mut state, vec![]);
            // The left arm extends past the map edge and must be clipped.
            let offset = vec2(8.0, 190.0);
            let pos = panes[0].min + offset;
            let out = tick(&mut state, vec![Event::PointerMoved(pos)]);
            assert!(state.hover_lat_lon.is_some());
            for (idx, pane) in panes.iter().enumerate() {
                let center = pane.min + offset;
                let mut dots = 0;
                let mut arms = 0;
                for shape in out.shapes.iter().filter(|s| s.clip_rect == *pane) {
                    match &shape.shape {
                        Shape::Circle(dot) if dot.fill == sky => {
                            assert!(dot.center.distance(center) < 0.01);
                            assert_eq!(dot.radius, 1.5);
                            dots += 1;
                        }
                        Shape::LineSegment { points, stroke } if stroke.color == sky => {
                            assert!((points[0].distance(center) - 4.0).abs() < 0.01);
                            assert!((points[1].distance(points[0]) - 16.0).abs() < 0.01);
                            arms += 1;
                        }
                        _ => {}
                    }
                }
                assert_eq!((dots, arms), if idx == 0 { (0, 0) } else { (1, 4) });
            }
            let out = tick(&mut state, vec![Event::PointerGone]);
            assert_eq!(state.hover_lat_lon, None);
            assert!(!out.shapes.iter().any(|s| match &s.shape {
                Shape::Circle(dot) => dot.fill == sky,
                Shape::LineSegment { stroke, .. } => stroke.color == sky,
                _ => false,
            }));
        }
    }

    #[test]
    fn camera_fly_to_eases_then_snaps_and_clears() {
        let ctx = egui::Context::default();
        let mut tick = map_frames(&ctx, Rect::from_min_size(Pos2::ZERO, vec2(960.0, 640.0)));
        let mut state = UiState::default();
        let start = state.camera;
        let target = MercatorCamera {
            center_lat: 36.5,
            center_lon: -99.0,
            zoom: 10.0,
        };
        request_camera_fly_to(&ctx, target.center_lat, target.center_lon, target.zoom);
        for frame in 1..=18 {
            tick(&mut state, vec![]);
            let ease = 1.0 - (-12.0 * f64::from(frame) / 60.0).exp();
            for (from, to, current) in [
                (start.center_lat, target.center_lat, state.camera.center_lat),
                (start.center_lon, target.center_lon, state.camera.center_lon),
                (start.zoom, target.zoom, state.camera.zoom),
            ] {
                assert!((current - (from + (to - from) * ease)).abs() < 1e-6);
            }
        }
        for _ in 0..42 {
            tick(&mut state, vec![]);
            if state.camera == target {
                break;
            }
        }
        assert_eq!(state.camera, target);
        state.camera = start;
        tick(&mut state, vec![]);
        assert_eq!(state.camera, start);
    }

    #[test]
    fn dragging_and_scrolling_interrupt_camera_fly_to_before_it_steps() {
        use egui::{Event, Modifiers, MouseWheelUnit};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(960.0, 640.0));
        let mut tick = map_frames(&ctx, screen);
        let mut state = UiState::default();
        let start = screen.center();
        let end = start + vec2(32.0, 12.0);
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        request_camera_fly_to(&ctx, 37.0, -99.0, 11.0);
        tick(&mut state, vec![Event::PointerMoved(start)]);
        tick(&mut state, vec![button(start, true)]);
        let mut expected = state.camera;
        expected.pan_by_pixels(32.0, 12.0);
        tick(&mut state, vec![Event::PointerMoved(end)]);
        assert_eq!(state.camera, expected);
        tick(&mut state, vec![button(end, false)]);
        tick(&mut state, vec![]);
        assert_eq!(state.camera, expected);

        request_camera_fly_to(&ctx, 37.0, -99.0, 11.0);
        let scroll = Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0.0, -4.0),
            phase: egui::TouchPhase::Move,
            modifiers: Modifiers::NONE,
        };
        tick(&mut state, vec![Event::PointerMoved(start), scroll]);
        assert!(state.camera.zoom < expected.zoom);
        assert!((state.camera.center_lat - expected.center_lat).abs() < 1e-9);
        assert!((state.camera.center_lon - expected.center_lon).abs() < 1e-9);
        assert!(ctx.data(|data| {
            data.get_temp::<MercatorCamera>(camera_fly_to_id())
                .is_none()
        }));
    }

    #[test]
    fn tactical_legend_clears_radar_and_grip_on_a_short_swipe_pane() {
        let pane = Rect::from_min_size(Pos2::ZERO, vec2(720.0, 340.0));
        let grip = swipe_grip_rect(pane, 480.0);
        let sim = Rect::from_min_max(pos2(494.0, 132.0), pos2(720.0, 252.0));
        let radar = Rect::from_min_size(pos2(420.0, 208.0), vec2(290.0, 34.0));
        let legend = tactical_legend_rect(sim, &[radar, grip]).unwrap();
        assert!(sim.contains_rect(legend));
        assert!(!legend.intersects(radar));
        assert!(!legend.intersects(grip));
        assert!(legend.width() >= 110.0 && legend.height() >= 26.0);
        assert!(tactical_legend_rect(sim.with_min_x(610.0), &[radar, grip]).is_none());
    }

    #[test]
    fn empty_sim_card_dispatches_both_actions_in_compare_and_narrow_swipe() {
        use crate::layout_engine::{HudLayoutInput, solve_hud_layout};
        use egui::{Event, Shape};

        let folder = rs_ingest::default_cache_dir().join("tiles");
        let tiles = TileManager::new(folder.clone());
        let vectors = VectorTileManager::new(folder);
        let input = empty_map(&tiles, &vectors, (35.33, -97.28));
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 960.0));
        for mode in [CompareMode::SideBySide, CompareMode::Swipe] {
            let ctx = egui::Context::default();
            let slots = solve_hud_layout(HudLayoutInput {
                screen,
                sim_island_active: false,
                meso_dock_open: false,
                right_inspector_open: false,
                compare_verify_active: false,
                rhi_dock_height: 0.0,
                toasts_count: 4,
            });
            ctx.data_mut(|d| d.insert_temp(egui::Id::new("hud_slot_rects"), slots));
            let mut cache = TileTextureCache::new();
            let mut state = UiState {
                compare_mode: mode,
                compare_swipe_pos: 0.8,
                ..Default::default()
            };
            state.overlays.show_basemap = false;
            let mut render = |state: &mut UiState, events| {
                let mut commands = Vec::new();
                let raw = egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                };
                let out = ctx.run_ui(raw, |ui| {
                    draw_multi_pane_viewport(ui, state, &mut cache, &input, &mut commands);
                });
                (out.shapes, commands)
            };
            let (shapes, commands) = render(&mut state, vec![]);
            assert!(commands.is_empty());
            let label = |text: &str| {
                shapes
                    .iter()
                    .find_map(|s| match &s.shape {
                        Shape::Text(t) if t.galley.text() == text => {
                            let rect = Rect::from_min_size(t.pos, t.galley.size());
                            assert!(s.clip_rect.contains_rect(rect));
                            Some(rect)
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("missing {text} in {mode:?}"))
            };
            let title = label("No ArWen / FlashDA Simulation Loaded");
            let primary = label("Launch FlashDA Nowcast");
            let secondary = label("Open ArWen Studio");
            let card = shapes
                .iter()
                .find_map(|s| {
                    let Shape::Vec(parts) = &s.shape else {
                        return None;
                    };
                    match parts.last()? {
                        Shape::Rect(frame) if frame.rect.contains_rect(title) => Some(frame.rect),
                        _ => None,
                    }
                })
                .expect("painted simulation card");
            assert!(card.contains_rect(primary) && card.contains_rect(secondary));
            assert!(!card.intersects(slots.toast_region()));
            assert!(!card.intersects(slots.bottom_timeline));
            if mode == CompareMode::Swipe {
                assert!(card.left() >= 800.0);
                assert!(!card.intersects(swipe_grip_rect(screen, 800.0)));
            } else {
                assert!(card.left() >= screen.center().x);
            }
            let click = |pos| {
                let button = |pressed| Event::PointerButton {
                    pos,
                    pressed,
                    button: PointerButton::Primary,
                    modifiers: egui::Modifiers::NONE,
                };
                vec![Event::PointerMoved(pos), button(true), button(false)]
            };
            let (_, commands) = render(&mut state, click(primary.center()));
            assert!(matches!(
                commands.as_slice(),
                [UiCommand::LaunchFlashDaNowcast]
            ));
            assert!(!state.arwen_modal_open);
            let (_, commands) = render(&mut state, click(secondary.center()));
            assert!(commands.is_empty());
            assert!(state.arwen_modal_open);
        }
    }

    #[test]
    fn swipe_keeps_focused_badges_and_model_raster_separate_and_honors_hud_slots() {
        use crate::layout_engine::{HudLayoutInput, solve_hud_layout};
        use egui::{Event, Shape, TextureId};

        let ctx = egui::Context::default();
        let mut state = UiState {
            compare_mode: CompareMode::Swipe,
            compare_swipe_pos: 0.5,
            active_pane: 0,
            active_tactical_layer: Some(rs_arwen::TacticalRasterLayer::FlashDaDeltaDbz),
            show_dualpol_badges: true,
            verify_report: Some(Default::default()),
            ..Default::default()
        };
        state.overlays.show_basemap = false;
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.));
        let slots = solve_hud_layout(HudLayoutInput {
            screen,
            rhi_dock_height: 150.,
            sim_island_active: true,
            compare_verify_active: true,
            meso_dock_open: false,
            right_inspector_open: true,
            toasts_count: 4,
        });
        let pane = Rect::from_min_size(Pos2::ZERO, vec2(1280., 650.));
        let texture = TextureId::User(91);
        let bounds = state.camera.viewport_bounds(700., 400.);
        ctx.data_mut(|data| {
            data.insert_temp(egui::Id::new("hud_slot_rects"), slots);
            data.insert_temp(
                egui::Id::new("active_tactical_raster"),
                Some((texture, bounds)),
            );
        });
        let (lat, lon) = state.camera.screen_to_lat_lon(180., 320., 1280., 650.);
        state
            .dualpol_report
            .zdr_columns
            .push(rs_arwen::ZdrColumnSignature {
                lat,
                lon,
                max_height_above_0c_km: 2.5,
                peak_zdr_db: 3.1,
                area_km2: 6.,
                tilts_detected: 3,
            });
        let (lat, lon) = state.camera.screen_to_lat_lon(180., 420., 1280., 650.);
        state.dualpol_report.tds_3d.push(rs_arwen::Tds3DSignature {
            lat,
            lon,
            debris_top_km_agl: 1.8,
            min_cc: 0.62,
            peak_ref_dbz: 48.,
            max_delta_vr_mps: 34.,
            tilts_detected: 2,
        });
        let folder = rs_ingest::default_cache_dir().join("tiles");
        let tiles = TileManager::new(folder.clone());
        let vectors = VectorTileManager::new(folder);
        let input = empty_map(&tiles, &vectors, (lat, lon));
        let mut cache = TileTextureCache::new();
        let mut render = |state: &mut UiState, events| {
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(pane),
                    events,
                    ..Default::default()
                },
                |ui| {
                    draw_multi_pane_viewport(ui, state, &mut cache, &input, &mut Vec::new());
                },
            )
            .shapes
        };
        let shapes = render(&mut state, vec![]);
        let (clip, raster) = shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Mesh(m) if m.texture_id == texture => Some((s.clip_rect, m)),
                _ => None,
            })
            .unwrap();
        assert_eq!(clip.left(), pane.center().x);
        assert_eq!(
            raster.calc_bounds(),
            radar_destination_rect(pane, &state.camera, Some(bounds))
        );
        assert!(
            raster
                .vertices
                .iter()
                .all(|v| (1..255).contains(&v.color.a()))
        );
        let label = |part: &str| {
            shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text().contains(part) => {
                        Some((s.clip_rect, Rect::from_min_size(t.pos, t.galley.size())))
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing {part}"))
        };
        for text in ["ZDR COL +2.5km", "TDS 1.8km LOFT"] {
            assert_eq!(label(text).0.right(), pane.center().x);
        }
        assert!(slots.verify_strip.unwrap().contains_rect(label("CSI35").1));
        assert!(slots.zoom_pill_rect().contains_rect(label("FIT").1));
        assert!(slots.scale_bar_rect().contains_rect(label(" mi").1));
        assert!(label("FlashDA ΔdBZ").1.top() > slots.verify_strip.unwrap().bottom());
        let strip = |code: &str| {
            shapes
                .iter()
                .find_map(|s| {
                    let Shape::Text(t) = &s.shape else {
                        return None;
                    };
                    if t.galley.text() != code {
                        return None;
                    }
                    shapes.iter().find_map(|s| match &s.shape {
                        Shape::Rect(r) if r.rect.height() == 34.0 && r.rect.contains(t.pos) => {
                            Some(r.rect)
                        }
                        _ => None,
                    })
                })
                .unwrap_or_else(|| panic!("missing {code} strip"))
        };
        let tactical = strip("DDBZ");
        assert!(tactical.right() < pane.center().x);
        for reserved in [
            strip(state.pane_product(0).short_code()),
            slots.product_rail,
            slots.scale_bar_rect(),
            slots.zoom_pill_rect(),
            swipe_grip_rect(pane, pane.center().x),
        ] {
            assert!(!reserved.intersects(tactical));
        }
        let pos = label("×").1.center();
        let press = |pressed| Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        };
        render(
            &mut state,
            vec![Event::PointerMoved(pos), press(true), press(false)],
        );
        assert!(state.active_tactical_layer.is_none());
        state.show_dualpol_badges = false;
        // The engine can leave the last texture in context until its next update.
        for s in render(&mut state, vec![]) {
            match s.shape {
                Shape::Mesh(m) => assert_ne!(m.texture_id, texture),
                Shape::Text(t) => assert!(
                    !["ZDR COL", "TDS ", "FlashDA ΔdBZ", "DDBZ"]
                        .iter()
                        .any(|prefix| t.galley.text().starts_with(prefix))
                ),
                _ => {}
            }
        }
    }

    #[test]
    fn swipe_clips_tactical_layers_to_the_timeline_even_without_pane_textures() {
        let ctx = egui::Context::default();
        let folder = rs_ingest::default_cache_dir().join("tiles");
        let mut cache = TileTextureCache::new();
        let mut state = UiState {
            compare_mode: CompareMode::Swipe,
            active_pane: usize::MAX,
            compare_swipe_pos: f32::NAN,
            ..Default::default()
        };
        state.overlays.show_basemap = false;
        let ll = |x, y| state.camera.screen_to_lat_lon(x, y, 960., 540.);
        let (lat, lon) = ll(240., 230.);
        let (ring_lat, ring_lon) = ll(300., 230.);
        state.detected_boundaries.push(rs_arwen::MesoscaleBoundary {
            kind: rs_arwen::BoundaryKind::ColdFront,
            points_lat_lon: vec![ll(80., 340.), ll(880., 340.)],
            peak_strength: 12.,
            length_km: 120.,
        });
        state.tracked_cells.push(rs_arwen::TrackedStormCell {
            id: "A1".into(),
            lat,
            lon,
            max_dbz: 55.,
            area_km2: 20.,
            motion_dir_deg: 90.,
            motion_speed_kt: 30.,
            dbz_trend_per_10m: 5.,
            trend: rs_arwen::CellTrend::Intensifying,
            history_lat_lon: vec![ll(200., 230.), (lat, lon)],
            forecast_rings: vec![rs_arwen::ForecastConeRing {
                lead_minutes: 15,
                lat: ring_lat,
                lon: ring_lon,
                radius_km: 5.,
            }],
            cone_polygon_lat_lon: vec![(lat, lon), ll(300., 210.), ll(300., 250.)],
        });
        let tiles = TileManager::new(folder.clone());
        let vectors = VectorTileManager::new(folder);
        let input = empty_map(&tiles, &vectors, (lat, lon));
        let mut render = |state: &mut UiState, size| {
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            let out = ctx.run_ui(raw, |ui| {
                let sizes =
                    draw_multi_pane_viewport(ui, state, &mut cache, &input, &mut Vec::new());
                assert_eq!(sizes.len(), 2);
            });
            out.shapes
                .into_iter()
                .filter_map(|s| {
                    let egui::Shape::Text(t) = s.shape else {
                        return None;
                    };
                    let label = t.galley.text();
                    if matches!(label, "CF" | "+15m") || label.starts_with("A1 ") {
                        assert_eq!(s.clip_rect.right(), 480.);
                        Some(label.to_owned())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        let size = vec2(960., 540.);
        let labels = render(&mut state, size);
        assert_eq!(state.compare_swipe_pos, 0.5);
        assert_eq!(state.active_pane, 0);
        assert!(labels.iter().any(|s| s == "CF"));
        assert!(labels.iter().any(|s| s == "A1 · 55 dBZ · E 30kt ^"));
        assert!(labels.iter().any(|s| s == "+15m"));
        state.show_storm_cones = false;
        assert_eq!(render(&mut state, size), ["CF"]);
        state.show_boundaries = false;
        assert!(render(&mut state, size).is_empty());
        for size in [Vec2::ZERO, Vec2::splat(1.), vec2(3., 20.)] {
            assert!(render(&mut state, size).is_empty());
        }
    }

    #[test]
    fn tile_coverage_reuses_stationary_keys_and_tracks_view_changes() {
        let mut coverage = TileCoverage::default();
        let mut camera = MercatorCamera::default();
        let bounds = camera.viewport_bounds(800.0, 600.0);
        let style = BasemapStyle::OpenFreeMapVector;
        coverage.update(bounds, camera.zoom, style);
        assert!(!coverage.vector.is_empty());
        let keys = coverage.vector.as_ptr();
        coverage.update(bounds, camera.zoom, style);
        assert_eq!(coverage.vector.as_ptr(), keys);

        camera.pan_by_pixels(600.0, 0.0);
        let moved = camera.viewport_bounds(800.0, 600.0);
        coverage.update(moved, camera.zoom, style);
        assert_eq!(
            coverage.vector,
            VectorTileManager::visible_vector_tiles(&moved, camera.zoom)
        );
        for style in [BasemapStyle::EsriImagery, BasemapStyle::EsriDarkGray] {
            coverage.update(moved, camera.zoom, style);
            assert!(coverage.vector.is_empty());
            assert_eq!(
                coverage.raster,
                TileManager::visible_tiles(&moved, camera.zoom, style)
            );
        }
    }

    #[test]
    fn minimized_maps_preserve_all_renderer_slots_including_swipe() {
        for compare_mode in [
            CompareMode::Off,
            CompareMode::SideBySide,
            CompareMode::Swipe,
        ] {
            for layout in [PaneLayout::Single, PaneLayout::Dual, PaneLayout::Quad] {
                let state = UiState {
                    compare_mode,
                    layout,
                    ..Default::default()
                };
                for rect in [
                    Rect::ZERO,
                    Rect::NOTHING,
                    Rect::EVERYTHING,
                    Rect::from_min_max(pos2(f32::NAN, 0.0), pos2(800.0, 600.0)),
                    Rect::from_min_max(pos2(-f32::MAX, 0.0), pos2(f32::MAX, 600.0)),
                    Rect::from_min_max(pos2(0.0, f32::MAX * 0.75), pos2(800.0, f32::MAX)),
                    Rect::from_min_size(Pos2::ZERO, vec2(0.0, 400.0)),
                    Rect::from_min_size(Pos2::ZERO, vec2(400.0, 0.0)),
                ] {
                    assert!(map_rects(rect, &state).is_empty());
                    let sizes = pane_sizes(rect, &state);
                    assert_eq!(sizes.len(), state.pane_count());
                    assert!(
                        sizes
                            .iter()
                            .copied()
                            .enumerate()
                            .all(|(i, slot)| slot == (i, (1, 1)))
                    );
                }
            }
        }
    }

    #[test]
    fn pane_layout_rects_partition_cleanly_without_overlap() {
        let total = Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 800.0));

        let single = compute_pane_rects(total, PaneLayout::Single);
        assert_eq!(*single, [total]);

        let dual = compute_pane_rects(total, PaneLayout::Dual);
        let [left, right]: [Rect; 2] = dual[..].try_into().unwrap();
        assert!(!left.intersects(right));
        assert!((left.width() - right.width()).abs() < 1.0);
        assert!((right.left() - left.right() - PANE_DIVIDER_PX).abs() < 1e-3);

        let quad = compute_pane_rects(total, PaneLayout::Quad);
        assert_eq!(quad.len(), 4);
        for (i, a) in quad.iter().enumerate() {
            for (j, &b) in quad.iter().enumerate().skip(i + 1) {
                assert!(!a.intersects(b), "quad panes {i} and {j} overlap");
            }
        }
    }

    #[test]
    fn radar_destination_rejects_invalid_panes_and_overflowing_projections() {
        let cam = MercatorCamera::default();
        let pane = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0));
        let mut bounds = rect_bounds(pane, &cam);
        for rect in [Rect::ZERO, Rect::NOTHING, Rect::EVERYTHING, Rect::NAN] {
            assert_eq!(radar_destination_rect(rect, &cam, Some(bounds)), Rect::ZERO);
        }
        for max in [f64::MAX, f64::INFINITY, f64::NAN] {
            bounds.mx_max = max;
            assert_eq!(radar_destination_rect(pane, &cam, Some(bounds)), pane);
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
