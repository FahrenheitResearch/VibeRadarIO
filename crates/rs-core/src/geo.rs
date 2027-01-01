use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

const EARTH_RADIUS_M: f64 = 6_371_008.8;
const EFFECTIVE_EARTH_RADIUS_M: f64 = EARTH_RADIUS_M * (4.0 / 3.0);
const MAX_MERCATOR_LAT: f64 = 85.051_128_78;

/// Web Mercator viewport bounds in normalized `[0, 1]` world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportBounds {
    pub mx_min: f64,
    pub my_min: f64,
    pub mx_max: f64,
    pub my_max: f64,
    pub world_px: f64,
}

/// Interactive Web Mercator slippy-map camera shared across synchronized multi-panes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MercatorCamera {
    pub center_lat: f64,
    pub center_lon: f64,
    /// Slippy-map zoom level (`2.0..=15.0`). World width = `256 * 2^zoom` px.
    pub zoom: f64,
}

impl Default for MercatorCamera {
    fn default() -> Self {
        Self {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 7.2,
        }
    }
}

/// Convert WGS84 `(lat_deg, lon_deg)` to normalized Web Mercator `(mx, my)` in `[0, 1]`.
#[inline]
pub fn lat_lon_to_merc_norm(lat_deg: f64, lon_deg: f64) -> (f64, f64) {
    let lat = lat_deg.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    let mx = (lon_deg + 180.0) / 360.0;
    let lat_rad = lat.to_radians();
    let my = (1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / PI) * 0.5;
    (mx, my)
}

/// Convert normalized Web Mercator `(mx, my)` in `[0, 1]` to WGS84 `(lat_deg, lon_deg)`.
#[inline]
pub fn merc_norm_to_lat_lon(mx: f64, my: f64) -> (f64, f64) {
    let lon = mx * 360.0 - 180.0;
    let n = PI * (1.0 - 2.0 * my);
    let lat = n.sinh().atan().to_degrees();
    (lat, lon)
}

impl MercatorCamera {
    pub const MIN_ZOOM: f64 = 2.0;
    pub const MAX_ZOOM: f64 = 15.0;

    #[inline]
    pub fn world_px(self) -> f64 {
        256.0 * self.zoom.exp2()
    }

    /// Normalized Web Mercator bounds for a viewport of `(width_px, height_px)`.
    #[inline]
    pub fn viewport_bounds(self, width_px: f64, height_px: f64) -> ViewportBounds {
        let world_px = self.world_px();
        let (cx, cy) = lat_lon_to_merc_norm(self.center_lat, self.center_lon);
        let half_w = (width_px * 0.5) / world_px;
        let half_h = (height_px * 0.5) / world_px;
        ViewportBounds {
            mx_min: cx - half_w,
            mx_max: cx + half_w,
            my_min: cy - half_h,
            my_max: cy + half_h,
            world_px,
        }
    }

    /// Convert viewport-local screen pixel `(sx, sy)` to `(lat_deg, lon_deg)`.
    #[inline]
    pub fn screen_to_lat_lon(self, sx: f64, sy: f64, width_px: f64, height_px: f64) -> (f64, f64) {
        let b = self.viewport_bounds(width_px, height_px);
        let mx = b.mx_min + sx / b.world_px;
        let my = b.my_min + sy / b.world_px;
        merc_norm_to_lat_lon(mx, my)
    }

    /// Convert `(lat_deg, lon_deg)` to viewport-local screen pixel `(sx, sy)`.
    #[inline]
    pub fn lat_lon_to_screen(
        self,
        lat_deg: f64,
        lon_deg: f64,
        width_px: f64,
        height_px: f64,
    ) -> (f32, f32) {
        let b = self.viewport_bounds(width_px, height_px);
        let (mx, my) = lat_lon_to_merc_norm(lat_deg, lon_deg);
        let sx = (mx - b.mx_min) * b.world_px;
        let sy = (my - b.my_min) * b.world_px;
        (sx as f32, sy as f32)
    }

    /// Pan camera by a pointer drag delta `(dx_px, dy_px)` in screen coordinates.
    pub fn pan_by_pixels(&mut self, dx_px: f64, dy_px: f64) {
        let world_px = self.world_px();
        let (cx, cy) = lat_lon_to_merc_norm(self.center_lat, self.center_lon);
        let new_mx = cx - dx_px / world_px;
        let new_my = (cy - dy_px / world_px).clamp(0.01, 0.99);
        let (lat, mut lon) = merc_norm_to_lat_lon(new_mx, new_my);
        if lon > 180.0 {
            lon -= 360.0;
        } else if lon < -180.0 {
            lon += 360.0;
        }
        self.center_lat = lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
        self.center_lon = lon;
    }

    /// Zoom smoothly while anchoring the geographic point under `(sx, sy)`.
    pub fn zoom_at_screen_point(
        &mut self,
        delta_zoom: f64,
        sx: f64,
        sy: f64,
        width_px: f64,
        height_px: f64,
    ) {
        let (anchor_lat, anchor_lon) = self.screen_to_lat_lon(sx, sy, width_px, height_px);
        self.zoom = (self.zoom + delta_zoom).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        let world_px = self.world_px();
        let (ax, ay) = lat_lon_to_merc_norm(anchor_lat, anchor_lon);
        let new_cx = ax + (width_px * 0.5 - sx) / world_px;
        let new_cy = (ay + (height_px * 0.5 - sy) / world_px).clamp(0.01, 0.99);
        let (lat, mut lon) = merc_norm_to_lat_lon(new_cx, new_cy);
        if lon > 180.0 {
            lon -= 360.0;
        } else if lon < -180.0 {
            lon += 360.0;
        }
        self.center_lat = lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
        self.center_lon = lon;
    }

    /// Recenter smoothly on a radar site with a nice default zoom level.
    pub fn focus_site(&mut self, lat: f64, lon: f64, zoom: f64) {
        self.center_lat = lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
        self.center_lon = lon;
        self.zoom = zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
    }
}

/// Great-circle `(distance_km, initial_bearing_deg_cw_from_north)` from point 1 to point 2.
pub fn haversine_bearing_km(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> (f64, f64) {
    let lat1 = lat1_deg.to_radians();
    let lat2 = lat2_deg.to_radians();
    let dlat = lat2 - lat1;
    let dlon = (lon2_deg - lon1_deg).to_radians();

    let sin_dlat = (dlat * 0.5).sin();
    let sin_dlon = (dlon * 0.5).sin();
    let a = sin_dlat * sin_dlat + lat1.cos() * lat2.cos() * sin_dlon * sin_dlon;
    let c = 2.0 * a.sqrt().min(1.0).asin();
    let dist_km = (EARTH_RADIUS_M * c) * 0.001;

    let y = dlon.sin() * lat2.cos();
    let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
    let bearing = (y.atan2(x).to_degrees() + 360.0) % 360.0;
    (dist_km, bearing)
}

/// Destination `(lat_deg, lon_deg)` starting from `(lat_deg, lon_deg)` moving `distance_km`
/// along `bearing_deg` clockwise from north.
pub fn destination_lat_lon(
    lat_deg: f64,
    lon_deg: f64,
    distance_km: f64,
    bearing_deg: f64,
) -> (f64, f64) {
    let lat1 = lat_deg.to_radians();
    let lon1 = lon_deg.to_radians();
    let brng = bearing_deg.to_radians();
    let ang = (distance_km * 1000.0) / EARTH_RADIUS_M;
    let sin_lat2 = lat1.sin() * ang.cos() + lat1.cos() * ang.sin() * brng.cos();
    let lat2 = sin_lat2.clamp(-1.0, 1.0).asin();
    let y = brng.sin() * ang.sin() * lat1.cos();
    let x = ang.cos() - lat1.sin() * lat2.sin();
    let lon2 = lon1 + y.atan2(x);
    (
        lat2.to_degrees(),
        ((lon2.to_degrees() + 540.0) % 360.0) - 180.0,
    )
}

/// Standard 4/3 effective Earth radius radar beam height `(msl_m, agl_m)`.
pub fn beam_height_m_43(slant_range_m: f64, elev_deg: f64, radar_elev_m: f64) -> (f64, f64) {
    let el = elev_deg.to_radians();
    let r = slant_range_m.max(0.0);
    let agl = (r * r
        + EFFECTIVE_EARTH_RADIUS_M * EFFECTIVE_EARTH_RADIUS_M
        + 2.0 * r * EFFECTIVE_EARTH_RADIUS_M * el.sin())
    .sqrt()
        - EFFECTIVE_EARTH_RADIUS_M;
    (agl + radar_elev_m, agl)
}
