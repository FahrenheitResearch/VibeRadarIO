//! Live National Weather Service (NWS) active warnings & alerts overlay manager
//! with GeoJSON `Polygon`/`MultiPolygon` parsing and ray-casting point-in-polygon hit testing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const NWS_ALERTS_URL: &str =
    "https://api.weather.gov/alerts/active?status=actual&message_type=alert,update";
const NWS_USER_AGENT: &str = "VibeRadarIO/0.1 (weather radar workstation)";

/// Errors produced when fetching or parsing NWS alerts.
#[derive(Debug, Error)]
pub enum AlertError {
    #[error("HTTP request error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("NWS API returned HTTP status {0}")]
    HttpStatus(u16),
    #[error("invalid NWS GeoJSON payload: {0}")]
    Json(#[from] serde_json::Error),
}

/// Classification of NWS active warnings and watches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AlertKind {
    TornadoWarning,
    SevereThunderstormWarning,
    FlashFloodWarning,
    SpecialMarineWarning,
    TornadoWatch,
    SevereThunderstormWatch,
    Other,
}

impl AlertKind {
    /// Classify an NWS `properties.event` string into an `AlertKind`.
    pub fn from_event(event: &str) -> Self {
        let lower = event.trim().to_ascii_lowercase();
        match lower.as_str() {
            "tornado warning" => Self::TornadoWarning,
            "severe thunderstorm warning" => Self::SevereThunderstormWarning,
            "flash flood warning" => Self::FlashFloodWarning,
            "special marine warning" => Self::SpecialMarineWarning,
            "tornado watch" => Self::TornadoWatch,
            "severe thunderstorm watch" => Self::SevereThunderstormWatch,
            _ => Self::Other,
        }
    }

    /// Priority rank (higher = more severe). Used for z-ordering and `hit_test` priority.
    pub fn severity_rank(self) -> u8 {
        match self {
            Self::TornadoWarning => 6,
            Self::SevereThunderstormWarning => 5,
            Self::FlashFloodWarning => 4,
            Self::SpecialMarineWarning => 3,
            Self::TornadoWatch => 2,
            Self::SevereThunderstormWatch => 1,
            Self::Other => 0,
        }
    }

    /// Authentic RadarScope-style polygon outline RGBA color.
    pub fn stroke_rgba(self) -> [u8; 4] {
        match self {
            Self::TornadoWarning => [255, 28, 28, 255],
            Self::SevereThunderstormWarning => [255, 215, 0, 255],
            Self::FlashFloodWarning => [36, 224, 92, 255],
            Self::SpecialMarineWarning => [255, 145, 0, 255],
            Self::TornadoWatch => [255, 72, 140, 220],
            Self::SevereThunderstormWatch => [240, 225, 115, 210],
            Self::Other => [105, 190, 255, 195],
        }
    }

    /// Translucent polygon interior fill RGBA color.
    pub fn fill_rgba(self) -> [u8; 4] {
        let [r, g, b, _] = self.stroke_rgba();
        let alpha = match self {
            Self::TornadoWarning => 58,
            Self::SevereThunderstormWarning => 44,
            Self::FlashFloodWarning => 42,
            Self::SpecialMarineWarning => 38,
            Self::TornadoWatch => 24,
            Self::SevereThunderstormWatch => 20,
            Self::Other => 18,
        };
        [r, g, b, alpha]
    }
}

/// A parsed NWS polygon weather alert ready for map rendering and click hit testing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatherAlert {
    pub id: String,
    pub kind: AlertKind,
    pub event: String,
    pub headline: String,
    pub area_desc: String,
    pub description: String,
    pub expires_utc: Option<DateTime<Utc>>,
    /// Each polygon is a ring of `(lat, lon)` degrees.
    pub polygons: Vec<Vec<(f64, f64)>>,
    /// `(min_lat, min_lon, max_lat, max_lon)` bounding box across all polygons.
    pub bbox: (f64, f64, f64, f64),
}

impl WeatherAlert {
    /// Returns `true` if `(lat, lon)` lies inside any polygon of this alert.
    pub fn contains_point(&self, lat: f64, lon: f64) -> bool {
        if !lat.is_finite() || !lon.is_finite() {
            return false;
        }
        let (min_lat, min_lon, max_lat, max_lon) = self.bbox;
        if lat < min_lat || lat > max_lat || lon < min_lon || lon > max_lon {
            return false;
        }
        self.polygons
            .iter()
            .any(|ring| point_in_polygon(lat, lon, ring))
    }
}

/// Ray-casting point-in-polygon test for a `(lat, lon)` ring.
pub fn point_in_polygon(lat: f64, lon: f64, ring: &[(f64, f64)]) -> bool {
    if ring.len() < 3 || !lat.is_finite() || !lon.is_finite() {
        return false;
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (yi, xi) = ring[i];
        let (yj, xj) = ring[j];
        let crosses = (yi > lat) != (yj > lat);
        if crosses {
            let x_intersect = (xj - xi) * (lat - yi) / (yj - yi) + xi;
            if lon < x_intersect {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Returns the highest-severity alert whose polygon contains `(lat, lon)`.
pub fn hit_test_alerts(alerts: &[WeatherAlert], lat: f64, lon: f64) -> Option<WeatherAlert> {
    if !lat.is_finite() || !lon.is_finite() {
        return None;
    }
    alerts
        .iter()
        .filter(|a| a.contains_point(lat, lon))
        .max_by_key(|a| a.kind.severity_rank())
        .cloned()
}

#[derive(Deserialize)]
struct GeoJsonFeatureCollection {
    #[serde(default)]
    features: Vec<GeoJsonFeature>,
}

#[derive(Deserialize)]
struct GeoJsonFeature {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    geometry: Option<serde_json::Value>,
    #[serde(default)]
    properties: Option<NwsAlertProperties>,
}

#[derive(Deserialize)]
struct NwsAlertProperties {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    event: Option<String>,
    #[serde(default)]
    headline: Option<String>,
    #[serde(default, rename = "areaDesc")]
    area_desc: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    expires: Option<String>,
    #[serde(default)]
    ends: Option<String>,
}

fn parse_ring_lon_lat(val: &serde_json::Value) -> Option<Vec<(f64, f64)>> {
    let arr = val.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let mut ring = Vec::with_capacity(arr.len());
    for pt in arr {
        let coords = pt.as_array()?;
        if coords.len() < 2 {
            return None;
        }
        let lon = coords[0].as_f64()?;
        let lat = coords[1].as_f64()?;
        if !lat.is_finite() || !lon.is_finite() {
            return None;
        }
        ring.push((lat, lon));
    }
    if ring.len() >= 3 { Some(ring) } else { None }
}

fn extract_polygons(geom: &serde_json::Value) -> Vec<Vec<(f64, f64)>> {
    let Some(gtype) = geom.get("type").and_then(|v| v.as_str()) else {
        return Vec::new();
    };
    let Some(coords) = geom.get("coordinates").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    match gtype {
        "Polygon" => {
            // Exterior ring is coordinates[0]
            coords
                .first()
                .and_then(parse_ring_lon_lat)
                .into_iter()
                .collect()
        }
        "MultiPolygon" => {
            let mut out = Vec::with_capacity(coords.len());
            for poly in coords {
                if let Some(rings) = poly.as_array()
                    && let Some(exterior) = rings.first().and_then(parse_ring_lon_lat)
                {
                    out.push(exterior);
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

fn compute_bbox(polygons: &[Vec<(f64, f64)>]) -> Option<(f64, f64, f64, f64)> {
    let mut min_lat = f64::INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut any = false;

    for ring in polygons {
        for &(lat, lon) in ring {
            min_lat = min_lat.min(lat);
            min_lon = min_lon.min(lon);
            max_lat = max_lat.max(lat);
            max_lon = max_lon.max(lon);
            any = true;
        }
    }

    if any {
        Some((min_lat, min_lon, max_lat, max_lon))
    } else {
        None
    }
}

/// Parse an NWS GeoJSON `FeatureCollection` string into polygon-backed `WeatherAlert`s.
/// Features without valid `Polygon` or `MultiPolygon` geometry are gracefully ignored.
/// Returned alerts are sorted ascending by severity so higher-severity warnings render on top.
pub fn parse_alerts_geojson(json: &str) -> Result<Vec<WeatherAlert>, AlertError> {
    let fc: GeoJsonFeatureCollection = serde_json::from_str(json)?;
    let mut alerts = Vec::with_capacity(fc.features.len());

    for feature in fc.features {
        let Some(geom) = feature.geometry.as_ref() else {
            continue;
        };
        let polygons = extract_polygons(geom);
        let Some(bbox) = compute_bbox(&polygons) else {
            continue;
        };

        let props = feature.properties;
        let id = props
            .as_ref()
            .and_then(|p| p.id.clone())
            .or(feature.id)
            .unwrap_or_default();
        let event = props
            .as_ref()
            .and_then(|p| p.event.clone())
            .unwrap_or_default();
        let headline = props
            .as_ref()
            .and_then(|p| p.headline.clone())
            .unwrap_or_default();
        let area_desc = props
            .as_ref()
            .and_then(|p| p.area_desc.clone())
            .unwrap_or_default();
        let description = props
            .as_ref()
            .and_then(|p| p.description.clone())
            .unwrap_or_default();
        let expires_utc = props
            .as_ref()
            .and_then(|p| p.expires.as_deref().or(p.ends.as_deref()))
            .and_then(|ts| DateTime::parse_from_rfc3339(ts).ok())
            .map(|dt| dt.with_timezone(&Utc));

        let kind = AlertKind::from_event(&event);
        alerts.push(WeatherAlert {
            id,
            kind,
            event,
            headline,
            area_desc,
            description,
            expires_utc,
            polygons,
            bbox,
        });
    }

    // Draw watches/other first and tornado warnings last (on top)
    alerts.sort_by_key(|a| a.kind.severity_rank());
    Ok(alerts)
}

struct AlertState {
    alerts: Arc<Vec<WeatherAlert>>,
    last_updated: Option<DateTime<Utc>>,
    last_error: Option<String>,
}

struct InFlightGuard(Arc<AtomicBool>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Thread-safe asynchronous NWS active warnings & alerts overlay manager.
pub struct AlertManager {
    state: Arc<RwLock<AlertState>>,
    in_flight: Arc<AtomicBool>,
}

impl Default for AlertManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AlertManager {
    /// Create a new empty `AlertManager`. Call [`refresh_async`](Self::refresh_async) to fetch live alerts.
    pub fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(AlertState {
                alerts: Arc::new(Vec::new()),
                last_updated: None,
                last_error: None,
            })),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Create an `AlertManager` pre-populated with alerts (useful for archive replay or testing).
    pub fn from_alerts(mut alerts: Vec<WeatherAlert>) -> Self {
        alerts.sort_by_key(|a| a.kind.severity_rank());
        Self {
            state: Arc::new(RwLock::new(AlertState {
                alerts: Arc::new(alerts),
                last_updated: Some(Utc::now()),
                last_error: None,
            })),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Trigger a non-blocking background refresh of active NWS alerts.
    /// Concurrent calls while a fetch is already running are safely ignored.
    pub fn refresh_async(&self, on_ready: Option<Arc<dyn Fn() + Send + Sync>>) {
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let state = Arc::clone(&self.state);
        let in_flight = Arc::clone(&self.in_flight);

        let spawned = thread::Builder::new()
            .name("rs-map-alerts".to_string())
            .spawn(move || {
                let _guard = InFlightGuard(in_flight);
                match fetch_live_nws_alerts() {
                    Ok(alerts) => {
                        let mut st = state.write();
                        st.alerts = Arc::new(alerts);
                        st.last_updated = Some(Utc::now());
                        st.last_error = None;
                    }
                    Err(err) => {
                        let mut st = state.write();
                        st.last_error = Some(err.to_string());
                    }
                }
                if let Some(cb) = on_ready {
                    cb();
                }
            });

        if spawned.is_err() {
            self.in_flight.store(false, Ordering::Release);
        }
    }

    /// Snapshot of currently active polygon-backed weather alerts.
    pub fn alerts(&self) -> Arc<Vec<WeatherAlert>> {
        Arc::clone(&self.state.read().alerts)
    }

    /// UTC timestamp of the last successful NWS alerts fetch.
    pub fn last_updated(&self) -> Option<DateTime<Utc>> {
        self.state.read().last_updated
    }

    /// Error message from the most recent failed fetch, if any.
    pub fn last_error(&self) -> Option<String> {
        self.state.read().last_error.clone()
    }

    /// Returns `true` if a background NWS fetch is currently in progress.
    pub fn is_refreshing(&self) -> bool {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Ray-casting point-in-polygon hit test returning the highest-severity alert containing `(lat, lon)`.
    pub fn hit_test(&self, lat: f64, lon: f64) -> Option<WeatherAlert> {
        let alerts = self.alerts();
        hit_test_alerts(&alerts, lat, lon)
    }
}

fn fetch_live_nws_alerts() -> Result<Vec<WeatherAlert>, AlertError> {
    let client = reqwest::blocking::Client::builder()
        .user_agent(NWS_USER_AGENT)
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(15))
        .build()?;

    let resp = client
        .get(NWS_ALERTS_URL)
        .header(reqwest::header::ACCEPT, "application/geo+json")
        .send()?;

    let status = resp.status();
    if !status.is_success() {
        return Err(AlertError::HttpStatus(status.as_u16()));
    }

    let body = resp.text()?;
    parse_alerts_geojson(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_GEOJSON: &str = r#"{
        "type": "FeatureCollection",
        "features": [
            {
                "id": "https://api.weather.gov/alerts/urn:oid:2.49.0.1.840.0.no-geom",
                "type": "Feature",
                "geometry": null,
                "properties": {
                    "id": "urn:oid:no-geom",
                    "event": "Flood Advisory",
                    "headline": "Flood Advisory without polygon",
                    "areaDesc": "Cleveland, OK",
                    "description": "Zone-only advisory should be ignored.",
                    "expires": "2026-05-03T23:30:00Z"
                }
            },
            {
                "id": "urn:oid:tor-watch",
                "type": "Feature",
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[
                            [-98.5, 34.5],
                            [-96.5, 34.5],
                            [-96.5, 36.2],
                            [-98.5, 36.2],
                            [-98.5, 34.5]
                        ]],
                        [[
                            [-96.0, 35.0],
                            [-95.0, 35.0],
                            [-95.0, 36.0],
                            [-96.0, 36.0],
                            [-96.0, 35.0]
                        ]]
                    ]
                },
                "properties": {
                    "id": "urn:oid:tor-watch",
                    "event": "Tornado Watch",
                    "headline": "Tornado Watch issued for Central Oklahoma",
                    "areaDesc": "Central Oklahoma",
                    "description": "Tornadoes and large hail possible.",
                    "expires": "2026-05-04T02:00:00Z"
                }
            },
            {
                "id": "urn:oid:tor-warn-moore",
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-97.60, 35.25],
                        [-97.30, 35.25],
                        [-97.25, 35.42],
                        [-97.58, 35.40],
                        [-97.60, 35.25]
                    ]]
                },
                "properties": {
                    "id": "urn:oid:tor-warn-moore",
                    "event": "Tornado Warning",
                    "headline": "Tornado Warning issued for Cleveland and Oklahoma Counties",
                    "areaDesc": "Cleveland, OK; Oklahoma, OK",
                    "description": "AT 615 PM CDT, A CONFIRMED LARGE AND EXTREMELY DANGEROUS TORNADO WAS LOCATED NEAR MOORE, MOVING NORTHEAST AT 30 MPH.",
                    "expires": "2026-05-03T23:45:00-05:00"
                }
            }
        ]
    }"#;

    #[test]
    fn parse_geojson_and_hit_test_tornado_warning() {
        let alerts = parse_alerts_geojson(FIXTURE_GEOJSON).expect("fixture must parse cleanly");
        // Null-geometry feature must be skipped -> 2 alerts remain
        assert_eq!(alerts.len(), 2);

        // Sorted ascending by severity: TornadoWatch first, TornadoWarning last (drawn on top)
        assert_eq!(alerts[0].kind, AlertKind::TornadoWatch);
        assert_eq!(alerts[0].polygons.len(), 2);

        let tor = &alerts[1];
        assert_eq!(tor.kind, AlertKind::TornadoWarning);
        assert_eq!(tor.id, "urn:oid:tor-warn-moore");
        assert_eq!(tor.event, "Tornado Warning");
        assert!(tor.description.contains("MOORE"));
        assert_eq!(tor.polygons.len(), 1);
        assert_eq!(tor.polygons[0].len(), 5);
        assert_eq!(
            tor.expires_utc.map(|dt| dt.to_rfc3339()),
            Some("2026-05-04T04:45:00+00:00".to_string())
        );

        // Verify bbox was computed from (lat, lon) swapped cleanly from GeoJSON [lon, lat]
        assert!((tor.bbox.0 - 35.25).abs() < 1e-9);
        assert!((tor.bbox.1 - (-97.60)).abs() < 1e-9);
        assert!((tor.bbox.2 - 35.42).abs() < 1e-9);
        assert!((tor.bbox.3 - (-97.25)).abs() < 1e-9);

        let mgr = AlertManager::from_alerts(alerts);

        // Point inside BOTH Tornado Watch and Tornado Warning (Moore, OK) -> must return Tornado Warning!
        let hit_moore = mgr.hit_test(35.33, -97.45).expect("Moore must hit warning");
        assert_eq!(hit_moore.kind, AlertKind::TornadoWarning);
        assert_eq!(hit_moore.id, "urn:oid:tor-warn-moore");

        // Point inside MultiPolygon second ring of Tornado Watch only -> must return Tornado Watch
        let hit_watch = mgr
            .hit_test(35.50, -95.50)
            .expect("eastern OK must hit watch");
        assert_eq!(hit_watch.kind, AlertKind::TornadoWatch);

        // Point far outside all polygons (Dallas, TX) -> None
        assert!(mgr.hit_test(32.78, -96.80).is_none());
    }
}
