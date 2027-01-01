//! Live NSSL mPING crowdsourced storm reports. Set `MPING_API_KEY` for authorized API access.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, NaiveDateTime, Utc};
use parking_lot::RwLock;
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderValue};
use rs_core::{MpingCategory, MpingReport};
use serde::Deserialize;
use serde_json::Value;

const MPING_URL: &str = "https://mping.ou.edu/mping/api/v2/reports?format=json";
const MPING_USER_AGENT: &str = "VibeRadarIO/0.1";

#[derive(Deserialize)]
struct ReportPage {
    #[serde(alias = "features")]
    results: Vec<Value>,
    next: Option<String>,
}

fn classify(category: &str, description: &str) -> MpingCategory {
    // The API groups ordinary rain and winter precipitation under "Rain/Snow".
    let category = if category.eq_ignore_ascii_case("rain/snow") {
        ""
    } else {
        category
    };
    let text = format!("{category} {description}").to_ascii_lowercase();
    let contains = |terms: &[&str]| terms.iter().any(|term| text.contains(term));
    if contains(&["tornado", "funnel", "waterspout"]) {
        MpingCategory::Tornado
    } else if text.contains("hail") {
        MpingCategory::Hail
    } else if text.contains("flood") {
        MpingCategory::Flooding
    } else if contains(&[
        "wind",
        "downburst",
        "microburst",
        "tree down",
        "trees down",
        "tree damage",
    ]) {
        MpingCategory::WindDamage
    } else if contains(&[
        "snow",
        "sleet",
        "freezing",
        "ice pellets",
        "graupel",
        "winter",
        "wintry",
    ]) || text.split_whitespace().any(|word| word == "ice")
    {
        MpingCategory::WinterPrecip
    } else {
        MpingCategory::Other
    }
}

fn coordinate(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse().ok())
}

fn location(report: &Value) -> Option<(f64, f64)> {
    let (lat, lon) = if let Some(point) = report.get("geometry").or_else(|| report.get("geom")) {
        if point.get("type").is_some_and(|kind| kind != "Point") {
            return None;
        }
        let coords = point.get("coordinates")?.as_array()?;
        (coordinate(coords.get(1)?)?, coordinate(coords.first()?)?)
    } else {
        (
            coordinate(report.get("lat").or_else(|| report.get("latitude"))?)?,
            coordinate(report.get("lon").or_else(|| report.get("longitude"))?)?,
        )
    };
    ((-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon)).then_some((lat, lon))
}

fn parse_time(time: &str) -> Option<DateTime<Utc>> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(time) {
        return Some(dt.with_timezone(&Utc));
    }
    // Unqualified observation times from mPING are UTC.
    NaiveDateTime::parse_from_str(time, "%Y-%m-%d %H:%M:%S%.f")
        .or_else(|_| NaiveDateTime::parse_from_str(time, "%Y-%m-%dT%H:%M:%S%.f"))
        .ok()
        .map(|dt| dt.and_utc())
}

fn parse_report(report: &Value) -> Option<MpingReport> {
    let (lat, lon) = location(report)?;
    let props = report.get("properties").unwrap_or(report);
    let id = match props.get("id").or_else(|| report.get("id")) {
        Some(Value::Number(id)) => id.to_string(),
        Some(Value::String(id)) => id.clone(),
        _ => String::new(),
    };
    let category = props["category"].as_str().unwrap_or_default().trim();
    let description = props["description"].as_str().unwrap_or_default().trim();
    let time_utc = ["obtime", "timestamp", "time", "time_utc"]
        .iter()
        .find_map(|key| parse_time(props[key].as_str()?.trim()));
    Some(MpingReport {
        id,
        category: classify(category, description),
        description: description.to_owned(),
        lat,
        lon,
        time_utc,
    })
}

fn parse_page(json: &str) -> Result<(Vec<MpingReport>, Option<String>), String> {
    let page: ReportPage =
        serde_json::from_str(json).map_err(|err| format!("Invalid mPING response: {err}"))?;
    Ok((
        page.results.iter().filter_map(parse_report).collect(),
        page.next,
    ))
}

/// Parse one GeoJSON FeatureCollection or Django REST Framework results page.
/// Skip individual reports with missing, non-point or out-of-range locations.
pub fn parse_mping_json(json: &str) -> Result<Vec<MpingReport>, String> {
    parse_page(json).map(|(reports, _)| reports)
}

struct MpingState {
    reports: Arc<Vec<MpingReport>>,
    last_error: Option<String>,
}

struct InFlightGuard(Arc<AtomicBool>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Thread-safe asynchronous mPING overlay manager.
pub struct MpingManager {
    state: Arc<RwLock<MpingState>>,
    in_flight: Arc<AtomicBool>,
}

impl Default for MpingManager {
    fn default() -> Self {
        Self::new()
    }
}

impl MpingManager {
    /// Create an empty manager. Call [`Self::refresh_async`] to load live reports.
    pub fn new() -> Self {
        Self::from_reports(Vec::new())
    }

    /// Seed the manager with an existing snapshot for replay or testing.
    pub fn from_reports(reports: Vec<MpingReport>) -> Self {
        Self {
            state: Arc::new(RwLock::new(MpingState {
                reports: Arc::new(reports),
                last_error: None,
            })),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Fetch the last four hours of reports in the background, ignoring overlapping calls.
    /// The callback runs on the worker after success or failure, outside the state lock.
    pub fn refresh_async(&self, on_ready: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.refresh_with(fetch_live_reports, on_ready);
    }

    fn refresh_with(
        &self,
        fetch: impl FnOnce() -> Result<Vec<MpingReport>, String> + Send + 'static,
        on_ready: Option<Arc<dyn Fn() + Send + Sync>>,
    ) {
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
            .name("rs-map-mping".to_string())
            .spawn(move || {
                let _guard = InFlightGuard(in_flight);
                match fetch() {
                    Ok(reports) => {
                        let mut st = state.write();
                        st.reports = Arc::new(reports);
                        st.last_error = None;
                    }
                    Err(err) => state.write().last_error = Some(err),
                }
                if let Some(cb) = on_ready {
                    cb();
                }
            });

        if let Err(err) = spawned {
            self.state.write().last_error = Some(format!("Failed to start mPING refresh: {err}"));
            self.in_flight.store(false, Ordering::Release);
        }
    }

    /// The most recent successful snapshot, retained across failed refreshes.
    pub fn reports(&self) -> Arc<Vec<MpingReport>> {
        Arc::clone(&self.state.read().reports)
    }

    pub fn is_refreshing(&self) -> bool {
        self.in_flight.load(Ordering::Acquire)
    }

    pub fn last_error(&self) -> Option<String> {
        self.state.read().last_error.clone()
    }
}

fn fetch_live_reports() -> Result<Vec<MpingReport>, String> {
    let timeout = Duration::from_secs(15);
    let client = reqwest::blocking::Client::builder()
        .user_agent(MPING_USER_AGENT)
        .connect_timeout(Duration::from_secs(8))
        .timeout(timeout)
        .build()
        .map_err(|err| err.to_string())?;
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
    if let Ok(key) = std::env::var("MPING_API_KEY")
        && !key.trim().is_empty()
    {
        let mut token = HeaderValue::from_str(&format!("Token {}", key.trim()))
            .map_err(|_| "Invalid MPING_API_KEY")?;
        token.set_sensitive(true);
        headers.insert(AUTHORIZATION, token);
    }

    let start = Instant::now();
    fetch_pages(|url| {
        let remaining = timeout
            .checked_sub(start.elapsed())
            .ok_or("mPING refresh timed out")?;
        let response = client
            .get(url)
            .headers(headers.clone())
            .timeout(remaining)
            .send()
            .map_err(|err| err.to_string())?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("mPING API returned HTTP {status}"));
        }
        response.text().map_err(|err| err.to_string())
    })
}

fn fetch_pages(
    mut get: impl FnMut(reqwest::Url) -> Result<String, String>,
) -> Result<Vec<MpingReport>, String> {
    let mut base = reqwest::Url::parse(MPING_URL).map_err(|err| err.to_string())?;
    let since = Utc::now() - chrono::Duration::hours(4);
    base.query_pairs_mut()
        .append_pair("obtime_gte", &since.format("%Y-%m-%d %H:%M:%S").to_string());
    let mut url = base.clone();
    let mut reports = Vec::new();
    loop {
        let body = get(url.clone())?;
        let (page, next) = parse_page(&body)?;
        reports.extend(page);
        let Some(next) = next else {
            return Ok(reports);
        };
        // Keep the HTTPS endpoint and time window even for relative or legacy HTTP links.
        let next = url.join(&next).map_err(|err| err.to_string())?;
        let mut next_page = base.clone();
        next_page.query_pairs_mut().extend_pairs(
            next.query_pairs()
                .filter(|(key, _)| key != "format" && key != "obtime_gte"),
        );
        if next_page == base || next_page == url {
            return Err("Invalid mPING pagination link".to_string());
        }
        url = next_page;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    const GEOJSON: &str = r#"{
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "id": 42,
             "geometry": {"type": "Point", "coordinates": [-97.5, 35.25]},
             "properties": {"description": "TORNADO on ground", "obtime": "2026-05-03T23:30:00-05:00"}},
            {"type": "Feature", "geometry": null, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[1,2],[3,4]]}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [180, -90, 100]},
             "properties": {"id": "stone", "category": "Hail", "description": "Quarter size"}}
        ]
    }"#;

    #[test]
    fn geojson_points_and_utc() {
        let reports = parse_mping_json(GEOJSON).unwrap();
        assert_eq!(reports.len(), 2);
        let first = &reports[0];
        assert_eq!(first.id, "42");
        assert_eq!(first.category, MpingCategory::Tornado);
        assert_eq!(first.description, "TORNADO on ground");
        assert_eq!((first.lat, first.lon), (35.25, -97.5));
        assert_eq!(
            first.time_utc.unwrap().to_rfc3339(),
            "2026-05-04T04:30:00+00:00"
        );
        assert_eq!(reports[1].id, "stone");
        assert_eq!(reports[1].category, MpingCategory::Hail);
        assert_eq!((reports[1].lat, reports[1].lon), (-90.0, 180.0));
        assert_eq!(reports[1].time_utc, None);
    }

    #[test]
    fn paginated_reports_and_precipitation_types() {
        let json = r#"{"count": 6, "next": "?page=2", "previous": null, "results": [
            {"id": 123, "obtime": "2026-05-04T00:30:00Z", "category": "Wind Damage",
             "description": "Limbs broken", "geom": {"type": "Point", "coordinates": [-98, 35]}},
            {"lat": 36, "lon": -97, "description": "Flash flooding", "timestamp": "bad"},
            {"latitude": "32.5", "longitude": "-95", "category": "Rain/Snow",
             "description": "Freezing drizzle", "obtime": "2026-05-04 00:15:00"},
            {"lat": 35, "lon": -98, "category": "Rain/Snow", "description": "Rain"}
        ]}"#;
        let reports = parse_mping_json(json).unwrap();
        assert_eq!(reports.len(), 4);
        assert_eq!(reports[0].category, MpingCategory::WindDamage);
        assert_eq!((reports[0].lat, reports[0].lon), (35.0, -98.0));
        assert_eq!(
            reports[0].time_utc.unwrap().to_rfc3339(),
            "2026-05-04T00:30:00+00:00"
        );
        assert_eq!(reports[1].category, MpingCategory::Flooding);
        assert_eq!(reports[1].time_utc, None);
        assert_eq!(reports[2].category, MpingCategory::WinterPrecip);
        assert_eq!(
            reports[2].time_utc.unwrap().to_rfc3339(),
            "2026-05-04T00:15:00+00:00"
        );
        assert_eq!(reports[3].category, MpingCategory::Other);
    }

    #[test]
    fn follows_next_page_without_changing_endpoint_or_time_window() {
        let mut first_url = None;
        let reports = fetch_pages(|url| {
            if let Some(first) = &first_url {
                assert_eq!(url.as_str(), format!("{first}&page=2"));
                Ok(r#"{"next": null, "results": [{"id": 2, "lat": 40, "lon": -90}]}"#.to_owned())
            } else {
                assert!(
                    url.as_str()
                        .starts_with(&format!("{MPING_URL}&obtime_gte="))
                );
                first_url = Some(url);
                Ok(
                    r#"{"next": "http://mping.ou.edu/mping/api/v2/reports?page=2",
                       "results": [{"id": 1, "lat": 41, "lon": -91}]}"#
                        .to_owned(),
                )
            }
        })
        .unwrap();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].id, "1");
        assert_eq!(reports[1].id, "2");
    }

    #[test]
    fn reject_invalid_payloads_and_skip_bad_locations() {
        assert!(parse_mping_json("broken").is_err());
        assert!(parse_mping_json(r#"{"detail":"Access denied"}"#).is_err());
        assert!(parse_mping_json(r#"{"results":{}}"#).is_err());
        let reports = parse_mping_json(
            r#"{"results": [
            null, {}, {"lat": 91, "lon": 12}, {"lat": 0, "lon": -181},
            {"lat": "NaN", "lon": 1}, {"geom": {"coordinates": [0]}},
            {"geometry": {"type": "Point", "coordinates": [181, 40]}}
        ]}"#,
        )
        .unwrap();
        assert!(reports.is_empty());
    }

    #[test]
    fn overlapping_refresh_is_ignored_and_errors_preserve_snapshot() {
        let manager = Arc::new(MpingManager::from_reports(
            parse_mping_json(GEOJSON).unwrap(),
        ));
        let original = manager.reports();
        let (release, wait) = mpsc::channel();
        let (done, ready) = mpsc::channel();
        let reader = Arc::clone(&manager);
        manager.refresh_with(
            move || {
                wait.recv().unwrap();
                Err("offline".to_owned())
            },
            Some(Arc::new(move || done.send(reader.last_error()).unwrap())),
        );
        assert!(manager.is_refreshing());
        let (duplicate, check) = mpsc::channel();
        manager.refresh_with(
            move || {
                duplicate.send(()).unwrap();
                Ok(Vec::new())
            },
            None,
        );
        assert_eq!(
            check.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        release.send(()).unwrap();
        assert_eq!(
            ready
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .as_deref(),
            Some("offline")
        );
        assert!(Arc::ptr_eq(&manager.reports(), &original));

        // AlertManager-style workers clear the in-flight flag after the callback returns.
        let deadline = Instant::now() + Duration::from_secs(2);
        while manager.is_refreshing() && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(!manager.is_refreshing());
        let (done, ready) = mpsc::channel();
        manager.refresh_with(
            || Ok(Vec::new()),
            Some(Arc::new(move || done.send(()).unwrap())),
        );
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(manager.last_error(), None);
        assert!(manager.reports().is_empty());
        assert_eq!(original.len(), 2);
    }
}
