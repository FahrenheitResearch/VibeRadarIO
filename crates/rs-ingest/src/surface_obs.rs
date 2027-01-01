//! Blocking AWC surface observations for analysis and assimilation.
//! The byte decoder and the raw group decoder are independent of network access.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

use chrono::{DateTime, Utc};
use reqwest::blocking::Client;

#[derive(Clone, Debug, PartialEq)]
pub struct RawSurfaceOb {
    pub station_id: String,
    pub lat: f64,
    pub lon: f64,
    /// Station elevation in metres. Defaults to zero when unavailable.
    pub elev_m: f32,
    pub temp_f: Option<f32>,
    pub dewpoint_f: Option<f32>,
    pub mslp_hpa: Option<f32>,
    pub wind_dir_deg: Option<f32>,
    pub wind_speed_kt: Option<f32>,
    pub wind_gust_kt: Option<f32>,
    /// Eastward component of the sustained wind.
    pub u10_mps: Option<f32>,
    /// Northward component of the sustained wind.
    pub v10_mps: Option<f32>,
    pub raw_metar: String,
    pub timestamp_utc: DateTime<Utc>,
}

/// Measurements recoverable without station metadata or a calendar date.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MetarFields {
    pub temp_f: Option<f32>,
    pub dewpoint_f: Option<f32>,
    pub mslp_hpa: Option<f32>,
    pub wind_dir_deg: Option<f32>,
    pub wind_speed_kt: Option<f32>,
    pub wind_gust_kt: Option<f32>,
}

impl MetarFields {
    // Reject individual measurements so a faulty sensor does not discard other data.
    fn checked(mut self) -> Self {
        self.temp_f = self.temp_f.filter(|t| (-80.0..=140.0).contains(t));
        self.dewpoint_f = self.dewpoint_f.filter(|&td| {
            (-150.0..=142.0).contains(&td) && self.temp_f.is_none_or(|t| td <= t + 2.0)
        });
        self.mslp_hpa = self.mslp_hpa.filter(valid_pressure);
        self.wind_dir_deg = self.wind_dir_deg.filter(|d| (0.0..=360.0).contains(d));
        self.wind_speed_kt = self.wind_speed_kt.filter(|s| (0.0..=160.0).contains(s));
        self.wind_gust_kt = self.wind_gust_kt.filter(|s| (0.0..=160.0).contains(s));
        self
    }

    fn components(self) -> Option<(f32, f32)> {
        let speed = self.wind_speed_kt?;
        if speed == 0.0 {
            return Some((0.0, 0.0));
        }
        // A bearing is clockwise from north and specifies where the wind comes from.
        let (sin, cos) = f64::from(self.wind_dir_deg?).to_radians().sin_cos();
        let mps = f64::from(speed) * (1852.0 / 3600.0);
        Some(((-mps * sin) as f32, (-mps * cos) as f32))
    }
}

fn valid_pressure(p: &f32) -> bool {
    (870.0..=1080.0).contains(p)
}

fn fahrenheit(c: f32) -> f32 {
    c * 1.8 + 32.0
}

fn digits(s: &str) -> Option<f32> {
    if !s.as_bytes().iter().all(u8::is_ascii_digit) {
        return None;
    }
    s.parse::<u16>().ok().map(f32::from)
}

fn metar_temperature(s: &str) -> Option<f32> {
    let (sign, magnitude) = s.strip_prefix('M').map_or((1.0, s), |n| (-1.0, n));
    if magnitude.len() != 2 {
        return None;
    }
    Some(fahrenheit(sign * digits(magnitude)?))
}

fn metar_wind(group: &str) -> Option<(Option<f32>, f32, Option<f32>)> {
    let (dir, rest) = group.strip_suffix("KT")?.split_at_checked(3)?;
    let bearing = match dir {
        "VRB" | "///" => None,
        _ => Some(digits(dir)?),
    };
    let speed = |s: &str| (2..=3).contains(&s.len()).then(|| digits(s)).flatten();
    let (sustained, gust) = match rest.split_once('G') {
        Some((s, g)) => (speed(s)?, Some(speed(g)?)),
        None => (speed(rest)?, None),
    };
    Some((bearing, sustained, gust))
}

/// Decode observed wind, T/Td and sea-level pressure from a METAR or SPECI.
/// Ignore forecast winds and temperatures and peak-wind remarks. SLP is usually
/// in the remarks and encodes the last three digits in tenths of a hPa.
pub fn parse_raw_metar_temp_dewp_wind(line: &str) -> MetarFields {
    let mut fields = MetarFields::default();
    let mut body = true;
    for token in line.split_ascii_whitespace() {
        let token = token.trim_end_matches('=');
        if matches!(token, "RMK" | "TEMPO" | "BECMG" | "NOSIG") {
            body = false;
        } else if let Some(code) = token.strip_prefix("SLP")
            && code.len() == 3
            && let Some(n) = digits(code)
        {
            let base = if n >= 500.0 { 900.0 } else { 1000.0 };
            fields.mslp_hpa = Some(base + n / 10.0);
        } else if body {
            if fields.wind_speed_kt.is_none()
                && let Some((dir, speed, gust)) = metar_wind(token)
            {
                fields.wind_dir_deg = dir;
                fields.wind_speed_kt = Some(speed);
                fields.wind_gust_kt = gust;
            } else if let Some((t, td)) = token.split_once('/')
                && let Some(temp) = metar_temperature(t)
            {
                let dewpoint = metar_temperature(td);
                if dewpoint.is_some() || td.trim_matches('/').is_empty() {
                    fields.temp_f = Some(temp);
                    fields.dewpoint_f = dewpoint;
                }
            }
        }
    }
    fields.checked()
}

// Undo the standard-atmosphere altimeter reduction, then reduce station pressure
// using the hypsometric equation with an estimated mean layer temperature.
// Without temperature or height, the altimeter setting itself is only a proxy.
fn estimate_mslp(altim: f32, elev_m: f32, temp_f: Option<f32>) -> Option<f32> {
    if !valid_pressure(&altim) {
        return None;
    }
    let Some(temp) = temp_f else {
        return Some(altim);
    };
    let z = f64::from(elev_m);
    let mean_k = 273.15 + (f64::from(temp) - 32.0) / 1.8 + 0.0065 * z / 2.0;
    let station = f64::from(altim) * (1.0 - 0.0065 * z / 288.15).powf(5.25588);
    let mslp = station * (9.80665 * z / (287.05 * mean_k)).exp();
    Some(mslp as f32).filter(valid_pressure)
}

fn timestamp(s: &str) -> Option<DateTime<Utc>> {
    if let Ok(seconds) = s.parse::<i64>() {
        DateTime::from_timestamp(seconds, 0)
    } else {
        s.parse().ok()
    }
}

#[derive(Default)]
struct Report {
    id: String,
    lat: Option<f64>,
    lon: Option<f64>,
    elev: Option<f32>,
    obs_time: Option<DateTime<Utc>>,
    report_time: Option<DateTime<Utc>>,
    raw: String,
    fields: MetarFields,
    variable: bool,
    altim: Option<f32>,
}

impl Report {
    fn set(&mut self, key: &str, value: Cow<'_, str>) {
        let s = value.trim();
        match key {
            "icaoId" => self.id = s.to_ascii_uppercase(),
            "lat" => self.lat = s.parse().ok(),
            "lon" => self.lon = s.parse().ok(),
            "elev" => self.elev = s.parse().ok(),
            "obsTime" => self.obs_time = timestamp(s),
            "reportTime" => self.report_time = timestamp(s),
            "rawOb" => self.raw = value.into_owned(),
            "temp" => self.fields.temp_f = s.parse().ok().map(fahrenheit),
            "dewp" => self.fields.dewpoint_f = s.parse().ok().map(fahrenheit),
            "slp" => self.fields.mslp_hpa = s.parse().ok(),
            "altim" => self.altim = s.parse().ok(),
            "wdir" => {
                self.variable = s.eq_ignore_ascii_case("VRB");
                self.fields.wind_dir_deg = s.parse().ok();
            }
            "wspd" => self.fields.wind_speed_kt = s.parse().ok(),
            "wgst" => self.fields.wind_gust_kt = s.parse().ok(),
            _ => {}
        }
    }

    fn finish(self) -> Option<RawSurfaceOb> {
        let (lat, lon) = (self.lat?, self.lon?);
        if self.id.is_empty() || !valid_position(lat, lon) {
            return None;
        }
        let timestamp_utc = self.obs_time.or(self.report_time)?;
        let elev_m = self.elev.filter(|e| e.is_finite()).unwrap_or_default();
        let fallback = parse_raw_metar_temp_dewp_wind(&self.raw);
        let mut f = self.fields;
        f.temp_f = f.temp_f.or(fallback.temp_f);
        f.dewpoint_f = f.dewpoint_f.or(fallback.dewpoint_f);
        f.mslp_hpa = f.mslp_hpa.filter(valid_pressure).or(fallback.mslp_hpa);
        if !self.variable {
            f.wind_dir_deg = f.wind_dir_deg.or(fallback.wind_dir_deg);
        }
        f.wind_speed_kt = f.wind_speed_kt.or(fallback.wind_speed_kt);
        f.wind_gust_kt = f.wind_gust_kt.or(fallback.wind_gust_kt);
        let f = f.checked();
        let (u10_mps, v10_mps) = f.components().unzip();
        Some(RawSurfaceOb {
            station_id: self.id,
            lat,
            lon,
            elev_m,
            temp_f: f.temp_f,
            dewpoint_f: f.dewpoint_f,
            mslp_hpa: f
                .mslp_hpa
                .or_else(|| estimate_mslp(self.altim?, elev_m, f.temp_f)),
            wind_dir_deg: f.wind_dir_deg,
            wind_speed_kt: f.wind_speed_kt,
            wind_gust_kt: f.wind_gust_kt,
            u10_mps,
            v10_mps,
            raw_metar: self.raw,
            timestamp_utc,
        })
    }
}

fn valid_position(lat: f64, lon: f64) -> bool {
    (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon)
}

// Share the connection pool between updates. Only cache successful initialization.
fn awc_client() -> reqwest::Result<&'static Client> {
    static CLIENT: OnceLock<Client> = OnceLock::new();
    if let Some(client) = CLIENT.get() {
        return Ok(client);
    }
    let client = Client::builder()
        .user_agent(concat!("VibeRadarIO/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(20))
        .build()?;
    Ok(CLIENT.get_or_init(|| client))
}

/// Fetch a single AWC response for a southwest-to-northeast bounding box.
/// Large boxes may be subject to the provider's per-query result limit.
pub fn fetch_live_surface_obs(
    lat_min: f64,
    lon_min: f64,
    lat_max: f64,
    lon_max: f64,
) -> Result<Vec<RawSurfaceOb>, String> {
    if !valid_position(lat_min, lon_min)
        || !valid_position(lat_max, lon_max)
        || lat_min >= lat_max
        || lon_min >= lon_max
    {
        return Err("Invalid AWC surface observation bounding box".into());
    }
    let url = format!(
        "https://aviationweather.gov/api/data/metar?bbox={lat_min},{lon_min},{lat_max},{lon_max}&format=json"
    );
    let response = awc_client()
        .and_then(|client| client.get(url).send())
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|e| format!("AWC METAR request failed: {e}"))?;
    if response.status() == reqwest::StatusCode::NO_CONTENT {
        return Ok(Vec::new());
    }
    let bytes = response
        .bytes()
        .map_err(|e| format!("Reading AWC METAR response: {e}"))?;
    parse_awc_metar_json(&bytes)
}

/// Decode an AWC JSON array. Skip reports lacking a station, position or time.
/// Return the newest observation per station, in station identifier order.
pub fn parse_awc_metar_json(bytes: &[u8]) -> Result<Vec<RawSurfaceOb>, String> {
    let input = std::str::from_utf8(bytes).map_err(|e| format!("Invalid AWC UTF-8: {e}"))?;
    let mut json = Json(input);
    let mut latest = BTreeMap::<String, RawSurfaceOb>::new();
    json.list('[', ']', |json| {
        if !json.0.starts_with('{') {
            json.value(0)?;
            return Ok(());
        }
        let mut report = Report::default();
        json.list('{', '}', |json| {
            let key = json.string()?;
            json.expect(':')?;
            if let Some(value) = json.value(0)? {
                report.set(&key, value);
            }
            Ok(())
        })?;
        if let Some(ob) = report.finish()
            && latest
                .get(&ob.station_id)
                .is_none_or(|old| ob.timestamp_utc > old.timestamp_utc)
        {
            latest.insert(ob.station_id.clone(), ob);
        }
        Ok(())
    })
    .map_err(|msg| {
        format!(
            "Invalid AWC JSON at byte {}: {msg}",
            bytes.len() - json.0.len()
        )
    })?;
    json.space();
    if !json.0.is_empty() {
        return Err("Trailing data after AWC METAR array".into());
    }
    Ok(latest.into_values().collect())
}

// rs-ingest has no direct JSON codec dependency. Walk the response in place,
// borrowing unescaped strings and numbers, and skipping nested data (e.g. clouds)
// without building a tree or interpreting nested fields as observations.
struct Json<'a>(&'a str);
type Parsed<T> = Result<T, &'static str>;

impl<'a> Json<'a> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn take(&mut self, ch: char) -> bool {
        if let Some(rest) = self.0.strip_prefix(ch) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, ch: char) -> Parsed<()> {
        self.space();
        self.take(ch).then_some(()).ok_or("unexpected delimiter")
    }

    fn list(
        &mut self,
        open: char,
        close: char,
        mut item: impl FnMut(&mut Self) -> Parsed<()>,
    ) -> Parsed<()> {
        self.expect(open)?;
        self.space();
        if self.take(close) {
            return Ok(());
        }
        loop {
            item(self)?;
            self.space();
            if self.take(close) {
                return Ok(());
            }
            self.expect(',')?;
            self.space();
        }
    }

    fn value(&mut self, depth: u8) -> Parsed<Option<Cow<'a, str>>> {
        if depth >= 64 {
            return Err("excessive nesting");
        }
        self.space();
        match self.0.as_bytes().first() {
            Some(b'"') => return self.string().map(Some),
            Some(b'-' | b'0'..=b'9') => return self.number().map(|s| Some(Cow::Borrowed(s))),
            Some(b'{') => self.list('{', '}', |json| {
                json.string()?;
                json.expect(':')?;
                json.value(depth + 1)?;
                Ok(())
            })?,
            Some(b'[') => self.list('[', ']', |json| {
                json.value(depth + 1)?;
                Ok(())
            })?,
            _ => {
                self.0 = ["null", "true", "false"]
                    .iter()
                    .find_map(|&literal| self.0.strip_prefix(literal))
                    .ok_or("expected a value")?;
            }
        }
        Ok(None)
    }

    fn number(&mut self) -> Parsed<&'a str> {
        let start = self.0;
        self.take('-');
        if !self.take('0') {
            self.decimal_digits()?;
        }
        if self.take('.') {
            self.decimal_digits()?;
        }
        if self.take('e') || self.take('E') {
            if !self.take('-') {
                self.take('+');
            }
            self.decimal_digits()?;
        }
        Ok(&start[..start.len() - self.0.len()])
    }

    fn decimal_digits(&mut self) -> Parsed<()> {
        let rest = self.0.trim_start_matches(|c: char| c.is_ascii_digit());
        if rest.len() == self.0.len() {
            return Err("expected digits");
        }
        self.0 = rest;
        Ok(())
    }

    fn string(&mut self) -> Parsed<Cow<'a, str>> {
        self.expect('"')?;
        let mut decoded = String::new();
        loop {
            let end = self
                .0
                .bytes()
                .position(|b| b == b'"' || b == b'\\' || b < 32)
                .ok_or("unterminated string")?;
            let (text, rest) = self.0.split_at(end);
            self.0 = rest;
            if self.take('"') {
                if decoded.is_empty() {
                    return Ok(Cow::Borrowed(text));
                }
                decoded.push_str(text);
                return Ok(Cow::Owned(decoded));
            }
            if !self.take('\\') {
                return Err("control character in string");
            }
            decoded.push_str(text);
            let escape = self.0.chars().next().ok_or("incomplete escape")?;
            self.0 = &self.0[escape.len_utf8()..];
            decoded.push(match escape {
                '"' | '\\' | '/' => escape,
                'b' => '\x08',
                'f' => '\x0c',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' => self.unicode()?,
                _ => return Err("invalid escape"),
            });
        }
    }

    fn hex(&mut self) -> Parsed<u32> {
        let (code, rest) = self.0.split_at_checked(4).ok_or("short Unicode escape")?;
        if !code.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid Unicode escape");
        }
        self.0 = rest;
        u32::from_str_radix(code, 16).map_err(|_| "invalid Unicode escape")
    }

    fn unicode(&mut self) -> Parsed<char> {
        let mut code = self.hex()?;
        if (0xd800..=0xdbff).contains(&code) {
            self.0 = self.0.strip_prefix("\\u").ok_or("missing low surrogate")?;
            let low = self.hex()?;
            if !(0xdc00..=0xdfff).contains(&low) {
                return Err("invalid low surrogate");
            }
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        }
        char::from_u32(code).ok_or("invalid Unicode character")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: Option<f32>, expected: f32) {
        assert!(
            (actual.unwrap() - expected).abs() < 0.001,
            "{actual:?} vs {expected}"
        );
    }

    fn one(fields: &str) -> RawSurfaceOb {
        let input = format!(
            r#"[{{"icaoId":"KOUN","lat":35.245,"lon":-97.472,"obsTime":1704067200,{fields}}}]"#
        );
        let mut obs = parse_awc_metar_json(input.as_bytes()).unwrap();
        assert_eq!(obs.len(), 1);
        obs.pop().unwrap()
    }

    #[test]
    fn awc_prefers_precise_fields_and_observation_time() {
        let ob = one(r#"
            "reportTime":"2024-01-01T00:05:00.000Z", "elev":357,
            "temp":28.5, "dewp":21.2, "slp":1008.3, "altim":1012,
            "wdir":180, "wspd":20, "wgst":24,
            "rawOb":"METAR KOUN 010000Z 18020G24KT 10SM 29/21 RMK SLP084"
        "#);
        assert_eq!(ob.station_id, "KOUN");
        assert_eq!((ob.lat, ob.lon, ob.elev_m), (35.245, -97.472, 357.0));
        assert_eq!(ob.timestamp_utc.timestamp(), 1704067200);
        assert_eq!(
            ob.raw_metar,
            "METAR KOUN 010000Z 18020G24KT 10SM 29/21 RMK SLP084"
        );
        close(ob.temp_f, 83.3);
        close(ob.dewpoint_f, 70.16);
        close(ob.mslp_hpa, 1008.3);
        assert_eq!(ob.wind_dir_deg, Some(180.0));
        assert_eq!(ob.wind_speed_kt, Some(20.0));
        assert_eq!(ob.wind_gust_kt, Some(24.0));
        close(ob.u10_mps, 0.0);
        close(ob.v10_mps, 10.28889);
    }

    #[test]
    fn meteorological_winds_point_downwind() {
        let speed = 10.28889;
        for (direction, u, v) in [
            (0, 0.0, -speed),
            (90, -speed, 0.0),
            (180, 0.0, speed),
            (270, speed, 0.0),
            (360, 0.0, -speed),
            (225, 7.27534, 7.27534),
        ] {
            let ob = one(&format!(r#""wdir":"{direction}", "wspd":"20""#));
            close(ob.u10_mps, u);
            close(ob.v10_mps, v);
        }
    }

    #[test]
    fn calm_variable_and_missing_are_distinct() {
        let calm = one(r#""wspd":0, "wdir":null"#);
        assert_eq!((calm.u10_mps, calm.v10_mps), (Some(0.0), Some(0.0)));
        let variable = one(r#""wspd":8,"wdir":"VRB","rawOb":"19008KT""#);
        assert_eq!(variable.wind_speed_kt, Some(8.0));
        assert_eq!(
            (variable.wind_dir_deg, variable.u10_mps, variable.v10_mps),
            (None, None, None)
        );
        for fields in [r#""wspd":10"#, r#""wdir":60"#, r#""temp":null"#] {
            let ob = one(fields);
            assert_eq!((ob.u10_mps, ob.v10_mps), (None, None));
            assert_eq!(ob.elev_m, 0.0);
            assert!(ob.raw_metar.is_empty());
        }
    }

    #[test]
    fn dedup_uses_newest_time_even_when_input_is_unsorted() {
        let obs = parse_awc_metar_json(
            br#"[
            {"icaoId":"KDEN","lat":39,"lon":-104,"obsTime":1704067200,"temp":1},
            {"icaoId":"KOUN","lat":35,"lon":-97,"reportTime":"2024-01-01T00:00:00Z","temp":5},
            {"icaoId":" kden ","lat":39,"lon":-104,"obsTime":"2024-01-01T01:00:00Z","temp":2},
            {"icaoId":"KDEN","lat":39,"lon":-104,"obsTime":"1704067300","temp":3},
            {"icaoId":"KOUN","lat":35,"lon":-97,"obsTime":1704067100,"temp":4}
        ]"#,
        )
        .unwrap();
        assert_eq!(obs.len(), 2);
        assert_eq!(obs[0].station_id, "KDEN");
        assert_eq!(obs[0].timestamp_utc.timestamp(), 1704070800);
        close(obs[0].temp_f, 35.6);
        assert_eq!(obs[1].station_id, "KOUN");
        close(obs[1].temp_f, 41.0);
    }

    #[test]
    fn incomplete_metadata_is_skipped_without_inventing_a_timestamp() {
        let obs = parse_awc_metar_json(
            br#"[
            null, {}, {"icaoId":" ","lat":1,"lon":2,"obsTime":1},
            {"icaoId":"A","lat":null,"lon":2,"obsTime":1},
            {"icaoId":"B","lat":1,"lon":-181,"obsTime":1},
            {"icaoId":"C","lat":91,"lon":2,"obsTime":1},
            {"icaoId":"D","lat":1,"lon":2,"obsTime":"bad"},
            {"icaoId":"E","lat":1,"lon":2},
            {"icaoId":"F","lat":1,"lon":2,"obsTime":1}
        ]"#,
        )
        .unwrap();
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].station_id, "F");
        assert_eq!(obs[0].temp_f, None);
        assert_eq!(obs[0].mslp_hpa, None);
    }

    #[test]
    fn qc_rejects_bad_sensors_without_losing_good_fields() {
        let ob =
            one(r#""temp":20,"dewp":22,"slp":760,"altim":29.92,"wdir":270,"wspd":161,"wgst":999"#);
        close(ob.temp_f, 68.0);
        assert_eq!(ob.dewpoint_f, None);
        assert_eq!(ob.mslp_hpa, None);
        assert_eq!(ob.wind_dir_deg, Some(270.0));
        assert_eq!((ob.wind_speed_kt, ob.wind_gust_kt), (None, None));
        assert_eq!((ob.u10_mps, ob.v10_mps), (None, None));
        for fields in [
            r#""temp":61,"dewp":999,"wspd":-1,"slp":1081,"wdir":361"#,
            r#""temp":-65,"dewp":-999,"wspd":"NaN","slp":869,"wdir":-1"#,
        ] {
            let ob = one(fields);
            assert_eq!((ob.temp_f, ob.dewpoint_f, ob.mslp_hpa), (None, None, None));
            assert_eq!((ob.wind_dir_deg, ob.wind_speed_kt), (None, None));
        }
        let edge = one(r#""temp":60,"dewp":61,"slp":1080,"wspd":160"#);
        close(edge.temp_f, 140.0);
        close(edge.dewpoint_f, 141.8);
        close(edge.mslp_hpa, 1080.0);
        close(edge.wind_speed_kt, 160.0);
    }

    #[test]
    fn raw_data_fills_gaps_before_pressure_estimation() {
        let ob =
            one(r#""temp":null,"slp":1111,"altim":1013,"rawOb":"18015G24KT 28/21 RMK SLP084=""#);
        close(ob.temp_f, 82.4);
        close(ob.dewpoint_f, 69.8);
        close(ob.mslp_hpa, 1008.4);
        close(ob.wind_gust_kt, 24.0);
        close(ob.v10_mps, 7.71667);
        close(one(r#""altim":1013.2"#).mslp_hpa, 1013.2);
        close(one(r#""altim":1013.2,"temp":12,"elev":0"#).mslp_hpa, 1013.2);
        let warm = one(r#""altim":1013.2,"temp":30,"elev":1000"#);
        let cold = one(r#""altim":1013.2,"temp":-10,"elev":1000"#);
        assert!((1004.0..1007.0).contains(&warm.mslp_hpa.unwrap()));
        assert!((1020.0..1024.0).contains(&cold.mslp_hpa.unwrap()));
    }

    #[test]
    fn raw_groups_decode_negative_values_gusts_and_both_pressure_prefixes() {
        let f = parse_raw_metar_temp_dewp_wind(
            "SPECI KDEN 311755Z AUTO 18015G24KT 1/2SM M04/M10 A2985 RMK AO2 SLP982=",
        );
        close(f.temp_f, 24.8);
        close(f.dewpoint_f, 14.0);
        close(f.mslp_hpa, 998.2);
        assert_eq!(f.wind_dir_deg, Some(180.0));
        assert_eq!(f.wind_speed_kt, Some(15.0));
        assert_eq!(f.wind_gust_kt, Some(24.0));
        let f = parse_raw_metar_temp_dewp_wind("VRB03KT 28/21 RMK SLP084");
        assert_eq!(f.wind_dir_deg, None);
        close(f.wind_speed_kt, 3.0);
        close(f.mslp_hpa, 1008.4);
        let f = parse_raw_metar_temp_dewp_wind("00000KT 04/ TEMPO 09025KT 20/10 RMK SLP///");
        close(f.wind_speed_kt, 0.0);
        close(f.temp_f, 39.2);
        assert_eq!(f.dewpoint_f, None);
        assert_eq!(f.mslp_hpa, None);
    }

    #[test]
    fn raw_parser_ignores_non_observation_groups_and_invalid_tokens() {
        for line in [
            "1/2SM R18/6000FT /// /////KT 99/99 RMK PK WND 25040/1642",
            "☁☁KT 1801KT 27015GKT M1/4 SLP0X2",
            "RMK 18010KT 28/21 SLP1234",
        ] {
            assert_eq!(parse_raw_metar_temp_dewp_wind(line), MetarFields::default());
        }
        let f = parse_raw_metar_temp_dewp_wind("270105G120KT");
        close(f.wind_speed_kt, 105.0);
        close(f.wind_gust_kt, 120.0);
    }

    #[test]
    fn json_handles_nested_metadata_escapes_and_exponents() {
        let ob = one(
            r#""clouds":[{"temp":90,"wspd":1,"other":[null,{},true,false]}],
            "name":"Airport, \"West\" } ] \uD83D\uDE80", "temp":-4e+0,
            "rawOb":"KOUN\tM04\/M10\u0020RMK SLP084""#,
        );
        assert_eq!(ob.raw_metar, "KOUN\tM04/M10 RMK SLP084");
        close(ob.temp_f, 24.8);
        close(ob.dewpoint_f, 14.0);
        assert_eq!(ob.wind_speed_kt, None);
        assert!(parse_awc_metar_json(b" \n[] ").unwrap().is_empty());
    }

    #[test]
    fn invalid_json_returns_an_error_instead_of_partial_results() {
        for input in [
            "",
            "{}",
            "[",
            "[{},]",
            "[{]",
            "[]x",
            "[01]",
            "[1e]",
            "[1.]",
            r#"[{"a":"\uDC00"}]"#,
            r#"[{"a":"\uD801"}]"#,
            r#"[{"a":"\q"}]"#,
            r#"[{"icaoId":"KDEN","lat":1,"lon":2,"obsTime":1}, {"temp":]"#,
        ] {
            assert!(parse_awc_metar_json(input.as_bytes()).is_err(), "{input}");
        }
        assert!(parse_awc_metar_json(&[0xff]).is_err());
        assert!(parse_awc_metar_json("[".repeat(1000).as_bytes()).is_err());
    }

    #[test]
    fn invalid_bbox_is_rejected_before_network_io() {
        assert!(fetch_live_surface_obs(36.0, -98.0, 35.0, -97.0).is_err());
        assert!(fetch_live_surface_obs(35.0, f64::NAN, 36.0, -97.0).is_err());
        assert!(fetch_live_surface_obs(35.0, -190.0, 36.0, -97.0).is_err());
    }
}
