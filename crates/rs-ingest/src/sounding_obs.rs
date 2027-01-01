//! Observed upper-air soundings. Only the blocking fetcher requires network access.

use std::borrow::Cow;
use std::time::Duration;

use chrono::{DateTime, DurationRound, TimeDelta, Utc};
use reqwest::blocking::Client;
use rs_core::{SoundingLevel, haversine_bearing_km};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaobStation {
    pub id: &'static str,
    pub wmo_id: &'static str,
    pub name: &'static str,
    pub lat: f64,
    pub lon: f64,
    /// Launch elevation in metres above mean sea level.
    pub elev_m: f32,
}

const fn station(
    id: &'static str,
    wmo_id: &'static str,
    name: &'static str,
    lat: f64,
    lon: f64,
    elev_m: f32,
) -> RaobStation {
    RaobStation {
        id,
        wmo_id,
        name,
        lat,
        lon,
        elev_m,
    }
}

/// CONUS upper-air sites, including historical and suspended launches for archive lookup.
/// Coordinates and elevations from NOAA IGRA, with VBG's reported sounding elevation.
/// https://www.ncei.noaa.gov/pub/data/igra/igra2-station-list.txt
#[rustfmt::skip]
pub static RAOB_STATIONS: &[RaobStation] = &[
    station("ABQ", "72365", "Albuquerque, NM", 35.0378, -106.6219, 1619.0),
    station("ABR", "72659", "Aberdeen, SD", 45.4556, -98.4133, 398.4),
    station("ALY", "72518", "Albany, NY", 42.7500, -73.8000, 88.0),
    station("AMA", "72363", "Amarillo, TX", 35.2331, -101.7091, 1095.0),
    station("APX", "72634", "Gaylord, MI", 44.9075, -84.7189, 447.7),
    station("BIS", "72764", "Bismarck, ND", 46.7717, -100.7594, 506.2),
    station("BMX", "72230", "Birmingham, AL", 33.1789, -86.7822, 174.0),
    station("BOI", "72681", "Boise, ID", 43.5672, -116.2113, 873.1),
    station("BRO", "72250", "Brownsville, TX", 25.9167, -97.4192, 7.1),
    station("BUF", "72528", "Buffalo, NY", 42.9411, -78.7189, 218.4),
    station("CAR", "72712", "Caribou, ME", 46.8683, -68.0136, 191.0),
    station("CHH", "74494", "Chatham, MA", 41.6569, -69.9589, 15.1),
    station("CHS", "72208", "Charleston, SC", 32.8950, -80.0275, 13.3),
    station("CRP", "72251", "Corpus Christi, TX", 27.7789, -97.5055, 14.8),
    station("DDC", "72451", "Dodge City, KS", 37.7614, -99.9686, 786.4),
    station("DNR", "72469", "Denver, CO", 39.7675, -104.8694, 1611.0),
    station("DRT", "72261", "Del Rio, TX", 29.3744, -100.9183, 314.0),
    station("DTX", "72632", "White Lake, MI", 42.6989, -83.4714, 330.2),
    station("DVN", "74455", "Davenport, IA", 41.6114, -90.5817, 230.5),
    station("EPZ", "72364", "Santa Teresa, NM", 31.8728, -106.6980, 1254.0),
    station("FFC", "72215", "Peachtree City, GA", 33.3558, -84.5672, 244.9),
    station("FGZ", "72376", "Flagstaff, AZ", 35.2300, -111.8216, 2179.0),
    station("FWD", "72249", "Fort Worth, TX", 32.8350, -97.2986, 195.2),
    station("GGW", "72768", "Glasgow, MT", 48.2067, -106.6255, 693.1),
    station("GJT", "72476", "Grand Junction, CO", 39.1200, -108.5250, 1474.0),
    station("GRB", "72645", "Green Bay, WI", 44.4986, -88.1119, 209.3),
    station("GSO", "72317", "Greensboro, NC", 36.0981, -79.9428, 276.5),
    station("GYX", "74389", "Gray, ME", 43.8925, -70.2572, 124.5),
    station("IAD", "72403", "Sterling/Dulles, VA", 38.9500, -77.4500, 95.0),
    station("ILN", "72426", "Wilmington, OH", 39.4214, -83.8217, 322.7),
    station("ILX", "74560", "Lincoln, IL", 40.1517, -89.3383, 179.2),
    station("INL", "72747", "International Falls, MN", 48.5647, -93.3975, 357.3),
    station("JAN", "72235", "Jackson, MS", 32.3189, -90.0800, 90.7),
    station("JAX", "72206", "Jacksonville, FL", 30.4839, -81.7011, 10.1),
    station("KEY", "72201", "Key West, FL", 24.5531, -81.7886, 13.4),
    station("LBF", "72562", "North Platte, NE", 41.1328, -100.7000, 848.8),
    station("LCH", "72240", "Lake Charles, LA", 30.1253, -93.2161, 4.8),
    station("LIX", "72233", "Slidell, LA", 30.3369, -89.8250, 9.9),
    station("LKN", "72582", "Elko, NV", 40.8600, -115.7422, 1593.0),
    station("LZK", "72340", "Little Rock, AR", 34.8350, -92.2594, 173.2),
    station("MAF", "72265", "Midland, TX", 31.9425, -102.1891, 874.9),
    station("MFL", "72202", "Miami, FL", 25.7500, -80.3833, 4.0),
    station("MFR", "72597", "Medford, OR", 42.3769, -122.8822, 398.2),
    station("MHX", "72305", "Morehead City/Newport, NC", 34.7761, -76.8767, 11.0),
    station("MPX", "72649", "Minneapolis/Chanhassen, MN", 44.8497, -93.5647, 290.2),
    station("NKX", "72293", "San Diego/Miramar, CA", 32.8333, -117.1166, 133.5),
    station("OAK", "72493", "Oakland, CA", 37.7444, -122.2236, 2.5),
    station("OAX", "72558", "Omaha/Valley, NE", 41.3200, -96.3669, 351.5),
    station("OHX", "72327", "Nashville, TN", 36.2333, -86.5500, 180.0),
    station("OKX", "72501", "Upton, NY", 40.8650, -72.8628, 19.6),
    station("OTX", "72786", "Spokane, WA", 47.6806, -117.6266, 729.1),
    station("OUN", "72357", "Norman, OK", 35.1808, -97.4378, 344.9),
    station("PIT", "72520", "Pittsburgh, PA", 40.5167, -80.2167, 361.0),
    station("REV", "72489", "Reno, NV", 39.5681, -119.7966, 1518.0),
    station("RIW", "72672", "Riverton, WY", 43.0647, -108.4766, 1699.0),
    station("RNK", "72318", "Blacksburg, VA", 37.2039, -80.4142, 639.4),
    station("SGF", "72440", "Springfield, MO", 37.2347, -93.4014, 391.1),
    station("SHV", "72248", "Shreveport, LA", 32.4511, -93.8414, 85.1),
    station("SLC", "72572", "Salt Lake City, UT", 40.7722, -111.9552, 1289.0),
    station("SLE", "72694", "Salem, OR", 44.9092, -123.0083, 62.4),
    station("TBW", "72210", "Tampa Bay/Ruskin, FL", 27.7053, -82.4006, 13.1),
    station("TFX", "72776", "Great Falls, MT", 47.4614, -111.3847, 1132.0),
    station("TLH", "72214", "Tallahassee, FL", 30.4461, -84.2994, 52.8),
    station("TOP", "72456", "Topeka, KS", 39.0722, -95.6305, 268.1),
    station("TWC", "72274", "Tucson, AZ", 32.2278, -110.9558, 751.4),
    station("UIL", "72797", "Quillayute, WA", 47.9339, -124.5602, 56.8),
    station("UNR", "72662", "Rapid City, SD", 44.0453, -103.0569, 965.6),
    station("VBG", "72393", "Vandenberg, CA", 34.7500, -120.5666, 121.0),
    station("VEF", "72388", "Las Vegas, NV", 36.0471, -115.1846, 697.2),
    station("WAL", "72402", "Wallops Island, VA", 37.9333, -75.4833, 12.2),
];

impl RaobStation {
    // IEM's IGRA mapping uses airport identifiers for several forecast offices.
    // https://github.com/akrherz/pyIEM/blob/main/src/pyiem/data/reference/igra2icao.txt
    fn iem_id(&self) -> &'static str {
        match self.id {
            "OHX" => "BNA",
            "TWC" => "TUS",
            "ALY" => "ALB",
            id => id,
        }
    }

    fn matches(&self, code: &str) -> bool {
        let code = code.trim();
        if code == self.wmo_id {
            return true;
        }
        let short = code
            .strip_prefix(['K', 'k'])
            .filter(|s| s.len() == 3)
            .unwrap_or(code);
        self.id.eq_ignore_ascii_case(short) || self.iem_id().eq_ignore_ascii_case(short)
    }
}

/// Look up a short station ID, ICAO identifier or five-digit WMO number.
pub fn find_raob_station(code: &str) -> Option<&'static RaobStation> {
    RAOB_STATIONS.iter().find(|s| s.matches(code))
}

/// Nearest catalog site and great-circle distance in kilometres.
pub fn nearest_raob_station(lat: f64, lon: f64) -> (&'static RaobStation, f64) {
    RAOB_STATIONS
        .iter()
        .map(|s| (s, haversine_bearing_km(lat, lon, s.lat, s.lon).0))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("nonempty RAOB catalog")
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObservedRaobSounding {
    pub station: RaobStation,
    pub valid_utc: String,
    pub levels: Vec<SoundingLevel>,
}

// Fields in source units: hPa, m MSL, C, C, degrees from north, knots.
// Never interpret a missing measurement as a zero wind or dew point.
fn level(elev_m: f32, fields: [Option<f32>; 6]) -> Option<SoundingLevel> {
    let [p, h, t, td, dir, speed] = fields;
    let p_hpa = p.filter(|&v| v > 0.0 && v <= 1100.0)?;
    let height = h.filter(|v| (-500.0..=60000.0).contains(v))?;
    let t_c = t.filter(|v| (-120.0..=65.0).contains(v))?;
    let td_c = td.filter(|v| (-150.0..=t_c + 1.0).contains(v))?;
    let knots = speed.filter(|v| (0.0..=400.0).contains(v))?;
    let (u_mps, v_mps) = if knots == 0.0 {
        (0.0, 0.0)
    } else {
        let direction = dir.filter(|v| (0.0..=360.0).contains(v))?;
        let (sin, cos) = f64::from(direction).to_radians().sin_cos();
        let mps = f64::from(knots) * (1852.0 / 3600.0);
        ((-mps * sin) as f32, (-mps * cos) as f32)
    };
    Some(SoundingLevel {
        z_agl_m: (height - elev_m).max(0.0),
        p_hpa,
        t_c,
        td_c,
        u_mps,
        v_mps,
    })
}

fn sounding(
    station: RaobStation,
    valid_utc: &str,
    mut levels: Vec<SoundingLevel>,
) -> Result<ObservedRaobSounding, String> {
    levels.sort_by(|a, b| b.p_hpa.total_cmp(&a.p_hpa));
    levels.dedup_by(|a, b| a.p_hpa == b.p_hpa);
    if levels.is_empty() {
        return Err(format!("No complete RAOB levels for {}", station.id));
    }
    if valid_utc.trim().is_empty() {
        return Err("Missing RAOB valid time".into());
    }
    Ok(ObservedRaobSounding {
        station,
        valid_utc: valid_utc.trim().to_owned(),
        levels,
    })
}

// In-place JSON cursor following surface_obs. Only retain recognized fields,
// and bound the recursion used to skip unrelated metadata.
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

    fn members(&mut self, mut field: impl FnMut(&mut Self, &str) -> Parsed<()>) -> Parsed<()> {
        self.list('{', '}', |json| {
            let key = json.string()?;
            json.expect(':')?;
            json.space();
            field(json, &key)
        })
    }

    fn value(&mut self, depth: u8) -> Parsed<Option<Cow<'a, str>>> {
        if depth >= 64 {
            return Err("excessive nesting");
        }
        self.space();
        match self.0.as_bytes().first() {
            Some(b'"') => return self.string().map(Some),
            Some(b'-' | b'0'..=b'9') => return self.number().map(|s| Some(Cow::Borrowed(s))),
            Some(b'{') => self.members(|json, _| json.value(depth + 1).map(drop))?,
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

const FIELDS: [&str; 6] = ["pres", "hght", "tmpc", "dwpc", "drct", "sknt"];

fn iem_level(json: &mut Json<'_>, elev_m: f32) -> Parsed<Option<SoundingLevel>> {
    if !json.0.starts_with('{') {
        json.value(0)?;
        return Ok(None);
    }
    let mut fields = [None; 6];
    json.members(|json, key| {
        let value = json.value(0)?;
        if let Some(index) = FIELDS.iter().position(|&name| name == key) {
            fields[index] = value.and_then(|s| s.trim().parse().ok());
        }
        Ok(())
    })?;
    Ok(level(elev_m, fields))
}

#[derive(Default)]
struct Profile {
    valid: String,
    levels: Vec<SoundingLevel>,
}

fn iem_profile(json: &mut Json<'_>, station: RaobStation) -> Parsed<Option<Profile>> {
    if !json.0.starts_with('{') {
        json.value(0)?;
        return Ok(None);
    }
    let mut profile = Profile::default();
    let mut matches = true;
    json.members(|json, key| {
        match key {
            "station" => matches = json.value(0)?.is_some_and(|s| station.matches(&s)),
            "valid" | "valid_utc" => {
                profile.valid = json.value(0)?.unwrap_or_default().into_owned()
            }
            "profile" | "levels" | "level" if json.0.starts_with('[') => {
                json.list('[', ']', |json| {
                    if let Some(row) = iem_level(json, station.elev_m)? {
                        profile.levels.push(row);
                    }
                    Ok(())
                })?;
            }
            _ => {
                json.value(0)?;
            }
        }
        Ok(())
    })?;
    Ok((matches && !profile.levels.is_empty()).then_some(profile))
}

/// Decode IEM's profiles[].profile array, keeping one station and launch.
/// Incomplete rows are skipped, including wind-only significant levels.
pub fn parse_iem_raob_json(
    bytes: &[u8],
    station: RaobStation,
) -> Result<ObservedRaobSounding, String> {
    let mut json = Json(std::str::from_utf8(bytes).map_err(|e| format!("Invalid IEM UTF-8: {e}"))?);
    let mut selected = None;
    let mut valid = String::new();
    json.members(|json, key| {
        match key {
            "profiles" => json.list('[', ']', |json| {
                if let Some(profile) = iem_profile(json, station)? {
                    selected.get_or_insert(profile);
                }
                Ok(())
            })?,
            "valid" | "valid_utc" => valid = json.value(0)?.unwrap_or_default().into_owned(),
            _ => {
                json.value(0)?;
            }
        }
        Ok(())
    })
    .map_err(|msg| {
        format!(
            "Invalid IEM JSON at byte {}: {msg}",
            bytes.len() - json.0.len()
        )
    })?;
    json.space();
    if !json.0.is_empty() {
        return Err("Trailing data after IEM RAOB object".into());
    }
    let profile = selected.ok_or_else(|| format!("No usable IEM profile for {}", station.id))?;
    let time = if profile.valid.is_empty() {
        &valid
    } else {
        &profile.valid
    };
    sounding(station, time, profile.levels)
}

fn table_fields(line: &str, fixed: bool) -> [Option<f32>; 6] {
    const COLUMNS: [usize; 6] = [0, 1, 2, 3, 6, 7];
    if fixed
        && line
            .get(..7)
            .is_some_and(|p| p.split_ascii_whitespace().count() <= 1)
    {
        // Wyoming uses seven-character fields. Preserve blanks so that theta,
        // for example, cannot slide into the wind speed column.
        return COLUMNS.map(|i| line.get(i * 7..i * 7 + 7)?.trim().parse().ok());
    }
    let mut values = line.split_ascii_whitespace();
    let row: [_; 8] = std::array::from_fn(|_| values.next().and_then(|s| s.parse().ok()));
    COLUMNS.map(|i| row[i])
}

/// Decode a Wyoming text/HTML table or an SPC %RAW% block. The caller supplies
/// the launch time because the surrounding page formats vary.
pub fn parse_uwyo_text_raob(
    text: &str,
    station: RaobStation,
    valid_utc: &str,
) -> Result<ObservedRaobSounding, String> {
    const HEADER: &str = "   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT";
    let mut lines = text.lines();
    let mut levels = Vec::new();
    for line in lines.by_ref() {
        if line.trim() == "%RAW%" {
            for line in lines.take_while(|s| s.trim() != "%END%") {
                let mut values = line.split(',');
                let fields = std::array::from_fn(|_| values.next()?.trim().parse().ok());
                if let Some(row) = level(station.elev_m, fields) {
                    levels.push(row);
                }
            }
            break;
        }
        if line
            .split_ascii_whitespace()
            .take(8)
            .eq(HEADER.split_ascii_whitespace())
        {
            let fixed = line.starts_with(HEADER);
            for line in lines {
                let trimmed = line.trim();
                if trimmed.starts_with("</")
                    || trimmed.starts_with("Station information")
                    || (!levels.is_empty() && trimmed.starts_with("---"))
                {
                    break;
                }
                if let Some(row) = level(station.elev_m, table_fields(line, fixed)) {
                    levels.push(row);
                }
            }
            break;
        }
    }
    sounding(station, valid_utc, levels)
}

fn latest_launch(
    station: RaobStation,
    now: DateTime<Utc>,
    mut request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<ObservedRaobSounding, String> {
    let cycle = TimeDelta::hours(12);
    let latest = now.duration_trunc(cycle).map_err(|e| e.to_string())?;
    let mut errors = Vec::new();
    for age in 0..3 {
        let launch = latest - cycle * age;
        let ts = launch.format("%Y%m%d%H%M");
        let url = format!(
            "https://mesonet.agron.iastate.edu/json/raob.py?station=K{}&ts={ts}",
            station.iem_id()
        );
        match request(&url).and_then(|bytes| parse_iem_raob_json(&bytes, station)) {
            Ok(profile) if profile.valid_utc.parse::<DateTime<Utc>>() == Ok(launch) => {
                return Ok(profile);
            }
            Ok(profile) => {
                errors.push(format!("{ts}: unexpected valid time {}", profile.valid_utc))
            }
            Err(e) => errors.push(format!("{ts}: {e}")),
        }
    }
    Err(format!(
        "No recent IEM RAOB for {} ({})",
        station.id,
        errors.join(", ")
    ))
}

/// Blocking, keyless IEM lookup for the nearest site. Try the current UTC
/// synoptic cycle, then the two preceding cycles, with eight seconds per request.
pub fn fetch_latest_observed_raob(lat: f64, lon: f64) -> Result<ObservedRaobSounding, String> {
    if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return Err("Invalid coordinates for RAOB lookup".into());
    }
    let (station, _) = nearest_raob_station(lat, lon);
    let client = Client::builder()
        .timeout(Duration::from_secs(8))
        .user_agent(concat!(
            "VibeRadarIO/",
            env!("CARGO_PKG_VERSION"),
            " (observed RAOB)"
        ))
        .build()
        .map_err(|e| format!("Creating IEM client: {e}"))?;
    latest_launch(*station, Utc::now(), |url| {
        client
            .get(url)
            .send()
            .and_then(reqwest::blocking::Response::error_for_status)
            .and_then(reqwest::blocking::Response::bytes)
            .map(|bytes| bytes.to_vec())
            .map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = "2025-12-31T00:00:00Z";
    const IEM: &str = r#"{
        "meta":{"profile":[null], "source":"IEM \u2601", "ok":true},
        "profiles":[
          {"station":"KFWD","valid":"2025-12-31T00:00:00Z","profile":[
            {"pres":999,"hght":190,"tmpc":25,"dwpc":18,"drct":20,"sknt":10}]},
          {"station":"K\u004fUN","valid":"2025-12-31T00:00:00Z","profile":[
            {"pres":850,"hght":1500,"tmpc":7.1,"dwpc":-3,"drct":270,"sknt":20},
            {"pres":960,"hght":342,"tmpc":20,"dwpc":15,"drct":180,"sknt":10},
            {"pres":"9.25e2","hght":720,"tmpc":18,"dwpc":13,"drct":null,"sknt":0},
            {"pres":850,"hght":1501,"tmpc":8,"dwpc":-3,"drct":180,"sknt":15},
            {"pres":800,"hght":2000,"tmpc":null,"dwpc":-10,"drct":180,"sknt":5},
            {"pres":750,"hght":null,"tmpc":3,"dwpc":0,"drct":0,"sknt":1},
            {"pres":700,"hght":3000,"tmpc":-8,"drct":80,"sknt":10},
            {"pres":650,"hght":3800,"tmpc":-9,"dwpc":-10,"drct":null,"sknt":2},
            {"pres":600,"hght":4200,"tmpc":-12,"dwpc":-19,"drct":20,"sknt":null},
            {"pres":500,"hght":5500,"tmpc":-22,"dwpc":-9999,"drct":0,"sknt":1},
            null
          ]}
        ]}"#;

    fn oun() -> RaobStation {
        *find_raob_station("OUN").unwrap()
    }

    fn near(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 0.001, "{actual} vs {expected}");
    }

    #[test]
    fn catalog_round_trips_unique_identifiers_and_locations() {
        assert!(RAOB_STATIONS.len() >= 65);
        for site in RAOB_STATIONS {
            assert_eq!(site.id.len(), 3);
            assert_eq!(site.wmo_id.len(), 5);
            assert!(site.wmo_id.bytes().all(|b| b.is_ascii_digit()));
            assert!((24.0..50.0).contains(&site.lat));
            assert!((-125.0..-66.0).contains(&site.lon));
            assert!((0.0..3000.0).contains(&site.elev_m));
            assert_eq!(find_raob_station(site.id), Some(site));
            assert_eq!(find_raob_station(site.wmo_id), Some(site));
            assert_eq!(
                find_raob_station(&format!("K{}", site.iem_id())),
                Some(site)
            );
            assert_eq!(nearest_raob_station(site.lat, site.lon), (site, 0.0));
        }
    }

    #[test]
    fn norman_lookup_and_distance() {
        let (site, km) = nearest_raob_station(35.22, -97.44);
        assert_eq!(site.id, "OUN");
        assert!((4.0..5.0).contains(&km));
        for code in ["oun", " KoUn ", "72357"] {
            assert_eq!(find_raob_station(code), Some(site));
        }
        for invalid in ["", "K", "K72357", "KKOUN", "99999", "UNO"] {
            assert!(find_raob_station(invalid).is_none());
        }
    }

    #[test]
    fn iem_selects_requested_site_and_keeps_complete_unique_levels() {
        let obs = parse_iem_raob_json(IEM.as_bytes(), oun()).unwrap();
        assert_eq!(obs.station, oun());
        assert_eq!(obs.valid_utc, VALID);
        let levels = &obs.levels;
        assert_eq!(
            levels.iter().map(|l| l.p_hpa).collect::<Vec<_>>(),
            [960., 925., 850.]
        );
        assert_eq!(levels[0].z_agl_m, 0.0);
        near(levels[0].u_mps, 0.0);
        near(levels[0].v_mps, 5.14444);
        assert_eq!((levels[1].u_mps, levels[1].v_mps), (0.0, 0.0));
        near(levels[2].z_agl_m, 1500.0 - oun().elev_m);
        assert_eq!((levels[2].t_c, levels[2].td_c), (7.1, -3.0));
        near(levels[2].u_mps, 10.28889);
        near(levels[2].v_mps, 0.0);
    }

    #[test]
    fn iem_accepts_alternate_array_names_and_top_level_time() {
        for key in ["level", "levels"] {
            let data = r#"{"profiles":[{"station":"72357","ROWS":[
               {"pres":970,"hght":350,"tmpc":1,"dwpc":-3,"drct":45,"sknt":10}
            ]}],"valid":"2025-12-31T00:00:00Z"}"#
                .replace("ROWS", key);
            let obs = parse_iem_raob_json(data.as_bytes(), oun()).unwrap();
            assert_eq!(obs.valid_utc, VALID);
            near(obs.levels[0].u_mps, -3.63767);
            near(obs.levels[0].v_mps, -3.63767);
        }
    }

    #[test]
    fn iem_rejects_corrupt_empty_or_wrong_station_response() {
        for data in [
            "",
            "<html>",
            "null",
            "{}",
            r#"{"profiles":[]}"#,
            r#"{"profiles":null}"#,
            r#"{"profiles":[{"valid":"12Z","profile":[{},null]}]}"#,
            r#"{"profiles":[{"valid":"12Z","profile":[{"pres":NaN}]}]}"#,
            &IEM[..IEM.len() - 1],
            &format!("{IEM}!!"),
            &IEM.replace("7.1", "7.1e+"),
            &IEM.replace(r"\u2601", r"\uDC00"),
            &IEM.replace("true", &format!("{}0{}", "[".repeat(80), "]".repeat(80))),
        ] {
            assert!(
                parse_iem_raob_json(data.as_bytes(), oun()).is_err(),
                "{data}"
            );
        }
        assert!(parse_iem_raob_json(&[0xff], oun()).is_err());
        assert!(parse_iem_raob_json(IEM.as_bytes(), *find_raob_station("AMA").unwrap()).is_err());
    }

    #[test]
    fn wyoming_preserves_blank_columns_and_stops_at_footer() {
        let text = r#"<PRE>
-----------------------------------------------------------------------------
   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV
    hPa      m      C      C      %    g/kg    deg   knot     K      K      K
-----------------------------------------------------------------------------
  950.0    440   20.0   16.0     78  12.10     90     10  299.0  334.0  301.0
  925.0    700   17.0   12.0     70  10.00                297.0  327.0  299.0
  900.0    965   13.0            70  10.00     90     10  297.0  327.0  299.0
  850.0   1500    8.5   -1.0     51   4.18    360     20  295.1  307.8  295.9
</PRE>
  700.0   3000   -8.5  -10.0     51   4.18    360     20  295.1  307.8  295.9"#;
        let obs = parse_uwyo_text_raob(text, oun(), VALID).unwrap();
        assert_eq!(obs.valid_utc, VALID);
        assert_eq!(obs.levels.len(), 2);
        let [low, high] = obs.levels[..] else {
            unreachable!()
        };
        assert_eq!(low.p_hpa, 950.);
        near(low.z_agl_m, 440. - oun().elev_m);
        near(low.u_mps, -5.14444);
        near(low.v_mps, 0.);
        assert_eq!(high.td_c, -1.);
        near(high.u_mps, 0.);
        near(high.v_mps, -10.28889);
    }

    #[test]
    fn whitespace_table_and_spc_raw_agree() {
        let table = "PRES HGHT TEMP DWPT RELH MIXR DRCT SKNT\n\
                     850 1500 8 -3 45 3.1 180 35\n\
                     960 320 20 15 73 11 225 20\n\
                     960 320 19 12 65 10 220 20\n\
                     910 800 12 -9999 0 0 180 10\n";
        let spc = "%TITLE%\n OUN\n%RAW%\n 960, 320,20,15,225,20\n\
                   910,800,12,,180,10\n850,1500,8,-3,180,35\n%END%\n700,3000,-8,-10,180,20";
        let obs = parse_uwyo_text_raob(table, oun(), VALID).unwrap();
        assert_eq!(obs, parse_uwyo_text_raob(spc, oun(), VALID).unwrap());
        assert_eq!(obs.levels.len(), 2);
        assert_eq!(obs.levels[0].p_hpa, 960.);
        assert_eq!(obs.levels[0].z_agl_m, 0.);
        near(obs.levels[0].u_mps, 7.27534);
        near(obs.levels[0].v_mps, 7.27534);
    }

    #[test]
    fn text_rejects_unrelated_or_unusable_tables() {
        for text in [
            "",
            "850 1500 8 -3 45 3.1 180 35",
            "PRES HGHT TEMP DWPT RELH MIXR DRCT SKNT",
            "%RAW%\n-1,100,1,0,0,0\n950,500,NaN,0,0,0\n900,950,3,2,500,50\n%END%",
            "PRES HGHT TEMP DWPT RELH MIXR DRCT SKNT\n960 350 18 14 75 10 120 -1\n",
        ] {
            assert!(parse_uwyo_text_raob(text, oun(), VALID).is_err());
        }
    }

    #[test]
    fn retries_transport_and_empty_profiles_across_new_year() {
        let now = "2026-01-01T11:59:59Z".parse().unwrap();
        let mut urls = Vec::new();
        let obs = latest_launch(oun(), now, |url| {
            urls.push(url.to_owned());
            match urls.len() {
                1 => Err("timeout".into()),
                2 => Ok(br#"{"profiles":[]}"#.to_vec()),
                _ => Ok(IEM.as_bytes().to_vec()),
            }
        })
        .unwrap();
        assert_eq!(obs.valid_utc, VALID);
        assert_eq!(
            urls,
            ["202601010000", "202512311200", "202512310000"].map(|ts| format!(
                "https://mesonet.agron.iastate.edu/json/raob.py?station=KOUN&ts={ts}"
            ))
        );
    }

    #[test]
    fn ignores_a_cached_profile_for_the_wrong_cycle() {
        let now = "2025-12-31T14:20:30Z".parse().unwrap();
        let mut requests = 0;
        let result = latest_launch(oun(), now, |_| {
            requests += 1;
            Ok(IEM.as_bytes().to_vec())
        })
        .unwrap();
        assert_eq!(requests, 2);
        assert_eq!(result.valid_utc, VALID);
    }

    #[test]
    fn stops_on_success_and_limits_failed_requests() {
        let now = "2025-12-31T12:00:00Z".parse().unwrap();
        let mut count = 0;
        latest_launch(oun(), now, |url| {
            assert!(url.ends_with("ts=202512311200"));
            count += 1;
            Ok(IEM.replace(VALID, "2025-12-31T12:00:00Z").into_bytes())
        })
        .unwrap();
        assert_eq!(count, 1);
        let mut failed = 0;
        let error = latest_launch(oun(), now, |_| {
            failed += 1;
            Err("unavailable".into())
        })
        .unwrap_err();
        assert_eq!(failed, 3);
        assert!(error.contains("OUN") && error.contains("202512301200"));
        assert!(fetch_latest_observed_raob(f64::NAN, 0.0).is_err());
        assert!(fetch_latest_observed_raob(0.0, 181.0).is_err());
    }
}
