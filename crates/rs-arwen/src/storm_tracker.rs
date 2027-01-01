//! SCIT-style tracking of thresholded reflectivity cores. Each call replays
//! the latest six distinct volume times. IDs are local to that replay.

use std::f64::consts::PI;

use rayon::prelude::*;
use rs_core::{CompactFrame, CompactSweep, Product, destination_lat_lon, haversine_bearing_km};

const GRID_KM: f64 = 2.0;
const MPS_PER_KT: f64 = 1.852 / 3.6;
const ID_COUNT: usize = 26 * 10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForecastConeRing {
    pub lead_minutes: u32,
    pub lat: f64,
    pub lon: f64,
    pub radius_km: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellTrend {
    Intensifying,
    Steady,
    Weakening,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackedStormCell {
    pub id: String,
    pub lat: f64,
    pub lon: f64,
    pub max_dbz: f32,
    pub area_km2: f32,
    /// Direction of travel, clockwise from true north.
    pub motion_dir_deg: f32,
    pub motion_speed_kt: f32,
    pub dbz_trend_per_10m: f32,
    pub trend: CellTrend,
    /// Oldest first, including the current fix.
    pub history_lat_lon: Vec<(f64, f64)>,
    pub forecast_rings: Vec<ForecastConeRing>,
    pub cone_polygon_lat_lon: Vec<(f64, f64)>,
}

impl TrackedStormCell {
    /// Include intercardinal half-points to distinguish e.g. NE from ENE.
    pub fn compass_8(&self) -> &'static str {
        const POINTS: [&str; 16] = [
            "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
            "NW", "NNW",
        ];
        POINTS[(self.motion_dir_deg.rem_euclid(360.0) / 22.5).round() as usize % 16]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StormTrackerConfig {
    pub threshold_dbz: f32,
    pub min_area_km2: f32,
    pub max_cells: usize,
    pub max_match_speed_kt: f32,
}

impl Default for StormTrackerConfig {
    fn default() -> Self {
        Self {
            threshold_dbz: 45.0,
            min_area_km2: 8.0,
            max_cells: 24,
            max_match_speed_kt: 95.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StormCellDetection {
    pub lat: f64,
    pub lon: f64,
    pub max_dbz: f32,
    pub area_km2: f32,
}

fn reflectivity(frame: &CompactFrame) -> Option<&CompactSweep> {
    frame
        .sweeps
        .iter()
        .filter(|s| {
            matches!(
                s.product,
                Product::Reflectivity | Product::CompositeReflectivity
            ) && s.elevation_deg.is_finite()
                && s.gate_spacing_m.is_finite()
                && s.gate_spacing_m > 0.0
                && s.first_gate_m.is_finite()
                && s.scale.is_finite()
                && s.offset.is_finite()
                && s.num_gates > 0
                && s.num_radials > 0
                && s.azimuths_deg.len() == s.num_radials as usize
                && (s.num_radials as usize).checked_mul(s.num_gates as usize) == Some(s.gates.len())
                // Bound the raster allocation even for corrupt sweep metadata.
                && (0.0..=1_000_000.0).contains(&s.max_range_m())
        })
        .min_by(|a, b| {
            (a.product != Product::Reflectivity)
                .cmp(&(b.product != Product::Reflectivity))
                .then_with(|| a.elevation_deg.total_cmp(&b.elevation_deg))
        })
}

// Use Cartesian bins only for connectivity. Preserve polar area and first
// moments inside each bin so sub-grid translations survive rasterization.
#[derive(Default)]
struct Moments {
    area: f64,
    weight: f64,
    east: f64,
    north: f64,
    peak: f32,
}

impl Moments {
    fn add(&mut self, area: f64, weight: f64, east: f64, north: f64, peak: f32) {
        self.peak = if self.area == 0.0 {
            peak
        } else {
            self.peak.max(peak)
        };
        self.area += area;
        self.weight += weight;
        self.east += east;
        self.north += north;
    }
}

/// Detect eight-connected cores in the lowest usable REF sweep, falling back
/// to stored composite reflectivity. Strongest cores are returned first.
pub fn extract_storm_cells_from_frame(
    frame: &CompactFrame,
    cfg: StormTrackerConfig,
) -> Vec<StormCellDetection> {
    if cfg.max_cells == 0
        || !(-90.0..=90.0).contains(&frame.site_lat)
        || !frame.site_lon.is_finite()
        || !cfg.threshold_dbz.is_finite()
    {
        return Vec::new();
    }
    let Some(s) = reflectivity(frame) else {
        return Vec::new();
    };
    // Compare packed bytes in the hot loop. Codes 0 and 1 are missing/folded.
    let mut z = [0.0; 256];
    let mut low = u8::MAX;
    let mut high = 0;
    for code in 2..=u8::MAX {
        let dbz = code as f32 * s.scale + s.offset;
        if dbz.is_finite() && dbz >= cfg.threshold_dbz {
            low = low.min(code);
            high = code;
            z[code as usize] = 10_f64.powf((dbz as f64 * 0.1).clamp(-30.0, 30.0));
        }
    }
    if high == 0 {
        return Vec::new();
    }

    // A one-bin empty border makes every neighbor of a populated bin valid.
    let range_km = s.max_range_m() as f64 * 0.001;
    let center = (range_km / GRID_KM).ceil() as usize + 2;
    let stride = center * 2 + 1;
    let mut index = vec![0_u32; stride * stride];
    let mut bins = vec![Moments::default()];
    let mut occupied = Vec::new();
    let dr = s.gate_spacing_m as f64 * 0.001;
    let first = s.first_gate_m as f64 * 0.001 + dr * 0.5;
    let az = &s.azimuths_deg;
    for (i, ray) in s.gates.chunks_exact(s.num_gates as usize).enumerate() {
        let prev = if i == 0 {
            az[az.len() - 1] - 360.0
        } else {
            az[i - 1]
        };
        let next = if i + 1 == az.len() {
            az[0] + 360.0
        } else {
            az[i + 1]
        };
        // Limit extrapolation into missing sectors to three degrees per side.
        let width = 0.5 * ((az[i] - prev).clamp(0.0, 6.0) + (next - az[i]).clamp(0.0, 6.0));
        if !width.is_finite() || width == 0.0 {
            continue;
        }
        let width = (width as f64).to_radians();
        let (sin, cos) = (az[i] as f64).to_radians().sin_cos();
        for (g, &code) in ray.iter().enumerate() {
            if code < low || code > high {
                continue;
            }
            let r = first + g as f64 * dr;
            if r <= 0.0 || r > range_km {
                continue;
            }
            let dbz = code as f32 * s.scale + s.offset;
            // At long range a single beam can span several grid columns.
            // Share its area across the footprint to keep adjacent rays joined.
            let span = r * width;
            let n = (span / GRID_KM).ceil() as usize;
            let area = dr * span / n as f64;
            let weight = area * z[code as usize];
            for k in 0..n {
                let offset = ((k as f64 + 0.5) / n as f64 - 0.5) * span;
                let east = r * sin + offset * cos;
                let north = r * cos - offset * sin;
                let col = (center as f64 + 0.5 + east / GRID_KM) as usize;
                let row = (center as f64 + 0.5 + north / GRID_KM) as usize;
                let p = row * stride + col;
                if index[p] == 0 {
                    index[p] = bins.len() as u32;
                    occupied.push(p);
                    bins.push(Moments::default());
                }
                bins[index[p] as usize].add(area, weight, weight * east, weight * north, dbz);
            }
        }
    }

    let mut cells = Vec::new();
    let mut stack = Vec::new();
    for seed in occupied {
        if index[seed] == 0 {
            continue;
        }
        stack.push((seed, std::mem::take(&mut index[seed])));
        let mut sum = Moments::default();
        while let Some((p, id)) = stack.pop() {
            let b = &bins[id as usize];
            sum.add(b.area, b.weight, b.east, b.north, b.peak);
            for mid in [p - stride, p, p + stride] {
                for (j, slot) in index[mid - 1..=mid + 1].iter_mut().enumerate() {
                    if *slot != 0 {
                        stack.push((mid - 1 + j, std::mem::take(slot)));
                    }
                }
            }
        }
        if sum.area < cfg.min_area_km2 as f64 {
            continue;
        }
        let (lat, lon) = destination_lat_lon(
            frame.site_lat,
            frame.site_lon,
            sum.east.hypot(sum.north) / sum.weight,
            sum.east.atan2(sum.north).to_degrees(),
        );
        cells.push(StormCellDetection {
            lat,
            lon,
            max_dbz: sum.peak,
            area_km2: sum.area as f32,
        });
    }
    cells.sort_by(|a, b| {
        b.max_dbz
            .total_cmp(&a.max_dbz)
            .then_with(|| b.area_km2.total_cmp(&a.area_km2))
    });
    cells.truncate(cfg.max_cells);
    cells
}

#[derive(Clone, Copy, Default)]
struct Motion {
    u: f64,
    v: f64,
    variance: f64,
    weight: f64,
}

impl Motion {
    // Time-weighted exponential mean with a ten-minute e-folding time.
    // Normalize during startup so the first interval doesn't dominate.
    fn observe(&mut self, u: f64, v: f64, seconds: f64) {
        let decay = (-seconds / 600.0).exp();
        self.weight = self.weight * decay + (1.0 - decay);
        let gain = (1.0 - decay) / self.weight;
        let du = u - self.u;
        let dv = v - self.v;
        self.variance = (1.0 - gain) * (self.variance + gain * (du * du + dv * dv));
        self.u += gain * du;
        self.v += gain * dv;
    }
}

struct Track {
    id: usize,
    fix: StormCellDetection,
    history: Vec<(f64, f64)>,
    motion: Motion,
    initial_dbz: f32,
    age_s: f64,
}

impl Track {
    fn new(id: usize, fix: StormCellDetection) -> Self {
        Self {
            id,
            fix,
            history: vec![(fix.lat, fix.lon)],
            motion: Motion::default(),
            initial_dbz: fix.max_dbz,
            age_s: 0.0,
        }
    }

    fn advance(&mut self, fix: StormCellDetection, seconds: f64) {
        let (km, bearing) = haversine_bearing_km(self.fix.lat, self.fix.lon, fix.lat, fix.lon);
        let (east, north) = bearing.to_radians().sin_cos();
        let speed = km * 1000.0 / seconds;
        self.motion.observe(speed * east, speed * north, seconds);
        self.age_s += seconds;
        self.fix = fix;
        self.history.push((fix.lat, fix.lon));
    }

    fn cost(&self, fix: StormCellDetection, seconds: f64, max_km: f64) -> f64 {
        let (km, bearing) = haversine_bearing_km(self.fix.lat, self.fix.lon, fix.lat, fix.lon);
        if km > max_km {
            return f64::INFINITY;
        }
        let (east, north) = bearing.to_radians().sin_cos();
        let residual = (east * km - self.motion.u * seconds * 0.001)
            .hypot(north * km - self.motion.v * seconds * 0.001);
        // Once motion is observed, reject implausible departures from the
        // prediction even if they satisfy the absolute speed limit.
        let gate = if self.age_s > 0.0 {
            GRID_KM + seconds * 0.001 * (12.0 + 2.0 * self.motion.variance.sqrt())
        } else {
            max_km.max(GRID_KM)
        };
        if residual > gate {
            return f64::INFINITY;
        }
        let dbz_change = (fix.max_dbz - self.fix.max_dbz).abs() as f64;
        let area_change = (fix.area_km2 as f64 / self.fix.area_km2 as f64).ln().abs();
        residual / gate + 0.01 * dbz_change.min(30.0) + 0.1 * area_change.min(3.0)
    }
}

// Rectangular Hungarian assignment. Each row is a new fix. Extra columns
// allow births at finite cost, so forbidden edges are never forced. Old
// columns left unused expire. Column zero anchors the augmenting path.
fn assign(costs: &[Vec<f64>], old_count: usize) -> Vec<Option<usize>> {
    let rows = costs.len();
    let cols = old_count + rows;
    let mut result = vec![None; rows];
    if old_count == 0 {
        return result;
    }
    let mut row_price = vec![0.0; rows + 1];
    let mut col_price = vec![0.0; cols + 1];
    let mut owner = vec![0; cols + 1];
    let mut parent = vec![0; cols + 1];
    let mut slack = vec![0.0; cols + 1];
    let mut visited = vec![false; cols + 1];
    for row in 1..=rows {
        owner[0] = row;
        slack.fill(f64::INFINITY);
        visited.fill(false);
        let mut col = 0;
        loop {
            visited[col] = true;
            let i = owner[col];
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for j in 1..=cols {
                if visited[j] {
                    continue;
                }
                let cost = costs[i - 1].get(j - 1).copied().unwrap_or(1.25);
                let reduced = cost - row_price[i] - col_price[j];
                if reduced < slack[j] {
                    slack[j] = reduced;
                    parent[j] = col;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    next = j;
                }
            }
            for j in 0..=cols {
                if visited[j] {
                    row_price[owner[j]] += delta;
                    col_price[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            col = next;
            if owner[col] == 0 {
                break;
            }
        }
        while col != 0 {
            owner[col] = owner[parent[col]];
            col = parent[col];
        }
    }
    for (j, &row) in owner[1..=old_count].iter().enumerate() {
        if row != 0 {
            result[row - 1] = Some(j);
        }
    }
    result
}

fn update_tracks(
    previous: Vec<Track>,
    mut fixes: Vec<StormCellDetection>,
    seconds: f64,
    speed_limit: f32,
    next_id: &mut usize,
) -> Vec<Track> {
    // Give simultaneous births deterministic IDs independent of peak ranking.
    fixes.sort_by(|a, b| {
        a.lon
            .total_cmp(&b.lon)
            .then_with(|| a.lat.total_cmp(&b.lat))
    });
    let max_km = speed_limit.max(0.0) as f64 * MPS_PER_KT * seconds * 0.001;
    let costs: Vec<Vec<_>> = fixes
        .iter()
        .map(|&fix| {
            previous
                .iter()
                .map(|track| track.cost(fix, seconds, max_km))
                .collect()
        })
        .collect();
    let matches = assign(&costs, previous.len());
    let mut active = [false; ID_COUNT];
    for &i in matches.iter().flatten() {
        active[previous[i].id] = true;
    }
    let mut old: Vec<_> = previous.into_iter().map(Some).collect();
    let mut tracks = Vec::with_capacity(fixes.len());
    let (mut u, mut v, mut count) = (0.0, 0.0, 0);
    for (fix, matched) in fixes.into_iter().zip(matches) {
        if let Some(i) = matched {
            let mut track = old[i].take().expect("one-to-one assignment");
            track.advance(fix, seconds);
            u += track.motion.u;
            v += track.motion.v;
            count += 1;
            tracks.push(track);
        } else {
            while active[*next_id] {
                *next_id = (*next_id + 1) % ID_COUNT;
            }
            tracks.push(Track::new(*next_id, fix));
            active[*next_id] = true;
            *next_id = (*next_id + 1) % ID_COUNT;
        }
    }
    // The domain estimate is a prediction only. It contributes no weight
    // once a cell has a measured displacement of its own.
    if count > 0 {
        for track in tracks.iter_mut().filter(|t| t.age_s == 0.0) {
            track.motion.u = u / count as f64;
            track.motion.v = v / count as f64;
        }
    }
    tracks
}

/// Replay the latest six distinct timestamps, oldest first. For duplicate
/// times the last supplied volume wins. Only cells in the newest scan survive.
/// The letter-digit namespace supports at most 260 simultaneous tracks.
pub fn track_storm_cells(
    frames: &[&CompactFrame],
    mut cfg: StormTrackerConfig,
) -> Vec<TrackedStormCell> {
    cfg.max_cells = cfg.max_cells.min(ID_COUNT);
    let mut recent: Vec<&CompactFrame> = Vec::with_capacity(7);
    for &frame in frames {
        match recent.binary_search_by_key(&frame.timestamp_utc, |f| f.timestamp_utc) {
            Ok(i) => recent[i] = frame,
            Err(i) => recent.insert(i, frame),
        }
        if recent.len() > 6 {
            recent.remove(0);
        }
    }
    let scans: Vec<_> = recent
        .par_iter()
        .map(|frame| extract_storm_cells_from_frame(frame, cfg))
        .collect();
    let mut tracks = Vec::new();
    let mut next_id = 0;
    for (i, fixes) in scans.into_iter().enumerate() {
        let seconds =
            (recent[i].timestamp_utc - recent[i.saturating_sub(1)].timestamp_utc).as_seconds_f64();
        tracks = update_tracks(tracks, fixes, seconds, cfg.max_match_speed_kt, &mut next_id);
    }
    tracks.into_iter().map(forecast).collect()
}

fn forecast(track: Track) -> TrackedStormCell {
    let fix = track.fix;
    let motion = track.motion;
    let speed = motion.u.hypot(motion.v);
    let heading = motion.u.atan2(motion.v).to_degrees().rem_euclid(360.0);
    let slope = if track.age_s > 0.0 {
        ((fix.max_dbz - track.initial_dbz) as f64 * 600.0 / track.age_s) as f32
    } else {
        0.0
    };
    // A two-dBZ dead band avoids classifying small peak fluctuations.
    let trend = if slope >= 2.0 {
        CellTrend::Intensifying
    } else if slope <= -2.0 {
        CellTrend::Weakening
    } else {
        CellTrend::Steady
    };
    let radius = (fix.area_km2 as f64 / PI).sqrt();
    // Heuristic spread in m/s: retain a 2 m/s evolution floor and taper
    // the 5 m/s startup uncertainty as independent displacements arrive.
    let sigma = (4.0 + motion.variance + 25.0 * (1.0 - motion.weight)).sqrt();
    let rings: Vec<_> = [15, 30, 45, 60]
        .into_iter()
        .map(|lead_minutes| {
            let t = lead_minutes as f64 * 0.06; // m/s to km at this lead
            let (lat, lon) = destination_lat_lon(fix.lat, fix.lon, speed * t, heading);
            ForecastConeRing {
                lead_minutes,
                lat,
                lon,
                radius_km: (radius + sigma * t) as f32,
            }
        })
        .collect();
    let polygon = envelope(fix, radius, rings[3]);
    let letter = (b'A' + (track.id % 26) as u8) as char;
    let digit = (track.id % 26 + track.id / 26 + 1) % 10;
    TrackedStormCell {
        id: format!("{letter}{digit}"),
        lat: fix.lat,
        lon: fix.lon,
        max_dbz: fix.max_dbz,
        area_km2: fix.area_km2,
        motion_dir_deg: heading as f32 % 360.0,
        motion_speed_kt: (speed / MPS_PER_KT) as f32,
        dbz_trend_per_10m: slope,
        trend,
        history_lat_lon: track.history,
        forecast_rings: rings,
        cone_polygon_lat_lon: polygon,
    }
}

// The intermediate centers and radii interpolate linearly between the two
// ends. The outer common tangent has normal angle acos((r0-r1)/distance).
// Use local forward bearings at each end to account for meridian convergence.
fn envelope(fix: StormCellDetection, radius: f64, end: ForecastConeRing) -> Vec<(f64, f64)> {
    let (distance, heading) = haversine_bearing_km(fix.lat, fix.lon, end.lat, end.lon);
    let outer = end.radius_km as f64;
    let mut polygon = Vec::with_capacity(76);
    let mut arc = |lat, lon, r: f64, bearing: f64, half_angle: f64| {
        // Intersect consecutive supporting tangents at <= 5 degree spacing.
        let steps = (2.0 * half_angle / 5.0_f64.to_radians()).ceil().max(1.0) as usize;
        let delta = half_angle / steps as f64;
        for i in 0..steps {
            let angle = (2 * i + 1) as f64 * delta - half_angle;
            polygon.push(destination_lat_lon(
                lat,
                lon,
                r / delta.cos(),
                bearing + angle.to_degrees(),
            ));
        }
    };
    if distance <= outer - radius {
        arc(end.lat, end.lon, outer, 0.0, PI);
    } else {
        let theta = ((radius - outer) / distance).acos();
        let (_, reverse) = haversine_bearing_km(end.lat, end.lon, fix.lat, fix.lon);
        arc(end.lat, end.lon, outer, reverse + 180.0, theta);
        arc(fix.lat, fix.lon, radius, heading + 180.0, PI - theta);
    }
    polygon.push(polygon[0]);
    polygon
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    const CFG: StormTrackerConfig = StormTrackerConfig {
        threshold_dbz: 45.0,
        min_area_km2: 8.0,
        max_cells: 24,
        max_match_speed_kt: 95.0,
    };

    // Paint 5 km radius cores directly onto a 460 km super-resolution
    // polar sweep. Each input gives east km, north km and peak dBZ.
    fn scan(minutes: u64, cores: &[(f64, f64, u8)]) -> CompactFrame {
        let mut s = CompactSweep {
            product: Product::Reflectivity,
            elevation_deg: 0.5,
            nyquist_mps: 0.0,
            num_radials: 720,
            num_gates: 1840,
            first_gate_m: 0.0,
            gate_spacing_m: 250.0,
            scale: 0.5,
            offset: -32.0,
            azimuths_deg: (0..720).map(|i| i as f32 * 0.5).collect(),
            gates: vec![80; 720 * 1840],
        };
        for (&az, ray) in s.azimuths_deg.iter().zip(s.gates.chunks_exact_mut(1840)) {
            let (east, north) = (az as f64).to_radians().sin_cos();
            for &(x, y, peak) in cores {
                let cross = x * north - y * east;
                let along = x * east + y * north;
                if cross.abs() > 5.0 || along < -5.0 {
                    continue;
                }
                let start = ((along - 5.0) * 4.0) as usize;
                for (i, code) in ray.iter_mut().enumerate().skip(start).take(42) {
                    let d2 = cross * cross + ((i as f64 + 0.5) * 0.25 - along).powi(2);
                    if d2 <= 25.0 {
                        *code = (*code).max(2 * (peak + 32) - (d2 * 0.4) as u8);
                    }
                }
            }
        }
        let mut frame = CompactFrame {
            id: minutes + 1,
            site_id: "KTLX".into(),
            site_lat: 35.333,
            site_lon: -97.278,
            site_elev_m: 370.0,
            timestamp_utc: Default::default(),
            source_label: "NEXRAD".into(),
            vcp: None,
            sweeps: vec![s],
        };
        frame.timestamp_utc += Duration::from_secs(60 * minutes);
        frame
    }

    fn position(minutes: u64) -> (f64, f64, u8) {
        let distance = 30.0 * 1.852 * minutes as f64 / 60.0;
        let (east, north) = 67.5_f64.to_radians().sin_cos();
        (40.0 + east * distance, 45.0 + north * distance, 58)
    }

    fn moving_storm() -> [CompactFrame; 4] {
        [0, 5, 10, 15].map(|t| scan(t, &[position(t)]))
    }

    #[test]
    fn ene_supercell_motion_and_half_hour_fix() {
        let frames = moving_storm();
        let cells = track_storm_cells(&frames.each_ref(), StormTrackerConfig::default());
        assert_eq!(cells.len(), 1);
        let c = &cells[0];
        assert_eq!(c.id, "A1");
        assert_eq!(c.history_lat_lon.len(), 4);
        assert_eq!(c.trend, CellTrend::Steady);
        assert!(
            (c.motion_speed_kt - 30.0).abs() < 1.5,
            "{}",
            c.motion_speed_kt
        );
        assert!(
            (c.motion_dir_deg - 67.5).abs() < 3.0,
            "{}",
            c.motion_dir_deg
        );
        assert_eq!(c.compass_8(), "ENE");
        let rings = &c.forecast_rings;
        assert_eq!(
            rings.iter().map(|r| r.lead_minutes).collect::<Vec<_>>(),
            [15, 30, 45, 60]
        );
        assert!(rings.windows(2).all(|w| w[0].radius_km < w[1].radius_km));
        let (x, y, _) = position(45);
        let (lat, lon) = destination_lat_lon(
            frames[0].site_lat,
            frames[0].site_lon,
            x.hypot(y),
            x.atan2(y).to_degrees(),
        );
        let error = haversine_bearing_km(lat, lon, rings[1].lat, rings[1].lon).0;
        eprintln!(
            "Motion {:.2} kt at {:.2} degrees, 30-minute miss {error:.3} km",
            c.motion_speed_kt, c.motion_dir_deg
        );
        assert!(error < 2.0, "forecast miss {error} km");
        let poly = &c.cone_polygon_lat_lon;
        assert_eq!(poly.first(), poly.last());
        assert!(poly.len() >= 72);
        // The two common tangents connect otherwise short, smooth arcs.
        assert_eq!(
            poly.windows(2)
                .filter(|p| { haversine_bearing_km(p[0].0, p[0].1, p[1].0, p[1].1).0 > 30.0 })
                .count(),
            2
        );
    }

    #[test]
    fn peak_order_reversal_preserves_both_tracks_and_trends() {
        let frames = [0, 1, 2, 3].map(|i| {
            let x = 3.0 * i as f64;
            let mut f = scan(
                5 * i,
                &[
                    (-42.0 + x, 30.0, 51 + 3 * i as u8),
                    (48.0 + x, 50.0, 60 - 3 * i as u8),
                ],
            );
            f.source_label = "ArWen".into();
            f.sweeps[0].product = Product::CompositeReflectivity;
            f
        });
        let refs = frames.each_ref();
        for n in 2..=4 {
            let cells = track_storm_cells(&refs[..n], CFG);
            assert_eq!(cells.len(), 2);
            let (a, b) = (&cells[0], &cells[1]);
            assert!(a.lon < b.lon);
            assert_eq!((&*a.id, &*b.id), ("A1", "B2"));
            assert_eq!(a.trend, CellTrend::Intensifying);
            assert_eq!(b.trend, CellTrend::Weakening);
            assert_eq!((a.dbz_trend_per_10m, b.dbz_trend_per_10m), (6.0, -6.0));
            assert_eq!((a.history_lat_lon.len(), b.history_lat_lon.len()), (n, n));
        }
    }

    #[test]
    fn clear_air_folded_missing_and_broken_sweeps() {
        assert!(track_storm_cells(&[], CFG).is_empty());
        let mut clear = scan(5, &[]);
        assert!(track_storm_cells(&[&scan(0, &[position(0)]), &clear], CFG).is_empty());
        clear.sweeps[0].gates.fill(1);
        clear.sweeps[0].gates[0] = 0;
        clear.sweeps[0].offset = 55.0;
        assert!(extract_storm_cells_from_frame(&clear, CFG).is_empty());
        clear.sweeps[0].gates.pop();
        assert!(extract_storm_cells_from_frame(&clear, CFG).is_empty());
        clear.sweeps.clear();
        assert!(track_storm_cells(&[&clear], CFG).is_empty());
    }

    #[test]
    fn lowest_tilt_area_threshold_and_capacity() {
        let mut f = scan(0, &[(0.0, 60.0, 55), (0.0, -80.0, 60)]);
        let mut high = f.sweeps[0].clone();
        high.elevation_deg = 1.5;
        high.gates.fill(0);
        f.sweeps.insert(0, high);
        let cells = extract_storm_cells_from_frame(
            &f,
            StormTrackerConfig {
                max_cells: 1,
                ..CFG
            },
        );
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].max_dbz, 60.0);
        assert!((cells[0].area_km2 - 25.0 * PI as f32).abs() < 3.0);
        assert!(
            extract_storm_cells_from_frame(
                &f,
                StormTrackerConfig {
                    min_area_km2: 86.0,
                    ..CFG
                }
            )
            .is_empty()
        );
        assert!(
            extract_storm_cells_from_frame(
                &f,
                StormTrackerConfig {
                    threshold_dbz: 61.0,
                    ..CFG
                }
            )
            .is_empty()
        );
    }

    #[test]
    fn global_assignment_beats_greedy_and_respects_gates() {
        let costs = [
            vec![0.2, 0.3],
            vec![0.21, f64::INFINITY],
            vec![f64::INFINITY; 2],
        ];
        assert_eq!(assign(&costs, 2), [Some(1), Some(0), None]);
    }

    #[test]
    fn predicted_positions_preserve_ids_at_a_crossing() {
        // Two small cores pass each other between the second and third scans.
        let mut tracks = Vec::new();
        let mut next_id = 0;
        for offset in [12.0, 4.0, -4.0] {
            let fixes = [-offset, offset].map(|east| {
                let (lat, lon) = destination_lat_lon(35.0, -97.0, east, 90.0);
                StormCellDetection {
                    lat,
                    lon,
                    max_dbz: 50.0,
                    area_km2: 10.0,
                }
            });
            tracks = update_tracks(
                tracks,
                fixes.to_vec(),
                300.0,
                CFG.max_match_speed_kt,
                &mut next_id,
            );
        }
        assert_eq!((tracks[0].id, tracks[1].id), (1, 0));
        assert!(tracks[0].motion.u < 0.0 && tracks[1].motion.u > 0.0);
    }

    #[test]
    fn variable_velocity_widens_the_cone() {
        let first = scan(0, &[(40.0, 40.0, 55)]);
        let second = scan(5, &[(44.0, 40.0, 55)]);
        let straight = scan(10, &[(48.0, 40.0, 55)]);
        let turn = scan(10, &[(47.0, 43.0, 55)]);
        let steady = track_storm_cells(&[&first, &second, &straight], CFG);
        let turning = track_storm_cells(&[&first, &second, &turn], CFG);
        assert_eq!(turning[0].history_lat_lon.len(), 3);
        assert!(
            turning[0].forecast_rings[3].radius_km > steady[0].forecast_rings[3].radius_km + 2.0
        );
    }

    #[test]
    fn split_birth_inherits_motion_and_distant_replacement_gets_new_id() {
        let first = scan(0, &[(40.0, 50.0, 55)]);
        let touching = scan(5, &[(36.0, 50.0, 54), (44.0, 50.0, 55)]);
        assert_eq!(extract_storm_cells_from_frame(&touching, CFG).len(), 1);
        let split = scan(5, &[(28.0, 50.0, 54), (44.0, 50.0, 55)]);
        let cells = track_storm_cells(&[&first, &split], CFG);
        assert_eq!(cells.len(), 2);
        let (child, parent) = (&cells[0], &cells[1]);
        assert_eq!(parent.id, "A1");
        assert_eq!(child.id, "B2");
        assert_eq!(child.history_lat_lon.len(), 1);
        assert_eq!(parent.history_lat_lon.len(), 2);
        assert!(parent.motion_speed_kt > 20.0);
        assert_eq!(child.motion_speed_kt, parent.motion_speed_kt);
        assert_eq!(child.motion_dir_deg, parent.motion_dir_deg);
        let far = scan(10, &[(-70.0, 12.0, 55)]);
        let cells = track_storm_cells(&[&first, &split, &far], CFG);
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].id, "C3");
        assert_eq!(cells[0].motion_speed_kt, 0.0);
        let ring = cells[0].forecast_rings[3];
        for &(lat, lon) in &cells[0].cone_polygon_lat_lon {
            let r = haversine_bearing_km(ring.lat, ring.lon, lat, lon).0;
            assert!((r - ring.radius_km as f64).abs() < 0.05);
        }
    }

    #[test]
    fn replay_sorts_deduplicates_and_limits_history() {
        let frames = [10, 5, 0, 30, 20, 15, 25].map(|t| scan(t, &[position(t)]));
        let mut refs = frames.each_ref().to_vec();
        refs.push(&frames[4]);
        let cells = track_storm_cells(&refs, CFG);
        assert_eq!(cells[0].history_lat_lon.len(), 6);
        let expected = extract_storm_cells_from_frame(&frames[1], CFG)[0];
        assert_eq!(cells[0].history_lat_lon[0], (expected.lat, expected.lon));
        assert_eq!(
            cells[0].history_lat_lon.last(),
            Some(&(cells[0].lat, cells[0].lon))
        );
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "release timing targets")]
    fn super_resolution_latency() {
        let frames = [0, 5, 10, 15].map(|t| {
            let cores: Vec<_> = (0..24)
                .map(|i| {
                    let x = (i % 6) as f64 * 90.0 - 225.0 + t as f64 * 0.8;
                    let y = (i / 6) as f64 * 90.0 - 135.0 + t as f64 * 0.3;
                    (x, y, 58)
                })
                .collect();
            scan(t, &cores)
        });
        let refs = frames.each_ref();
        let mut extraction = [Duration::ZERO; 21];
        let mut tracking = extraction;
        for (one, four) in extraction.iter_mut().zip(&mut tracking) {
            let start = Instant::now();
            let cells = extract_storm_cells_from_frame(refs[0], CFG);
            *one = start.elapsed();
            assert_eq!(cells.len(), 24);
            let start = Instant::now();
            let tracks = track_storm_cells(&refs, CFG);
            *four = start.elapsed();
            assert_eq!(tracks.len(), 24);
            assert!(tracks.iter().all(|t| t.history_lat_lon.len() == 4));
        }
        extraction.sort();
        tracking.sort();
        eprintln!(
            "Median extraction {:?}, four scans {:?}",
            extraction[10], tracking[10]
        );
        assert!(extraction[10] < Duration::from_millis(2));
        assert!(tracking[10] < Duration::from_millis(10));
    }
}
