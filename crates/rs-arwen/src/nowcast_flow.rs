//! Short-range reflectivity forecasts from consecutive same-site radar volumes.
//! Cartesian arrays are row-major, east fastest, with row zero at the south.
//! Pass the two latest observations to `generate_5min_nowcast_frames` or use
//! `None` for the previous volume to advect with the supplied storm motion.

use chrono::Duration;
use rayon::prelude::*;
use rs_core::{CompactFrame, CompactSweep, GateSample, Product, StormMotion, frame::next_frame_id};

#[derive(Clone, Copy, Debug)]
pub struct NowcastFlowConfig {
    pub step_minutes: u32,
    pub total_lead_minutes: u32,
    pub grid_size: usize,
    pub range_km: f32,
    /// E-folding time of linear reflectivity. Non-positive disables decay.
    pub decay_tau_minutes: f32,
}

impl Default for NowcastFlowConfig {
    fn default() -> Self {
        Self {
            step_minutes: 5,
            total_lead_minutes: 60,
            grid_size: 256,
            range_km: 230.0,
            decay_tau_minutes: 180.0,
        }
    }
}

impl NowcastFlowConfig {
    fn dx_km(&self) -> f32 {
        2.0 * self.range_km / self.grid_size as f32
    }

    fn valid_grid(&self) -> bool {
        self.grid_size >= 2
            && self.grid_size.checked_mul(self.grid_size).is_some()
            && self.dx_km().is_normal()
            && self.range_km > 0.0
    }
}

#[derive(Clone, Debug)]
pub struct MotionVectorField {
    pub nx: usize,
    pub ny: usize,
    pub dx_km: f32,
    pub u_mps: Vec<f32>,
    pub v_mps: Vec<f32>,
    /// Domain-wide correlation displacement converted to east/north m/s.
    pub mean_u_mps: f32,
    pub mean_v_mps: f32,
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
                && s.gate_spacing_m > 0.0
                && s.num_radials > 0
                && s.num_gates > 0
                && s.azimuths_deg.len() == s.num_radials as usize
                && (s.num_radials as usize).checked_mul(s.num_gates as usize) == Some(s.gates.len())
        })
        .min_by(|a, b| {
            (a.product != Product::Reflectivity)
                .cmp(&(b.product != Product::Reflectivity))
                .then_with(|| a.elevation_deg.total_cmp(&b.elevation_deg))
        })
}

/// Sample the lowest REF sweep (or a precomputed composite) at cell centers.
/// Missing, folded, and out-of-range gates are NaN. No usable sweep or invalid
/// geometry returns an empty array.
pub fn project_frame_to_cartesian(frame: &CompactFrame, cfg: &NowcastFlowConfig) -> Vec<f32> {
    let Some(sweep) = reflectivity(frame).filter(|_| cfg.valid_grid()) else {
        return Vec::new();
    };
    let n = cfg.grid_size;
    let center = (n - 1) as f32 * 0.5;
    let dx_m = cfg.dx_km() * 1000.0;
    let mut grid = vec![f32::NAN; n * n];
    grid.par_chunks_mut(n)
        .enumerate()
        .with_min_len(4)
        .for_each(|(j, row)| {
            let y = j as f32 - center;
            for (i, value) in row.iter_mut().enumerate() {
                let x = i as f32 - center;
                let range = (x * x + y * y).sqrt() * dx_m;
                if range <= cfg.range_km * 1000.0
                    && let GateSample::Value(z) = sweep.sample_at(x.atan2(y).to_degrees(), range)
                {
                    *value = z;
                }
            }
        });
    grid
}

struct Level {
    n: usize,
    prev: Vec<f32>,
    curr: Vec<f32>,
}

fn downsample(image: &[f32], n: usize) -> Vec<f32> {
    let half = n / 2;
    let mut out = Vec::with_capacity(half * half);
    for y in 0..half {
        for x in 0..half {
            let i = 2 * (y * n + x);
            out.push((image[i] + image[i + 1] + image[i + n] + image[i + n + 1]) * 0.25);
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
struct Shift {
    x: f32,
    y: f32,
    confidence: f32,
}

struct Block {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
}

impl Block {
    fn energy(&self, image: &[f32], n: usize) -> f32 {
        (self.y0..self.y1)
            .map(|y| {
                image[y * n + self.x0..y * n + self.x1]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
            })
            .sum()
    }

    // Compare current(x,y) with previous(x-dx,y-dy). Use full current-block
    // energy so a sliver of overlap at the edge cannot win by itself.
    fn correlation(&self, level: &Level, dx: i32, dy: i32, energy: f32) -> f32 {
        let n = level.n;
        let x0 = self.x0.max(dx.max(0) as usize);
        let x1 = self.x1.min((n as i32 + dx).max(0) as usize);
        let y0 = self.y0.max(dy.max(0) as usize);
        let y1 = self.y1.min((n as i32 + dy).max(0) as usize);
        if x0 >= x1 || y0 >= y1 {
            return 0.0;
        }
        let mut cross = 0.0;
        let mut power = 0.0;
        for y in y0..y1 {
            let i = y * n + x0;
            let j = (y as i32 - dy) as usize * n + (x0 as i32 - dx) as usize;
            let a = &level.curr[i..i + x1 - x0];
            let b = &level.prev[j..j + x1 - x0];
            let (mut dot, mut norm) = (0.0, 0.0);
            for (&c, &p) in a.iter().zip(b) {
                dot += c * p;
                norm += p * p;
            }
            cross += dot;
            power += norm;
        }
        cross / (power * energy).sqrt().max(1e-6)
    }
}

// Parabolic interpolation around the discrete maximum. A whole pixel here
// would be ~6 m/s for adjacent five-minute scans at default resolution.
fn peak_offset(left: f32, center: f32, right: f32) -> f32 {
    let curvature = 2.0 * center - left - right;
    if curvature > 1e-6 {
        (0.5 * (right - left) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// Coarse full search followed by small residual searches on finer levels.
/// Local blocks have a weak quadratic prior toward the global solution.
fn match_pyramid(
    levels: &[Level],
    limit: f32,
    local: Option<(usize, usize, usize, Shift)>,
) -> Shift {
    let (mut bx, mut by) = (0, 0);
    for (k, level) in levels.iter().enumerate().rev() {
        let scale = 1usize << k;
        let n = level.n;
        let (block, prior) = if let Some((x, y, r, global)) = local {
            let r = (r / scale).max(3);
            let (x, y) = (x / scale, y / scale);
            (
                Block {
                    x0: x.saturating_sub(r),
                    x1: (x + r + 1).min(n),
                    y0: y.saturating_sub(r),
                    y1: (y + r + 1).min(n),
                },
                global,
            )
        } else {
            (
                Block {
                    x0: 0,
                    x1: n,
                    y0: 0,
                    y1: n,
                },
                Shift::default(),
            )
        };
        let energy = block.energy(&level.curr, n);
        if energy < 1.0 {
            return Shift::default();
        }
        let bound = (limit / scale as f32).ceil() as i32;
        let radius = if k + 1 == levels.len() { bound } else { 2 };
        let (cx, cy) = (2 * bx, 2 * by);
        let penalty = if local.is_some() {
            0.04 / (limit * limit).max(1.0)
        } else {
            0.0
        };
        let score = |x: i32, y: i32| {
            let u = x as f32 * scale as f32 - prior.x;
            let v = y as f32 * scale as f32 - prior.y;
            block.correlation(level, x, y, energy) - penalty * (u * u + v * v)
        };
        let mut best = f32::NEG_INFINITY;
        for y in (cy - radius).max(-bound)..=(cy + radius).min(bound) {
            for x in (cx - radius).max(-bound)..=(cx + radius).min(bound) {
                let s = score(x, y);
                if s > best {
                    (bx, by, best) = (x, y, s);
                }
            }
        }
        if k == 0 {
            let x = bx as f32 + peak_offset(score(bx - 1, by), best, score(bx + 1, by));
            let y = by as f32 + peak_offset(score(bx, by - 1), best, score(bx, by + 1));
            return Shift {
                x: x.clamp(-limit, limit),
                y: y.clamp(-limit, limit),
                confidence: ((best - 0.4) / 0.6).clamp(0.0, 1.0) * (energy / 10000.0).min(1.0),
            };
        }
    }
    Shift::default()
}

// A confidence-weighted 5x5 binomial Gaussian on the sparse motion lattice.
// The global prior fills gaps in texture instead of assigning zero motion.
fn smooth(nodes: &[Shift], width: usize, global: Shift) -> Vec<Shift> {
    let kernel = [1.0, 4.0, 6.0, 4.0, 1.0];
    (0..nodes.len())
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let (mut u, mut v, mut weight) = (0.0, 0.0, 4.0);
            for j in y.saturating_sub(2)..=(y + 2).min(width - 1) {
                for k in x.saturating_sub(2)..=(x + 2).min(width - 1) {
                    let s = nodes[j * width + k];
                    let w = kernel[j + 2 - y] * kernel[k + 2 - x] * s.confidence;
                    u += w * (s.x - global.x);
                    v += w * (s.y - global.y);
                    weight += w;
                }
            }
            Shift {
                x: global.x + u / weight,
                y: global.y + v / weight,
                confidence: 1.0,
            }
        })
        .collect()
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

/// Bilinear stencil shared by both wind components at each RK stage.
#[derive(Clone, Copy)]
struct Stencil {
    i: usize,
    n: usize,
    fx: f32,
    fy: f32,
}

impl Stencil {
    #[inline]
    fn new(x: f32, y: f32, n: usize) -> Self {
        let ix = (x as usize).min(n - 2);
        let iy = (y as usize).min(n - 2);
        Self {
            i: iy * n + ix,
            n,
            fx: x - ix as f32,
            fy: y - iy as f32,
        }
    }

    #[inline]
    fn sample(self, at: impl Fn(usize) -> f32) -> f32 {
        let row = |i| lerp(at(i), at(i + 1), self.fx);
        lerp(row(self.i), row(self.i + self.n), self.fy)
    }
}

fn motion_from_grids(
    prev: &[f32],
    curr: &[f32],
    dt_s: f32,
    fallback: StormMotion,
    cfg: &NowcastFlowConfig,
) -> MotionVectorField {
    let n = if curr.is_empty() { 0 } else { cfg.grid_size };
    let dx_km = if n == 0 { 0.0 } else { cfg.dx_km() };
    let (u, v) = fallback.uv_mps();
    let uniform = || MotionVectorField {
        nx: n,
        ny: n,
        dx_km,
        mean_u_mps: u,
        mean_v_mps: v,
        u_mps: vec![u; n * n],
        v_mps: vec![v; n * n],
    };
    if n == 0 || prev.is_empty() {
        return uniform();
    }
    let mps = dx_km * 1000.0 / dt_s;
    let limit = (45.0 / mps).min((n / 2) as f32);
    // Emphasize storm cores and taper the outer ~10% of the radar radius.
    // Otherwise the stationary edge of a widespread weak echo can dominate
    // the correlation. Advection still uses the original signed dBZ.
    let signal = |grid: &[f32]| {
        let coord = |i: usize| (2 * i + 1) as f32 / n as f32 - 1.0;
        grid.iter()
            .enumerate()
            .map(|(i, &z)| {
                let (x, y) = (coord(i % n), coord(i / n));
                let taper = ((1.0 - x * x - y * y) * 5.0).clamp(0.0, 1.0);
                (z - 5.0).max(0.0).powi(2) * (taper / 30.0)
            })
            .collect()
    };
    let mut levels = vec![Level {
        n,
        prev: signal(prev),
        curr: signal(curr),
    }];
    while let Some(level) = levels.last() {
        let scale = n / level.n;
        if level.n < 32 || (level.n <= 128 && limit <= 5.0 * scale as f32) {
            break;
        }
        levels.push(Level {
            n: level.n / 2,
            prev: downsample(&level.prev, level.n),
            curr: downsample(&level.curr, level.n),
        });
    }
    let global = match_pyramid(&levels, limit, None);
    if global.confidence <= 0.0 {
        return uniform();
    }
    // Overlapping ~36 km windows at ~18 km spacing on the default grid.
    let stride = (18.0 / dx_km).round().clamp(6.0, 32.0) as usize;
    let width = (n - 1).div_ceil(stride) + 1;
    let nodes: Vec<_> = (0..width * width)
        .into_par_iter()
        .map(|i| {
            let x = (i % width * stride).min(n - 1);
            let y = (i / width * stride).min(n - 1);
            match_pyramid(&levels, limit, Some((x, y, stride, global)))
        })
        .collect();
    let nodes = smooth(&nodes, width, global);
    let mut u_mps = vec![0.0; n * n];
    let mut v_mps = vec![0.0; n * n];
    u_mps
        .par_chunks_mut(n)
        .zip(v_mps.par_chunks_mut(n))
        .enumerate()
        .for_each(|(j, (u, v))| {
            for i in 0..n {
                let p = Stencil::new(i as f32 / stride as f32, j as f32 / stride as f32, width);
                u[i] = mps * p.sample(|k| nodes[k].x);
                v[i] = mps * p.sample(|k| nodes[k].y);
            }
        });
    MotionVectorField {
        nx: n,
        ny: n,
        dx_km,
        u_mps,
        v_mps,
        mean_u_mps: global.x * mps,
        mean_v_mps: global.y * mps,
    }
}

fn analyze(
    prev: Option<&CompactFrame>,
    curr: &CompactFrame,
    fallback: StormMotion,
    cfg: &NowcastFlowConfig,
) -> (Vec<f32>, MotionVectorField) {
    let pair = prev.filter(|p| p.site_id == curr.site_id).and_then(|p| {
        let dt = curr.timestamp_utc - p.timestamp_utc;
        (Duration::seconds(60)..=Duration::seconds(1800))
            .contains(&dt)
            .then_some((p, dt.as_seconds_f32()))
    });
    let (old, current, dt_s) = if let Some((p, dt)) = pair {
        let (a, b) = rayon::join(
            || project_frame_to_cartesian(p, cfg),
            || project_frame_to_cartesian(curr, cfg),
        );
        (a, b, dt)
    } else {
        (Vec::new(), project_frame_to_cartesian(curr, cfg), 0.0)
    };
    let field = motion_from_grids(&old, &current, dt_s, fallback, cfg);
    (current, field)
}

/// Estimate eastward and northward storm velocity from consecutive observations.
/// Missing, different-site, unmatchable or out-of-interval (60..=1800 s) prior
/// scans yield a uniform fallback. No current reflectivity yields an empty field.
pub fn estimate_storm_motion(
    prev: Option<&CompactFrame>,
    curr: &CompactFrame,
    fallback: StormMotion,
    cfg: &NowcastFlowConfig,
) -> MotionVectorField {
    analyze(prev, curr, fallback, cfg).1
}

impl MotionVectorField {
    #[inline]
    fn velocity(&self, x: f32, y: f32) -> (f32, f32) {
        let p = Stencil::new(x, y, self.nx);
        (p.sample(|i| self.u_mps[i]), p.sample(|i| self.v_mps[i]))
    }

    // Midpoint RK2, in grid-cell units. Do not clamp an escaping trajectory
    // onto the border, which would streak the last observed gate inward.
    #[inline]
    fn back_step(&self, x: f32, y: f32, dt: f32) -> Option<(f32, f32)> {
        let max = (self.nx - 1) as f32;
        let inside = |x: f32, y: f32| x >= 0.0 && y >= 0.0 && x <= max && y <= max;
        let (u, v) = self.velocity(x, y);
        let (mx, my) = (x - 0.5 * dt * u, y - 0.5 * dt * v);
        if !inside(mx, my) {
            return None;
        }
        let (u, v) = self.velocity(mx, my);
        let (x, y) = (x - dt * u, y - dt * v);
        inside(x, y).then_some((x, y))
    }
}

#[derive(Clone, Copy, Default)]
struct Echo {
    dbz: f32,
    detail: f32,
    valid: f32,
}

// Estimate small-scale positive anomalies above a ~10 km neighborhood.
// These lose contrast faster than broad stratiform echoes.
fn echoes(grid: &[f32], n: usize, dx_km: f32) -> Vec<Echo> {
    let r = (5.0 / dx_km).round().max(1.0) as usize;
    grid.par_iter()
        .enumerate()
        .map(|(i, &z)| {
            if !z.is_finite() {
                return Echo::default();
            }
            let (x, y) = (i % n, i / n);
            let detail = if z > 30.0 && x >= r && y >= r && x < n - r && y < n - r {
                let background = [grid[i - r], grid[i + r], grid[i - r * n], grid[i + r * n]]
                    .into_iter()
                    .map(|v| v.max(0.0))
                    .sum::<f32>()
                    * 0.25;
                (z - background).clamp(0.0, z - 30.0)
            } else {
                0.0
            };
            Echo {
                dbz: z,
                detail,
                valid: 1.0,
            }
        })
        .collect()
}

const RAYS: usize = 720;

/// Extrapolate the latest scan at each complete step through the requested
/// horizon. The output has 0.5 degree rays and two range gates per grid cell.
/// Trace directly from each output gate, reusing the stationary trajectory
/// across leads and sampling the original grid just once per forecast value.
pub fn generate_5min_nowcast_frames(
    prev: Option<&CompactFrame>,
    curr: &CompactFrame,
    fallback: StormMotion,
    cfg: &NowcastFlowConfig,
) -> Vec<CompactFrame> {
    let Some(sweep) = reflectivity(curr) else {
        return Vec::new();
    };
    if !cfg.valid_grid() || cfg.step_minutes == 0 || cfg.step_minutes > cfg.total_lead_minutes {
        return Vec::new();
    }
    let n = cfg.grid_size;
    let (scale, offset) = Product::Reflectivity.quantization();
    let azimuths: Vec<_> = (0..RAYS).map(|i| i as f32 * 360.0 / RAYS as f32).collect();
    let mut frames = Vec::new();
    let mut losses = Vec::new();
    for step in 1..=cfg.total_lead_minutes / cfg.step_minutes {
        let lead = step * cfg.step_minutes;
        let Some(timestamp_utc) = curr
            .timestamp_utc
            .checked_add_signed(Duration::minutes(lead.into()))
        else {
            break;
        };
        let t = if cfg.decay_tau_minutes > 0.0 {
            lead as f32 / cfg.decay_tau_minutes
        } else {
            0.0
        };
        // Exponential decay in Z is additive in dBZ.
        losses.push((10.0 * std::f32::consts::LOG10_E * t, 1.0 - (-t).exp()));
        frames.push(CompactFrame {
            id: next_frame_id(),
            site_id: curr.site_id.clone(),
            site_lat: curr.site_lat,
            site_lon: curr.site_lon,
            site_elev_m: curr.site_elev_m,
            timestamp_utc,
            source_label: format!("ArWen Nowcast +{lead}m"),
            vcp: None,
            sweeps: vec![CompactSweep {
                product: Product::Reflectivity,
                elevation_deg: sweep.elevation_deg,
                nyquist_mps: 0.0,
                num_radials: RAYS as u32,
                num_gates: n as u32,
                first_gate_m: 0.0,
                gate_spacing_m: cfg.dx_km() * 500.0,
                scale,
                offset,
                azimuths_deg: azimuths.clone(),
                gates: Vec::with_capacity(RAYS * n),
            }],
        });
    }
    if frames.is_empty() {
        return frames;
    }
    let (grid, field) = analyze(prev, curr, fallback, cfg);
    let source = echoes(&grid, n, field.dx_km);
    let center = (n - 1) as f32 * 0.5;
    let substeps = cfg.step_minutes.div_ceil(5);
    let dt = cfg.step_minutes as f32 * 60.0 / (substeps as f32 * field.dx_km * 1000.0);
    let rays: Vec<_> = azimuths
        .par_iter()
        .map(|az| {
            let (east, north) = az.to_radians().sin_cos();
            let mut codes = vec![0u8; n * losses.len()];
            'gate: for g in 0..n {
                let r = (g as f32 + 0.5) * 0.5;
                let (mut x, mut y) = (center + east * r, center + north * r);
                if x < 0.0 || y < 0.0 || x > 2.0 * center || y > 2.0 * center {
                    continue;
                }
                for (k, &(loss, fraction)) in losses.iter().enumerate() {
                    for _ in 0..substeps {
                        let Some(next) = field.back_step(x, y, dt) else {
                            continue 'gate;
                        };
                        (x, y) = next;
                    }
                    let p = Stencil::new(x, y, n);
                    let support = p.sample(|i| source[i].valid);
                    if support >= 0.5 {
                        let dbz = p.sample(|i| source[i].dbz);
                        let detail = p.sample(|i| source[i].detail);
                        let z = (dbz - detail * fraction) / support - loss;
                        if z >= Product::Reflectivity.value_range().0 {
                            codes[k * n + g] = (((z - offset) / scale + 0.5) as u8).max(2);
                        }
                    }
                }
            }
            codes
        })
        .collect();
    for ray in rays {
        for (frame, row) in frames.iter_mut().zip(ray.chunks_exact(n)) {
            frame.sweeps[0].gates.extend_from_slice(row);
        }
    }
    frames
}

/// Blend co-located FlashDA and NSSL2 WRF dBZ samples. The cubic sigmoid
/// has zero slope at both endpoints, with pure flow through +15 min and
/// pure WRF at +60 min. A missing source leaves the other unchanged.
pub fn blend_nowcast_with_wrf_dbz(nowcast_dbz: f32, wrf_dbz: f32, lead_min: f32) -> f32 {
    if !wrf_dbz.is_finite() || (nowcast_dbz.is_finite() && lead_min <= 15.0) {
        return nowcast_dbz;
    }
    if !nowcast_dbz.is_finite() || lead_min >= 60.0 {
        return wrf_dbz;
    }
    let t = (lead_min - 15.0) / 45.0;
    lerp(nowcast_dbz, wrf_dbz, t * t * (3.0 - 2.0 * t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::DateTime;
    use std::time::Instant;

    // Build polar scans analytically, independent of the projection code.
    fn scan(seconds: i64, cells: &[(f32, f32)]) -> CompactFrame {
        let angles: Vec<_> = (0..720).map(|i| i as f32 * 0.5).collect();
        let mut values = Vec::with_capacity(720 * 920);
        for &az in &angles {
            let (s, c) = az.to_radians().sin_cos();
            for g in 0..920 {
                let r = (g as f32 + 0.5) * 0.25;
                let mut z = 0.0_f32;
                for &(x, y) in cells {
                    let d2 = (r * s - x).powi(2) + (r * c - y).powi(2);
                    z = z.max(60.0 * (-d2 / (2.0 * 8.0 * 8.0)).exp());
                }
                values.push(if z > 1.0 { z } else { f32::NAN });
            }
        }
        CompactFrame {
            id: next_frame_id(),
            site_id: "KTLX".into(),
            site_lat: 35.33,
            site_lon: -97.28,
            site_elev_m: 370.0,
            timestamp_utc: DateTime::from_timestamp(1_700_000_000 + seconds, 123_000_000).unwrap(),
            source_label: "NEXRAD".into(),
            vcp: Some(12),
            sweeps: vec![CompactSweep::from_f32_grid(
                Product::Reflectivity,
                0.5,
                0.0,
                0.0,
                250.0,
                &angles,
                &values,
                None,
            )],
        }
    }

    fn pair() -> (CompactFrame, CompactFrame) {
        (scan(0, &[(40.0, -32.0)]), scan(300, &[(44.5, -29.0)]))
    }

    fn fallback() -> StormMotion {
        // Deliberately far from the expected translation.
        StormMotion {
            speed_mps: 12.0,
            heading_deg: 270.0,
        }
    }

    fn centroid(frame: &CompactFrame) -> (f64, f64) {
        let sweep = &frame.sweeps[0];
        let (mut x, mut y, mut sum) = (0.0, 0.0, 0.0);
        for (&az, row) in sweep
            .azimuths_deg
            .iter()
            .zip(sweep.gates.chunks_exact(sweep.num_gates as usize))
        {
            let (s, c) = (az as f64).to_radians().sin_cos();
            for (g, &code) in row.iter().enumerate() {
                if let GateSample::Value(z) = sweep.decode_code(code) {
                    let r = (g as f64 + 0.5) * sweep.gate_spacing_m as f64 / 1000.0;
                    // Polar gate area is proportional to radius.
                    let weight = r * (z as f64).max(0.0);
                    x += r * s * weight;
                    y += r * c * weight;
                    sum += weight;
                }
            }
        }
        assert!(sum > 0.0);
        (x / sum, y / sum)
    }

    #[test]
    fn gaussian_motion_is_subpixel() {
        let (prev, curr) = pair();
        let f = estimate_storm_motion(
            Some(&prev),
            &curr,
            fallback(),
            &NowcastFlowConfig::default(),
        );
        assert_eq!((f.nx, f.ny), (256, 256));
        let (u, v) = (f.mean_u_mps, f.mean_v_mps);
        eprintln!("Gaussian motion ({u:.3}, {v:.3}) m/s");
        assert!((u - 15.0).hypot(v - 10.0) < 2.0);
        let (u, v) = f.velocity(127.5 + 44.5 / f.dx_km, 127.5 - 29.0 / f.dx_km);
        assert!((u - 15.0).hypot(v - 10.0) < 2.0, "local ({u}, {v})");
    }

    #[test]
    fn full_hour_and_analytical_centroid() {
        let (prev, curr) = pair();
        let start = Instant::now();
        let frames = generate_5min_nowcast_frames(
            Some(&prev),
            &curr,
            fallback(),
            &NowcastFlowConfig::default(),
        );
        eprintln!(
            "12 leads including motion estimation in {:?}",
            start.elapsed()
        );
        assert_eq!(frames.len(), 12);
        for (k, frame) in frames.iter().enumerate() {
            let lead = (k as i64 + 1) * 5;
            assert_eq!(
                frame.timestamp_utc,
                curr.timestamp_utc + Duration::minutes(lead)
            );
            assert_eq!(frame.source_label, format!("ArWen Nowcast +{lead}m"));
            assert!(frame.is_arwen_model());
            assert_eq!(frame.site_id, curr.site_id);
            assert_ne!(frame.id, curr.id);
            let s = &frame.sweeps[0];
            assert_eq!(s.gates.len(), (s.num_radials * s.num_gates) as usize);
            assert!(s.gates.contains(&0) && s.gates.iter().any(|&g| g > 2));
            assert!(!s.gates.contains(&1));
        }
        let (x, y) = centroid(&frames[2]);
        let error = (x - (44.5 + 15.0 * 0.9)).hypot(y - (-29.0 + 10.0 * 0.9));
        eprintln!("+15 min centroid error {error:.3} km");
        assert!(error < 3.0);
        let peak = |i: usize| frames[i].sweeps[0].gates.iter().max().unwrap();
        assert!(peak(11) < peak(0));
    }

    #[test]
    fn opposing_cells_have_distinct_local_vectors() {
        let prev = scan(0, &[(-70.0, 25.0), (70.0, 25.0)]);
        let curr = scan(300, &[(-65.5, 25.0), (65.5, 25.0)]);
        let f = estimate_storm_motion(
            Some(&prev),
            &curr,
            fallback(),
            &NowcastFlowConfig::default(),
        );
        let at = |x: f32| f.velocity(127.5 + x / f.dx_km, 127.5 + 25.0 / f.dx_km).0;
        let (west, east) = (at(-65.5), at(65.5));
        assert!(west > 10.0 && east < -10.0, "west {west}, east {east}");
    }

    #[test]
    fn scan_interval_endpoints_and_large_displacements() {
        let cfg = NowcastFlowConfig::default();
        let prev = scan(0, &[(18.0, -25.0)]);
        for (dt, u, v) in [(60, -15.0, 10.0), (1800, -44.0, 24.0)] {
            let time = dt as f32 / 1000.0;
            let curr = scan(dt, &[(18.0 + u * time, -25.0 + v * time)]);
            let f = estimate_storm_motion(Some(&prev), &curr, fallback(), &cfg);
            let (east, north) = (f.mean_u_mps, f.mean_v_mps);
            assert!(
                (east - u).hypot(north - v) < 2.0,
                "{dt}s motion ({east}, {north})"
            );
        }
    }

    #[test]
    fn midpoint_samples_the_spatially_varying_wind() {
        // Solid-body rotation about (2,2): u = 2-y, v = x-2.
        let f = MotionVectorField {
            nx: 5,
            ny: 5,
            dx_km: 1.0,
            mean_u_mps: 0.0,
            mean_v_mps: 0.0,
            u_mps: (0..25).map(|i| 2.0 - (i / 5) as f32).collect(),
            v_mps: (0..25).map(|i| (i % 5) as f32 - 2.0).collect(),
        };
        assert_eq!(f.back_step(3.0, 2.0, 0.5), Some((2.875, 1.5)));
        assert_eq!(f.back_step(4.0, 4.0, 0.5), None);
    }

    #[test]
    fn fallback_and_custom_cadence() {
        let (mut prev, curr) = pair();
        let cfg = NowcastFlowConfig {
            grid_size: 127,
            step_minutes: 10,
            total_lead_minutes: 25,
            ..Default::default()
        };
        let check = |p: Option<&CompactFrame>| {
            let f = estimate_storm_motion(p, &curr, fallback(), &cfg);
            let (u, v) = fallback().uv_mps();
            assert_eq!(f.u_mps, vec![u; 127 * 127]);
            assert_eq!(f.v_mps, vec![v; 127 * 127]);
        };
        check(None);
        for dt in [-10, 0, 59, 1801] {
            prev.timestamp_utc = curr.timestamp_utc - Duration::seconds(dt);
            check(Some(&prev));
        }
        prev.timestamp_utc = curr.timestamp_utc - Duration::minutes(5);
        prev.site_id = "KOUN".into();
        check(Some(&prev));
        let frames = generate_5min_nowcast_frames(None, &curr, fallback(), &cfg);
        assert_eq!(frames.len(), 2);
        let (x, y) = centroid(&frames[1]);
        assert!((x - (44.5 - 12.0 * 1.2)).hypot(y + 29.0) < 1.0);
        let invalid = NowcastFlowConfig {
            step_minutes: 0,
            ..cfg
        };
        assert!(generate_5min_nowcast_frames(None, &curr, fallback(), &invalid).is_empty());
    }

    #[test]
    fn projection_selects_lowest_tilt_and_respects_masks() {
        let mut frame = scan(0, &[(0.0, 10.0)]);
        let cfg = NowcastFlowConfig {
            grid_size: 5,
            range_km: 25.0,
            ..Default::default()
        };
        let mut high = frame.sweeps[0].clone();
        high.elevation_deg = 3.0;
        high.gates.fill(1);
        frame.sweeps.insert(0, high);
        let grid = project_frame_to_cartesian(&frame, &cfg);
        assert!(grid[17] > 59.0 && grid[0].is_nan());
        frame.sweeps.remove(0);
        frame.sweeps[0].product = Product::CompositeReflectivity;
        assert!(project_frame_to_cartesian(&frame, &cfg)[17] > 59.0);
        frame.sweeps[0].gates.fill(1);
        assert!(
            project_frame_to_cartesian(&frame, &cfg)
                .iter()
                .all(|x| x.is_nan())
        );
        frame.sweeps.clear();
        assert!(generate_5min_nowcast_frames(None, &frame, fallback(), &cfg).is_empty());
    }

    #[test]
    fn blend_is_monotone_and_handles_missing_sources() {
        let blend = |t| blend_nowcast_with_wrf_dbz(10.0, 50.0, t);
        assert_eq!(blend(15.0), 10.0);
        assert_eq!(blend(37.5), 30.0);
        assert_eq!(blend(60.0), 50.0);
        for t in 0..70 {
            assert!(blend(t as f32) <= blend(t as f32 + 1.0));
        }
        assert_eq!(blend_nowcast_with_wrf_dbz(20.0, f32::NAN, 60.0), 20.0);
        assert_eq!(blend_nowcast_with_wrf_dbz(f32::NAN, 30.0, 0.0), 30.0);
    }

    fn dense_pair() -> (CompactFrame, CompactFrame) {
        let (mut prev, mut curr) = pair();
        // Include work in every block, even far from the Gaussian core.
        for frame in [&mut prev, &mut curr] {
            let s = &mut frame.sweeps[0];
            let background = s.encode_value(12.0);
            for code in &mut s.gates {
                *code = (*code).max(background);
            }
        }
        (prev, curr)
    }

    #[test]
    fn static_radar_boundary_does_not_pin_the_storm() {
        let (prev, curr) = dense_pair();
        let f = estimate_storm_motion(
            Some(&prev),
            &curr,
            fallback(),
            &NowcastFlowConfig::default(),
        );
        assert!((f.mean_u_mps - 15.0).hypot(f.mean_v_mps - 10.0) < 2.0);
    }

    // Opt in on a release build so debug builds and busy CI hosts do not
    // turn an otherwise deterministic correctness test into a timing race.
    #[test]
    #[ignore = "release performance measurement"]
    fn full_hour_latency() {
        let (prev, curr) = dense_pair();
        let cfg = NowcastFlowConfig::default();
        let mut samples = Vec::new();
        for _ in 0..11 {
            let start = Instant::now();
            let frames = generate_5min_nowcast_frames(Some(&prev), &curr, fallback(), &cfg);
            samples.push(start.elapsed());
            assert_eq!(frames.len(), 12);
        }
        samples.sort();
        eprintln!(
            "12 leads min/median/max {:?} / {:?} / {:?}",
            samples[0], samples[5], samples[10]
        );
        assert!(samples[5] < std::time::Duration::from_millis(50));
    }
}
