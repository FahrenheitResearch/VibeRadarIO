//! Two-pass Barnes analysis of a single, caller-selected observation time window.
//! Coordinates are local tangent-plane kilometres (east, north). The first
//! guess is a continuous function: evaluate it at the sites themselves, then
//! accumulate both grid passes together. No raster interpolation error enters
//! the residuals, even for sites just outside the output rectangle.

use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use std::time::Instant;

/// One report per site, with earth-relative wind components.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceStationOb {
    pub station_id: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub temp_f: Option<f32>,
    pub dewpoint_f: Option<f32>,
    pub mslp_hpa: Option<f32>,
    pub u10_mps: Option<f32>,
    pub v10_mps: Option<f32>,
    pub timestamp_utc: chrono::DateTime<chrono::Utc>,
}

#[derive(Clone, Copy, Debug)]
pub struct BarnesConfig {
    /// None selects the Koch et al. (1983) scale.
    pub kappa_km2: Option<f32>,
    /// Second-pass scale ratio, limited to 0.2 through 0.4.
    pub gamma: f32,
    pub max_radius_km: f32,
    /// Ratio of along-wind to cross-wind Gaussian length.
    pub anisotropic_flow_stretch: f32,
    pub terrain_scale_m: f32,
}

impl Default for BarnesConfig {
    fn default() -> Self {
        Self {
            kappa_km2: None,
            gamma: 0.25,
            max_radius_km: 250.0,
            anisotropic_flow_stretch: 1.35,
            terrain_scale_m: 400.0,
        }
    }
}

/// Row-major from southwest, x increasing east and y north. Unsupported
/// quantities are NaN. Relative humidity is in percent.
#[derive(Clone, Debug)]
pub struct BarnesSurfaceGrid {
    pub nx: usize,
    pub ny: usize,
    pub dx_m: f32,
    pub lats: Vec<f32>,
    pub lons: Vec<f32>,
    pub t2_f: Vec<f32>,
    pub td2_f: Vec<f32>,
    pub rh2m: Vec<f32>,
    pub mslp_hpa: Vec<f32>,
    pub u10_mps: Vec<f32>,
    pub v10_mps: Vec<f32>,
    pub wind10_kt: Vec<f32>,
    pub theta_e_k: Vec<f32>,
    /// Negative divergence of specific humidity flux, kg/kg/s.
    pub mfc: Vec<f32>,
    /// Kinematic potential-temperature frontogenesis, K/m/s.
    pub frontogenesis: Vec<f32>,
    pub stations_used: usize,
    /// Koch estimate even when a manual scale was selected.
    pub auto_kappa_km2: f32,
    pub elapsed_ms: f32,
}

const EARTH_KM: f64 = 6371.0088;
const KM_DEG: f64 = EARTH_KM * std::f64::consts::PI / 180.0;
const NAN: f32 = f32::NAN;
// Temperature, dewpoint, pressure, east wind, north wind. In innovation
// space the first three slots hold kelvin, mixing ratio and pascals.
type Fields = [f32; 5];

fn values(o: &SurfaceStationOb) -> Fields {
    [o.temp_f, o.dewpoint_f, o.mslp_hpa, o.u10_mps, o.v10_mps]
        .map(|v| v.filter(|x| x.is_finite()).unwrap_or(NAN))
}

fn valid(o: &SurfaceStationOb) -> bool {
    o.lat.abs() <= 90.0
        && o.lon.abs() <= 180.0
        && o.elev_m.is_finite()
        && values(o).into_iter().any(f32::is_finite)
}

/// Return (mean nearest distinct site distance in km, Koch kappa in km²).
/// Compare squared chords on the unit sphere and convert only the minima to
/// great-circle distances. Co-located reports do not define a length scale.
/// With fewer than two distinct sites use a nominal 30 km spacing.
pub fn estimate_station_spacing_km(obs: &[SurfaceStationOb]) -> (f32, f32) {
    spacing(obs.iter().filter(|o| valid(o)))
}

fn spacing<'a>(obs: impl Iterator<Item = &'a SurfaceStationOb>) -> (f32, f32) {
    let points: Vec<_> = obs
        .map(|o| {
            let (s, c) = o.lat.to_radians().sin_cos();
            let (y, x) = o.lon.to_radians().sin_cos();
            [x * c, y * c, s]
        })
        .collect();
    let mut nearest = vec![f64::INFINITY; points.len()];
    for (i, &[x, y, z]) in points.iter().enumerate() {
        for (j, &[a, b, c]) in points[..i].iter().enumerate() {
            let d2 = (x - a).powi(2) + (y - b).powi(2) + (z - c).powi(2);
            if d2 > 1e-24 {
                nearest[i] = nearest[i].min(d2);
                nearest[j] = nearest[j].min(d2);
            }
        }
    }
    let dn = if nearest.first().is_some_and(|d| d.is_finite()) {
        (nearest
            .iter()
            .map(|d| (0.5 * d.sqrt()).min(1.0).asin())
            .sum::<f64>()
            * 2.0
            * EARTH_KM
            / nearest.len() as f64) as f32
    } else {
        30.0
    };
    (dn, 5.052 * (2.0 * dn / std::f32::consts::PI).powi(2))
}

fn wrap(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

struct Plane {
    lat: f64,
    lon: f64,
    lon_scale: f64,
}

impl Plane {
    fn new(lat: f64, lon: f64) -> Self {
        Self {
            lat,
            lon,
            lon_scale: KM_DEG * lat.to_radians().cos().max(1e-6),
        }
    }
    fn xy(&self, lat: f64, lon: f64) -> [f32; 2] {
        [
            (wrap(lon - self.lon) * self.lon_scale) as f32,
            ((lat - self.lat) * KM_DEG) as f32,
        ]
    }
}

struct Kernel {
    inv_k: f32,
    inv_gamma: f32,
    r2: f32,
    inv_h: f32,
    stretch: f32,
}

impl Kernel {
    fn new(cfg: BarnesConfig, auto: f32) -> Self {
        let defaults = BarnesConfig::default();
        let positive = |v: f32, fallback| {
            if v.is_finite() && v > 0.0 {
                v
            } else {
                fallback
            }
        };
        Self {
            inv_k: positive(cfg.kappa_km2.unwrap_or(auto), auto).recip(),
            inv_gamma: positive(cfg.gamma, defaults.gamma).clamp(0.2, 0.4).recip(),
            r2: positive(cfg.max_radius_km, defaults.max_radius_km).powi(2),
            inv_h: positive(cfg.terrain_scale_m, defaults.terrain_scale_m).recip(),
            stretch: positive(
                cfg.anisotropic_flow_stretch,
                defaults.anisotropic_flow_stretch,
            )
            .max(1.0),
        }
    }
}

#[derive(Clone, Copy)]
struct Site {
    x: f32,
    y: f32,
    z: f32,
    // Subtract this projection squared from circular distance squared.
    ax: f32,
    ay: f32,
    f: Fields,
    residual: Fields,
}

impl Site {
    fn new(o: &SurfaceStationOb, plane: &Plane, k: &Kernel) -> Self {
        let [x, y] = plane.xy(o.lat, o.lon);
        let mut site = Self {
            x,
            y,
            z: o.elev_m,
            ax: 0.0,
            ay: 0.0,
            f: values(o),
            residual: [0.0; 5],
        };
        site.orient(k);
        site
    }

    fn orient(&mut self, k: &Kernel) {
        let (u, v) = (self.f[3], self.f[4]);
        let speed2 = u * u + v * v;
        (self.ax, self.ay) = if speed2 >= 0.25 {
            let scale = ((1.0 - k.stretch.recip().powi(2)) / speed2).sqrt();
            (u * scale, v * scale)
        } else {
            (0.0, 0.0)
        };
    }

    #[inline]
    fn distance2(&self, x: f32, y: f32) -> f32 {
        (x - self.x).powi(2) + (y - self.y).powi(2)
    }

    #[inline]
    fn costs(&self, x: f32, y: f32, z: f32, d2: f32, k: &Kernel) -> (f32, f32) {
        let along = (x - self.x) * self.ax + (y - self.y) * self.ay;
        (
            (d2 - along * along) * k.inv_k,
            ((z - self.z) * k.inv_h).powi(2),
        )
    }
}

// Include the site's own unit weight. Summing weighted differences directly
// avoids subtracting nearly equal pressures to obtain a small residual.
fn residuals(sites: &mut [Site], k: &Kernel) {
    for i in 0..sites.len() {
        let a = sites[i];
        let mut sum = [0.0; 5];
        let mut weight = [0.0; 5];
        for b in sites.iter() {
            let d2 = b.distance2(a.x, a.y);
            if d2 > k.r2 {
                continue;
            }
            let (h, t) = b.costs(a.x, a.y, a.z, d2, k);
            let w = (-h - t).exp();
            for j in 0..5 {
                if b.f[j].is_finite() {
                    sum[j] += w * (a.f[j] - b.f[j]);
                    weight[j] += w;
                }
            }
        }
        sites[i].residual = std::array::from_fn(|j| sum[j] / weight[j]);
    }
}

// A lone bad report must be removed from BOTH passes. Retain other good
// channels and require local isolation so a resolved discontinuity survives.
fn quality_control(sites: &mut [Site], k: &Kernel) -> bool {
    residuals(sites, k);
    let mut changed = false;
    for (j, floor) in [1.0, 1.5, 0.5, 0.75, 0.75].into_iter().enumerate() {
        let mut errors: Vec<_> = sites
            .iter()
            .map(|s| s.residual[j].abs())
            .filter(|d| d.is_finite())
            .collect();
        let n = errors.len();
        if n < 3 {
            continue;
        }
        // RMS about the expected zero innovation. A single spike can mask
        // itself in small samples, so also use a robust Gaussian scale.
        let rms = (errors.iter().map(|d| d * d).sum::<f32>() / n as f32).sqrt();
        let median = *errors.select_nth_unstable_by(n / 2, f32::total_cmp).1;
        let mut sigma = rms.min(1.4826 * median);
        if n < 10 {
            // With very few sites, a spike can also contaminate most
            // neighbors' first guesses. Limit the scale by the raw MAD.
            errors.clear();
            errors.extend(sites.iter().map(|s| s.f[j]).filter(|v| v.is_finite()));
            let mid = *errors.select_nth_unstable_by(n / 2, f32::total_cmp).1;
            errors.iter_mut().for_each(|v| *v = (*v - mid).abs());
            sigma = sigma.min(1.4826 * *errors.select_nth_unstable_by(n / 2, f32::total_cmp).1);
        }
        let limit = 4.0 * sigma.max(floor);
        let mut reject = Vec::new();
        for (i, a) in sites.iter().enumerate() {
            if !a.residual[j].is_finite() || a.residual[j].abs() <= limit {
                continue;
            }
            let mut count = 0;
            let mut supported = false;
            for (l, b) in sites.iter().enumerate() {
                if i != l
                    && b.f[j].is_finite()
                    && b.distance2(a.x, a.y) <= k.r2
                    && (a.z - b.z).abs() * k.inv_h <= 2.0
                {
                    count += 1;
                    if (a.f[j] - b.f[j]).abs() <= limit {
                        supported = true;
                        break;
                    }
                }
            }
            if count >= 2 && !supported {
                reject.push(i);
            }
        }
        for i in reject {
            sites[i].f[j] = NAN;
            changed = true;
        }
    }
    if changed {
        for s in sites {
            s.orient(k);
        }
    }
    changed
}

// Each tile owns a compact list of intersecting footprints. The exact
// circular cutoff is applied again per point, before any exponentials.
const TILE: usize = 16;
fn neighborhood(sites: &[Site], k: &Kernel, lo: [f32; 2], hi: [f32; 2]) -> Vec<Site> {
    sites
        .iter()
        .filter(|s| s.distance2(s.x.clamp(lo[0], hi[0]), s.y.clamp(lo[1], hi[1])) <= k.r2)
        .copied()
        .collect()
}

// Tighten the candidate set only with a guaranteed reference station
// covering the whole tile and all channels. In the stretched metric the
// distance changes by at most the tile half-diagonal. The elevation proxy
// lies between the local extrema. Thus omitted weights are < exp(-22)
// times a retained weight in BOTH passes, even over variable terrain.
fn prune(local: &mut Vec<Site>, k: &Kernel, x: f32, y: f32, half_diag: f32) {
    if local.len() < 16 {
        return;
    }
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    let mut nearest = f32::INFINITY;
    for s in local.iter() {
        low = low.min(s.z);
        high = high.max(s.z);
        nearest = nearest.min(s.distance2(x, y));
    }
    let far = nearest.sqrt() + half_diag;
    if far * far > k.r2 {
        return;
    }
    let limit = ((far * far + (22.0 + ((high - low) * k.inv_h).powi(2)) / k.inv_k).sqrt()
        + half_diag)
        .powi(2);
    if limit >= k.r2 {
        return;
    }
    local.retain(|s| {
        let along = (x - s.x) * s.ax + (y - s.y) * s.ay;
        s.distance2(x, y) - along * along <= limit
    });
}

// In the absence of a DEM use an exact-at-sites inverse fourth-power
// estimate. This avoids artificial jumps at nearest-site cell boundaries.
#[inline]
fn terrain(heights: &[[f32; 3]], k: &Kernel, x: f32, y: f32) -> f32 {
    let (mut total, mut weights) = (0.0, 0.0);
    for &[sx, sy, z] in heights {
        let d2 = (x - sx).powi(2) + (y - sy).powi(2);
        if d2 <= k.r2 {
            if d2 < 1e-10 {
                return z;
            }
            let w = (d2 * d2).recip();
            total += w * z;
            weights += w;
        }
    }
    total / weights
}

// Shift the exponents independently for sparse channels and distant
// observations. A tiny unnormalized weight need not imply missing data.
fn channel(sites: &[Site], k: &Kernel, x: f32, y: f32, z: f32, j: usize, second: bool) -> f32 {
    let mut min = f32::INFINITY;
    let mut sum = 0.0;
    let mut weights = 0.0;
    for s in sites {
        let d2 = s.distance2(x, y);
        if d2 > k.r2 || !s.f[j].is_finite() {
            continue;
        }
        let (h, t) = s.costs(x, y, z, d2, k);
        let cost = if second { h * k.inv_gamma + t } else { h + t };
        if cost < min {
            let scale = (cost - min).exp();
            sum *= scale;
            weights *= scale;
            min = cost;
        }
        let w = (min - cost).exp();
        sum += w * if second { s.residual[j] } else { s.f[j] };
        weights += w;
    }
    sum / weights
}

#[inline]
fn analyze<const FULL: bool>(sites: &[Site], k: &Kernel, x: f32, y: f32, z: f32) -> Fields {
    let mut first = [0.0; 5];
    let mut second = [0.0; 5];
    let mut w1 = [0.0; 5];
    let mut w2 = [0.0; 5];
    for s in sites {
        let d2 = s.distance2(x, y);
        if d2 > k.r2 {
            continue;
        }
        let (h, t) = s.costs(x, y, z, d2, k);
        // Avoid subnormal arithmetic. If the entire neighborhood is
        // this remote, channel() re-centers the exponents below.
        if h + t > 80.0 {
            continue;
        }
        let a = (-h - t).exp();
        let cost = h * k.inv_gamma + t;
        let b = if cost > 80.0 { 0.0 } else { (-cost).exp() };
        if FULL {
            w1[0] += a;
            w2[0] += b;
        }
        for j in 0..5 {
            if FULL || s.f[j].is_finite() {
                first[j] += a * s.f[j];
                second[j] += b * s.residual[j];
                if !FULL {
                    w1[j] += a;
                    w2[j] += b;
                }
            }
        }
    }
    std::array::from_fn(|j| {
        let idx = if FULL { 0 } else { j };
        if w2[idx] < 1e-24 {
            channel(sites, k, x, y, z, j, false) + channel(sites, k, x, y, z, j, true)
        } else {
            first[j] / w1[idx] + second[j] / w2[idx]
        }
    })
}

#[inline]
fn kelvin(f: f32) -> f32 {
    (f - 32.0) * (5.0 / 9.0) + 273.15
}

#[inline]
fn vapor_hpa(t: f32) -> f32 {
    let c = t - 273.15;
    6.112 * (17.67 * c / (c + 243.5)).exp()
}

// Hypsometric reduction with a 6.5 K/km column lapse rate.
#[inline]
fn surface_hpa(mslp: f32, t: f32, elevation: f32) -> f32 {
    mslp * (-9.80665 * elevation / (287.05 * (t + 0.00325 * elevation))).exp()
}

#[inline]
fn thermo(t_f: f32, td_f: f32, mslp: f32, z: f32) -> [f32; 4] {
    let t = kelvin(t_f);
    let td = kelvin(td_f);
    let p = surface_hpa(mslp, t, z);
    let e = vapor_hpa(td);
    let rh = (100.0 * e / vapor_hpa(t)).clamp(0.0, 100.0);
    let theta = t * (1000.0 / p).powf(287.05 / 1004.0);
    if p <= e {
        return [rh, NAN, NAN, theta];
    }
    let r = 0.622 * e / (p - e);
    // Bolton (1980), using dry-air partial pressure at the LCL step.
    let tl = 56.0 + ((td - 56.0).recip() + (t / td).ln() / 800.0).recip();
    let theta_dl = t * (1000.0 / (p - e)).powf(287.05 / 1004.0) * (t / tl).powf(0.28 * r);
    let theta_e = theta_dl * ((3036.0 / tl - 1.78) * r * (1.0 + 0.448 * r)).exp();
    [rh, theta_e, r / (1.0 + r), theta]
}

fn derivatives(grid: &mut BarnesSurfaceGrid, qt: &[[f32; 2]]) {
    let (nx, ny) = (grid.nx, grid.ny);
    let (u, v) = (&grid.u10_mps, &grid.v10_mps);
    let inv = 1.0 / grid.dx_m;
    (&mut grid.mfc, &mut grid.frontogenesis)
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (mfc, fg))| {
            let (x, y) = (i % nx, i / nx);
            let l = if x > 0 { i - 1 } else { i };
            let r = if x + 1 < nx { i + 1 } else { i };
            let b = if y > 0 { i - nx } else { i };
            let a = if y + 1 < ny { i + nx } else { i };
            let dx = if r - l == 2 { 0.5 * inv } else { inv };
            let dy = if a - b == 2 * nx { 0.5 * inv } else { inv };
            if !u[i].is_finite() || !v[i].is_finite() {
                *mfc = NAN;
                *fg = NAN;
                return;
            }
            *mfc = if qt[i][0].is_finite() {
                -((qt[r][0] * u[r] - qt[l][0] * u[l]) * dx
                    + (qt[a][0] * v[a] - qt[b][0] * v[b]) * dy)
            } else {
                NAN
            };
            let tx = (qt[r][1] - qt[l][1]) * dx;
            let ty = (qt[a][1] - qt[b][1]) * dy;
            let mag = (tx * tx + ty * ty).sqrt();
            // Petterssen in tensor form: -grad(theta)^T grad(V) grad(theta) / |grad(theta)|.
            *fg = if !qt[i][1].is_finite() {
                NAN
            } else if mag == 0.0 {
                0.0
            } else {
                let ux = (u[r] - u[l]) * dx;
                let vx = (v[r] - v[l]) * dx;
                let uy = (u[a] - u[b]) * dy;
                let vy = (v[a] - v[b]) * dy;
                -(tx * tx * ux + tx * ty * (uy + vx) + ty * ty * vy) / mag
            };
        });
}

/// Analyze an equally spaced local mesh centered between the outermost
/// samples. Supply positive finite spacing and a non-polar domain center.
/// The observation time window and duplicate report selection belong to
/// the caller. Elevations are inferred from the reports for this mesh.
pub fn run_barnes_surface_analysis(
    obs: &[SurfaceStationOb],
    center_lat: f64,
    center_lon: f64,
    nx: usize,
    ny: usize,
    dx_m: f32,
    cfg: BarnesConfig,
) -> BarnesSurfaceGrid {
    let start = Instant::now();
    let plane = Plane::new(center_lat, center_lon);
    let dx = dx_m * 0.001;
    let x0 = -0.5 * (nx as f32 - 1.0) * dx;
    let y0 = -0.5 * (ny as f32 - 1.0) * dx;
    let radius2 = Kernel::new(cfg, 1.0).r2;
    let reports: Vec<_> = obs
        .iter()
        .filter(|o| {
            if !valid(o) {
                return false;
            }
            let [x, y] = plane.xy(o.lat, o.lon);
            (x.abs() + x0).max(0.0).powi(2) + (y.abs() + y0).max(0.0).powi(2) <= radius2
        })
        .collect();
    let (_, auto) = spacing(reports.iter().copied());
    let k = Kernel::new(cfg, auto);
    let mut sites: Vec<_> = reports.iter().map(|o| Site::new(o, &plane, &k)).collect();
    if quality_control(&mut sites, &k) {
        sites.retain(|s| s.f.iter().any(|v| v.is_finite()));
        residuals(&mut sites, &k);
    }

    let n = nx * ny;
    let blank = || vec![0.0; n];
    let mut grid = BarnesSurfaceGrid {
        nx,
        ny,
        dx_m,
        lats: blank(),
        lons: blank(),
        t2_f: blank(),
        td2_f: blank(),
        rh2m: blank(),
        mslp_hpa: blank(),
        u10_mps: blank(),
        v10_mps: blank(),
        wind10_kt: blank(),
        theta_e_k: blank(),
        mfc: blank(),
        frontogenesis: blank(),
        stations_used: sites.len(),
        auto_kappa_km2: auto,
        elapsed_ms: 0.0,
    };
    if n == 0 {
        return grid;
    }
    let mut qt = vec![[0.0; 2]; n];
    let cols = nx.div_ceil(TILE);
    let bins: Vec<_> = (0..cols * ny.div_ceil(TILE))
        .map(|i| {
            let x = x0 + (i % cols * TILE) as f32 * dx;
            let y = y0 + (i / cols * TILE) as f32 * dx;
            let width = TILE as f32 * dx;
            let mut local = neighborhood(&sites, &k, [x, y], [x + width, y + width]);
            let heights: Vec<_> = local.iter().map(|s| [s.x, s.y, s.z]).collect();
            let full = local.iter().all(|s| s.f.iter().all(|v| v.is_finite()));
            if full {
                prune(
                    &mut local,
                    &k,
                    x + 0.5 * width,
                    y + 0.5 * width,
                    width * std::f32::consts::FRAC_1_SQRT_2,
                );
            }
            (local, full, heights)
        })
        .collect();
    let lon: Vec<_> = (0..nx)
        .map(|i| wrap(center_lon + (x0 + i as f32 * dx) as f64 / plane.lon_scale) as f32)
        .collect();
    (
        grid.lats.par_chunks_mut(nx),
        grid.lons.par_chunks_mut(nx),
        grid.t2_f.par_chunks_mut(nx),
        grid.td2_f.par_chunks_mut(nx),
        grid.mslp_hpa.par_chunks_mut(nx),
        grid.u10_mps.par_chunks_mut(nx),
        grid.v10_mps.par_chunks_mut(nx),
        grid.wind10_kt.par_chunks_mut(nx),
        grid.rh2m.par_chunks_mut(nx),
        grid.theta_e_k.par_chunks_mut(nx),
        qt.par_chunks_mut(nx),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(row, (lat, lons, t, td, p, u, v, wind, rh, te, qt))| {
            let y = y0 + row as f32 * dx;
            lat.fill((center_lat + y as f64 / KM_DEG) as f32);
            lons.copy_from_slice(&lon);
            for i in 0..nx {
                let x = x0 + i as f32 * dx;
                let (local, full, heights) = &bins[row / TILE * cols + i / TILE];
                let z = terrain(heights, &k, x, y);
                let f = if !z.is_finite() {
                    [NAN; 5]
                } else if *full {
                    analyze::<true>(local, &k, x, y, z)
                } else {
                    analyze::<false>(local, &k, x, y, z)
                };
                [t[i], td[i], p[i], u[i], v[i]] = f;
                wind[i] = (u[i] * u[i] + v[i] * v[i]).sqrt() * 1.943844;
                [rh[i], te[i], qt[i][0], qt[i][1]] = thermo(t[i], td[i], p[i], z);
            }
        });
    derivatives(&mut grid, &qt);
    grid.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    grid
}

/// Row-major increments (T2 K, Q2 kg/kg mixing ratio, U10 and V10 m/s
/// in model coordinates, PSFC Pa), in the same order as the input mesh.
pub type BarnesSurfaceIncrements = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[derive(Clone, Copy)]
struct Patch {
    corners: [usize; 4],
    fx: f32,
    fy: f32,
}

impl Patch {
    fn sample(self, field: &[f32]) -> f32 {
        let [a, b, c, d] = self.corners.map(|i| field[i]);
        let low = a + (b - a) * self.fx;
        low + (c + (d - c) * self.fx - low) * self.fy
    }
}

// Invert the real projected quadrilateral, starting with the domain's
// affine approximation. Clamp only patch indices while solving, so a
// station outside the domain cannot be snapped to its edge.
fn locate(xy: &[[f32; 2]], nx: usize, ny: usize, s: &Site) -> Option<Patch> {
    let (mut x, mut y) = (0.0, 0.0);
    let (mut sx, mut sy) = (nx - 1, ny - 1);
    for _ in 0..7 {
        let i = (x as usize).min(nx - 2);
        let j = (y as usize).min(ny - 2);
        let p = j * nx + i;
        let corners = [p, p + sx, p + sy * nx, p + sy * nx + sx];
        let fx = (x - i as f32) / sx as f32;
        let fy = (y - j as f32) / sy as f32;
        let component = |q: usize| {
            let [a, b, c, d] = corners.map(|idx| xy[idx][q]);
            let cross = (d - c) - (b - a);
            let dx = b - a + fy * cross;
            let dy = c - a + fx * cross;
            (a + fx * dx + fy * (c - a), dx / sx as f32, dy / sy as f32)
        };
        let (px, xx, xy_y) = component(0);
        let (py, yx, yy) = component(1);
        let det = xx * yy - xy_y * yx;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let dx = ((s.x - px) * yy - (s.y - py) * xy_y) / det;
        let dy = ((s.y - py) * xx - (s.x - px) * yx) / det;
        if sx == 1
            && sy == 1
            && dx.abs().max(dy.abs()) < 1e-4
            && x >= -0.001
            && y >= -0.001
            && x <= nx as f32 - 0.999
            && y <= ny as f32 - 0.999
        {
            return Some(Patch {
                corners,
                fx: fx.clamp(0.0, 1.0),
                fy: fy.clamp(0.0, 1.0),
            });
        }
        x += dx;
        y += dy;
        sx = 1;
        sy = 1;
    }
    None
}

fn grid_axis(w: &WrfFullState3D, i: usize) -> [f32; 2] {
    let a = if i.is_multiple_of(w.nx) { i } else { i - 1 };
    let b = if i % w.nx == w.nx - 1 { i } else { i + 1 };
    let east = wrap(w.lons[b] as f64 - w.lons[a] as f64) as f32 * w.lats[i].to_radians().cos();
    let north = w.lats[b] - w.lats[a];
    let norm = (east * east + north * north).sqrt();
    [east / norm, north / norm]
}

fn departure(s: &mut Site, patch: Patch, w: &WrfFullState3D) {
    let [tf, tdf, mslp, u, v] = s.f;
    let z = patch.sample(&w.hgt_m);
    let tb = patch.sample(&w.t2_k);
    let pb = patch.sample(&w.psfc_pa);
    let t = kelvin(tf);
    let model_t = if t.is_finite() {
        t + 0.0065 * (s.z - z)
    } else {
        tb
    };
    let p = 100.0 * surface_hpa(mslp, model_t, z);
    // Vapor mixing ratio is approximately conserved in lifting a parcel
    // between station and model terrain. Evaluate vapor pressure at the site.
    let site_t = if t.is_finite() {
        t
    } else {
        tb + 0.0065 * (z - s.z)
    };
    let site_p = if mslp.is_finite() {
        surface_hpa(mslp, site_t, s.z)
    } else {
        surface_hpa(pb * 0.01, site_t, s.z - z)
    };
    let e = vapor_hpa(kelvin(tdf));
    let r = if site_p > e {
        0.622 * e / (site_p - e)
    } else {
        NAN
    };
    let [a, b, c, d] = patch.corners.map(|i| grid_axis(w, i));
    let axis = |j: usize| {
        let lo = a[j] + patch.fx * (b[j] - a[j]);
        lo + patch.fy * (c[j] + patch.fx * (d[j] - c[j]) - lo)
    };
    let (east, north) = (axis(0), axis(1));
    let norm = (east * east + north * north).sqrt();
    let ug = patch.sample(&w.u10_mps);
    let vg = patch.sample(&w.v10_mps);
    s.f = [
        t + 0.0065 * (s.z - z) - tb,
        r - patch.sample(&w.q2_kgkg),
        p - pb,
        u - (east * ug - north * vg) / norm,
        v - (north * ug + east * vg) / norm,
    ];
}

/// Analyze observation-minus-bilinear-background departures on the native
/// WRF grid. Use a single time window. The returned arrays are additive
/// increments, with zeros where observations are unsupported. Invalid or
/// incomplete input grid shapes return five empty arrays. The wind rotation
/// assumes a right-handed, locally orthogonal horizontal WRF grid.
pub fn barnes_surface_increments_for_wrf(
    obs: &[SurfaceStationOb],
    wrf: &WrfFullState3D,
    cfg: BarnesConfig,
) -> BarnesSurfaceIncrements {
    let (nx, ny) = (wrf.nx, wrf.ny);
    let Some(n) = nx.checked_mul(ny) else {
        return Default::default();
    };
    if nx < 2
        || ny < 2
        || [
            &wrf.lats,
            &wrf.lons,
            &wrf.hgt_m,
            &wrf.t2_k,
            &wrf.q2_kgkg,
            &wrf.psfc_pa,
            &wrf.u10_mps,
            &wrf.v10_mps,
        ]
        .iter()
        .any(|a| a.len() != n)
    {
        return Default::default();
    }
    let mid = (ny / 2) * nx + nx / 2;
    let plane = Plane::new(wrf.lats[mid] as f64, wrf.lons[mid] as f64);
    let xy: Vec<_> = wrf
        .lats
        .iter()
        .zip(&wrf.lons)
        .map(|(&lat, &lon)| plane.xy(lat as f64, lon as f64))
        .collect();
    if xy.iter().flatten().any(|v| !v.is_finite()) {
        return Default::default();
    }
    let initial = Kernel::new(cfg, 1.0);
    let mut sites = Vec::new();
    let mut reports = Vec::new();
    for o in obs.iter().filter(|o| valid(o)) {
        let site = Site::new(o, &plane, &initial);
        if let Some(patch) = locate(&xy, nx, ny, &site) {
            reports.push((o, patch));
            sites.push(site);
        }
    }
    let k = Kernel::new(cfg, spacing(reports.iter().map(|&(o, _)| o)).1);
    quality_control(&mut sites, &k);
    for (s, (_, patch)) in sites.iter_mut().zip(reports) {
        departure(s, patch, wrf);
    }
    sites.retain(|s| s.f.iter().any(|v| v.is_finite()));
    residuals(&mut sites, &k);

    let blank = || vec![0.0; n];
    let mut out = (blank(), blank(), blank(), blank(), blank());
    if sites.is_empty() {
        return out;
    }
    let cols = nx.div_ceil(TILE);
    let bins: Vec<_> = (0..cols * ny.div_ceil(TILE))
        .map(|i| {
            let (x, y) = (i % cols * TILE, i / cols * TILE);
            let mut lo = [f32::INFINITY; 2];
            let mut hi = [f32::NEG_INFINITY; 2];
            for j in y..(y + TILE).min(ny) {
                for point in &xy[j * nx + x..j * nx + (x + TILE).min(nx)] {
                    for d in 0..2 {
                        lo[d] = lo[d].min(point[d]);
                        hi[d] = hi[d].max(point[d]);
                    }
                }
            }
            neighborhood(&sites, &k, lo, hi)
        })
        .collect();
    (&mut out.0, &mut out.1, &mut out.2, &mut out.3, &mut out.4)
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (dt, dq, du, dv, dp))| {
            let [x, y] = xy[i];
            let local = &bins[i / nx / TILE * cols + i % nx / TILE];
            let z = wrf.hgt_m[i];
            if local.is_empty() || !z.is_finite() {
                return;
            }
            let [t, q, p, u, v] =
                analyze::<false>(local, &k, x, y, z).map(|v| if v.is_finite() { v } else { 0.0 });
            let [east, north] = grid_axis(wrf, i);
            *dt = t;
            *dq = q;
            *dp = p;
            if east.is_finite() && north.is_finite() {
                *du = east * u + north * v;
                *dv = east * v - north * u;
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(x: f32, y: f32) -> SurfaceStationOb {
        SurfaceStationOb {
            station_id: format!("{x}/{y}"),
            lat: 35.0 + y as f64 / KM_DEG,
            lon: -97.0 + x as f64 / (KM_DEG * 35f64.to_radians().cos()),
            elev_m: 300.0,
            temp_f: Some(82.0),
            dewpoint_f: Some(if x < 0.0 { 28.0 } else { 72.0 }),
            mslp_hpa: Some(1008.0),
            u10_mps: Some(0.0),
            v10_mps: Some(8.0),
            timestamp_utc: chrono::DateTime::UNIX_EPOCH,
        }
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "wall-clock budget requires an optimized build"
    )]
    fn benchmark_240_by_240() {
        let obs: Vec<_> = (0..150)
            .map(|i| {
                let x = ((i % 15) as f32 - 7.0) * 46.0 + 13.0 * (i as f32).sin();
                let y = ((i / 15) as f32 - 4.5) * 70.0 + 17.0 * (i as f32).cos();
                let mut o = report(x, y);
                o.elev_m += 0.3 * x + 0.1 * y;
                o.temp_f = Some(82.0 - 0.02 * y);
                o.mslp_hpa = Some(1008.0 + 0.01 * x);
                o.u10_mps = Some(0.02 * x);
                o.v10_mps = Some(8.0 - 0.01 * y);
                o
            })
            .collect();
        let run = || {
            run_barnes_surface_analysis(
                &obs,
                35.0,
                -97.0,
                240,
                240,
                3000.0,
                BarnesConfig::default(),
            )
        };
        let warm = run();
        assert_eq!(warm.stations_used, 150);
        assert!(warm.theta_e_k.iter().all(|x| x.is_finite()));
        let mut times = [0.0; 21];
        for t in &mut times {
            let start = Instant::now();
            let grid = std::hint::black_box(run());
            *t = start.elapsed().as_secs_f32() * 1000.0;
            assert_eq!(grid.mfc.len(), 240 * 240);
        }
        times.sort_by(f32::total_cmp);
        let median = times[times.len() / 2];
        eprintln!(
            "{} Rayon threads, median {median:.3} ms, range {:.3}..{:.3} ms",
            rayon::current_num_threads(),
            times[0],
            times[times.len() - 1]
        );
        assert!(median < 10.0, "median analysis time {median:.3} ms");
    }

    fn run(
        obs: &[SurfaceStationOb],
        nx: usize,
        ny: usize,
        dx_m: f32,
        cfg: BarnesConfig,
    ) -> BarnesSurfaceGrid {
        run_barnes_surface_analysis(obs, 35.0, -97.0, nx, ny, dx_m, cfg)
    }

    #[test]
    fn actual_spherical_spacing_and_koch_scale() {
        let mut sites = vec![report(0.0, 0.0), report(0.0, 10.0), report(0.0, 40.0)];
        let mut missing = report(0.0, 41.0);
        missing.lat = NAN as f64;
        sites.push(missing);
        let (dn, k) = estimate_station_spacing_km(&sites);
        let expected = 50.0 / 3.0;
        assert!((dn - expected).abs() < 0.0001);
        assert!((k - 5.052 * (2.0 * expected / std::f32::consts::PI).powi(2)).abs() < 0.001);
        sites[0].lat = 0.0;
        sites[0].lon = 179.95;
        sites[1].lat = 0.0;
        sites[1].lon = -179.95;
        assert!((estimate_station_spacing_km(&sites[..2]).0 - 11.1195).abs() < 0.001);
    }

    #[test]
    fn sharp_dryline_reduces_grid_and_station_rmse() {
        let obs: Vec<_> = (-4..=4)
            .flat_map(|j| (-7..7).map(move |i| report((i as f32 + 0.5) * 20.0, j as f32 * 20.0)))
            .collect();
        let cfg = BarnesConfig::default();
        let g = run(&obs, 140, 81, 2000.0, cfg);
        let k = Kernel::new(cfg, g.auto_kappa_km2);
        let plane = Plane::new(35.0, -97.0);
        let mut sites: Vec<_> = obs.iter().map(|o| Site::new(o, &plane, &k)).collect();
        residuals(&mut sites, &k);
        let mut sq = [0.0_f64; 2];
        for (i, &td) in g.td2_f.iter().enumerate() {
            let x = (i % g.nx) as f32 * 2.0 - 139.0;
            let y = (i / g.nx) as f32 * 2.0 - 80.0;
            let truth = if x < 0.0 { 28.0 } else { 72.0 };
            let guess = channel(&sites, &k, x, y, 300.0, 1, false);
            let correction = channel(&sites, &k, x, y, 300.0, 1, true);
            assert!((td - guess - correction).abs() < 0.0002);
            sq[0] += f64::from(guess - truth).powi(2);
            sq[1] += f64::from(td - truth).powi(2);
        }
        let rmse = sq.map(|e| (e / g.td2_f.len() as f64).sqrt());
        eprintln!("Dryline grid RMSE {:.4} -> {:.4} F", rmse[0], rmse[1]);
        assert!(rmse[1] < 0.85 * rmse[0]);
        let mut first = 0.0;
        let mut second = 0.0;
        for s in &sites {
            first += s.residual[1].powi(2);
            second += (s.f[1] - analyze::<true>(&sites, &k, s.x, s.y, s.z)[1]).powi(2);
        }
        assert!(second < first);
    }

    #[test]
    fn buddy_check_removes_spike_from_both_passes() {
        let mut tiny = [report(-10.0, 0.0), report(0.0, 0.0), report(10.0, 0.0)];
        tiny[1].temp_f = Some(180.0);
        let g = run(&tiny, 1, 1, 1000.0, BarnesConfig::default());
        assert!((g.t2_f[0] - 82.0).abs() < 0.001);
        for radius in [1, 3, 6] {
            let mut obs: Vec<_> = (-radius..=radius)
                .flat_map(|j| {
                    (-radius..=radius).map(move |i| report(i as f32 * 15.0, j as f32 * 15.0))
                })
                .collect();
            let mid = obs.len() / 2;
            obs[mid].temp_f = Some(180.0);
            let g = run(&obs, 61, 61, 2000.0, BarnesConfig::default());
            assert!(
                g.t2_f.iter().all(|&t| (t - 82.0).abs() < 0.001),
                "radius {radius}, center {}",
                g.t2_f[1860]
            );
            assert!(g.td2_f[1860] > 60.0);
        }
    }

    #[test]
    fn support_missing_fields_and_underflow() {
        let cfg = BarnesConfig {
            kappa_km2: Some(0.01),
            max_radius_km: 15.0,
            ..Default::default()
        };
        let mut a = report(-10.0, 0.0);
        let mut b = report(10.0, 0.0);
        a.temp_f = None;
        b.dewpoint_f = Some(NAN);
        let g = run(&[a, b], 7, 1, 10000.0, cfg);
        assert!(g.t2_f[0].is_nan() && g.td2_f[6].is_nan());
        assert_eq!(g.t2_f[3], 82.0);
        assert_eq!(g.td2_f[3], 28.0);
        assert!(g.td2_f[4].is_nan());
        assert!((g.wind10_kt[3] - 15.55075).abs() < 0.001);
        let empty = run(&[], 2, 2, 1000.0, cfg);
        assert_eq!(empty.stations_used, 0);
        assert!(empty.t2_f.iter().all(|v| v.is_nan()));
        assert!(empty.lats[0] < empty.lats[2] && empty.lons[0] < empty.lons[1]);
    }

    #[test]
    fn wind_alignment_and_terrain_change_influence() {
        let cfg = BarnesConfig {
            kappa_km2: Some(100.0),
            anisotropic_flow_stretch: 2.0,
            ..Default::default()
        };
        let a = report(-10.0, 0.0);
        let mut b = report(0.0, 10.0);
        let isotropic = run(
            &[a.clone(), b.clone()],
            1,
            1,
            1000.0,
            BarnesConfig {
                anisotropic_flow_stretch: 1.0,
                ..cfg
            },
        );
        let stretched = run(&[a.clone(), b.clone()], 1, 1, 1000.0, cfg);
        assert!((isotropic.td2_f[0] - 50.0).abs() < 0.001);
        assert!(stretched.td2_f[0] > 55.0);
        b.elev_m += 1800.0;
        let valley = run(&[a, b], 3, 3, 10000.0, cfg);
        assert!((valley.td2_f[3] - 28.0).abs() < 0.001);
        assert!((valley.td2_f[7] - 72.0).abs() < 0.001);
    }

    #[test]
    fn bolton_and_convergent_flow_diagnostics() {
        let [rh, theta_e, q, _] = thermo(68.0, 64.4, 850.0, 0.0);
        assert!((theta_e - 353.9).abs() < 0.25);
        assert!((rh - 88.25).abs() < 0.2);
        assert!((q - 0.01524).abs() < 0.0001);
        let mut g = run(&[], 5, 5, 1000.0, BarnesConfig::default());
        let qt: Vec<_> = (0..25)
            .map(|i| {
                let x = (i % 5) as f32;
                g.u10_mps[i] = 5.0 - x;
                g.v10_mps[i] = 0.0;
                [0.01, 290.0 + 2.0 * x]
            })
            .collect();
        derivatives(&mut g, &qt);
        assert!(g.mfc.iter().all(|&m| (m - 1e-5).abs() < 1e-10));
        assert!(g.frontogenesis.iter().all(|&f| (f - 2e-6).abs() < 1e-10));
    }

    fn rotated_background() -> WrfFullState3D {
        // Grid x points north, grid y west. The report lies at the center
        // of the southwest cell, between four distinct temperatures.
        let points: Vec<_> = (0..9)
            .map(|i| report(5.0 - (i / 3) as f32 * 10.0, (i % 3) as f32 * 10.0 - 5.0))
            .collect();
        WrfFullState3D {
            nx: 3,
            ny: 3,
            nz: 1,
            dx_m: 10000.0,
            timestamp_utc: chrono::DateTime::UNIX_EPOCH,
            source_label: String::new(),
            lats: points.iter().map(|o| o.lat as f32).collect(),
            lons: points.iter().map(|o| o.lon as f32).collect(),
            hgt_m: vec![0.0; 9],
            t2_k: (0..9).map(|i| 291.0 + i as f32).collect(),
            psfc_pa: vec![99000.0; 9],
            q2_kgkg: vec![0.01; 9],
            u10_mps: vec![4.0; 9],
            v10_mps: vec![1.0; 9],
            z_agl_m: vec![],
            p_pa: vec![],
            t_k: vec![],
            qv_kgkg: vec![],
            qr_kgkg: vec![],
            qg_kgkg: vec![],
            qh_kgkg: vec![],
            u_mps: vec![],
            v_mps: vec![],
            w_mps: vec![],
            refl_dbz: vec![],
            zdr_db: None,
            cc: None,
        }
    }

    #[test]
    fn wrf_sharpens_departures_on_a_nonuniform_background() {
        let w = rotated_background();
        let ob = |i: usize, offset: f32| SurfaceStationOb {
            lat: w.lats[i] as f64,
            lon: w.lons[i] as f64,
            elev_m: 0.0,
            temp_f: Some((w.t2_k[i] + offset - 273.15) * 1.8 + 32.0),
            dewpoint_f: None,
            mslp_hpa: None,
            u10_mps: None,
            v10_mps: None,
            ..report(0.0, 0.0)
        };
        let obs = [ob(0, 6.0), ob(2, -3.0)];
        let cfg = BarnesConfig {
            kappa_km2: Some(400.0),
            gamma: 0.4,
            ..Default::default()
        };
        let (dt, dq, du, dv, dp) = barnes_surface_increments_for_wrf(&obs, &w, cfg);
        let d = ((obs[1].lat - obs[0].lat) * KM_DEG) as f32;
        let a = (-d * d / 400.0).exp();
        let b = (-d * d / 160.0).exp();
        let first = (6.0 - 3.0 * a) / (1.0 + a);
        let corrected = first + (6.0 - first) * (1.0 - b) / (1.0 + b);
        assert!((dt[0] - corrected).abs() < 0.0001);
        assert!((dt[2] - (3.0 - corrected)).abs() < 0.0001);
        assert!(dt[0] > first);
        for field in [dq, du, dv, dp] {
            assert_eq!(field, vec![0.0; 9]);
        }
    }

    #[test]
    fn wrf_bilinear_departures_pressure_mixing_ratio_and_rotation() {
        let w = rotated_background();
        let mut ob = report(0.0, 0.0);
        ob.elev_m = 0.0;
        ob.temp_f = Some(68.0);
        ob.dewpoint_f = Some(50.0);
        ob.mslp_hpa = Some(1000.0);
        ob.u10_mps = Some(3.0);
        let cfg = BarnesConfig {
            max_radius_km: 12.0,
            ..Default::default()
        };
        let (dt, dq, du, dv, dp) = barnes_surface_increments_for_wrf(&[ob.clone()], &w, cfg);
        assert!((dt[0] - 0.15).abs() < 0.002);
        assert!((dq[0] + 0.002272).abs() < 0.00001);
        assert!((du[0] - 4.0).abs() < 0.001 && (dv[0] + 4.0).abs() < 0.001);
        assert!((dp[0] - 1000.0).abs() < 0.01);
        for field in [dt, dq, du, dv, dp] {
            assert_eq!(field.len(), 9);
            assert_eq!(field[8], 0.0);
        }
        ob.temp_f = None;
        ob.mslp_hpa = None;
        let (dt, dq, _, _, dp) = barnes_surface_increments_for_wrf(&[ob], &w, cfg);
        assert_eq!(dt, vec![0.0; 9]);
        assert_eq!(dp, vec![0.0; 9]);
        assert!(dq[0] < 0.0);
    }
}
