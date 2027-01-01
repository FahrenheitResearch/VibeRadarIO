//! CPU mesoanalysis overlays in geographic and Web Mercator coordinates.

use std::time::Instant;

use rayon::prelude::*;
use rs_core::{MercatorCamera, MesoField, MesoGrid2D, merc_norm_to_lat_lon, sample_meso_color};

use crate::volume3d::parallel;

/// Geographic isoline. Closed lines repeat their first (latitude, longitude) pair.
#[derive(Clone, Debug, PartialEq)]
pub struct ContourPolyline {
    pub level: f32,
    pub points: Vec<(f64, f64)>,
}

/// Earth-relative 10 m wind in metres per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindBarbSample {
    pub lat: f64,
    pub lon: f64,
    pub u_mps: f32,
    pub v_mps: f32,
}

fn grid_len(grid: &MesoGrid2D) -> Option<usize> {
    let n = grid.nx.checked_mul(grid.ny)?;
    (grid.nx >= 2 && grid.ny >= 2 && grid.lats.len() >= n && grid.lons.len() >= n).then_some(n)
}

#[inline]
fn lon_delta(d: f64) -> f64 {
    if d.abs() > 180.0 {
        (d + 180.0).rem_euclid(360.0) - 180.0
    } else {
        d
    }
}

/// Inverse map for a regular or smoothly curved regional WRF grid.
/// Build once per grid and reuse across queries and worker threads.
pub struct MesoGridLookup<'a> {
    grid: &'a MesoGrid2D,
    origin: usize,
    // Inverse of the mean corner-to-corner basis, in cells per degree.
    di: (f64, f64),
    dj: (f64, f64),
}

impl<'a> MesoGridLookup<'a> {
    pub fn new(grid: &'a MesoGrid2D) -> Option<Self> {
        let ne = grid_len(grid)? - 1;
        let se = grid.nx - 1;
        let nw = ne - se;
        let slopes = |data: &[f32], delta: fn(f64) -> f64| {
            let diff = |a: usize, b: usize| delta(data[a] as f64 - data[b] as f64);
            (
                (diff(se, 0) + diff(ne, nw)) / (2 * se) as f64,
                (diff(nw, 0) + diff(ne, se)) / (2 * (grid.ny - 1)) as f64,
            )
        };
        let (xi, xj) = slopes(&grid.lons, lon_delta);
        let (yi, yj) = slopes(&grid.lats, |d| d);
        let det = xi * yj - xj * yi;
        if !det.is_finite() || det == 0.0 {
            return None;
        }
        Some(Self {
            grid,
            origin: (grid.ny / 2) * grid.nx + grid.nx / 2,
            di: (yj / det, -xj / det),
            dj: (-yi / det, xi / det),
        })
    }

    /// Fractional column and row, inclusive of the actual curved grid edges.
    #[inline]
    pub fn fractional_ij(&self, lat: f64, lon: f64) -> Option<(f64, f64)> {
        let g = self.grid;
        let dx = lon_delta(lon - g.lons[self.origin] as f64);
        let dy = lat - g.lats[self.origin] as f64;
        let mut i = (g.nx / 2) as f64 + self.di.0 * dx + self.di.1 * dy;
        let mut j = (g.ny / 2) as f64 + self.dj.0 * dx + self.dj.1 * dy;

        // Two Newton steps normally suffice. Large corrections can cross
        // cell seams, in which case refine with the new cell's Jacobian.
        let imax = (g.nx - 1) as f64;
        let jmax = (g.ny - 1) as f64;
        for iter in 0..8 {
            let cell = Cell::at(g, i, j);
            let (x, xi, xj) = cell.surface(&g.lons, lon, lon_delta);
            let (y, yi, yj) = cell.surface(&g.lats, lat, |d| d);
            let det = xi * yj - xj * yi;
            if det == 0.0 || !det.is_finite() {
                return None;
            }
            let di = (x * yj - y * xj) / det;
            let dj = (y * xi - x * yi) / det;
            i -= di;
            j -= dj;
            let correction = di.abs().max(dj.abs());
            if iter >= 1 && correction < 1e-5 {
                // Allow roundoff from inverse Mercator at the domain edge.
                const EPS: f64 = 1e-9;
                if i < -EPS || j < -EPS || i > imax + EPS || j > jmax + EPS {
                    return None;
                }
                if correction < EPS || (i > 0.0 && i < imax && j > 0.0 && j < jmax) {
                    return Some((i.clamp(0.0, imax), j.clamp(0.0, jmax)));
                }
            }
        }
        None
    }
}

struct Cell {
    k: usize,
    nx: usize,
    u: f64,
    v: f64,
}

impl Cell {
    #[inline]
    fn at(grid: &MesoGrid2D, i: f64, j: f64) -> Self {
        // Last row and column are addressable with weight one.
        let x = (i as usize).min(grid.nx - 2);
        let y = (j as usize).min(grid.ny - 2);
        Self {
            k: y * grid.nx + x,
            nx: grid.nx,
            u: i - x as f64,
            v: j - y as f64,
        }
    }

    // Bilinear residual and both partial derivatives in grid coordinates.
    #[inline]
    fn surface(&self, values: &[f32], target: f64, delta: impl Fn(f64) -> f64) -> (f64, f64, f64) {
        let k = self.k;
        let a = values[k] as f64;
        let b = delta(values[k + 1] as f64 - a);
        let c = delta(values[k + self.nx] as f64 - a);
        let cross = delta(values[k + self.nx + 1] as f64 - a) - b - c;
        let di = b + self.v * cross;
        (
            delta(a - target) + self.u * di + self.v * c,
            di,
            c + self.u * cross,
        )
    }

    #[inline]
    fn sample(&self, data: &[f32]) -> f32 {
        let row = |k: usize| data[k] as f64 * (1.0 - self.u) + data[k + 1] as f64 * self.u;
        (row(self.k) * (1.0 - self.v) + row(self.k + self.nx) * self.v) as f32
    }
}

/// Rasterize pixel centres into straight-alpha RGBA and return elapsed microseconds.
pub fn render_meso_mercator_cpu(
    grid: &MesoGrid2D,
    field: MesoField,
    camera: &MercatorCamera,
    width: u32,
    height: u32,
    opacity: f32,
    out_rgba: &mut Vec<u8>,
) -> f64 {
    let start = Instant::now();
    let elapsed = || start.elapsed().as_secs_f64() * 1e6;
    let (w, h) = (width as usize, height as usize);
    out_rgba.clear();
    out_rgba.resize(w * h * 4, 0);
    let data = grid.field_slice(field);
    let Some(lookup) = MesoGridLookup::new(grid) else {
        return elapsed();
    };
    if out_rgba.is_empty()
        || data.len() < grid.nx * grid.ny
        || !opacity.is_finite()
        || opacity <= 0.0
    {
        return elapsed();
    }

    let opacity = opacity.min(1.0);
    let (visible_min, visible_max) = match field {
        _ if field.saturates_both_ends() => (f32::MIN, f32::MAX),
        MesoField::SbCin => (f32::MIN, -15.0),
        _ => (field.range().0, f32::MAX),
    };
    let bounds = camera.viewport_bounds(w as f64, h as f64);
    let lons: Vec<_> = (0..w)
        .map(|x| merc_norm_to_lat_lon(bounds.mx_min + (x as f64 + 0.5) / bounds.world_px, 0.5).1)
        .collect();

    parallel(|| {
        out_rgba
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let my = bounds.my_min + (y as f64 + 0.5) / bounds.world_px;
                let lat = merc_norm_to_lat_lon(0.5, my).0;
                for (pixel, &lon) in row.chunks_exact_mut(4).zip(&lons) {
                    let Some((i, j)) = lookup.fractional_ij(lat, lon) else {
                        continue;
                    };
                    let value = Cell::at(grid, i, j).sample(data);
                    if !(visible_min..=visible_max).contains(&value) {
                        continue;
                    }
                    let mut color = sample_meso_color(field, value);
                    color[3] = (color[3] as f32 * opacity).round() as u8;
                    pixel.copy_from_slice(&color);
                }
            });
    });
    elapsed()
}

/// Bilinearly sample both wind components on a centred screen lattice. Its
/// stride in grid cells follows zoom and local Mercator scale automatically.
pub fn sample_wind_barbs(
    grid: &MesoGrid2D,
    camera: &MercatorCamera,
    viewport_w: f64,
    viewport_h: f64,
    target_spacing_px: f64,
) -> Vec<WindBarbSample> {
    let mut samples = Vec::new();
    let Some(lookup) = MesoGridLookup::new(grid) else {
        return samples;
    };
    if [viewport_w, viewport_h, target_spacing_px]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
        || grid.u10_mps.len() < grid.nx * grid.ny
        || grid.v10_mps.len() < grid.nx * grid.ny
    {
        return samples;
    }
    let spacing = target_spacing_px.max(1.0);
    let axis = |size: f64| {
        let count = ((size / spacing).floor() as usize).max(1);
        let start = (size - (count - 1) as f64 * spacing) * 0.5;
        (0..count).map(move |n| start + n as f64 * spacing)
    };
    let b = camera.viewport_bounds(viewport_w, viewport_h);
    for y in axis(viewport_h) {
        let lat = merc_norm_to_lat_lon(0.5, b.my_min + y / b.world_px).0;
        for x in axis(viewport_w) {
            let lon = merc_norm_to_lat_lon(b.mx_min + x / b.world_px, 0.5).1;
            if let Some((i, j)) = lookup.fractional_ij(lat, lon) {
                let cell = Cell::at(grid, i, j);
                let u_mps = cell.sample(&grid.u10_mps);
                let v_mps = cell.sample(&grid.v10_mps);
                if u_mps.is_finite() && v_mps.is_finite() {
                    samples.push(WindBarbSample {
                        lat,
                        lon,
                        u_mps,
                        v_mps,
                    });
                }
            }
        }
    }
    samples
}

// Edge numbers run counterclockwise from south. Opposite edges differ by
// two, so a crossing in the neighbouring cell has index edge ^ 2.
const SOUTH: u8 = 0;
const EAST: u8 = 1;
const NORTH: u8 = 2;
const WEST: u8 = 3;

#[inline]
fn crossings(a: f32, b: f32, c: f32, d: f32, level: f32) -> u8 {
    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return 0;
    }
    let corners = (a >= level) as u8
        | ((b >= level) as u8) << 1
        | ((c >= level) as u8) << 2
        | ((d >= level) as u8) << 3;
    // Adjacent corners on opposite sides mark the crossed edges.
    (corners ^ (corners >> 1 | corners << 3)) & 15
}

struct March<'a> {
    grid: &'a MesoGrid2D,
    data: &'a [f32],
    level: f32,
    edges: Vec<u8>,
}

impl March<'_> {
    fn point(&self, k: usize, edge: u8) -> (f64, f64) {
        let nx = self.grid.nx;
        // Always interpolate west to east or south to north, so the two
        // representations of a shared edge produce bit-identical endpoints.
        let (a, b) = match edge {
            SOUTH => (k, k + 1),
            EAST => (k + 1, k + nx + 1),
            NORTH => (k + nx, k + nx + 1),
            WEST => (k, k + nx),
            _ => unreachable!(),
        };
        let v = self.data[a] as f64;
        let t = (self.level as f64 - v) / (self.data[b] as f64 - v);
        let lat = self.grid.lats[a] as f64;
        let lon = self.grid.lons[a] as f64;
        (
            lat + t * (self.grid.lats[b] as f64 - lat),
            lon + t * lon_delta(self.grid.lons[b] as f64 - lon),
        )
    }

    fn neighbour(&self, k: usize, edge: u8) -> usize {
        // Last row and column are empty sentinels. Underflow at the south
        // or west boundary is handled by the checked lookup in trace.
        match edge {
            SOUTH => k.wrapping_sub(self.grid.nx),
            EAST => k + 1,
            NORTH => k + self.grid.nx,
            WEST => k.wrapping_sub(1),
            _ => unreachable!(),
        }
    }

    fn trace(&mut self, mut k: usize, mut entry: u8, points: &mut Vec<(f64, f64)>) {
        let nx = self.grid.nx;
        while let Some(&mask) = self.edges.get(k) {
            if mask & (1 << entry) == 0 {
                break;
            }
            let exit = if mask == 15 {
                // Asymptotic decider for a bilinear saddle. Preserve the
                // second branch for a later traversal of the same cell.
                let f = |i: usize| self.data[i] as f64 - self.level as f64;
                let q = f(k) * f(k + nx + 1) - f(k + 1) * f(k + nx);
                entry ^ if q >= 0.0 { 1 } else { 3 }
            } else {
                (mask ^ (1 << entry)).trailing_zeros() as u8
            };
            self.edges[k] ^= (1 << entry) | (1 << exit);
            let point = self.point(k, exit);
            if points.last() != Some(&point) {
                points.push(point);
            }
            k = self.neighbour(k, exit);
            entry = exit ^ 2;
        }
    }
}

/// Extract geographic isolines at multiples of a positive interval. For very
/// fine intervals use an integer multiple of the step to stay within 64 levels.
/// Stop after 32K points at a complete polyline boundary on noisy fields.
pub fn extract_meso_contours(
    grid: &MesoGrid2D,
    field: MesoField,
    step: f32,
) -> Vec<ContourPolyline> {
    const BLOCK: usize = 8;
    const MAX_LEVELS: usize = 64;
    const MAX_POINTS: usize = 32_768;
    let mut lines = Vec::new();
    let Some(len) = grid_len(grid) else {
        return lines;
    };
    let data = grid.field_slice(field);
    if !step.is_finite() || step <= 0.0 || data.len() < len {
        return lines;
    }

    // Include the shared rim of vertices in each block's finite range.
    let nx = grid.nx;
    let mut blocks = Vec::new();
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    for y in (0..grid.ny - 1).step_by(BLOCK) {
        let y1 = (y + BLOCK).min(grid.ny - 1);
        for x in (0..nx - 1).step_by(BLOCK) {
            let x1 = (x + BLOCK).min(nx - 1);
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for j in y..=y1 {
                for &v in &data[j * nx + x..=j * nx + x1] {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            min = min.min(lo);
            max = max.max(hi);
            if lo < hi {
                blocks.push((x, x1, y, y1, lo, hi));
            }
        }
    }
    if min >= max {
        return lines;
    }

    let step = step as f64;
    let stride = ((max as f64 - min as f64) / (step * MAX_LEVELS as f64))
        .ceil()
        .max(1.0);
    let interval = stride * step;
    let first = (min as f64 / interval).floor() + 1.0;
    let mut march = March {
        grid,
        data,
        level: 0.0,
        edges: vec![0; len],
    };
    let mut active = Vec::new();
    let mut total = 0;
    for n in 0..MAX_LEVELS {
        let level = ((first + n as f64) * interval) as f32;
        if level > max {
            break;
        }
        if level <= min || (n > 0 && level == march.level) {
            continue;
        }
        march.level = level;
        for &(x, x1, y, y1, lo, hi) in &blocks {
            if level <= lo || level > hi {
                continue;
            }
            for j in y..y1 {
                for k in j * nx + x..j * nx + x1 {
                    let mask =
                        crossings(data[k], data[k + 1], data[k + nx + 1], data[k + nx], level);
                    if mask != 0 {
                        march.edges[k] = mask;
                        active.push(k);
                    }
                }
            }
        }

        // Following both directions joins open paths even when the first
        // visited cell is in the middle. A closed loop consumes both sides.
        for k in active.drain(..) {
            while march.edges[k] != 0 {
                let edge = march.edges[k].trailing_zeros() as u8;
                let mut points = Vec::with_capacity(8);
                points.push(march.point(k, edge));
                march.trace(k, edge, &mut points);
                let other = march.neighbour(k, edge);
                if march
                    .edges
                    .get(other)
                    .is_some_and(|m| m & (1 << (edge ^ 2)) != 0)
                {
                    points.reverse();
                    march.trace(other, edge ^ 2, &mut points);
                }
                if points.len() > 1 {
                    total += points.len();
                    lines.push(ContourPolyline { level, points });
                    if total >= MAX_POINTS {
                        return lines;
                    }
                }
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize) -> MesoGrid2D {
        let n = nx * ny;
        MesoGrid2D {
            id: 1,
            nx,
            ny,
            dx_m: 1000.0,
            timestamp_utc: chrono::DateTime::UNIX_EPOCH,
            source_label: "synthetic".into(),
            lats: (0..n)
                .map(|k| 33.0 + 4.0 * (k / nx) as f32 / (ny - 1) as f32)
                .collect(),
            lons: (0..n)
                .map(|k| -102.0 + 4.0 * (k % nx) as f32 / (nx - 1) as f32)
                .collect(),
            lat_min: 33.0,
            lat_max: 37.0,
            lon_min: -102.0,
            lon_max: -98.0,
            u10_mps: vec![8.0; n],
            v10_mps: vec![-3.0; n],
            u500_mps: vec![],
            v500_mps: vec![],
            refl_comp_dbz: vec![],
            sbcape: vec![1000.0; n],
            mlcape: vec![],
            cape03: vec![],
            sbcin: vec![],
            srh01: vec![],
            srh03: vec![],
            shear06_kt: vec![],
            stp: vec![],
            ehi: vec![],
            uh25: vec![],
            t2_f: vec![],
            td2_f: vec![],
            rh2m: vec![],
            mslp_hpa: vec![1012.0; n],
            wind10_kt: vec![],
            vort500: vec![],
        }
    }

    fn camera(zoom: f64) -> MercatorCamera {
        MercatorCamera {
            center_lat: 35.0,
            center_lon: -100.0,
            zoom,
        }
    }

    #[test]
    fn curved_grid_round_trip_and_outside_edges() {
        let mut g = grid(320, 231);
        for (lat, lon) in g.lats.iter_mut().zip(&mut g.lons) {
            let (x, y) = (*lon + 100.0, *lat - 35.0);
            *lat += 0.07 * x * x - 0.08 * x;
            *lon += 0.06 * x * y + 0.04 * y;
        }
        let lookup = MesoGridLookup::new(&g).unwrap();
        let start = Instant::now();
        let mut count = 0;
        for j in 0..g.ny - 1 {
            for i in 0..g.nx - 1 {
                let k = j * g.nx + i;
                let u = if i == 0 {
                    0.0
                } else if i == g.nx - 2 {
                    1.0
                } else {
                    0.273
                };
                let v = if j == 0 {
                    0.0
                } else if j == g.ny - 2 {
                    1.0
                } else {
                    0.859
                };
                let forward = |values: &[f32]| {
                    let row = |k: usize| values[k] as f64 * (1.0 - u) + values[k + 1] as f64 * u;
                    row(k) * (1.0 - v) + row(k + g.nx) * v
                };
                let (fi, fj) = lookup
                    .fractional_ij(forward(&g.lats), forward(&g.lons))
                    .unwrap();
                assert!((fi - i as f64 - u).abs() < 1e-4 && (fj - j as f64 - v).abs() < 1e-4);
                count += 1;
            }
        }
        eprintln!(
            "Curved grid round trip including forward interpolation: {:?} per query",
            start.elapsed() / count
        );
        for k in [0, 130, 319] {
            assert!(
                lookup
                    .fractional_ij(g.lats[k] as f64 - 1e-6, g.lons[k] as f64)
                    .is_none()
            );
        }
        assert!(lookup.fractional_ij(f64::NAN, -100.0).is_none());
    }

    #[test]
    fn pixel_centres_interpolate_values_before_shading_and_scale_alpha() {
        let mut g = grid(2, 2);
        g.sbcape = vec![250.0, 750.0, 1250.0, 4250.0];
        let cam = MercatorCamera {
            center_lat: 36.0,
            center_lon: -101.0,
            zoom: 5.0,
        };
        let mut rgba = vec![255; 151 * 151 * 4];
        let us = render_meso_mercator_cpu(&g, MesoField::SbCape, &cam, 151, 151, 0.5, &mut rgba);
        assert!(us.is_finite() && us >= 0.0);
        for y in 0..151 {
            for x in 0..151 {
                let (lat, lon) =
                    cam.screen_to_lat_lon(x as f64 + 0.5, y as f64 + 0.5, 151.0, 151.0);
                let (u, v) = ((lon + 102.0) / 4.0, (lat - 33.0) / 4.0);
                let k = (y * 151 + x) * 4;
                if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                    let value = (250.0 + 500.0 * u + 1000.0 * v + 2500.0 * u * v) as f32;
                    let mut expected = sample_meso_color(MesoField::SbCape, value);
                    expected[3] = (expected[3] as f32 * 0.5).round() as u8;
                    assert_eq!(rgba[k..k + 4], expected, "at ({x}, {y})");
                } else {
                    assert_eq!(&rgba[k..k + 4], &[0; 4]);
                }
            }
        }
        let center = 4 * (75 * 151 + 75);
        let mut expected = sample_meso_color(MesoField::SbCape, 1593.75);
        expected[3] = (expected[3] as f32 * 0.5).round() as u8;
        assert_eq!(&rgba[center..center + 4], &expected);
    }

    #[test]
    fn all_field_ramps_match_sampler_across_cutoffs_and_dryline() {
        let mut g = grid(2, 2);
        // At zoom 10 the two columns are exactly 4096 pixels apart.
        // Sweep from half a span below lo to half a span above hi.
        let camera = MercatorCamera {
            center_lat: 0.0,
            center_lon: 0.0,
            zoom: 10.0,
        };
        g.lats = vec![-1.0, -1.0, 1.0, 1.0];
        g.lons = vec![-2.8125, 2.8125, -2.8125, 2.8125];
        g.lat_min = -1.0;
        g.lat_max = 1.0;
        g.lon_min = -2.8125;
        g.lon_max = 2.8125;
        let ramp = |field: MesoField| {
            let (lo, hi) = field.range();
            let half = (hi - lo) * 0.5;
            [lo - half, hi + half].repeat(2)
        };
        g.sbcape = ramp(MesoField::SbCape);
        g.mlcape = ramp(MesoField::MlCape);
        g.cape03 = ramp(MesoField::Cape03);
        g.sbcin = ramp(MesoField::SbCin);
        g.srh01 = ramp(MesoField::Srh01);
        g.srh03 = ramp(MesoField::Srh03);
        g.shear06_kt = ramp(MesoField::Shear06);
        g.stp = ramp(MesoField::Stp);
        g.ehi = ramp(MesoField::Ehi);
        g.uh25 = ramp(MesoField::Uh25);
        g.t2_f = ramp(MesoField::Temp2m);
        g.td2_f = ramp(MesoField::Dewpoint2m);
        g.rh2m = ramp(MesoField::Rh2m);
        g.mslp_hpa = ramp(MesoField::Mslp);
        g.wind10_kt = ramp(MesoField::Wind10m);
        g.vort500 = ramp(MesoField::RelVort500);
        let mut rgba = Vec::new();
        for &field in MesoField::ALL {
            let (lo, hi) = field.range();
            render_meso_mercator_cpu(&g, field, &camera, 4095, 1, 1.0, &mut rgba);
            assert_eq!(rgba.len(), 4095 * 4);
            for (x, pixel) in rgba.chunks_exact(4).enumerate() {
                let value = lo + (hi - lo) * ((x as f32 - 1023.0) / 2048.0);
                assert_eq!(
                    pixel,
                    sample_meso_color(field, value),
                    "{field:?} at {value}"
                );
                if field == MesoField::Dewpoint2m {
                    assert_ne!(pixel[3], 0, "dryline gap at {value} F");
                }
            }
        }
    }

    #[test]
    fn field_cutoffs_missing_data_and_empty_frames() {
        let mut g = grid(3, 3);
        let mut rgba = vec![255; 12];
        for (field, value) in [
            (MesoField::SbCape, 249.99),
            (MesoField::SbCape, 250.0),
            (MesoField::SbCape, 6000.0),
            (MesoField::SbCape, f32::NAN),
            (MesoField::Dewpoint2m, 10.0),
            (MesoField::Dewpoint2m, 39.5),
            (MesoField::Dewpoint2m, 40.0),
            (MesoField::Mslp, 950.0),
            (MesoField::SbCin, -400.0),
            (MesoField::SbCin, -15.0),
            (MesoField::SbCin, -14.99),
        ] {
            g.sbcape.fill(value);
            g.td2_f = vec![value; 9];
            g.mslp_hpa.fill(value);
            g.sbcin = vec![value; 9];
            render_meso_mercator_cpu(&g, field, &camera(6.0), 1, 1, 1.0, &mut rgba);
            assert_eq!(rgba, sample_meso_color(field, value));
        }
        for (field, opacity) in [(MesoField::Mslp, 0.0), (MesoField::MlCape, 1.0)] {
            rgba.fill(255);
            render_meso_mercator_cpu(&g, field, &camera(6.0), 1, 1, opacity, &mut rgba);
            assert_eq!(rgba, [0; 4]);
        }
        render_meso_mercator_cpu(&g, MesoField::Mslp, &camera(6.0), 0, 1, 1.0, &mut rgba);
        assert!(rgba.is_empty());
    }

    #[test]
    fn gaussian_cape_hill_and_pressure_low_make_closed_circles() {
        let mut g = grid(320, 320);
        for k in 0..g.sbcape.len() {
            let r2 = (g.lons[k] + 100.0).powi(2) + (g.lats[k] - 35.0).powi(2);
            let bell = (-r2).exp();
            g.sbcape[k] = 4000.0 * bell;
            g.mslp_hpa[k] = 1016.0 - 24.0 * bell;
        }
        for (field, count) in [(MesoField::SbCape, 7), (MesoField::Mslp, 11)] {
            let start = Instant::now();
            let lines = extract_meso_contours(&g, field, field.default_contour_step());
            eprintln!("{field:?} 320x320: {:?}", start.elapsed());
            assert_eq!(lines.len(), count);
            for (n, line) in lines.iter().enumerate() {
                let fraction = if field == MesoField::SbCape {
                    assert_eq!(line.level, 500.0 * (n + 1) as f32);
                    line.level / 4000.0
                } else {
                    assert_eq!(line.level, 994.0 + 2.0 * n as f32);
                    (1016.0 - line.level) / 24.0
                };
                let radius = (-fraction.ln()).sqrt() as f64;
                assert!(line.points.len() > 100);
                assert_eq!(line.points.first(), line.points.last());
                for pair in line.points.windows(2) {
                    let (lat, lon) = pair[0];
                    assert!(((lat - 35.0).hypot(lon + 100.0) - radius).abs() < 0.001);
                    let distance = (lat - pair[1].0).hypot(lon - pair[1].1);
                    assert!(distance > 0.0 && distance < 0.019);
                }
            }
        }
    }

    #[test]
    fn contours_cross_block_boundaries_and_stop_at_missing_cells() {
        let mut g = grid(17, 21);
        for (v, lon) in g.sbcape.iter_mut().zip(&g.lons) {
            *v = (*lon + 100.0) * 4.0;
        }
        g.sbcape[10 * 17 + 8] = f32::NAN;
        let lines = extract_meso_contours(&g, MesoField::SbCape, 5.0);
        assert_eq!(
            lines.iter().map(|l| l.level).collect::<Vec<_>>(),
            [-5.0, 0.0, 0.0, 5.0]
        );
        for line in lines {
            assert_eq!(line.points.len(), if line.level == 0.0 { 10 } else { 21 });
            assert!(
                line.points
                    .iter()
                    .all(|&(_, lon)| lon == -100.0 + line.level as f64 / 4.0)
            );
        }
        for step in [0.0, -2.0, f32::NAN, f32::INFINITY] {
            assert!(extract_meso_contours(&g, MesoField::SbCape, step).is_empty());
        }
        // The missing vertex splits several levels into two separate lines.
        let mut fine = extract_meso_contours(&g, MesoField::SbCape, 1e-15);
        fine.dedup_by_key(|line| line.level);
        assert_eq!(fine.len(), 64);
        assert_eq!(fine.first().unwrap().level, -7.75);
        assert_eq!(fine.last().unwrap().level, 8.0);
    }

    #[test]
    fn noisy_grid_stops_only_between_complete_contours() {
        let mut g = grid(320, 320);
        for (k, v) in g.sbcape.iter_mut().enumerate() {
            *v = if (k / g.nx + k % g.nx).is_multiple_of(2) {
                750.0
            } else {
                0.0
            };
        }
        let start = Instant::now();
        let lines = extract_meso_contours(&g, MesoField::SbCape, 500.0);
        eprintln!("Checkerboard 320x320: {:?}", start.elapsed());
        let total: usize = lines.iter().map(|line| line.points.len()).sum();
        assert!((32_768..32_773).contains(&total));
        for line in lines {
            let first = line.points[0];
            let last = *line.points.last().unwrap();
            let boundary = |(lat, lon)| lat == 33.0 || lat == 37.0 || lon == -102.0 || lon == -98.0;
            assert!(first == last || (boundary(first) && boundary(last)));
        }
    }

    #[test]
    fn saddles_keep_both_branches_and_change_pairing() {
        let mut g = grid(2, 2);
        for high in [0.5, 2.0] {
            g.sbcape = vec![high, -1.0, -1.0, high];
            let lines = extract_meso_contours(&g, MesoField::SbCape, 5.0);
            assert_eq!(lines.len(), 2);
            assert!(lines.iter().all(|l| l.points.len() == 2 && l.level == 0.0));
            let pair = &lines[0].points;
            assert_eq!(pair[0].0, 33.0);
            assert_eq!(pair[1].1, if high > 1.0 { -98.0 } else { -102.0 });
        }
    }

    #[test]
    fn projected_wind_spacing_and_zoom_adapt_to_curved_grid() {
        let mut g = grid(65, 49);
        for k in 0..g.lats.len() {
            g.lats[k] += 0.08 * (g.lons[k] + 100.0).powi(2);
            g.u10_mps[k] = (g.lons[k] + 100.0) * 3.0;
            g.v10_mps[k] = (g.lats[k] - 35.0) * 2.0;
        }
        let mut previous = 0;
        for zoom in [5.0, 6.0, 7.0, 8.0] {
            let cam = camera(zoom);
            let samples = sample_wind_barbs(&g, &cam, 640.0, 480.0, 40.0);
            assert!(samples.len() > previous);
            previous = samples.len();
            let mut positions = Vec::new();
            for s in samples {
                assert!((s.u_mps as f64 - (s.lon + 100.0) * 3.0).abs() < 1e-5);
                assert!((s.v_mps as f64 - (s.lat - 35.0) * 2.0).abs() < 1e-5);
                let (x, y) = cam.lat_lon_to_screen(s.lat, s.lon, 640.0, 480.0);
                assert!((0.0..640.0).contains(&x) && (0.0..480.0).contains(&y));
                for &(px, py) in &positions {
                    assert!(f32::hypot(x - px, y - py) >= 39.999);
                }
                positions.push((x, y));
            }
        }
        assert_eq!(previous, 16 * 12);
        assert!(sample_wind_barbs(&g, &camera(8.0), 640.0, 480.0, 0.0).is_empty());
        g.v10_mps.fill(f32::NAN);
        assert!(sample_wind_barbs(&g, &camera(8.0), 640.0, 480.0, 40.0).is_empty());
    }
}
