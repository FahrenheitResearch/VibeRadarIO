//! Trace surface boundaries on a south-to-north, west-to-east mesoanalysis grid.

use rayon::prelude::*;
use rs_core::MesoGrid2D;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundaryKind {
    Dryline,
    OutflowBoundary,
    ColdFront,
    ConvergenceLine,
}

impl BoundaryKind {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Dryline => "DL",
            Self::OutflowBoundary => "OFB",
            Self::ColdFront => "CF",
            Self::ConvergenceLine => "CONV",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Dryline => "Dryline",
            Self::OutflowBoundary => "Outflow Boundary",
            Self::ColdFront => "Cold Front",
            Self::ConvergenceLine => "Convergence Line",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MesoscaleBoundary {
    pub kind: BoundaryKind,
    /// Ordered (latitude, longitude) in degrees. The moist or warm side is on the right.
    pub points_lat_lon: Vec<(f64, f64)>,
    /// Peak Td or T gradient (°F/100 km), convergence (10⁻⁴/s), or MFC (g/kg/h).
    pub peak_strength: f32,
    pub length_km: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct BoundaryDetectConfig {
    pub min_length_km: f32,
    pub max_boundaries: usize,
    pub smooth_passes: usize,
}

impl Default for BoundaryDetectConfig {
    fn default() -> Self {
        Self {
            min_length_km: 25.0,
            max_boundaries: 12,
            smooth_passes: 2,
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Vec2(f32, f32);

impl std::ops::Sub for Vec2 {
    type Output = Self;

    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
}

impl Vec2 {
    fn dot(self, b: Self) -> f32 {
        self.0 * b.0 + self.1 * b.1
    }

    fn norm(self) -> f32 {
        self.dot(self).sqrt()
    }

    fn scale(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s)
    }

    fn left(self) -> Self {
        Self(-self.1, self.0)
    }

    fn mix(self, b: Self, t: f32) -> Self {
        self - (self - b).scale(t)
    }

    fn grid_step(self, nx: usize) -> isize {
        self.0.round() as isize + nx as isize * self.1.round() as isize
    }
}

// Separable binomial Gaussian. Replicate endpoints; leave missing observations
// missing so a hole in station coverage cannot act like a thermodynamic step.
fn gaussian(src: &[f32], nx: usize, tmp: &mut [f32]) -> Vec<f32> {
    let n = tmp.len();
    if src.len() != n {
        return vec![f32::NAN; n];
    }
    let kernel = |a: f32, b: f32, c: f32| (a + 2.0 * b + c) * 0.25;
    for (row, out) in src.chunks_exact(nx).zip(tmp.chunks_exact_mut(nx)) {
        out[0] = kernel(row[0], row[0], row[1]);
        for (v, w) in out[1..].iter_mut().zip(row.windows(3)) {
            *v = kernel(w[0], w[1], w[2]);
        }
        out[nx - 1] = kernel(row[nx - 2], row[nx - 1], row[nx - 1]);
    }
    let mut result = Vec::with_capacity(n);
    for y in (0..n).step_by(nx) {
        let a = &tmp[y.saturating_sub(nx)..][..nx];
        let b = &tmp[y..][..nx];
        let c = &tmp[(y + nx).min(n - nx)..][..nx];
        result.extend((0..nx).map(|x| kernel(a[x], b[x], c[x])));
    }
    result
}

fn difference(f: &[f32], i: usize, nx: usize) -> Vec2 {
    Vec2(f[i + 1] - f[i - 1], f[i + nx] - f[i - nx])
}

struct Surface {
    nx: usize,
    t: Vec<f32>,
    td: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    thermal: Vec<f32>,
    moisture: Vec<f32>,
    convergence: Vec<f32>,
    mfc: Vec<f32>,
    frontogenesis: Vec<f32>,
}

// Strong seed thresholds in MesoGrid2D display units. Supporting pixels
// may fall to 65% of these levels along a connected ridge.
const DEWPOINT_GRADIENT: f32 = 14.0;
const THERMAL_GRADIENT: f32 = 12.0;
const FRONTOGENESIS: f32 = 3.0;
const OUTFLOW_CONVERGENCE: f32 = 1.8;
const CONVERGENCE: f32 = 1.5;
const MFC: f32 = 2.5;
const LOW: f32 = 0.65;

impl Surface {
    fn new(grid: &MesoGrid2D) -> Self {
        let nx = grid.nx;
        let n = nx * grid.ny;
        let mut tmp = vec![0.0; n];
        let mut filter = |f: &[f32]| gaussian(f, nx, &mut tmp);
        let t = filter(&grid.t2_f);
        let td = filter(&grid.td2_f);
        let u = filter(&grid.u10_mps);
        let v = filter(&grid.v10_mps);
        let mfc = filter(&grid.mfc);
        let frontogenesis = filter(&grid.frontogenesis);
        let mut thermal = vec![0.0; n];
        let mut moisture = vec![0.0; n];
        let mut convergence = tmp;
        let grad_scale = 50_000.0 / grid.dx_m;
        let conv_scale = -5_000.0 / grid.dx_m;
        for y in 1..grid.ny - 1 {
            for i in y * nx + 1..(y + 1) * nx - 1 {
                thermal[i] = difference(&t, i, nx).norm() * grad_scale;
                moisture[i] = difference(&td, i, nx).norm() * grad_scale;
                convergence[i] = ((u[i + 1] - u[i - 1]) + (v[i + nx] - v[i - nx])) * conv_scale;
            }
        }
        Self {
            nx,
            t,
            td,
            u,
            v,
            thermal,
            moisture,
            convergence,
            mfc,
            frontogenesis,
        }
    }

    fn frontal_shift(&self, i: usize, dt: Vec2) -> bool {
        let normal = dt.scale(1.0 / dt.norm());
        let wind = |offset: Vec2| {
            let j = i.wrapping_add_signed(offset.grid_step(self.nx));
            Vec2(self.u[j], self.v[j])
        };
        // Sample two cells into each air mass, beyond the difference stencil.
        let warm = wind(normal.scale(2.0));
        let cold = wind(normal.scale(-2.0));
        // Expanding cold pools can also have strong frontogenesis. Look for
        // opposing inflow and lateral spreading just behind the gust front.
        if self.convergence[i] >= OUTFLOW_CONVERGENCE
            && warm.dot(normal) < 0.0
            && cold.dot(normal) > 0.0
        {
            let along = normal.left();
            let a = wind((along - normal).scale(1.4));
            let b = wind((along.scale(-1.0) - normal).scale(1.4));
            if (a - b).dot(along) > 0.0 {
                return false;
            }
        }
        // At least a 30-degree turn in measurable wind, not just a speed change.
        warm.norm() >= 1.0
            && cold.norm() >= 1.0
            && warm.dot(cold) <= 0.866_025_4 * warm.norm() * cold.norm()
    }

    fn ridge(&self, i: usize) -> Option<Ridge> {
        use BoundaryKind::*;
        let td = self.moisture[i];
        let t = self.thermal[i];
        let c = self.convergence[i];
        let m = self.mfc[i];
        let f = self.frontogenesis[i];
        if !(td >= DEWPOINT_GRADIENT * LOW
            || c >= CONVERGENCE * LOW
            || m >= MFC * LOW
            || (t >= THERMAL_GRADIENT * LOW && f >= FRONTOGENESIS * LOW))
        {
            return None;
        }
        let dt = difference(&self.t, i, self.nx);
        let dew = difference(&self.td, i, self.nx);
        let dry = td >= DEWPOINT_GRADIENT * LOW && td > 1.3 * t && {
            let step = dew.scale(2.0 / dew.norm()).grid_step(self.nx);
            self.td[i.wrapping_add_signed(step)] >= 48.0
        };
        // Give full signatures priority over weaker extensions. A directional
        // shift plus frontogenesis distinguishes a front from a gust line.
        let classify = |k: f32| {
            if dry && td >= DEWPOINT_GRADIENT * k {
                Some(Dryline)
            } else if t >= THERMAL_GRADIENT * k
                && f >= FRONTOGENESIS * k
                && self.frontal_shift(i, dt)
            {
                Some(ColdFront)
            } else if c >= OUTFLOW_CONVERGENCE * k
                && (t >= THERMAL_GRADIENT * k || f >= FRONTOGENESIS * k)
            {
                Some(OutflowBoundary)
            } else if c >= CONVERGENCE * k || m >= MFC * k {
                Some(ConvergenceLine)
            } else {
                None
            }
        };
        let strong = classify(1.0);
        let kind = strong.or_else(|| classify(LOW))?;
        let (field, normal, side) = match kind {
            Dryline => (&self.moisture, dew, dew),
            ColdFront => (&self.thermal, dt, dt),
            OutflowBoundary if t >= THERMAL_GRADIENT * LOW => (&self.convergence, dt, dt),
            _ => {
                // Compare relative to each diagnostic's strong threshold.
                let field = if kind == ConvergenceLine
                    && m.is_finite()
                    && (!c.is_finite() || m / MFC > c / CONVERGENCE)
                {
                    &self.mfc
                } else {
                    &self.convergence
                };
                let side = if t > 0.0 {
                    dt
                } else if td > 0.0 {
                    dew
                } else {
                    Vec2::default()
                };
                (field, curvature_normal(field, i, self.nx), side)
            }
        };
        let (normal, offset) = suppress(field, i, self.nx, normal)?;
        Some(Ridge {
            i,
            kind,
            strong: strong.is_some(),
            strength: field[i],
            normal,
            side,
            offset,
        })
    }
}

// For a scalar forcing maximum the gradient vanishes. Use the eigenvector of
// its Hessian with the most negative curvature as the cross-ridge direction.
fn curvature_normal(a: &[f32], i: usize, nx: usize) -> Vec2 {
    let xx = a[i - 1] + a[i + 1] - 2.0 * a[i];
    let yy = a[i - nx] + a[i + nx] - 2.0 * a[i];
    let xy = (a[i + nx + 1] - a[i + nx - 1] - a[i - nx + 1] + a[i - nx - 1]) * 0.25;
    let lambda = 0.5 * (xx + yy - Vec2(xx - yy, 2.0 * xy).norm());
    if lambda >= 0.0 {
        Vec2::default()
    } else if xx <= yy {
        Vec2(yy - lambda, -xy)
    } else {
        Vec2(-xy, xx - lambda)
    }
}

// Interpolate the two samples on the normal, breaking ties on a two-cell
// plateau consistently. Fit a parabola for sub-cell geographic positioning.
fn suppress(a: &[f32], i: usize, nx: usize, n: Vec2) -> Option<(Vec2, Vec2)> {
    let (major, minor, d, e) = if n.0.abs() >= n.1.abs() {
        (n.0, n.1, 1, nx)
    } else {
        (n.1, n.0, nx, 1)
    };
    if major == 0.0 || !a[i].is_finite() {
        return None;
    }
    let ratio = minor / major;
    let interpolate = |j, k| a[j] + ratio.abs() * (a[k] - a[j]);
    let (p, q) = if ratio >= 0.0 {
        (i - d - e, i + d + e)
    } else {
        (i - d + e, i + d - e)
    };
    let lo = interpolate(i - d, p);
    let hi = interpolate(i + d, q);
    if a[i] > lo && a[i] >= hi {
        let shift = 0.5 * (hi - lo) / ((a[i] - lo) + (a[i] - hi));
        Some((n.scale(1.0 / n.norm()), n.scale(shift / major)))
    } else {
        None
    }
}

struct Ridge {
    i: usize,
    kind: BoundaryKind,
    strong: bool,
    strength: f32,
    normal: Vec2,
    side: Vec2,
    offset: Vec2,
}

const EMPTY: usize = usize::MAX;

fn cell(i: usize, nx: usize) -> Vec2 {
    Vec2((i % nx) as f32, (i / nx) as f32)
}

// Walk both ways from a strong seed. Prefer tangent continuity over scan
// order at corners and junctions. Weak pixels can extend but never seed a line.
fn extend(
    line: &mut Vec<usize>,
    ridges: &[Ridge],
    available: &mut [usize],
    nx: usize,
    mut direction: Vec2,
) {
    while let Some(&id) = line.last() {
        let here = &ridges[id];
        let mut best = EMPTY;
        let mut score = 0.0;
        for (y, row) in [here.i - nx, here.i, here.i + nx].into_iter().enumerate() {
            for (x, &next) in available[row - 1..=row + 1].iter().enumerate() {
                if next == EMPTY || ridges[next].kind != here.kind {
                    continue;
                }
                let delta = Vec2(x as f32 - 1.0, y as f32 - 1.0);
                let step = delta.scale(1.0 / delta.norm());
                let forward = direction.dot(step);
                let alignment = ridges[next].normal.left().dot(step).abs();
                if forward > 0.45 && alignment > 0.45 && forward + alignment > score {
                    score = forward + alignment;
                    best = next;
                }
            }
        }
        if best == EMPTY {
            break;
        }
        let next = &ridges[best];
        let tangent = next.normal.left();
        direction = tangent.scale(tangent.dot(direction).signum());
        available[next.i] = EMPTY;
        line.push(best);
    }
}

fn chaikin(points: &[Vec2], closed: bool) -> Vec<Vec2> {
    let mut out = Vec::with_capacity(2 * points.len());
    if !closed {
        out.push(points[0]);
    }
    for w in points.windows(2) {
        out.push(w[0].mix(w[1], 0.25));
        out.push(w[0].mix(w[1], 0.75));
    }
    out.push(if closed {
        out[0]
    } else {
        points[points.len() - 1]
    });
    out
}

// Iterative Douglas-Peucker also handles a closed ring (initial zero-length chord).
fn simplify(points: &mut Vec<Vec2>, tolerance_km: f32) {
    let last = points.len() - 1;
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[last] = true;
    let mut stack = vec![(0, last)];
    while let Some((a, b)) = stack.pop() {
        let chord = points[b] - points[a];
        let denom = chord.dot(chord).max(f32::MIN_POSITIVE);
        let mut max_sq = tolerance_km * tolerance_km;
        let mut split = None;
        for (k, &p) in points[a + 1..b].iter().enumerate() {
            let delta = p - points[a];
            let residual = delta - chord.scale((delta.dot(chord) / denom).clamp(0.0, 1.0));
            let sq = residual.dot(residual);
            if sq > max_sq {
                max_sq = sq;
                split = Some(a + 1 + k);
            }
        }
        if let Some(k) = split {
            keep[k] = true;
            stack.extend([(a, k), (k, b)]);
        }
    }
    let mut flags = keep.into_iter();
    points.retain(|_| flags.next().unwrap());
}

fn interpolate(field: &[f32], nx: usize, r: &Ridge) -> f64 {
    let Vec2(x, y) = r.offset;
    let i = r.i;
    let j = if x < 0.0 { i - 1 } else { i + 1 };
    let k = if y < 0.0 { i - nx } else { i + nx };
    let l = if y < 0.0 { j - nx } else { j + nx };
    let mix = |a: usize, b: usize| {
        f64::from(field[a]) + f64::from(x.abs()) * (f64::from(field[b]) - f64::from(field[a]))
    };
    let lo = mix(i, j);
    lo + f64::from(y.abs()) * (mix(k, l) - lo)
}

fn polyline(
    line: &[usize],
    ridges: &[Ridge],
    grid: &MesoGrid2D,
    cfg: BoundaryDetectConfig,
) -> Option<MesoscaleBoundary> {
    let first = &ridges[line[0]];
    let last = &ridges[line[line.len() - 1]];
    let closed = line.len() >= 6 && (cell(first.i, grid.nx) - cell(last.i, grid.nx)).norm() < 1.5;
    // Work in local kilometres so simplification respects the actual lat/lon
    // mesh, including rotation and curvature of projected model grids.
    let lat0 = f64::from(grid.lats[first.i]);
    let lon0 = f64::from(grid.lons[first.i]);
    let lat_scale = 6371.0_f64.to_radians();
    let lon_scale = lat_scale * lat0.to_radians().cos();
    let mut points = Vec::with_capacity(line.len() + 1);
    let mut vote = 0.0;
    let mut peak = 0.0_f32;
    let mut previous = first.i;
    for &id in line {
        let r = &ridges[id];
        let lat = interpolate(&grid.lats, grid.nx, r);
        let lon = interpolate(&grid.lons, grid.nx, r);
        if !lat.is_finite() || !lon.is_finite() {
            return None;
        }
        points.push(Vec2(
            ((lon - lon0) * lon_scale) as f32,
            ((lat - lat0) * lat_scale) as f32,
        ));
        peak = peak.max(r.strength);
        let step = cell(r.i, grid.nx) - cell(previous, grid.nx);
        // A northbound line has east on its right.
        vote += step.dot(r.side.left());
        previous = r.i;
    }
    if vote < 0.0 {
        points.reverse();
    }
    if closed {
        points.push(points[0]);
    }
    // Neither corner cutting nor simplification can lengthen the chain.
    let raw_length: f32 = points.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
    if raw_length < cfg.min_length_km {
        return None;
    }
    for _ in 0..cfg.smooth_passes {
        // Stop subdividing once every edge is far below the 2 km tolerance.
        if points.windows(2).all(|w| (w[1] - w[0]).norm() < 0.1) {
            break;
        }
        points = chaikin(&points, closed);
    }
    simplify(&mut points, 2.0);
    let length_km: f32 = points.windows(2).map(|w| (w[1] - w[0]).norm()).sum();
    if length_km < cfg.min_length_km || length_km <= 0.0 {
        return None;
    }
    Some(MesoscaleBoundary {
        kind: first.kind,
        points_lat_lon: points
            .into_iter()
            .map(|Vec2(x, y)| {
                (
                    lat0 + f64::from(y) / lat_scale,
                    lon0 + f64::from(x) / lon_scale,
                )
            })
            .collect(),
        peak_strength: peak,
        length_km,
    })
}

/// Trace the strongest coherent surface ridges, ranked by peak strength × length.
/// A two-cell margin is reserved for derivatives and cross-boundary sampling.
pub fn detect_mesoscale_boundaries(
    grid: &MesoGrid2D,
    cfg: BoundaryDetectConfig,
) -> Vec<MesoscaleBoundary> {
    let (nx, ny) = (grid.nx, grid.ny);
    let Some(n) = nx.checked_mul(ny) else {
        return Vec::new();
    };
    if nx < 5
        || ny < 5
        || cfg.max_boundaries == 0
        || !grid.dx_m.is_finite()
        || grid.dx_m <= 0.0
        || grid.lats.len() != n
        || grid.lons.len() != n
    {
        return Vec::new();
    }
    let surface = Surface::new(grid);
    // Collect in row order before linking so seed priority is independent
    // of the number of workers or the order in which blocks finish.
    let ridges: Vec<_> = (2..ny - 2)
        .into_par_iter()
        .with_min_len(16)
        .flat_map_iter(|y| (y * nx + 2..(y + 1) * nx - 2).filter_map(|i| surface.ridge(i)))
        .collect();
    let mut available = vec![EMPTY; n];
    for (id, r) in ridges.iter().enumerate() {
        available[r.i] = id;
    }
    let mut boundaries = Vec::new();
    let mut line = Vec::new();
    for (seed, r) in ridges.iter().enumerate() {
        if !r.strong || available[r.i] == EMPTY {
            continue;
        }
        available[r.i] = EMPTY;
        line.clear();
        line.push(seed);
        let tangent = r.normal.left();
        extend(&mut line, &ridges, &mut available, nx, tangent);
        line.reverse();
        extend(&mut line, &ridges, &mut available, nx, tangent.scale(-1.0));
        if line.len() > 1
            && let Some(boundary) = polyline(&line, &ridges, grid, cfg)
        {
            // A diagonal normal can pass between two pixels on a flat crest.
            // Retire parallel remnants only after tracing, so thinning cannot
            // punch holes at bends in an otherwise continuous front.
            for &id in &line {
                let p = &ridges[id];
                for (stride, component) in [(1, p.normal.0), (nx, p.normal.1)] {
                    if component.abs() < 0.6 {
                        continue;
                    }
                    for j in [p.i - stride, p.i + stride] {
                        if let Some(other) = ridges.get(available[j])
                            && other.kind == p.kind
                            && other.normal.dot(p.normal).abs() > 0.9
                        {
                            available[j] = EMPTY;
                        }
                    }
                }
            }
            boundaries.push(boundary);
        }
    }
    let rank = |b: &MesoscaleBoundary| b.peak_strength * b.length_km;
    boundaries.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
    boundaries.truncate(cfg.max_boundaries);
    boundaries
}

#[cfg(test)]
mod tests {
    use super::*;
    use BoundaryKind::*;

    const LAT: f64 = 35.5;
    const LON: f64 = -98.0;
    const DX: f64 = 3.0;
    const KM_DEG: f64 = 6371.0 * std::f64::consts::PI / 180.0;

    fn grid(nx: usize, ny: usize) -> MesoGrid2D {
        let n = nx * ny;
        let dlat = DX / KM_DEG;
        let dlon = dlat / LAT.to_radians().cos();
        let lat_min = LAT - (ny - 1) as f64 * dlat / 2.0;
        let lon_min = LON - (nx - 1) as f64 * dlon / 2.0;
        MesoGrid2D {
            id: 0,
            nx,
            ny,
            dx_m: (1000.0 * DX) as f32,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: (0..n)
                .map(|i| (lat_min + (i / nx) as f64 * dlat) as f32)
                .collect(),
            lons: (0..n)
                .map(|i| (lon_min + (i % nx) as f64 * dlon) as f32)
                .collect(),
            lat_min,
            lat_max: 2.0 * LAT - lat_min,
            lon_min,
            lon_max: 2.0 * LON - lon_min,
            u10_mps: vec![0.0; n],
            v10_mps: vec![0.0; n],
            t2_f: vec![86.0; n],
            td2_f: vec![60.0; n],
            mfc: vec![0.0; n],
            frontogenesis: vec![0.0; n],
            u500_mps: vec![],
            v500_mps: vec![],
            refl_comp_dbz: vec![],
            sbcape: vec![],
            mlcape: vec![],
            cape03: vec![],
            sbcin: vec![],
            srh01: vec![],
            srh03: vec![],
            shear06_kt: vec![],
            stp: vec![],
            ehi: vec![],
            uh25: vec![],
            rh2m: vec![],
            mslp_hpa: vec![],
            wind10_kt: vec![],
            vort500: vec![],
            ecape: vec![],
            srh05: vec![],
            esrh: vec![],
            stp_eff: vec![],
            scp: vec![],
            dcape: vec![],
            streamwise_frac: vec![],
            vppgf: vec![],
        }
    }

    fn detect(g: &MesoGrid2D) -> Vec<MesoscaleBoundary> {
        detect_mesoscale_boundaries(g, BoundaryDetectConfig::default())
    }

    #[test]
    fn oklahoma_dryline_tracks_meridian_with_moist_east_on_right() {
        let mut g = grid(80, 64);
        for row in g.td2_f.chunks_exact_mut(g.nx) {
            row[..40].fill(26.0);
            row[40..].fill(68.0);
        }
        let lines = detect(&g);
        assert_eq!(lines.len(), 1);
        let b = &lines[0];
        assert_eq!(b.kind, Dryline);
        assert_eq!(b.points_lat_lon.len(), 2);
        assert!(b.points_lat_lon[0].0 < b.points_lat_lon[1].0);
        for &(_, lon) in &b.points_lat_lon {
            assert!((lon - LON).abs() * KM_DEG * LAT.to_radians().cos() < DX);
        }
        assert!((b.length_km - 177.0).abs() < 0.1);
        assert!((b.peak_strength - 525.0).abs() < 0.1);
        // An equally well-defined change confined to dry air should not qualify.
        for row in g.td2_f.chunks_exact_mut(g.nx) {
            row[40..].fill(47.0);
        }
        assert!(detect(&g).is_empty());
    }

    fn gust_front(n: usize, radius: f32) -> MesoGrid2D {
        let mut g = grid(n, n);
        let mid = (n - 1) as f32 * 0.5;
        for i in 0..n * n {
            let p = cell(i, n) - Vec2(mid, mid);
            let r = p.norm();
            let speed = if r < radius {
                g.t2_f[i] = 68.0;
                12.0
            } else {
                -3.0
            };
            let wind = p.scale(speed / r.max(1.0));
            g.u10_mps[i] = wind.0;
            g.v10_mps[i] = wind.1;
        }
        g
    }

    #[test]
    fn diagonal_dryline_is_single_and_points_southwest_for_moist_northwest() {
        let mut g = grid(80, 80);
        for (i, td) in g.td2_f.iter_mut().enumerate() {
            *td = if i % g.nx < i / g.nx { 68.0 } else { 26.0 };
        }
        let lines = detect(&g);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let b = &lines[0];
        assert!(b.length_km > 310.0);
        let p = &b.points_lat_lon;
        assert!(p[0].0 > p.last().unwrap().0 && p[0].1 > p.last().unwrap().1);
    }

    #[test]
    fn missing_observations_split_a_west_moist_dryline() {
        let mut g = grid(60, 80);
        for row in g.td2_f.chunks_exact_mut(g.nx) {
            row[..30].fill(68.0);
            row[30..].fill(26.0);
        }
        g.td2_f[38 * g.nx..42 * g.nx].fill(f32::NAN);
        let lines = detect(&g);
        assert_eq!(lines.len(), 2);
        for b in lines {
            let p = &b.points_lat_lon;
            assert!(p[0].0 > p[1].0);
            assert!((p[0].0 - LAT) * (p[1].0 - LAT) > 0.0);
        }
    }

    #[test]
    fn circular_outflow_tracks_cold_pool_with_warm_air_outside() {
        let lines = detect(&gust_front(101, 30.0));
        assert_eq!(lines.len(), 1);
        let arc = &lines[0];
        assert_eq!(arc.kind, OutflowBoundary);
        assert_eq!(arc.points_lat_lon.first(), arc.points_lat_lon.last());
        assert!((arc.length_km - std::f32::consts::TAU * 90.0).abs() < 12.0);
        assert!(arc.points_lat_lon.len() >= 12);
        let mut area = 0.0;
        for w in arc.points_lat_lon.windows(2) {
            let (lat, lon) = w[0];
            let x = (lon - LON) * KM_DEG * LAT.to_radians().cos();
            let y = (lat - LAT) * KM_DEG;
            assert!((x.hypot(y) - 90.0).abs() < DX, "{x}, {y}");
            area += (lon - LON) * (w[1].0 - LAT) - (lat - LAT) * (w[1].1 - LON);
        }
        assert!(area > 0.0, "outward-facing ring must be counterclockwise");
    }

    #[test]
    fn spreading_cold_pool_with_frontogenesis_remains_one_gust_front() {
        let mut g = gust_front(121, 45.0);
        for (i, f) in g.frontogenesis.iter_mut().enumerate() {
            let radius = (cell(i, g.nx) - Vec2(60.0, 60.0)).norm();
            if (radius - 45.0).abs() < 2.0 {
                *f = 8.0;
            }
        }
        let lines = detect(&g);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].kind, OutflowBoundary);
        assert!(lines[0].length_km > 800.0);
    }

    #[test]
    fn tranquil_and_missing_data_create_no_boundaries() {
        let mut g = grid(55, 40);
        assert!(detect(&g).is_empty());
        g.td2_f[400..800].fill(f32::NAN);
        g.u10_mps.fill(12.0);
        g.u10_mps[400..800].fill(f32::NAN);
        assert!(detect(&g).is_empty());
        assert!(detect(&grid(4, 30)).is_empty());
    }

    #[test]
    fn cold_front_needs_frontogenesis_and_wind_turn() {
        let mut g = grid(48, 40);
        let mid = g.nx * g.ny / 2;
        g.t2_f[mid..].fill(58.0);
        g.u10_mps.fill(6.0);
        g.frontogenesis.fill(4.0);
        assert!(detect(&g).is_empty());
        g.u10_mps[mid..].fill(-6.0);
        let lines = detect(&g);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].kind, ColdFront);
        let p = &lines[0].points_lat_lon;
        assert!(p[0].1 < p[1].1, "warm south must be on the right");
        g.frontogenesis.fill(2.9);
        assert!(detect(&g).is_empty());
    }

    #[test]
    fn convergence_units_and_frontogenesis_only_gust_front() {
        let mut g = grid(60, 40);
        for row in g.u10_mps.chunks_exact_mut(g.nx) {
            row[..30].fill(1.28);
        }
        let lines = detect(&g);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].kind, ConvergenceLine);
        assert!((lines[0].peak_strength - 1.6).abs() < 0.001);
        g.frontogenesis.fill(6.0);
        for row in g.u10_mps.chunks_exact_mut(g.nx) {
            row[..30].fill(2.0);
        }
        assert_eq!(detect(&g)[0].kind, OutflowBoundary);
    }

    #[test]
    fn mfc_hysteresis_ranking_and_filters() {
        let mut g = grid(60, 60);
        g.v10_mps.fill(f32::NAN);
        for row in g.mfc.chunks_exact_mut(g.nx) {
            row[10] = 4.0; // filtered peak 2.0, below the seed threshold
        }
        assert!(detect(&g).is_empty());
        g.mfc[30 * g.nx + 10] = 8.0;
        for row in g.mfc.chunks_exact_mut(g.nx) {
            row[45] = 10.0;
        }
        let lines = detect(&g);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].kind, ConvergenceLine);
        assert_eq!(lines[0].peak_strength, 5.0);
        assert_eq!(lines[1].peak_strength, 3.0);
        assert!(lines[1].length_km > 160.0);
        let mut cfg = BoundaryDetectConfig {
            max_boundaries: 1,
            ..Default::default()
        };
        assert_eq!(detect_mesoscale_boundaries(&g, cfg), lines[..1]);
        cfg.min_length_km = 200.0;
        assert!(detect_mesoscale_boundaries(&g, cfg).is_empty());
    }

    #[test]
    fn row_partitioning_preserves_exact_traces_and_ranking() {
        let mut g = gust_front(160, 33.0);
        for row in g.td2_f.chunks_exact_mut(g.nx) {
            row[..20].fill(26.0);
        }
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| detect(&g))
        };
        let serial = run(1);
        assert!(serial.len() >= 2);
        assert_eq!(serial, run(4));
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "timing requires an optimized build")]
    fn benchmark_240_by_240() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};
        let g = gust_front(240, 72.0);
        assert!(detect(&g).iter().any(|b| b.kind == OutflowBoundary));
        let mut samples = [Duration::ZERO; 21];
        for elapsed in &mut samples {
            let start = Instant::now();
            black_box(detect(black_box(&g)));
            *elapsed = start.elapsed();
        }
        samples.sort_unstable();
        let median = samples[samples.len() / 2];
        eprintln!("240×240 gust front median {median:?}");
        assert!(median < Duration::from_millis(8), "{median:?}");
    }
}
