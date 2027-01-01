//! Column diagnostics shared by the live mesoanalysis and point soundings.
//! Winds are east/north in m/s. SRH uses the signed lower × upper storm-relative
//! wind determinant, with levels traversed from the ground up.

use std::sync::LazyLock;

use chrono::{DateTime, Utc};
use rayon::prelude::*;
use rs_core::{MesoGrid2D, SoundingLevel, SoundingProfile, frame::next_frame_id};

use crate::{BarnesSurfaceGrid, WrfFullState3D};

/// Borrowed, destaggered WRF mass points on a square horizontal mesh.
/// Surface fields use `[j][i]`, volumes use `[k][j][i]`, with i fastest, increasing
/// AGL heights and decreasing pressure. Humidities are vapor mixing ratios.
/// T2/Q2/PSFC may be empty or missing (NaN) to use the lowest mass point.
#[derive(Clone, Copy)]
pub struct ThermoColumnGrid<'a> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx_m: f32,
    pub timestamp_utc: DateTime<Utc>,
    pub source_label: &'a str,
    pub lats: &'a [f32],
    pub lons: &'a [f32],
    pub hgt_m: &'a [f32],
    pub t2_k: &'a [f32],
    pub q2_kgkg: &'a [f32],
    pub psfc_pa: &'a [f32],
    pub u10_mps: &'a [f32],
    pub v10_mps: &'a [f32],
    pub z_agl_m: &'a [f32],
    pub p_pa: &'a [f32],
    pub t_k: &'a [f32],
    pub qv_kgkg: &'a [f32],
    pub u_mps: &'a [f32],
    pub v_mps: &'a [f32],
    pub w_mps: &'a [f32],
    pub refl_dbz: &'a [f32],
}

/// Pass a decoded WRF state directly to avoid copying the diagnostic input
/// arrays. Standalone column grids are also supported.
pub struct MesoInput<'a> {
    grid: ThermoColumnGrid<'a>,
    wrf: Option<&'a WrfFullState3D>,
}

impl<'a> From<&'a WrfFullState3D> for MesoInput<'a> {
    fn from(wrf: &'a WrfFullState3D) -> Self {
        Self {
            grid: wrf.as_thermo_view(),
            wrf: Some(wrf),
        }
    }
}

impl<'a> From<&ThermoColumnGrid<'a>> for MesoInput<'a> {
    fn from(grid: &ThermoColumnGrid<'a>) -> Self {
        Self {
            grid: *grid,
            wrf: None,
        }
    }
}

impl ThermoColumnGrid<'_> {
    // The SOTA solvers take owned-buffer WRF states. For a standalone view
    // gather only the inputs they read, and only one column for a sounding.
    fn sota_state(&self, column: Option<usize>) -> WrfFullState3D {
        let (nx, ny) = if column.is_some() {
            (1, 1)
        } else {
            (self.nx, self.ny)
        };
        let surface = |field: &[f32]| match column {
            Some(i) => field.get(i).copied().into_iter().collect(),
            None => field.to_vec(),
        };
        let volume = |field: &[f32]| match column {
            Some(i) => self.indices(i).map(|j| field[j]).collect(),
            None => field.to_vec(),
        };
        WrfFullState3D {
            nx,
            ny,
            nz: self.nz,
            dx_m: self.dx_m,
            timestamp_utc: self.timestamp_utc,
            source_label: self.source_label.to_owned(),
            lats: surface(self.lats),
            lons: surface(self.lons),
            hgt_m: surface(self.hgt_m),
            t2_k: surface(self.t2_k),
            q2_kgkg: surface(self.q2_kgkg),
            psfc_pa: surface(self.psfc_pa),
            u10_mps: surface(self.u10_mps),
            v10_mps: surface(self.v10_mps),
            z_agl_m: volume(self.z_agl_m),
            p_pa: volume(self.p_pa),
            t_k: volume(self.t_k),
            qv_kgkg: volume(self.qv_kgkg),
            u_mps: volume(self.u_mps),
            v_mps: volume(self.v_mps),
            w_mps: volume(self.w_mps),
            qr_kgkg: Vec::new(),
            qg_kgkg: Vec::new(),
            qh_kgkg: Vec::new(),
            refl_dbz: Vec::new(),
            zdr_db: None,
            cc: None,
        }
    }

    fn valid_shape(&self) -> bool {
        let Some(n) = self.nx.checked_mul(self.ny) else {
            return false;
        };
        let Some(m) = n.checked_mul(self.nz) else {
            return false;
        };
        m > 0
            && self.dx_m > 0.0
            && self.dx_m.is_finite()
            && [self.lats, self.lons, self.hgt_m, self.u10_mps, self.v10_mps]
                .iter()
                .all(|a| a.len() == n)
            && [self.t2_k, self.q2_kgkg, self.psfc_pa]
                .iter()
                .all(|a| a.is_empty() || a.len() == n)
            && [
                self.z_agl_m,
                self.p_pa,
                self.t_k,
                self.qv_kgkg,
                self.u_mps,
                self.v_mps,
                self.w_mps,
                self.refl_dbz,
            ]
            .iter()
            .all(|a| a.len() == m)
    }

    fn air(&self, i: usize) -> Air {
        Air {
            z: self.z_agl_m[i],
            p: self.p_pa[i] * 0.01,
            t: self.t_k[i],
            q: self.qv_kgkg[i].max(0.0),
        }
    }

    fn surface(&self, i: usize) -> Air {
        if let (Some(&t), Some(&q), Some(&p)) =
            (self.t2_k.get(i), self.q2_kgkg.get(i), self.psfc_pa.get(i))
            && t.is_finite()
            && t > 0.0
            && q.is_finite()
            && q >= 0.0
            && p.is_finite()
            && p > 0.0
        {
            Air {
                z: 0.0,
                p: p * 0.01,
                t,
                q,
            }
        } else {
            self.air(i)
        }
    }

    fn indices(&self, i: usize) -> impl Iterator<Item = usize> {
        let n = self.nx * self.ny;
        (0..self.nz).map(move |k| k * n + i)
    }
}

const G: f32 = 9.80665;
const RD: f32 = 287.05;
const CP: f32 = 1004.0;
const LV: f32 = 2.5e6;
const EPS: f32 = 0.622;
const KAPPA: f32 = RD / CP;
const K0: f32 = 273.15;
const KT: f32 = 1.943844;

fn lerp(a: f32, b: f32, f: f32) -> f32 {
    a + (b - a) * f
}

fn es(t_c: f32) -> f32 {
    6.112 * (17.67 * t_c / (t_c + 243.5)).exp()
}

fn relative_humidity(t_c: f32, td_c: f32) -> f32 {
    if !t_c.is_finite() || !td_c.is_finite() {
        return f32::NAN;
    }
    100.0 * (es(td_c) / es(t_c)).clamp(0.0, 1.0)
}

fn td_c(p_hpa: f32, qv: f32) -> f32 {
    let e = p_hpa * qv / (EPS + qv);
    let x = (e.max(1e-10) / 6.112).ln();
    243.5 * x / (17.67 - x)
}

fn saturation_q(p: f32, t: f32) -> f32 {
    let e = es(t - K0);
    EPS * e / (p - e)
}

fn tv(t: f32, q: f32) -> f32 {
    t * (1.0 + 0.61 * q)
}

#[derive(Clone, Copy)]
struct Air {
    z: f32, // m AGL
    p: f32, // hPa
    t: f32, // K
    q: f32, // kg/kg
}

// Integrate potential temperature (referenced to surface pressure) and
// mixing ratio in pressure coordinates. Split the last interval at 100 hPa.
fn mixed_layer(g: &ThermoColumnGrid<'_>, i: usize, s: Air) -> Air {
    let mut prev = s;
    let mut theta = s.t;
    let (mut t_sum, mut q_sum, mut depth) = (0.0, 0.0, 0.0);
    for j in g.indices(i) {
        let a = g.air(j);
        if a.p >= prev.p || a.p <= 0.0 {
            continue;
        }
        let next = a.t * (s.p / a.p).powf(KAPPA);
        let dp = prev.p - a.p;
        let weight = dp.min(100.0 - depth);
        let mid = 0.5 * weight / dp;
        t_sum += weight * lerp(theta, next, mid);
        q_sum += weight * lerp(prev.q, a.q, mid);
        depth += weight;
        if depth >= 100.0 {
            break;
        }
        prev = a;
        theta = next;
    }
    if depth > 0.0 {
        Air {
            t: t_sum / depth,
            q: q_sum / depth,
            ..s
        }
    } else {
        s
    }
}

// Saturated pseudoadiabatic dT/d(ln p). Condensate falls out immediately.
fn moist_slope(t: f32, q: f32) -> f32 {
    (RD * t + LV * q) / (CP + (LV * LV * EPS / RD) * q / (t * t))
}

// Positive area, negative area and onset of positive buoyancy, splitting
// the trapezoid into triangles if buoyancy changes sign.
fn buoyancy_areas(z: f32, dz: f32, b0: f32, b1: f32) -> (f32, f32, f32) {
    if b0 < 0.0 && b1 > 0.0 {
        let f = b0 / (b0 - b1);
        (0.5 * b1 * dz * (1.0 - f), 0.5 * b0 * dz * f, z + dz * f)
    } else if b0 > 0.0 && b1 < 0.0 {
        let f = b0 / (b0 - b1);
        (0.5 * b0 * dz * f, 0.5 * b1 * dz * (1.0 - f), z)
    } else {
        let area = 0.5 * (b0 + b1) * dz;
        (area.max(0.0), area.min(0.0), z)
    }
}

#[derive(Clone, Copy)]
struct Parcel {
    start: Air,
    lcl_p: f32,
    lcl_z: f32,
    lfc: Option<f32>,
    t: f32,
    q: f32,
    b: f32,
    cape: f32,
    cape03: f32,
    cin: f32,
}

impl Parcel {
    fn new(start: Air, env: Air) -> Self {
        let td = (td_c(start.p, start.q) + K0).min(start.t);
        // Bolton (1980), eq. 15, followed by Poisson's dry adiabat.
        let tl = 56.0 + 1.0 / (1.0 / (td - 56.0) + (start.t / td).ln() / 800.0);
        let lcl_p = start.p * (tl / start.t).min(1.0).powf(1.0 / KAPPA);
        Self {
            start,
            lcl_p,
            // Dry hydrostatic estimate for LCLs above the model top.
            lcl_z: start.z + CP * (start.t - tl).max(0.0) / G,
            lfc: None,
            t: start.t,
            q: start.q,
            b: G * (tv(start.t, start.q) / tv(env.t, env.q) - 1.0),
            cape: 0.0,
            cape03: 0.0,
            cin: 0.0,
        }
    }

    fn dry_t(&self, p: f32) -> f32 {
        self.start.t * (p / self.start.p).powf(KAPPA)
    }

    // Explicit midpoint RK2. Both saturated parcels share pressure steps,
    // and each reuses its endpoint saturation in the next step.
    fn moist_ascent<const N: usize>(mut parcels: [&mut Self; N], mut p: f32, end: f32) {
        while p > end {
            let next = (p * 0.96).max(end);
            let dl = (next / p).ln();
            let mid = (next * p).sqrt();
            for parcel in &mut parcels {
                let t_mid = parcel.t + 0.5 * dl * moist_slope(parcel.t, parcel.q);
                let q_mid = saturation_q(mid, t_mid);
                parcel.t += dl * moist_slope(t_mid, q_mid);
                parcel.q = saturation_q(next, parcel.t);
            }
            p = next;
        }
    }

    fn lift(&mut self, mut lo: Air, hi: Air) {
        if hi.p >= self.lcl_p {
            self.t = self.dry_t(hi.p);
            self.integrate(lo.z, hi, false);
            if hi.p == self.lcl_p {
                self.lcl_z = hi.z;
            }
            return;
        }
        if lo.p > self.lcl_p {
            let f = (self.lcl_p / lo.p).ln() / (hi.p / lo.p).ln();
            let lcl = Air {
                z: lerp(lo.z, hi.z, f),
                p: self.lcl_p,
                t: lerp(lo.t, hi.t, f),
                q: lerp(lo.q, hi.q, f),
            };
            self.lcl_z = lcl.z;
            self.t = self.dry_t(lcl.p);
            self.integrate(lo.z, lcl, false);
            lo = lcl;
        }
        Self::moist_ascent([self], lo.p, hi.p);
        self.integrate(lo.z, hi, true);
    }

    // Inhibition ends at the first LFC at or above the LCL.
    fn integrate(&mut self, z: f32, hi: Air, saturated: bool) {
        let b0 = self.b;
        let b1 = G * (tv(self.t, self.q) / tv(hi.t, hi.q) - 1.0);
        self.b = b1;
        let dz = hi.z - z;
        let (positive, negative, onset) = buoyancy_areas(z, dz, b0, b1);
        if self.lfc.is_none() && (!saturated || b0 <= 0.0) {
            self.cin += negative;
        }
        if saturated && positive > 0.0 {
            self.lfc.get_or_insert(onset);
            self.cape += positive;
            if hi.z <= 3000.0 {
                self.cape03 = self.cape;
            } else if z < 3000.0 {
                // Clip the linear buoyancy profile before splitting at zero.
                let depth = 3000.0 - z;
                let top = lerp(b0, b1, depth / dz);
                self.cape03 += buoyancy_areas(z, depth, b0, top).0.min(positive);
            }
        }
    }
}

type Wind = (f32, f32);

fn wind_at(a: Wind, b: Wind, f: f32) -> Wind {
    (lerp(a.0, b.0, f), lerp(a.1, b.1, f))
}

fn determinant(a: Wind, b: Wind) -> f32 {
    a.0 * b.1 - b.0 * a.1
}

#[derive(Default)]
struct Hodograph {
    integral: Wind,
    area: f32,
    // Untranslated determinants and endpoint winds at 1 and 3 km.
    layers: [(f32, Wind); 2],
}

impl Hodograph {
    fn segment(&mut self, z0: f32, a: Wind, z1: f32, b: Wind) {
        let dz = z1 - z0;
        self.integral.0 += 0.5 * dz * (a.0 + b.0);
        self.integral.1 += 0.5 * dz * (a.1 + b.1);
        if z0 < 3000.0 {
            for (layer, top) in self.layers.iter_mut().zip([1000.0, 3000.0]) {
                if z0 < top && z1 >= top {
                    let end = wind_at(a, b, (top - z0) / dz);
                    *layer = (self.area + determinant(a, end), end);
                }
            }
            self.area += determinant(a, b);
        }
    }

    fn finish(&self, surface: Wind, top: Wind) -> (Wind, f32, f32, f32) {
        let du = top.0 - surface.0;
        let dv = top.1 - surface.1;
        let shear = du.hypot(dv);
        let scale = if shear > 0.0 { 7.5 / shear } else { 0.0 };
        let rm = (
            self.integral.0 / 6000.0 + dv * scale,
            self.integral.1 / 6000.0 - du * scale,
        );
        // Sum det(a-c,b-c) in one pass: the storm-motion terms telescope.
        let [srh01, srh03] = self
            .layers
            .map(|(area, end)| area - determinant(rm, (end.0 - surface.0, end.1 - surface.1)));
        (rm, shear, srh01, srh03)
    }
}

fn vorticity(g: &ThermoColumnGrid<'_>, i: usize) -> f32 {
    // Centered interior stencil, one-sided at the edges. A singleton
    // dimension contributes zero to the corresponding derivative.
    let x = i % g.nx;
    let y = (i / g.nx) % g.ny;
    let left = usize::from(x > 0);
    let right = usize::from(x + 1 < g.nx);
    let south = usize::from(y > 0);
    let north = usize::from(y + 1 < g.ny);
    let dv = (g.v_mps[i + right] - g.v_mps[i - left]) / (left + right).max(1) as f32;
    let du =
        (g.u_mps[i + north * g.nx] - g.u_mps[i - south * g.nx]) / (south + north).max(1) as f32;
    (dv - du) / g.dx_m
}

// Differentiate the interpolated pressure surface once all rows are ready.
fn fill_vort500(out: &mut MesoGrid2D) {
    let (nx, ny, dx) = (out.nx, out.ny, out.dx_m);
    if nx < 2 || ny < 2 {
        return; // Leave the zero-initialized field intact.
    }
    let (u, v) = (&out.u500_mps, &out.v500_mps);
    out.vort500
        .par_chunks_mut(nx)
        .enumerate()
        .for_each(|(y, row)| {
            let south = y.saturating_sub(1);
            let north = (y + 1).min(ny - 1);
            let dy = (north - south) as f32 * dx;
            let v = &v[y * nx..(y + 1) * nx];
            for (x, value) in row.iter_mut().enumerate() {
                let west = x.saturating_sub(1);
                let east = (x + 1).min(nx - 1);
                let dv_dx = (v[east] - v[west]) / ((east - west) as f32 * dx);
                let du_dy = (u[north * nx + x] - u[south * nx + x]) / dy;
                *value = (dv_dx - du_dy) * 1e5;
            }
        });
}

fn uh_segment(z0: f32, z1: f32, w0: f32, w1: f32, vort0: f32, vort1: f32) -> f32 {
    if w0 <= 0.0 && w1 <= 0.0 {
        return 0.0;
    }
    let dz = z1 - z0;
    let mut a = ((2000.0 - z0) / dz).max(0.0);
    let mut b = ((5000.0 - z0) / dz).min(1.0);
    if w0 < 0.0 {
        a = a.max(w0 / (w0 - w1));
    }
    if w1 < 0.0 {
        b = b.min(w0 / (w0 - w1));
    }
    if b <= a {
        return 0.0;
    }
    // Simpson's rule integrates the product of the linear interpolants exactly.
    let product = |f| lerp(w0, w1, f) * lerp(vort0, vort1, f);
    dz * (b - a) * (product(a) + 4.0 * product(0.5 * (a + b)) + product(b)) / 6.0
}

fn ehi(sbcape: f32, srh01: f32) -> f32 {
    sbcape.max(0.0) * srh01.max(0.0) / 160_000.0
}

fn stp(mlcape: f32, lcl: f32, srh01: f32, shear: f32, mlcin: f32) -> f32 {
    if shear < 12.5 || lcl > 2000.0 {
        return 0.0;
    }
    (mlcape / 1500.0)
        * ((2000.0 - lcl) / 1000.0).clamp(0.0, 1.0)
        * (srh01 / 150.0).max(0.0)
        * (shear / 20.0).clamp(0.0, 1.5)
        * ((200.0 + mlcin) / 150.0).clamp(0.0, 1.0)
}

struct Column {
    sb: Parcel,
    ml: Parcel,
    rm: Wind,
    srh01: f32,
    srh03: f32,
    shear06_kt: f32,
    stp: f32,
    uh25: f32,
    t2_f: f32,
    td2_f: f32,
    rh2m: f32,
    mslp_hpa: f32,
    wind10_kt: f32,
    wind500: Wind,
    refl: f32,
}

fn analyze(g: &ThermoColumnGrid<'_>, i: usize) -> Column {
    let s = g.surface(i);
    let mut sb = Parcel::new(s, s);
    let mut ml = Parcel::new(mixed_layer(g, i, s), s);
    let surface = (g.u10_mps[i], g.v10_mps[i]);
    let mut hodo = Hodograph::default();
    let (mut wind, mut z) = (surface, 0.0);
    let mut wind500 = (f32::NAN, f32::NAN);
    let mut refl = f32::NAN;
    let mut uh25 = 0.0;
    let mut prev = s;
    let mut last = i;
    let mut vort = None;
    for j in g.indices(i) {
        let a = g.air(j);
        let uv = (g.u_mps[j], g.v_mps[j]);
        refl = refl.max(g.refl_dbz[j]);
        if a.z > prev.z && a.p > 0.0 && a.p < prev.p && prev.p.is_finite() {
            if prev.p <= sb.lcl_p && prev.p <= ml.lcl_p {
                Parcel::moist_ascent([&mut sb, &mut ml], prev.p, a.p);
                sb.integrate(prev.z, a, true);
                ml.integrate(prev.z, a, true);
            } else {
                sb.lift(prev, a);
                ml.lift(prev, a);
            }
            prev = a;
        }
        if a.p == 500.0 {
            wind500 = uv;
        } else if g.p_pa[last] > 50000.0 && g.p_pa[j] < 50000.0 && g.p_pa[j] > 0.0 {
            let f = (50000.0 / g.p_pa[last]).ln() / (g.p_pa[j] / g.p_pa[last]).ln();
            wind500 = wind_at((g.u_mps[last], g.v_mps[last]), uv, f);
        }
        if z < 6000.0 && a.z > z {
            let end = a.z.min(6000.0);
            let upper = if a.z > end {
                wind_at(wind, uv, (end - z) / (a.z - z))
            } else {
                uv
            };
            hodo.segment(z, wind, end, upper);
            wind = upper;
            z = end;
        }
        let lower = g.z_agl_m[last];
        if a.z > 2000.0 && lower < 5000.0 && a.z > lower {
            let bottom = vort.unwrap_or_else(|| vorticity(g, last));
            let top = vorticity(g, j);
            uh25 += uh_segment(lower, a.z, g.w_mps[last], g.w_mps[j], bottom, top);
            vort = Some(top);
        }
        last = j;
    }
    // Hold the last available wind constant for shallow model domains.
    if z < 6000.0 {
        hodo.segment(z, wind, 6000.0, wind);
    }
    let (rm, shear, srh01, srh03) = hodo.finish(surface, wind);
    let height = g.hgt_m[i] + s.z;
    let mean_tv = tv(s.t + 0.5 * 0.0065 * height, s.q);
    let t2_c = s.t - K0;
    let td2_c = td_c(s.p, s.q);
    Column {
        sb,
        ml,
        rm,
        srh01,
        srh03,
        shear06_kt: shear * KT,
        stp: stp(ml.cape, sb.lcl_z, srh01, shear, ml.cin),
        uh25,
        t2_f: t2_c * 1.8 + 32.0,
        td2_f: td2_c * 1.8 + 32.0,
        rh2m: relative_humidity(t2_c, td2_c),
        mslp_hpa: s.p * (G * height / (RD * mean_tv)).exp(),
        wind10_kt: surface.0.hypot(surface.1) * KT,
        wind500,
        refl,
    }
}

fn bounds(values: &[f32]) -> (f64, f64) {
    let (lo, hi) = values
        .iter()
        .fold((f32::NAN, f32::NAN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    (lo as f64, hi as f64)
}

/// Compute a georeferenced frame. The 500 hPa wind is interpolated in log
/// pressure and is NaN where the model does not span that pressure.
///
/// # Panics
/// Panics for empty or inconsistent dimensions or invalid grid spacing.
pub fn compute_meso_grid<'a>(input: impl Into<MesoInput<'a>>) -> MesoGrid2D {
    let input = input.into();
    let grid = &input.grid;
    assert!(grid.valid_shape(), "invalid thermodynamic grid geometry");
    let sota = match input.wrf {
        Some(wrf) => crate::meso_sota::compute_sota_meso(wrf),
        None => crate::meso_sota::compute_sota_meso(&grid.sota_state(None)),
    };
    let n = grid.nx * grid.ny;
    let (lat_min, lat_max) = bounds(grid.lats);
    let (lon_min, lon_max) = bounds(grid.lons);
    let mut out = MesoGrid2D {
        id: next_frame_id(),
        nx: grid.nx,
        ny: grid.ny,
        dx_m: grid.dx_m,
        timestamp_utc: grid.timestamp_utc,
        source_label: grid.source_label.to_owned(),
        lats: grid.lats.to_vec(),
        lons: grid.lons.to_vec(),
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        u10_mps: grid.u10_mps.to_vec(),
        v10_mps: grid.v10_mps.to_vec(),
        u500_mps: vec![0.0; n],
        v500_mps: vec![0.0; n],
        refl_comp_dbz: vec![0.0; n],
        sbcape: vec![0.0; n],
        mlcape: vec![0.0; n],
        cape03: vec![0.0; n],
        sbcin: vec![0.0; n],
        srh01: vec![0.0; n],
        srh03: vec![0.0; n],
        shear06_kt: vec![0.0; n],
        stp: vec![0.0; n],
        ehi: vec![0.0; n],
        uh25: vec![0.0; n],
        t2_f: vec![0.0; n],
        td2_f: vec![0.0; n],
        rh2m: vec![0.0; n],
        mslp_hpa: vec![0.0; n],
        wind10_kt: vec![0.0; n],
        vort500: vec![0.0; n],
        ecape: sota.ecape,
        srh05: sota.srh05,
        esrh: sota.esrh,
        stp_eff: sota.stp_eff,
        scp: sota.scp,
        dcape: sota.dcape,
        mfc: sota.mfc,
        frontogenesis: sota.frontogenesis,
        streamwise_frac: sota.streamwise_frac,
        vppgf: sota.vppgf,
    };
    // Write directly into disjoint output slices, without a temporary grid
    // of parcels or a serial transpose. Reuse a 32-worker application pool.
    let mut fill = || {
        let severe = (
            &mut out.sbcape,
            &mut out.mlcape,
            &mut out.sbcin,
            &mut out.srh01,
            &mut out.srh03,
            &mut out.shear06_kt,
            &mut out.stp,
            &mut out.uh25,
            &mut out.cape03,
            &mut out.ehi,
        );
        let fields = (
            &mut out.t2_f,
            &mut out.td2_f,
            &mut out.rh2m,
            &mut out.mslp_hpa,
            &mut out.wind10_kt,
            &mut out.u500_mps,
            &mut out.v500_mps,
            &mut out.refl_comp_dbz,
        );
        (0..n)
            .into_par_iter()
            .zip(severe)
            .zip(fields)
            .with_min_len(32)
            .for_each(|((i, severe), fields)| {
                let c = analyze(grid, i);
                let (sb, ml, cin, srh1, srh3, shear, stp, uh, cape03, energy_helicity) = severe;
                *cape03 = c.sb.cape03;
                *energy_helicity = ehi(c.sb.cape, c.srh01);
                (*sb, *ml, *cin, *srh1, *srh3, *shear, *stp, *uh) = (
                    c.sb.cape,
                    c.ml.cape,
                    c.sb.cin,
                    c.srh01,
                    c.srh03,
                    c.shear06_kt,
                    c.stp,
                    c.uh25,
                );
                let (t, td, rh, p, speed, u, v, dbz) = fields;
                (*t, *td, *rh, *p, *speed, *u, *v, *dbz) = (
                    c.t2_f,
                    c.td2_f,
                    c.rh2m,
                    c.mslp_hpa,
                    c.wind10_kt,
                    c.wind500.0,
                    c.wind500.1,
                    c.refl,
                );
            });
        fill_vort500(&mut out);
    };
    static POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(32)
            .build()
            .expect("mesoanalysis worker pool")
    });
    if rayon::current_num_threads() == 32 {
        fill();
    } else {
        POOL.install(fill);
    }
    out
}

/// Build a live surface analysis without a model frame. Preserve gaps in the
/// observation coverage as NaN and zero-fill unavailable model diagnostics.
pub fn meso_grid_from_barnes(grid: &BarnesSurfaceGrid, valid_utc: DateTime<Utc>) -> MesoGrid2D {
    let n = grid.nx * grid.ny;
    let (lat_min, lat_max) = bounds(&grid.lats);
    let (lon_min, lon_max) = bounds(&grid.lons);
    // Convert kg/kg/s to g/kg/h and K/m/s to K per 100 km per 3 h.
    let mfc = grid.mfc.iter().map(|v| v * 3_600_000.0).collect();
    let frontogenesis = grid
        .frontogenesis
        .iter()
        .map(|v| v * 1_080_000_000.0)
        .collect();
    MesoGrid2D {
        id: next_frame_id(),
        nx: grid.nx,
        ny: grid.ny,
        dx_m: grid.dx_m,
        timestamp_utc: valid_utc,
        source_label: format!("Barnes ASOS/METAR ({} stations)", grid.stations_used),
        lats: grid.lats.clone(),
        lons: grid.lons.clone(),
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        t2_f: grid.t2_f.clone(),
        td2_f: grid.td2_f.clone(),
        rh2m: grid.rh2m.clone(),
        mslp_hpa: grid.mslp_hpa.clone(),
        u10_mps: grid.u10_mps.clone(),
        v10_mps: grid.v10_mps.clone(),
        wind10_kt: grid.wind10_kt.clone(),
        mfc,
        frontogenesis,
        u500_mps: vec![0.0; n],
        v500_mps: vec![0.0; n],
        refl_comp_dbz: vec![0.0; n],
        sbcape: vec![0.0; n],
        mlcape: vec![0.0; n],
        cape03: vec![0.0; n],
        sbcin: vec![0.0; n],
        srh01: vec![0.0; n],
        srh03: vec![0.0; n],
        shear06_kt: vec![0.0; n],
        stp: vec![0.0; n],
        ehi: vec![0.0; n],
        uh25: vec![0.0; n],
        vort500: vec![0.0; n],
        ecape: vec![0.0; n],
        srh05: vec![0.0; n],
        esrh: vec![0.0; n],
        stp_eff: vec![0.0; n],
        scp: vec![0.0; n],
        dcape: vec![0.0; n],
        streamwise_frac: vec![0.0; n],
        vppgf: vec![0.0; n],
    }
}

// Ray casting against the perimeter of a projected (possibly rotated) mesh.
// Include points on an edge, even for a single row or column.
fn contains(g: &ThermoColumnGrid<'_>, lat: f64, lon: f64) -> bool {
    // Snap clicks to the precision of the geographic coordinate arrays so
    // decimal boundary points survive the f32 round trip.
    let (lat, lon) = (lat as f32 as f64, lon as f32 as f64);
    let nx = g.nx;
    let last_row = (g.ny - 1) * nx;
    let perimeter = (0..nx)
        .chain((1..g.ny).map(|j| j * nx + nx - 1))
        .chain((0..nx - 1).rev().map(|i| last_row + i))
        .chain((0..g.ny - 1).rev().map(|j| j * nx));
    let mut inside = false;
    let mut prev = 0;
    for i in perimeter {
        let (x, y) = (g.lons[i] as f64, g.lats[i] as f64);
        let (x0, y0) = (g.lons[prev] as f64, g.lats[prev] as f64);
        let cross = (x - x0) * (lat - y0) - (y - y0) * (lon - x0);
        if cross == 0.0 && (lon - x0) * (lon - x) <= 0.0 && (lat - y0) * (lat - y) <= 0.0 {
            return true;
        }
        if (y > lat) != (y0 > lat) && (cross > 0.0) == (y > y0) {
            inside = !inside;
        }
        prev = i;
    }
    inside
}

/// Extract all model levels at the closest mass point inside the grid
/// perimeter. Heights of the LCL and LFC refer to the surface parcel.
/// An absent LFC is NaN. Invalid grids and out-of-domain clicks return None.
pub fn extract_sounding_at_latlon<'a>(
    input: impl Into<MesoInput<'a>>,
    target_lat: f64,
    target_lon: f64,
) -> Option<SoundingProfile> {
    let input = input.into();
    let grid = &input.grid;
    if !grid.valid_shape()
        || !target_lat.is_finite()
        || !target_lon.is_finite()
        || !contains(grid, target_lat, target_lon)
    {
        return None;
    }
    // The haversine is monotone with great-circle distance.
    let cos_lat = target_lat.to_radians().cos();
    let mut best = f64::INFINITY;
    let mut nearest = None;
    for i in 0..grid.lats.len() {
        let lat = grid.lats[i] as f64;
        let lon = grid.lons[i] as f64;
        let dy = (0.5 * (lat - target_lat).to_radians()).sin();
        let dx = (0.5 * (lon - target_lon).to_radians()).sin();
        let distance = dy * dy + cos_lat * lat.to_radians().cos() * dx * dx;
        if distance < best {
            best = distance;
            nearest = Some(i);
        }
    }
    let i = nearest?;
    let sota = match input.wrf {
        Some(wrf) => crate::meso_sota::compute_sota_point_diagnostics(wrf, i),
        None => crate::meso_sota::compute_sota_point_diagnostics(&grid.sota_state(Some(i)), 0),
    };
    let c = analyze(grid, i);
    let levels = grid
        .indices(i)
        .map(|j| {
            let a = grid.air(j);
            SoundingLevel {
                z_agl_m: a.z,
                p_hpa: a.p,
                t_c: a.t - K0,
                td_c: td_c(a.p, a.q),
                u_mps: grid.u_mps[j],
                v_mps: grid.v_mps[j],
            }
        })
        .collect();
    Some(SoundingProfile {
        lat: grid.lats[i] as f64,
        lon: grid.lons[i] as f64,
        timestamp_utc: grid.timestamp_utc,
        source_label: grid.source_label.to_owned(),
        levels,
        sbcape: c.sb.cape,
        sbcin: c.sb.cin,
        mlcape: c.ml.cape,
        mlcin: c.ml.cin,
        lcl_m: c.sb.lcl_z,
        lfc_m: c.sb.lfc.unwrap_or(f32::NAN),
        srh01: c.srh01,
        srh03: c.srh03,
        shear06_kt: c.shear06_kt,
        stp: c.stp,
        uh25: c.uh25,
        t2_f: c.t2_f,
        td2_f: c.td2_f,
        bunkers_rm_uv: c.rm,
        ecape: sota.ecape,
        srh05: sota.srh05,
        esrh: sota.esrh,
        stp_eff: sota.stp_eff,
        scp: sota.scp,
        dcape: sota.dcape,
        streamwise_frac: sota.streamwise_frac,
        critical_angle_deg: sota.critical_angle_deg,
    })
}

pub use extract_sounding_at_latlon as extract_sounding_at;

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::MesoField;
    use std::time::Instant;

    fn close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} ± {tolerance}"
        );
    }

    // Hydrostatic test atmosphere with a moist, nearly dry-adiabatic
    // boundary layer, steep midlevel lapse rate and isothermal stratosphere.
    fn supercell(nx: usize, ny: usize, nz: usize, check: impl FnOnce(ThermoColumnGrid<'_>)) {
        let n = nx * ny;
        let surface =
            |f: fn(usize, usize) -> f32| (0..n).map(|i| f(i % nx, i / nx)).collect::<Vec<_>>();
        let q2 = saturation_q(1000.0, 295.15);
        let mut z = Vec::with_capacity(n * nz);
        let mut p = Vec::with_capacity(n * nz);
        let mut t = Vec::with_capacity(n * nz);
        let mut q = Vec::with_capacity(n * nz);
        let mut u = Vec::with_capacity(n * nz);
        let mut v = Vec::with_capacity(n * nz);
        let mut w = Vec::with_capacity(n * nz);
        let mut dbz = Vec::with_capacity(n * nz);
        let (mut last_z, mut last_tv, mut pressure) = (0.0, tv(302.0, q2), 100000.0);
        for k in 0..nz {
            let h = 40.0 + 14500.0 * (k as f32 / (nz - 1) as f32).powf(1.35);
            let temp = 302.0 - 0.0093 * h.min(800.0) - 0.0071 * (h - 800.0).clamp(0.0, 10200.0);
            let vapor = q2 * (-(h - 700.0).max(0.0) / 1900.0).exp();
            let virtual_t = tv(temp, vapor);
            pressure *= (-2.0 * G * (h - last_z) / (RD * (last_tv + virtual_t))).exp();
            last_z = h;
            last_tv = virtual_t;
            // Counterclockwise quarter circle gives positive lower × upper SRH.
            let angle = std::f32::consts::FRAC_PI_2 * (h / 1000.0).min(1.0);
            let f = ((h - 1000.0) / 5000.0).clamp(0.0, 1.0);
            let east = 17.0 * (1.0 - angle.cos()) + 13.0 * f;
            let north = -17.0 * angle.sin() + 17.0 * f;
            for i in 0..n {
                let x = (i % nx) as f32 - (nx / 2) as f32;
                let y = (i / nx) as f32 - (ny / 2) as f32;
                let rotation = 2.0 / (1.0 + 0.01 * (x * x + y * y));
                z.push(h);
                p.push(pressure);
                t.push(temp);
                q.push(vapor);
                u.push(east - rotation * y);
                v.push(north + rotation * x);
                w.push(10.0);
                dbz.push(if k == nz / 2 { 55.0 } else { -20.0 });
            }
        }
        check(ThermoColumnGrid {
            nx,
            ny,
            nz,
            dx_m: 1000.0,
            timestamp_utc: DateTime::UNIX_EPOCH,
            source_label: "supercell",
            lats: &surface(|_, j| 34.0 + j as f32 * 0.01),
            lons: &surface(|i, _| -98.0 + i as f32 * 0.01),
            hgt_m: &vec![200.0; n],
            t2_k: &vec![302.0; n],
            q2_kgkg: &vec![q2; n],
            psfc_pa: &vec![100000.0; n],
            u10_mps: &vec![0.0; n],
            v10_mps: &vec![0.0; n],
            z_agl_m: &z,
            p_pa: &p,
            t_k: &t,
            qv_kgkg: &q,
            u_mps: &u,
            v_mps: &v,
            w_mps: &w,
            refl_dbz: &dbz,
        });
    }

    #[test]
    fn barnes_surface_fields_use_display_units_and_preserve_gaps() {
        let grid = BarnesSurfaceGrid {
            nx: 2,
            ny: 1,
            dx_m: 9000.0,
            lats: vec![35.0; 2],
            lons: vec![-98.0, -97.9],
            t2_f: vec![80.0, 75.0],
            td2_f: vec![60.0, 62.0],
            rh2m: vec![50.0, 64.0],
            mslp_hpa: vec![1009.0, 1010.0],
            u10_mps: vec![3.0, -4.0],
            v10_mps: vec![4.0, 0.0],
            wind10_kt: vec![5.0 * KT, 4.0 * KT],
            theta_e_k: vec![340.0; 2],
            mfc: vec![1e-6, f32::NAN],
            frontogenesis: vec![-2e-9, f32::NAN],
            stations_used: 4,
            auto_kappa_km2: 900.0,
            elapsed_ms: 0.0,
        };
        let valid = DateTime::from_timestamp(1_700_000_000, 0).unwrap();
        let m = meso_grid_from_barnes(&grid, valid);
        assert_eq!((m.nx, m.ny, m.dx_m), (2, 1, grid.dx_m));
        assert_eq!(m.timestamp_utc, valid);
        assert_eq!((m.lat_min, m.lat_max), (35.0, 35.0));
        assert_eq!((m.lon_min, m.lon_max), (-98.0, grid.lons[1] as f64));
        assert_eq!(m.lats, grid.lats);
        assert_eq!(m.lons, grid.lons);
        assert_eq!(m.t2_f, grid.t2_f);
        assert_eq!(m.td2_f, grid.td2_f);
        assert_eq!(m.rh2m, grid.rh2m);
        assert_eq!(m.mslp_hpa, grid.mslp_hpa);
        assert_eq!(m.u10_mps, grid.u10_mps);
        assert_eq!(m.v10_mps, grid.v10_mps);
        assert_eq!(m.wind10_kt, grid.wind10_kt);
        close(m.mfc[0], 3.6, 1e-5);
        close(m.frontogenesis[0], -2.16, 1e-5);
        assert!(m.mfc[1].is_nan() && m.frontogenesis[1].is_nan());
        for &field in MesoField::ALL {
            match field {
                MesoField::Temp2m
                | MesoField::Dewpoint2m
                | MesoField::Rh2m
                | MesoField::Mslp
                | MesoField::Wind10m
                | MesoField::Mfc
                | MesoField::Frontogenesis => {}
                _ => assert_eq!(m.field_slice(field), &[0.0; 2], "{field:?}"),
            }
        }
        for field in [&m.u500_mps, &m.v500_mps, &m.refl_comp_dbz] {
            assert_eq!(field, &[0.0; 2]);
        }
    }

    #[test]
    fn sota_grid_and_sounding_match_solvers_for_state_and_view() {
        supercell(3, 3, 49, |grid| {
            let mut wrf = grid.sota_state(None);
            wrf.refl_dbz = grid.refl_dbz.to_vec();
            // Give the surface stencils a temperature gradient and convergence.
            wrf.t2_k[5] += 1.0;
            wrf.u10_mps[5] = -2.0;
            let view = wrf.as_thermo_view();
            let expected = crate::compute_sota_meso(&wrf);
            assert!(expected.ecape[4] > 0.0 && expected.dcape[4] > 0.0);
            assert!(expected.mfc[4] > 0.0 && expected.frontogenesis[4] > 0.0);
            for m in [compute_meso_grid(&wrf), compute_meso_grid(&view)] {
                assert_eq!(m.ecape, expected.ecape);
                assert_eq!(m.srh05, expected.srh05);
                assert_eq!(m.esrh, expected.esrh);
                assert_eq!(m.stp_eff, expected.stp_eff);
                assert_eq!(m.scp, expected.scp);
                assert_eq!(m.dcape, expected.dcape);
                assert_eq!(m.mfc, expected.mfc);
                assert_eq!(m.frontogenesis, expected.frontogenesis);
                assert_eq!(m.streamwise_frac, expected.streamwise_frac);
                assert_eq!(m.vppgf, expected.vppgf);
            }
            let (lat, lon) = (view.lats[5] as f64, view.lons[5] as f64);
            let point = crate::compute_sota_point_diagnostics(&wrf, 5);
            for s in [
                extract_sounding_at_latlon(&wrf, lat, lon).unwrap(),
                extract_sounding_at(&view, lat, lon).unwrap(),
            ] {
                assert_eq!(s.ecape, point.ecape);
                assert_eq!(s.srh05, point.srh05);
                assert_eq!(s.esrh, point.esrh);
                assert_eq!(s.stp_eff, point.stp_eff);
                assert_eq!(s.scp, point.scp);
                assert_eq!(s.dcape, point.dcape);
                assert_eq!(s.streamwise_frac, point.streamwise_frac);
                assert_eq!(s.critical_angle_deg, point.critical_angle_deg);
            }
        });
    }

    #[test]
    fn supercell_sounding_matches_grid() {
        supercell(3, 3, 49, |g| {
            let s = extract_sounding_at(&g, 34.011, -97.989).unwrap();
            eprintln!(
                "SB {}/{} ML {}/{} LCL {} LFC {} SRH {}/{} shear {} STP {} UH {}",
                s.sbcape,
                s.sbcin,
                s.mlcape,
                s.mlcin,
                s.lcl_m,
                s.lfc_m,
                s.srh01,
                s.srh03,
                s.shear06_kt,
                s.stp,
                s.uh25
            );
            assert_eq!((s.lat, s.lon), (g.lats[4] as f64, g.lons[4] as f64));
            assert_eq!(s.levels.len(), g.nz);
            close(s.levels[1].p_hpa, g.p_pa[13] / 100.0, 0.001);
            close(s.levels[1].t_c, g.t_k[13] - K0, 0.001);
            assert!((2000.0..4500.0).contains(&s.sbcape));
            assert!(s.sbcin <= 0.0 && s.mlcin <= 0.0 && s.mlcape > 1500.0);
            assert!((750.0..950.0).contains(&s.lcl_m) && s.lfc_m >= s.lcl_m);
            assert!(s.srh01 > 150.0 && s.shear06_kt > 35.0 && s.stp > 2.0);
            close(s.uh25, 120.0 / 1.01, 0.001);
            let m = compute_meso_grid(&g);
            assert_eq!(m.source_label, s.source_label);
            assert_eq!(m.timestamp_utc, s.timestamp_utc);
            for &field in MesoField::ALL {
                assert_eq!(m.field_slice(field).len(), 9);
                assert!(m.field_slice(field).iter().all(|x| x.is_finite()));
            }
            assert_eq!(
                [
                    m.sbcape[4],
                    m.sbcin[4],
                    m.mlcape[4],
                    m.srh01[4],
                    m.srh03[4],
                    m.shear06_kt[4],
                    m.stp[4],
                    m.uh25[4]
                ],
                [
                    s.sbcape,
                    s.sbcin,
                    s.mlcape,
                    s.srh01,
                    s.srh03,
                    s.shear06_kt,
                    s.stp,
                    s.uh25
                ]
            );
            close(m.t2_f[4], 83.93, 0.01);
            close(m.td2_f[4], 71.6, 0.01);
            close(m.mslp_hpa[4], 1022.6, 0.2);
            assert_eq!(m.refl_comp_dbz[4], 55.0);
            assert!(m.u500_mps[4] > 27.0 && m.v500_mps[4].abs() < 3.0);
        });
    }

    #[test]
    fn rh2m_handles_saturated_dry_and_invalid_inputs() {
        supercell(3, 1, 10, |g| {
            let g = ThermoColumnGrid {
                t2_k: &[303.15; 3],
                q2_kgkg: &[
                    saturation_q(1000.0, 303.15),
                    saturation_q(1000.0, 263.15),
                    saturation_q(1000.0, 305.15),
                ],
                ..g
            };
            let m = compute_meso_grid(&g);
            close(m.rh2m[0], 100.0, 0.001);
            // At 30 C with a -10 C dewpoint, e is about 2.87 of 42.46 hPa.
            close(m.rh2m[1], 6.75, 0.01);
            assert_eq!(m.rh2m[2], 100.0);
        });
        assert!(relative_humidity(f32::NAN, 0.0).is_nan());
        assert!(relative_humidity(25.0, f32::INFINITY).is_nan());
    }

    #[test]
    fn cape03_and_ehi_use_surface_parcel_and_low_level_helicity() {
        supercell(4, 3, 49, |g| {
            let m = compute_meso_grid(&g);
            for i in 0..g.nx * g.ny {
                assert!(m.cape03[i] > 0.0 && m.cape03[i] < m.sbcape[i]);
                assert!(m.srh01[i] > 0.0);
                assert_eq!(m.ehi[i], m.sbcape[i] * m.srh01[i] / 160_000.0);
            }
        });
        for bad in [-10.0, f32::NAN] {
            assert_eq!(ehi(bad, 150.0), 0.0);
            assert_eq!(ehi(2400.0, bad), 0.0);
            assert_eq!(ehi(bad, bad), 0.0);
        }
    }

    #[test]
    fn cape03_clips_buoyancy_before_integrating_positive_area() {
        let s = Air {
            z: 2000.0,
            p: 800.0,
            t: 280.0,
            q: 0.0,
        };
        // The layer spans 2–4 km. Test a trapezoid and zero crossings
        // on either side of 3 km, in both directions.
        for (b0, b1, below, total) in [
            (0.1, 0.3, 150.0, 400.0),
            (-0.1, 0.3, 25.0, 225.0),
            (-0.3, 0.1, 0.0, 25.0),
            (0.1, -0.3, 25.0, 25.0),
            (0.3, -0.1, 200.0, 225.0),
        ] {
            let mut parcel = Parcel::new(s, s);
            parcel.b = b0;
            let hi = Air {
                z: 4000.0,
                t: s.t / (1.0 + b1 / G),
                ..s
            };
            parcel.integrate(s.z, hi, true);
            close(parcel.cape03, below, 0.002);
            close(parcel.cape, total, 0.002);
            assert!(parcel.cape03 <= parcel.cape);
        }
    }

    #[test]
    fn vort500_solid_body_rotation_including_edges_and_corners() {
        for (nx, ny) in [(5, 4), (2, 2), (1, 4), (5, 1)] {
            supercell(nx, ny, 3, |g| {
                let omega = 0.001;
                let dx = 2000.0;
                let mut u = Vec::new();
                let mut v = Vec::new();
                for _ in 0..g.nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            u.push(-omega * dx * y as f32);
                            v.push(omega * dx * x as f32);
                        }
                    }
                }
                let m = compute_meso_grid(&ThermoColumnGrid {
                    dx_m: dx,
                    u_mps: &u,
                    v_mps: &v,
                    ..g
                });
                let expected = if nx < 2 || ny < 2 {
                    0.0
                } else {
                    2.0 * omega * 1e5
                };
                assert_eq!(m.vort500, vec![expected; nx * ny]);
            });
        }
    }

    #[test]
    fn vort500_centers_interior_differences_for_quadratic_winds() {
        supercell(3, 3, 2, |g| {
            // v = x² and u = -y² in grid coordinates. Each axis contributes
            // differences of 1, 2, 3 m/s per grid spacing.
            let m = compute_meso_grid(&ThermoColumnGrid {
                u_mps: &[0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -4.0, -4.0, -4.0].repeat(2),
                v_mps: &[0.0, 1.0, 4.0].repeat(6),
                ..g
            });
            for y in 0..3 {
                for x in 0..3 {
                    close(m.vort500[3 * y + x], (x + y + 2) as f32 * 100.0, 0.0001);
                }
            }
        });
    }

    #[test]
    fn bolton_and_parcel_temperatures() {
        close(es(0.0), 6.112, 0.0001);
        close(es(20.0), 23.369, 0.001);
        close(td_c(1000.0, 0.014884), 20.0, 0.01);
        let s = Air {
            z: 0.0,
            p: 1000.0,
            t: 303.15,
            q: saturation_q(1000.0, 293.15),
        };
        let parcel = Parcel::new(s, s);
        close(parcel.lcl_p, 864.77, 0.01);
        close(parcel.dry_t(parcel.lcl_p), 290.815, 0.001);
        let saturated = Air { t: 293.15, ..s };
        let mut wet = Parcel::new(saturated, saturated);
        close(wet.lcl_z, 0.0, 0.01);
        Parcel::moist_ascent([&mut wet], 1000.0, 500.0);
        // Reference integration with 0.01 hPa pressure steps.
        close(wet.t, 264.655, 0.03);
        close(wet.q, saturation_q(500.0, wet.t), 1e-7);
    }

    #[test]
    fn pressure_weighting_clips_partial_top_layer() {
        supercell(1, 1, 3, |g| {
            let s = Air {
                z: 0.0,
                p: 1000.0,
                t: 300.0,
                q: 0.016,
            };
            // Linear theta and q profiles sampled at irregular pressures.
            let g = ThermoColumnGrid {
                p_pa: &[98000.0, 92000.0, 84000.0],
                t_k: &[
                    301.0 * 0.98_f32.powf(KAPPA),
                    304.0 * 0.92_f32.powf(KAPPA),
                    308.0 * 0.84_f32.powf(KAPPA),
                ],
                qv_kgkg: &[0.014, 0.008, 0.0],
                ..g
            };
            let ml = mixed_layer(&g, 0, s);
            close(ml.t, 302.5, 0.0001);
            close(ml.q, 0.011, 1e-7);
        });
    }

    #[test]
    fn buoyancy_crossings_split_cape_and_cin() {
        let s = Air {
            z: 0.0,
            p: 1000.0,
            t: 300.0,
            q: 0.0,
        };
        let mut a = Parcel::new(s, s);
        a.b = -0.1;
        a.integrate(
            0.0,
            Air {
                z: 1000.0,
                t: s.t / (1.0 + 0.3 / G),
                ..s
            },
            true,
        );
        close(a.lfc.unwrap(), 250.0, 0.01);
        close(a.cin, -12.5, 0.001);
        close(a.cape, 112.5, 0.001);
        a.integrate(
            1000.0,
            Air {
                z: 2000.0,
                t: s.t / (1.0 - 0.3 / G),
                ..s
            },
            true,
        );
        close(a.cape, 187.5, 0.001);
        close(a.cin, -12.5, 0.001);
    }

    #[test]
    fn bunkers_and_signed_helicity_interpolate_layer_tops() {
        let mut h = Hodograph::default();
        let a = (2.0, 4.0);
        let b = (22.0, 4.0);
        h.segment(0.0, a, 6000.0, b);
        let (rm, shear, srh1, srh3) = h.finish(a, b);
        assert_eq!(rm, (12.0, -3.5));
        assert_eq!(shear, 20.0);
        close(srh1, -25.0, 0.0001);
        close(srh3, -75.0, 0.0001);
        let mut calm = Hodograph::default();
        calm.segment(0.0, a, 6000.0, a);
        assert_eq!(calm.finish(a, a), (a, 0.0, 0.0, 0.0));
    }

    #[test]
    fn fixed_layer_limits_and_updraft_clipping() {
        assert_eq!(stp(1500.0, 800.0, 150.0, 40.0, -20.0), 1.5);
        assert_eq!(stp(1500.0, 1500.0, 150.0, 20.0, -125.0), 0.25);
        assert_eq!(stp(1500.0, 800.0, 150.0, 12.4, 0.0), 0.0);
        assert_eq!(stp(1500.0, 2100.0, 150.0, 20.0, 0.0), 0.0);
        assert_eq!(stp(1500.0, 800.0, -100.0, 20.0, 0.0), 0.0);
        assert_eq!(stp(1500.0, 800.0, 150.0, 20.0, -200.0), 0.0);
        // w crosses zero at 3 km and reaches 4 m/s at 5 km.
        close(
            uh_segment(1000.0, 6000.0, -4.0, 6.0, 0.01, 0.01),
            40.0,
            0.001,
        );
        close(
            uh_segment(1000.0, 6000.0, 3.0, 3.0, -0.01, -0.01),
            -90.0,
            0.001,
        );
        assert_eq!(uh_segment(2000.0, 5000.0, -1.0, -2.0, 1.0, 1.0), 0.0);
    }

    #[test]
    fn lowest_level_fallback_and_domain_checks() {
        supercell(1, 1, 40, |g| {
            let g = ThermoColumnGrid {
                t2_k: &[],
                q2_kgkg: &[],
                psfc_pa: &[],
                ..g
            };
            let s = extract_sounding_at(&g, 34.0, -98.0).unwrap();
            close(s.t2_f, s.levels[0].t_c * 1.8 + 32.0, 0.001);
            assert_eq!(s.uh25, 0.0);
            assert!(extract_sounding_at(&g, 34.0, -99.0).is_none());
            assert!(extract_sounding_at(&g, f64::NAN, -98.0).is_none());
            let invalid = ThermoColumnGrid { nz: 0, ..g };
            assert!(extract_sounding_at(&invalid, 34.0, -98.0).is_none());
        });
        supercell(2, 2, 40, |g| {
            let rotated = ThermoColumnGrid {
                lats: &[33.0, 34.0, 34.0, 35.0],
                lons: &[-98.0, -97.0, -99.0, -98.0],
                ..g
            };
            assert!(extract_sounding_at(&rotated, 34.9, -97.1).is_none());
            assert!(extract_sounding_at(&rotated, 34.5, -97.5).is_some());
        });
    }

    #[test]
    fn stable_sounding_and_log_pressure_winds() {
        supercell(1, 1, 3, |g| {
            let g = ThermoColumnGrid {
                z_agl_m: &[100.0, 4000.0, 8000.0],
                p_pa: &[99000.0, 62500.0, 40000.0],
                t_k: &[302.0; 3],
                qv_kgkg: &[0.001; 3],
                q2_kgkg: &[0.001],
                u10_mps: &[3.0],
                v10_mps: &[4.0],
                u_mps: &[3.0, 5.0, 25.0],
                v_mps: &[4.0, 4.0, -6.0],
                ..g
            };
            let s = extract_sounding_at(&g, 34.0, -98.0).unwrap();
            assert!(s.lfc_m.is_nan());
            assert_eq!((s.sbcape, s.mlcape, s.stp), (0.0, 0.0, 0.0));
            let m = compute_meso_grid(&g);
            assert_eq!((m.cape03[0], m.ehi[0]), (0.0, 0.0));
            // 500 hPa is the geometric mean of 625 and 400 hPa.
            close(m.u500_mps[0], 15.0, 0.0001);
            close(m.v500_mps[0], -1.0, 0.0001);
            close(m.wind10_kt[0], 5.0 * KT, 0.0001);
            close(m.shear06_kt[0], 13.0 * KT, 0.0001);
        });
    }

    #[test]
    fn benchmark_frames() {
        for (side, levels) in [(120, 40), (168, 49)] {
            supercell(side, side, levels, |g| {
                let warm = compute_meso_grid(&g);
                let mut times = [std::time::Duration::ZERO; 7];
                for sample in &mut times {
                    let start = Instant::now();
                    let m = compute_meso_grid(&g);
                    *sample = start.elapsed();
                    assert_ne!(warm.id, m.id);
                    assert_eq!(warm.sbcape, m.sbcape);
                }
                times.sort();
                eprintln!(
                    "{side}×{side}×{levels} warm frames: median {:?}, best {:?}",
                    times[3], times[0]
                );
            });
        }
    }
}
