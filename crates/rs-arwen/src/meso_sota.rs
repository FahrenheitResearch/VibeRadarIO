//! Native WRF mass-grid diagnostics. Heights in m AGL, pressures in Pa,
//! temperatures in K and water vapor **mixing ratios** in kg/kg dry air.
//! Point and grid analyses use the same column solver. The pressure inversion
//! is a finite-domain diagnostic, with a fixed iteration budget and arbitrary
//! pressure datum. It is not a prediction of tornado occurrence.
//!
//! References: Peters et al. (2023), doi:10.1175/JAS-D-23-0003.1, especially
//! Eqs. 39–42 and Fig. 5. Thompson et al. (2007), doi:10.1175/WAF969.1.
//! Bunkers et al. (2000), Bolton (1980), Coffer et al. (2019).

use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Each field is a row-major array indexed by y * nx + x.
#[derive(Clone, Debug, Default)]
pub struct SotaMesoOutputs {
    /// Surface entraining CAPE (J/kg).
    pub ecape: Vec<f32>,
    /// Signed 0–500 m SRH (m²/s²).
    pub srh05: Vec<f32>,
    /// Signed effective inflow SRH (m²/s²).
    pub esrh: Vec<f32>,
    /// Effective significant tornado parameter with CIN.
    pub stp_eff: Vec<f32>,
    /// Right-moving supercell composite.
    pub scp: Vec<f32>,
    /// Saturated descent energy (J/kg).
    pub dcape: Vec<f32>,
    /// Surface moisture flux convergence (g/kg/h).
    pub mfc: Vec<f32>,
    /// Horizontal kinematic theta-e frontogenesis (K / 100 km / 3 h).
    pub frontogenesis: Vec<f32>,
    /// Positive streamwise alignment in the lowest 500 m (%).
    pub streamwise_frac: Vec<f32>,
    /// Mean upward dynamic pressure acceleration, 500–3000 m (0.01 m/s²).
    pub vppgf: Vec<f32>,
}

/// Same units and conventions as [`SotaMesoOutputs`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SotaPointDiagnostics {
    pub ecape: f32,
    pub srh05: f32,
    pub esrh: f32,
    pub stp_eff: f32,
    pub scp: f32,
    pub dcape: f32,
    pub streamwise_frac: f32,
    /// Angle between incoming surface flow and 0–500 m shear (0–180°).
    /// NaN if either vector has zero length.
    pub critical_angle_deg: f32,
}

const G: f64 = 9.80665;
const RD: f64 = 287.05;
const CP: f64 = 1004.0;
const LV: f64 = 2.5e6;
const EPS: f64 = 0.622;
const KAPPA: f64 = RD / CP;

#[derive(Clone, Copy, Debug, Default)]
struct Wind(f64, f64);

impl Wind {
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
    fn lerp(self, b: Self, f: f64) -> Self {
        Self(self.0 + f * (b.0 - self.0), self.1 + f * (b.1 - self.1))
    }
    fn dot(self, b: Self) -> f64 {
        self.0 * b.0 + self.1 * b.1
    }
    fn speed(self) -> f64 {
        self.dot(self).sqrt()
    }
}

#[derive(Clone, Copy, Default)]
struct Level {
    z: f64,
    p: f64,
    t: f64,
    r: f64,
    wind: Wind,
}

impl Level {
    fn tv(self) -> f64 {
        virtual_t(self.t, self.r)
    }

    fn h(self) -> f64 {
        CP * self.t + G * self.z + LV * self.r / (1.0 + self.r)
    }

    // Bolton's equivalent potential temperature, using dry-air pressure.
    fn theta_e(self) -> f64 {
        let e = (self.p * self.r / (EPS + self.r)).max(1e-8);
        let tl = self.t_lcl();
        self.t
            * (100000.0 / (self.p - e)).powf(0.2854)
            * (self.t / tl).powf(0.28 * self.r)
            * ((3036.0 / tl - 1.78) * self.r * (1.0 + 0.448 * self.r)).exp()
    }

    fn t_lcl(self) -> f64 {
        let e = (self.p * self.r / (EPS + self.r)).max(1e-8);
        let l = (e / 611.2).ln();
        let td = (273.15 + 243.5 * l / (17.67 - l)).min(self.t);
        56.0 + 1.0 / (1.0 / (td - 56.0) + (self.t / td).ln() / 800.0)
    }

    // Refine Bolton's initial estimate to the intersection of the dry
    // adiabat and constant mixing-ratio line with our own saturation law.
    // ln(es(T)) - ln(e0) - ln(T/T0)/kappa = 0.
    fn condensation(self) -> (f64, f64) {
        let e0 = (self.p * self.r / (EPS + self.r)).max(1e-8);
        if e0 >= es(self.t) {
            return (self.t, self.p);
        }
        let mut t = self.t_lcl();
        for _ in 0..4 {
            let residual = (es(t) / e0).ln() - (t / self.t).ln() / KAPPA;
            let slope = 17.67 * 243.5 / (t - 29.65).powi(2) - 1.0 / (KAPPA * t);
            let delta = residual / slope;
            t -= delta;
            if delta.abs() < 1e-6 {
                break;
            }
        }
        (t, self.p * (t / self.t).powf(1.0 / KAPPA))
    }

    fn valid(self) -> bool {
        self.z.is_finite()
            && self.p.is_finite()
            && self.p > 0.0
            && (100.0..400.0).contains(&self.t)
            && (0.0..1.0).contains(&self.r)
            && self.wind.speed().is_finite()
    }
}

fn virtual_t(t: f64, r: f64) -> f64 {
    t * (1.0 + r / EPS) / (1.0 + r)
}

fn es(t: f64) -> f64 {
    611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp()
}

fn rs(t: f64, p: f64) -> f64 {
    let e = es(t).min(0.99 * p);
    EPS * e / (p - e)
}

fn surface(w: &WrfFullState3D, i: usize) -> Level {
    let mut s = Level {
        z: 0.0,
        t: w.t2_k.get(i).copied().unwrap_or(f32::NAN) as f64,
        p: w.psfc_pa.get(i).copied().unwrap_or(f32::NAN) as f64,
        r: w.q2_kgkg.get(i).copied().unwrap_or(f32::NAN) as f64,
        wind: Wind(w.u10_mps[i] as f64, w.v10_mps[i] as f64),
    };
    if !s.valid() {
        s.t = w.t_k[i] as f64;
        s.r = w.qv_kgkg[i] as f64;
        s.p = w.p_pa[i] as f64;
    }
    s
}

fn profile(w: &WrfFullState3D, i: usize) -> Vec<Level> {
    let mut a = Vec::with_capacity(w.nz + 1);
    let s = surface(w, i);
    if !s.valid() {
        return a;
    }
    a.push(s);
    for k in 0..w.nz {
        let j = k * w.nx * w.ny + i;
        let l = Level {
            z: w.z_agl_m[j] as f64,
            t: w.t_k[j] as f64,
            p: w.p_pa[j] as f64,
            r: w.qv_kgkg[j] as f64,
            wind: Wind(w.u_mps[j] as f64, w.v_mps[j] as f64),
        };
        let last = a.last().unwrap();
        if l.valid() && l.z > last.z && l.p < last.p {
            a.push(l);
        }
    }
    a
}

// Pseudoadiabatic first law in pressure coordinates. RK4 works in either
// direction. Subdivide long steps (especially the wet-bulb return from LCL).
fn moist_step(mut t: f64, mut p: f64, end: f64) -> f64 {
    fn slope(t: f64, p: f64) -> f64 {
        let r = rs(t, p);
        (RD * t + LV * r) / (p * (CP + LV * LV * EPS * r / (RD * t * t)))
    }
    let n = ((end - p).abs() / (0.09 * end.min(p)))
        .ceil()
        .clamp(1.0, 256.0) as usize;
    let dp = (end - p) / n as f64;
    for _ in 0..n {
        let a = slope(t, p);
        let b = slope(t + 0.5 * dp * a, p + 0.5 * dp);
        let c = slope(t + 0.5 * dp * b, p + 0.5 * dp);
        let d = slope(t + dp * c, p + dp);
        t += dp * (a + 2.0 * (b + c) + d) / 6.0;
        p += dp;
    }
    t
}

/// Integrate only the positive part of a line, splitting exactly at zero.
fn positive(b0: f64, b1: f64, dz: f64) -> f64 {
    if b0.min(b1) >= 0.0 {
        return 0.5 * dz * (b0 + b1);
    }
    let hi = b0.max(b1);
    if hi <= 0.0 {
        return 0.0;
    }
    0.5 * dz * hi * hi / (b1 - b0).abs()
}

#[derive(Clone, Copy, Debug, Default)]
struct Lift {
    cape: f64,
    cin: f64,
    lcl: f64,
    el: f64,
}

impl Lift {
    // Accumulate CIN only below the first saturated positive area.
    // The last positive-to-negative crossing is the EL. An open buoyant
    // layer is truncated at the sounding top.
    fn segment(&mut self, z0: f64, z1: f64, b0: f64, b1: f64) {
        if self.cape == 0.0 && (z0 < self.lcl || b0 <= 0.0) {
            self.cin -= positive(-b0, -b1, z1 - z0);
        }
        if z0 >= self.lcl && b0.max(b1) > 0.0 {
            self.cape += positive(b0, b1, z1 - z0);
            self.el = if b1 < 0.0 {
                z0 + (z1 - z0) * b0 / (b0 - b1)
            } else {
                z1
            };
        }
    }
}

fn lift(a: &[Level], origin: Level) -> Lift {
    let (tl, pl) = origin.condensation();
    let mut out = Lift {
        lcl: if pl >= origin.p {
            origin.z
        } else {
            f64::INFINITY
        },
        ..Lift::default()
    };
    let mut t = origin.t;
    let mut b = G * (origin.tv() / a[0].tv() - 1.0);
    for pair in a.windows(2) {
        let (x, y) = (pair[0], pair[1]);
        let mut z = x.z;
        if x.p > pl && y.p <= pl {
            let f = (pl / x.p).ln() / (y.p / x.p).ln();
            z += f * (y.z - x.z);
            out.lcl = z;
            let bl = G * (virtual_t(tl, origin.r) / (x.tv() + f * (y.tv() - x.tv())) - 1.0);
            out.segment(x.z, z, b, bl);
            b = bl;
            t = tl;
        }
        let r = if y.p > pl {
            t = origin.t * (y.p / origin.p).powf(KAPPA);
            origin.r
        } else {
            t = moist_step(t, pl.min(x.p), y.p);
            rs(t, y.p)
        };
        let next = G * (virtual_t(t, r) / y.tv() - 1.0);
        out.segment(z, y.z, b, next);
        b = next;
    }
    out
}

fn mixed_layer(a: &[Level]) -> Level {
    let s = a[0];
    let floor = s.p - 10000.0;
    let mut sum = [0.0; 2];
    let mut depth = 0.0;
    let at_surface = |l: Level| [l.t * (s.p / l.p).powf(KAPPA), l.r];
    let mut lo = at_surface(s);
    for &l in &a[1..] {
        let hi = at_surface(l);
        let dp = (s.p - depth) - l.p;
        let use_dp = dp.min(10000.0 - depth);
        for j in 0..2 {
            sum[j] += use_dp * (lo[j] + 0.5 * (hi[j] - lo[j]) * use_dp / dp);
        }
        depth += use_dp;
        if l.p <= floor {
            break;
        }
        lo = hi;
    }
    Level {
        t: sum[0] / depth,
        r: sum[1] / depth,
        ..s
    }
}

fn downdraft(a: &[Level]) -> f64 {
    let mut source = 0;
    let mut minimum = f64::INFINITY;
    for (i, &l) in a.iter().enumerate() {
        if a[0].p - l.p > 40000.0 {
            break;
        }
        let theta = l.theta_e();
        if theta < minimum {
            source = i;
            minimum = theta;
        }
    }
    let l = a[source];
    let (tl, pl) = l.condensation();
    let mut tw = moist_step(tl, pl, l.p);
    let deficit = |t, e: Level| G * (1.0 - virtual_t(t, rs(t, e.p)) / e.tv());
    let mut d = deficit(tw, l);
    let mut energy = 0.0;
    for j in (0..source).rev() {
        tw = moist_step(tw, a[j + 1].p, a[j].p);
        let next = deficit(tw, a[j]);
        energy += positive(d, next, a[j + 1].z - a[j].z);
        d = next;
    }
    energy
}

// Exact solution of ds/dz = -epsilon (s - s_env) for linear environmental
// data. The series avoids cancellation for very weak entrainment.
fn mixing_weights(x: f64) -> (f64, f64) {
    if x < 1e-5 {
        return (x * (1.0 - x / 2.0), x * (0.5 - x / 6.0));
    }
    let mixed = 1.0 - (-x).exp();
    (mixed, 1.0 - mixed / x)
}

// Reversible liquid-water plume. h and total specific water are conserved
// between mixing events. Solve cp*T + Lv*qs(T,p) = h - gz by Newton iteration,
// then include the retained condensate in the parcel density temperature.
fn plume_state(h: f64, qt: f64, l: Level, guess: f64) -> (f64, f64, f64) {
    let heat = h - G * l.z;
    let dry = (heat - LV * qt) / CP;
    let qs = |t| {
        let e = es(t).min(0.99 * l.p);
        EPS * e / (l.p - (1.0 - EPS) * e)
    };
    let saturation_deficit = qs(dry) - qt;
    if saturation_deficit >= 0.0 {
        return (
            dry,
            dry * (1.0 + (1.0 / EPS - 1.0) * qt),
            saturation_deficit,
        );
    }
    let mut t = guess.max(dry).min(heat / CP);
    for _ in 0..12 {
        let q = qs(t);
        let dq = q * (1.0 + (1.0 - EPS) * q / EPS) * 17.67 * 243.5 / (t - 29.65).powi(2);
        let step = (CP * t + LV * q - heat) / (CP + LV * dq);
        t -= step;
        if step.abs() < 1e-5 {
            break;
        }
    }
    (t, t * (1.0 - qt + qs(t) / EPS), saturation_deficit)
}

fn plume_cape(a: &[Level], epsilon: f64) -> f64 {
    let mut h = a[0].h();
    let mut qt = a[0].r / (1.0 + a[0].r);
    let r0 = rs(a[0].t, a[0].p);
    let (mut t, mut b, mut deficit) = (a[0].t, 0.0, r0 / (1.0 + r0) - qt);
    let mut cape = 0.0;
    let mut cloudy = deficit <= 0.0;
    for pair in a.windows(2) {
        let (x, y) = (pair[0], pair[1]);
        let dz = y.z - x.z;
        let (mix, slope) = mixing_weights(epsilon * dz);
        let qx = x.r / (1.0 + x.r);
        h += mix * (x.h() - h) + slope * (y.h() - x.h());
        qt += mix * (qx - qt) + slope * (y.r / (1.0 + y.r) - qx);
        let (next_t, density_t, next_deficit) = plume_state(h, qt, y, t - 0.005 * dz);
        let next = G * (density_t / y.tv() - 1.0);
        if cloudy {
            cape += positive(b, next, dz);
        } else if next_deficit <= 0.0 {
            let f = deficit / (deficit - next_deficit);
            cape += positive(b + f * (next - b), next, dz * (1.0 - f));
            cloudy = true;
        }
        t = next_t;
        deficit = next_deficit;
        b = next;
    }
    cape
}

// Peters et al. (2023), numerical version of the non-augmented closure.
// Continuity gives R = 2 sigma H V_sr / (pi alpha sqrt(2 E)), where the
// inflow integration depth H is approximated by the undiluted EL. The
// observed 0–1 km mean speed supplies V_sr. Solve E = CAPE_plume(eps(E))
// directly in place of the paper's analytic NCAPE approximation.
fn entraining_cape(a: &[Level], sb: Lift, sr_speed: f64) -> f64 {
    if sb.cape <= 0.0 || sb.el <= 0.0 || sr_speed <= 1e-8 {
        return 0.0;
    }
    const K2: f64 = 0.18;
    const PR: f64 = 1.0 / 3.0;
    const MIX: f64 = 120.0;
    const ALPHA: f64 = 0.8;
    const SIGMA: f64 = 1.131;
    let r2_e = 0.5 * (2.0 * SIGMA * sb.el * sr_speed / (PI * ALPHA)).powi(2);
    let eps_per_j = 2.0 * K2 * MIX / (PR * r2_e);
    let mut lo = 0.0;
    let mut hi = sb.cape;
    let mut flo = plume_cape(a, 0.0);
    if flo <= 0.0 {
        return 0.0;
    }
    let mut fhi = plume_cape(a, hi * eps_per_j) - hi;
    if fhi >= 0.0 {
        return hi;
    }
    // Illinois false position: downweight a repeatedly retained endpoint.
    // For a badly conditioned sounding finish with pure bisection.
    let mut last = 0;
    for iteration in 0..32 {
        let f = if iteration < 12 {
            flo / (flo - fhi)
        } else {
            0.5
        };
        let e = lo + (hi - lo) * f;
        let residual = plume_cape(a, e * eps_per_j) - e;
        if residual.abs() < 0.05 || hi - lo < 0.05 {
            return e;
        }
        if residual > 0.0 {
            lo = e;
            flo = residual;
            if last == 1 {
                fhi *= 0.5;
            }
            last = 1;
        } else {
            hi = e;
            fhi = residual;
            if last == -1 {
                flo *= 0.5;
            }
            last = -1;
        }
    }
    0.5 * (lo + hi)
}

fn wind_at(a: &[Level], z: f64) -> Wind {
    let k = a.partition_point(|l| l.z < z);
    if k == 0 || k == a.len() {
        return a[k.saturating_sub(1)].wind;
    }
    let (x, y) = (a[k - 1], a[k]);
    x.wind.lerp(y.wind, (z - x.z) / (y.z - x.z))
}

#[derive(Default)]
struct Layer {
    mean: Wind,
    speed: f64,
    srh: f64,
    streamwise: f64,
}

// Piecewise linear hodograph. The shear-parallel component varies linearly
// along each segment; its perpendicular component is constant. Integrate
// speed and signed streamwise cosine analytically, including partial cells.
fn layer(a: &[Level], base: f64, top: f64, storm: Wind) -> Layer {
    let top = top.min(a.last().unwrap().z);
    let mut out = Layer::default();
    if top <= base {
        return out;
    }
    let mut z = base;
    let mut u = wind_at(a, z).sub(storm);
    for l in &a[a.partition_point(|l| l.z <= base)..] {
        let end = l.z.min(top);
        let v = u.lerp(l.wind.sub(storm), (end - z) / (l.z - z));
        let weight = (end - z) / (top - base);
        out.mean.0 += 0.5 * weight * (u.0 + v.0);
        out.mean.1 += 0.5 * weight * (u.1 + v.1);
        let d = v.sub(u);
        let shear = d.speed();
        let helicity = u.1 * d.0 - u.0 * d.1;
        out.srh += helicity;
        if shear > 1e-7 {
            let x = u.dot(d) / shear;
            let y = x + shear;
            let perp = helicity / shear;
            let arc = if perp.abs() > 1e-10 {
                (y / perp.abs()).asinh() - (x / perp.abs()).asinh()
            } else {
                0.0
            };
            out.streamwise += weight * perp * arc / shear;
            out.speed +=
                weight * (y * v.speed() - x * u.speed() + perp * perp * arc) / (2.0 * shear);
        } else {
            out.speed += weight * u.speed();
        }
        if end >= top {
            break;
        }
        z = end;
        u = v;
    }
    out
}

fn bunkers_rm(a: &[Level]) -> Wind {
    let zero = Wind::default();
    let top = a.last().unwrap().z.min(6000.0);
    let mean = layer(a, 0.0, top, zero).mean;
    let depth = 500.0_f64.min(top / 2.0);
    let d = layer(a, top - depth, top, zero)
        .mean
        .sub(layer(a, 0.0, depth, zero).mean);
    if d.speed() < 1e-6 {
        return mean;
    }
    let k = 7.5 / d.speed();
    Wind(mean.0 + k * d.1, mean.1 - k * d.0)
}

// Search all launch levels until the first contiguous qualifying layer
// closes and the lowest 300 hPa have been evaluated for MUCAPE.
fn inflow(a: &[Level], sb: Lift) -> (Option<(f64, f64)>, Lift) {
    let mut bounds = None;
    let mut closed = false;
    let mut mu = sb;
    for (j, &l) in a.iter().enumerate() {
        let in_mu = a[0].p - l.p <= 30000.0;
        if closed && !in_mu {
            break;
        }
        let parcel = if j == 0 { sb } else { lift(&a[j..], l) };
        if in_mu && parcel.cape > mu.cape {
            mu = parcel;
        }
        if !closed && parcel.cape >= 100.0 && parcel.cin >= -250.0 {
            let (_, top) = bounds.get_or_insert((l.z, l.z));
            *top = l.z;
        } else if bounds.is_some() {
            closed = true;
        }
    }
    (bounds, mu)
}

fn composites(ml: Lift, mu: Lift, base: f64, srh: f64, shear: f64) -> (f32, f32) {
    let cyclonic = srh.max(0.0);
    let stp = if base > 0.0 || shear < 12.5 {
        0.0
    } else {
        ml.cape / 1500.0
            * ((2000.0 - ml.lcl) / 1000.0).clamp(0.0, 1.0)
            * (cyclonic / 150.0)
            * (shear / 20.0).min(1.5)
            * ((200.0 + ml.cin) / 150.0).clamp(0.0, 1.0)
    };
    let scp = if shear < 10.0 {
        0.0
    } else {
        mu.cape / 1000.0 * (cyclonic / 50.0) * (shear / 20.0).min(1.0)
    };
    (stp as f32, scp as f32)
}

/// Single-column path, no horizontal stencils or pressure solve. Returns
/// zeros for an out-of-range column or fewer than two usable levels.
pub fn compute_sota_point_diagnostics(
    wrf: &WrfFullState3D,
    col_idx: usize,
) -> SotaPointDiagnostics {
    if col_idx >= wrf.nx * wrf.ny || wrf.nz == 0 {
        return SotaPointDiagnostics::default();
    }
    let a = profile(wrf, col_idx);
    if a.len() < 2 {
        return SotaPointDiagnostics::default();
    }
    let storm = bunkers_rm(&a);
    let low = layer(&a, 0.0, 500.0, storm);
    let shear = wind_at(&a, 500.0).sub(a[0].wind);
    let incoming = storm.sub(a[0].wind);
    let cos = incoming.dot(shear) / (incoming.speed() * shear.speed());
    let sb = lift(&a, a[0]);
    let (bounds, mu) = inflow(&a, sb);
    let mut out = SotaPointDiagnostics {
        ecape: entraining_cape(&a, sb, layer(&a, 0.0, 1000.0, storm).speed) as f32,
        srh05: low.srh as f32,
        streamwise_frac: (100.0 * low.streamwise.clamp(0.0, 1.0)) as f32,
        critical_angle_deg: cos.clamp(-1.0, 1.0).acos().to_degrees() as f32,
        dcape: downdraft(&a) as f32,
        ..Default::default()
    };
    if let Some((base, top)) = bounds {
        let srh = layer(&a, base, top, storm).srh;
        let ebwd = wind_at(&a, 0.5 * (base + mu.el.max(base)))
            .sub(wind_at(&a, base))
            .speed();
        out.esrh = srh as f32;
        (out.stp_eff, out.scp) = composites(lift(&a, mixed_layer(&a)), mu, base, srh, ebwd);
    }
    out
}

// Orthogonal curvilinear grid. WRF winds are grid-relative, so include
// rotation of the local basis via the spatial derivatives of scale factors.
#[derive(Clone, Copy)]
struct Metric {
    west: usize,
    east: usize,
    south: usize,
    north: usize,
    dx: f64,
    dy: f64,
    inv_x: f64,
    inv_y: f64,
    bend_x: f64,
    bend_y: f64,
}

impl Metric {
    fn gradient(self, value: impl Fn(usize) -> f64) -> (f64, f64) {
        (
            (value(self.east) - value(self.west)) * self.inv_x,
            (value(self.north) - value(self.south)) * self.inv_y,
        )
    }
}

fn metrics(w: &WrfFullState3D) -> Vec<Metric> {
    let distance = |i: usize, j: usize, count: usize| {
        if count > 0 {
            let lat = |k: usize| (w.lats[k] as f64).to_radians();
            let dlon = (w.lons[j] as f64 - w.lons[i] as f64).to_radians();
            let h = ((lat(j) - lat(i)) / 2.0).sin().powi(2)
                + lat(i).cos() * lat(j).cos() * (dlon / 2.0).sin().powi(2);
            let spacing = 12742000.0 * h.sqrt().asin() / count as f64;
            if spacing.is_finite() && spacing > 0.01 {
                return spacing;
            }
        }
        w.dx_m.max(0.01) as f64
    };
    let n = w.nx * w.ny;
    let raw: Vec<_> = (0..n)
        .into_par_iter()
        .map(|i| {
            let x = i % w.nx;
            let west = if x > 0 { i - 1 } else { i };
            let east = if x + 1 < w.nx { i + 1 } else { i };
            let south = if i >= w.nx { i - w.nx } else { i };
            let north = if i + w.nx < n { i + w.nx } else { i };
            let nx = east - west;
            let ny = (north - south) / w.nx;
            let dx = distance(west, east, nx);
            let dy = distance(south, north, ny);
            Metric {
                west,
                east,
                south,
                north,
                dx,
                dy,
                inv_x: 1.0 / (dx * nx.max(1) as f64),
                inv_y: 1.0 / (dy * ny.max(1) as f64),
                bend_x: 0.0,
                bend_y: 0.0,
            }
        })
        .collect();
    raw.par_iter()
        .map(|&m| Metric {
            bend_x: m.gradient(|j| raw[j].dx).1 / m.dx,
            bend_y: m.gradient(|j| raw[j].dy).0 / m.dy,
            ..m
        })
        .collect()
}

fn surface_forcing(w: &WrfFullState3D, grid: &[Metric]) -> (Vec<f32>, Vec<f32>) {
    let fields: Vec<_> = (0..grid.len())
        .into_par_iter()
        .map(|i| {
            let s = surface(w, i);
            (s.theta_e(), s.r * s.wind.0, s.r * s.wind.1)
        })
        .collect();
    grid.par_iter()
        .enumerate()
        .map(|(i, &m)| {
            let (tx, ty) = m.gradient(|j| fields[j].0);
            let (ux, uy) = m.gradient(|j| w.u10_mps[j] as f64);
            let (vx, vy) = m.gradient(|j| w.v10_mps[j] as f64);
            let u = w.u10_mps[i] as f64;
            let v = w.v10_mps[i] as f64;
            let div = m.gradient(|j| fields[j].1).0
                + m.gradient(|j| fields[j].2).1
                + fields[i].1 * m.bend_y
                + fields[i].2 * m.bend_x;
            let mag = (tx * tx + ty * ty).sqrt();
            let frnt = if mag > 1e-12 {
                -(tx * tx * (ux + v * m.bend_x)
                    + ty * ty * (vy + u * m.bend_y)
                    + tx * ty * (uy + vx - v * m.bend_y - u * m.bend_x))
                    / mag
            } else {
                0.0
            };
            ((-3.6e6 * div) as f32, (100000.0 * 10800.0 * frnt) as f32)
        })
        .unzip()
}

fn density(w: &WrfFullState3D, j: usize) -> f64 {
    w.p_pa[j] as f64 / (RD * virtual_t(w.t_k[j] as f64, w.qv_kgkg[j].max(0.0) as f64))
}

// Return (Poisson RHS, cell depth). A nonuniform three-point derivative
// is exact for quadratics in the interior. Convert wind gradients on sloping
// mass levels to constant-MSL gradients by the chain rule.
fn pressure_source(w: &WrfFullState3D, m: Metric, j: usize) -> (f64, f64) {
    let n = w.nx * w.ny;
    let i = j % n;
    let off = j - i;
    let bottom = j < n;
    let top = j + n >= n * w.nz;
    let lo = if bottom { j } else { j - n };
    let hi = if top { j } else { j + n };
    let z = |k: usize| w.z_agl_m[k] as f64;
    let down = if bottom { z(hi) - z(j) } else { z(j) - z(lo) };
    let up = if top { down } else { z(hi) - z(j) };
    let (zx, zy) = m.gradient(|k| z(off + k) + w.hgt_m[k] as f64);
    let grad = |f: &[f32]| {
        let dz = if bottom || top {
            (f[hi] as f64 - f[lo] as f64) / (z(hi) - z(lo))
        } else {
            (up / down * (f[j] as f64 - f[lo] as f64) + down / up * (f[hi] as f64 - f[j] as f64))
                / (down + up)
        };
        let (x, y) = m.gradient(|k| f[off + k] as f64);
        (x - zx * dz, y - zy * dz, dz)
    };
    let (ux, uy, uz) = grad(&w.u_mps);
    let (vx, vy, vz) = grad(&w.v_mps);
    let (wx, wy, wz) = grad(&w.w_mps);
    let (u, v) = (w.u_mps[j] as f64, w.v_mps[j] as f64);
    let trace = (ux + v * m.bend_x).powi(2)
        + (vy + u * m.bend_y).powi(2)
        + wz * wz
        + 2.0 * ((uy - v * m.bend_y) * (vx - u * m.bend_x) + uz * wx + vz * wy);
    (-density(w, j) * trace, 0.5 * (up + down))
}

#[derive(Clone, Copy, Default)]
struct Stencil {
    weights: [f32; 6],
    forcing: f32,
}

// Store the two colors separately. Each row has ceil(nx/2) slots, with
// one unused slot on alternate rows for odd nx. All neighbor reads during
// a half-sweep are from the immutable opposite color.
struct Pressure {
    nx: usize,
    ny: usize,
    values: [Vec<f32>; 2],
}

impl Pressure {
    fn at(&self, i: usize, k: usize) -> f64 {
        let (x, y) = (i % self.nx, i / self.nx);
        self.values[(x + y + k) & 1][(k * self.ny + y) * self.nx.div_ceil(2) + x / 2] as f64
    }
}

fn relax(current: &mut [f32], other: &[f32], rows: &[Stencil], color: usize, nx: usize, ny: usize) {
    let stride = nx.div_ceil(2);
    let plane = stride * ny;
    current
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(row, dst)| {
            let k = row / ny;
            let y = row % ny;
            let first = (k + y + color) & 1;
            let start = row * stride;
            let bottom = start.saturating_sub(plane);
            let top = (start + plane).min(other.len() - stride);
            let south = start.saturating_sub(stride);
            let north = (start + stride).min(other.len() - stride);
            for (l, p) in dst.iter_mut().take((nx + 1 - first) / 2).enumerate() {
                let c = start + l;
                let s = rows[c];
                let [w, e, s_y, n_y, b, t] = s.weights;
                let right = c + first;
                // At a closed face the weight is zero; clamp only to keep
                // even the unused neighbor address in bounds.
                let target = w * other[right.saturating_sub(1)]
                    + e * other[right.min(other.len() - 1)]
                    + s_y * other[south + l]
                    + n_y * other[north + l]
                    + b * other[bottom + l]
                    + t * other[top + l]
                    - s.forcing;
                *p += 1.65 * (target - *p);
            }
        });
}

// Finite-volume, seven-point Laplacian on locally orthogonal columns.
// Adjacent cells share face conductances. Zero external conductance gives
// homogeneous Neumann conditions. The source must have zero volume integral;
// the solution is reported relative to its volume-weighted mean.
fn dynamic_pressure(w: &WrfFullState3D, grid: &[Metric]) -> Option<Pressure> {
    let n = grid.len();
    if w.nz < 2 || n == 0 {
        return None;
    }
    let source: Vec<_> = (0..n * w.nz)
        .into_par_iter()
        .map(|j| pressure_source(w, grid[j % n], j))
        .collect();
    let volume = |j: usize| {
        let m = grid[j % n];
        m.dx * m.dy * source[j].1
    };
    let mut total = 0.0;
    let mut integral = 0.0;
    for (j, &(rhs, dz)) in source.iter().enumerate() {
        if !rhs.is_finite()
            || !dz.is_finite()
            || dz <= 0.0
            || (j >= n && w.z_agl_m[j] <= w.z_agl_m[j - n])
        {
            return None;
        }
        total += volume(j);
        integral += rhs * volume(j);
    }
    let mean = integral / total;
    let stride = w.nx.div_ceil(2);
    let len = stride * w.ny * w.nz;
    let stencil = |color: usize| -> Vec<Stencil> {
        (0..len)
            .into_par_iter()
            .map(|c| {
                let row = c / stride;
                let k = row / w.ny;
                let y = row % w.ny;
                let x = 2 * (c % stride) + ((color + k + y) & 1);
                if x >= w.nx {
                    return Stencil::default();
                }
                let i = y * w.nx + x;
                let j = k * n + i;
                let m = grid[i];
                let horizontal = |q: usize, along_x: bool| {
                    if q == i {
                        return 0.0;
                    }
                    let neighbor = grid[q];
                    let dz = 0.5 * (source[j].1 + source[k * n + q].1);
                    let aspect = (m.dy + neighbor.dy) / (m.dx + neighbor.dx);
                    if along_x { dz * aspect } else { dz / aspect }
                };
                let vertical =
                    |q: usize| m.dx * m.dy / (w.z_agl_m[j] as f64 - w.z_agl_m[q] as f64).abs();
                let conductance = [
                    horizontal(m.west, true),
                    horizontal(m.east, true),
                    horizontal(m.south, false),
                    horizontal(m.north, false),
                    if k > 0 { vertical(j - n) } else { 0.0 },
                    if k + 1 < w.nz { vertical(j + n) } else { 0.0 },
                ];
                let diag: f64 = conductance.iter().sum();
                Stencil {
                    weights: conductance.map(|d| (d / diag) as f32),
                    forcing: ((source[j].0 - mean) * volume(j) / diag) as f32,
                }
            })
            .collect()
    };
    let (red, black) = rayon::join(|| stencil(0), || stencil(1));
    let mut a = vec![0.0; len];
    let mut b = vec![0.0; len];
    for _ in 0..24 {
        relax(&mut a, &b, &red, 0, w.nx, w.ny);
        relax(&mut b, &a, &black, 1, w.nx, w.ny);
    }
    let mut p = Pressure {
        nx: w.nx,
        ny: w.ny,
        values: [a, b],
    };
    let datum = (0..n * w.nz)
        .map(|j| p.at(j % n, j / n) * volume(j))
        .sum::<f64>()
        / total;
    for v in &mut p.values {
        v.par_iter_mut().for_each(|x| *x -= datum as f32);
    }
    Some(p)
}

fn acceleration(w: &WrfFullState3D, p: &Pressure, i: usize) -> f32 {
    let n = w.nx * w.ny;
    let mut impulse = 0.0;
    let mut depth = 0.0;
    for k in 1..w.nz {
        let j = k * n + i;
        let z0 = w.z_agl_m[j - n] as f64;
        let z1 = w.z_agl_m[j] as f64;
        let bottom = z0.max(500.0);
        let top = z1.min(3000.0);
        if top > bottom {
            let f = (0.5 * (bottom + top) - z0) / (z1 - z0);
            let alpha = (1.0 - f) / density(w, j - n) + f / density(w, j);
            impulse -= alpha * (p.at(i, k) - p.at(i, k - 1)) * (top - bottom) / (z1 - z0);
            depth += top - bottom;
        }
        if z1 >= 3000.0 {
            break;
        }
    }
    if depth > 0.0 {
        (100.0 * impulse / depth) as f32
    } else {
        0.0
    }
}

/// Compute all ten fields from a decoded frame. Surface and volume buffers
/// follow [`WrfFullState3D`]'s shape contract. A missing vertical domain or
/// invalid pressure stencil disables the nonlocal pressure diagnostic.
pub fn compute_sota_meso(wrf: &WrfFullState3D) -> SotaMesoOutputs {
    let n = wrf.nx * wrf.ny;
    if n == 0 || wrf.nz == 0 {
        return SotaMesoOutputs {
            ecape: vec![0.0; n],
            srh05: vec![0.0; n],
            esrh: vec![0.0; n],
            stp_eff: vec![0.0; n],
            scp: vec![0.0; n],
            dcape: vec![0.0; n],
            mfc: vec![0.0; n],
            frontogenesis: vec![0.0; n],
            streamwise_frac: vec![0.0; n],
            vppgf: vec![0.0; n],
        };
    }
    let grid = metrics(wrf);
    let (mfc, frontogenesis) = surface_forcing(wrf, &grid);
    let vppgf = if let Some(p) = dynamic_pressure(wrf, &grid) {
        (0..n)
            .into_par_iter()
            .map(|i| acceleration(wrf, &p, i))
            .collect()
    } else {
        vec![0.0; n]
    };
    let points: Vec<_> = (0..n)
        .into_par_iter()
        .map(|i| compute_sota_point_diagnostics(wrf, i))
        .collect();
    SotaMesoOutputs {
        ecape: points.iter().map(|p| p.ecape).collect(),
        srh05: points.iter().map(|p| p.srh05).collect(),
        esrh: points.iter().map(|p| p.esrh).collect(),
        stp_eff: points.iter().map(|p| p.stp_eff).collect(),
        scp: points.iter().map(|p| p.scp).collect(),
        dcape: points.iter().map(|p| p.dcape).collect(),
        streamwise_frac: points.iter().map(|p| p.streamwise_frac).collect(),
        mfc,
        frontogenesis,
        vppgf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sounding(nz: usize) -> Vec<Level> {
        let mut a = vec![Level {
            t: 303.0,
            p: 100000.0,
            r: 0.018,
            z: 0.0,
            wind: Wind(1.0, 4.0),
        }];
        for k in 1..=nz {
            let prev = a[k - 1];
            let f = k as f64 / nz as f64;
            let z = 16000.0 * f * (0.25 + 0.75 * f);
            let t = 303.0 - 0.0076 * z.min(12000.0);
            let p = prev.p * (-G * (z - prev.z) / (RD * 0.5 * (prev.t + t))).exp();
            let r = (0.018 * (-z / 2400.0).exp()).min(0.85 * rs(t, p));
            a.push(Level {
                z,
                t,
                p,
                r,
                wind: Wind(1.0 + 0.004 * z, 4.0 + 9.0 * (z / 1200.0).min(1.0)),
            });
        }
        a
    }

    fn frame(nx: usize, ny: usize, nz: usize) -> WrfFullState3D {
        let a = sounding(nz);
        let n = nx * ny;
        let vol = |field: fn(Level) -> f64| {
            a[1..]
                .iter()
                .flat_map(|&l| std::iter::repeat_n(field(l) as f32, n))
                .collect()
        };
        WrfFullState3D {
            nx,
            ny,
            nz,
            dx_m: 500.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![0.0; n],
            lons: vec![0.0; n],
            hgt_m: vec![0.0; n],
            t2_k: vec![303.0; n],
            psfc_pa: vec![100000.0; n],
            q2_kgkg: vec![0.018; n],
            u10_mps: vec![1.0; n],
            v10_mps: vec![4.0; n],
            z_agl_m: vol(|l| l.z),
            p_pa: vol(|l| l.p),
            t_k: vol(|l| l.t),
            qv_kgkg: vol(|l| l.r),
            u_mps: vol(|l| l.wind.0),
            v_mps: vol(|l| l.wind.1),
            w_mps: vec![0.0; n * nz],
            qr_kgkg: vec![0.0; n * nz],
            qg_kgkg: vec![0.0; n * nz],
            qh_kgkg: vec![0.0; n * nz],
            refl_dbz: vec![-40.0; n * nz],
            zdr_db: None,
            cc: None,
        }
    }

    #[test]
    fn entrainment_responds_to_inflow_and_free_tropospheric_drying() {
        let a = sounding(96);
        let sb = lift(&a, a[0]);
        let speed = |p: &[Level]| layer(p, 0.0, 1000.0, bunkers_rm(p)).speed;
        let e = entraining_cape(&a, sb, speed(&a));
        assert!(e > 0.0 && e < sb.cape, "ECAPE={e}, SB={sb:?}");
        let radius = 2.0 * 1.131 * sb.el * speed(&a) / (PI * 0.8 * (2.0 * e).sqrt());
        let epsilon = 2.0 * 0.18 * 120.0 / ((1.0 / 3.0) * radius.powi(2));
        assert!((plume_cape(&a, epsilon) - e).abs() < 0.05);
        let mut dry = a.clone();
        for l in &mut dry {
            if (2000.0..7000.0).contains(&l.z) {
                // Preserve environmental density and isolate the effect of
                // moisture on entrainment from the virtual correction to CAPE.
                let tv = l.tv();
                l.r *= 0.08;
                l.t = tv / virtual_t(1.0, l.r);
            }
        }
        let dry_sb = lift(&dry, dry[0]);
        assert!((dry_sb.cape - sb.cape).abs() < 1e-6);
        let dry_e = entraining_cape(&dry, dry_sb, speed(&dry));
        assert!(dry_e < e - 1.0, "dry={dry_e}, control={e}");
        let mut strong = a.clone();
        for l in &mut strong {
            l.wind.0 += 0.006 * l.z;
        }
        assert!(speed(&strong) > speed(&a));
        let strong_e = entraining_cape(&strong, sb, speed(&strong));
        assert!(
            strong_e > e && strong_e <= sb.cape,
            "strong={strong_e}, control={e}"
        );
        assert_eq!(entraining_cape(&a, sb, 0.0), 0.0);
        assert_eq!(entraining_cape(&a, Lift::default(), 20.0), 0.0);
    }

    #[test]
    fn mixing_and_saturation_conserve_energy_and_total_water() {
        let (w, slope) = mixing_weights(1.0);
        assert!((1.0 - w - (-1.0_f64).exp()).abs() < 1e-12);
        assert!((slope - (-1.0_f64).exp()).abs() < 1e-12);
        let a = sounding(49);
        let h = a[0].h();
        let qt = a[0].r / (1.0 + a[0].r);
        for &l in &a[1..] {
            let (t, density_t, _) = plume_state(h, qt, l, l.t);
            let r = rs(t, l.p);
            let q = qt.min(r / (1.0 + r));
            assert!((CP * t + G * l.z + LV * q - h).abs() < 0.01);
            assert!((density_t / t - (1.0 - qt + q / EPS)).abs() < 1e-8);
        }
    }

    #[test]
    fn helicity_and_alignment_clip_segments_at_exact_heights() {
        let mut a = sounding(20);
        for l in &mut a {
            l.wind = Wind(0.02 * l.z, 10.0);
        }
        let layer_05 = layer(&a, 0.0, 500.0, Wind::default());
        assert!((layer_05.srh - 100.0).abs() < 1e-8);
        assert!((layer(&a, 200.0, 425.0, Wind::default()).srh - 45.0).abs() < 1e-8);
        assert!((layer_05.streamwise - 1.0_f64.asinh()).abs() < 1e-8);
        let mut spiral: Vec<_> = (0..=20)
            .map(|i| {
                let angle = 0.025 * PI * i as f64;
                Level {
                    z: 25.0 * i as f64,
                    wind: Wind(10.0 * angle.sin(), 10.0 * angle.cos()),
                    ..Level::default()
                }
            })
            .collect();
        let frac = |p: &[Level]| 100.0 * layer(p, 0.0, 500.0, Wind::default()).streamwise.max(0.0);
        assert!(frac(&spiral) > 99.9);
        for l in &mut spiral {
            l.wind.0 *= -1.0;
        }
        assert!(frac(&spiral) < 15.0);
        for l in &mut spiral {
            l.wind = Wind(5.0 + l.z / 50.0, 0.0);
        }
        assert_eq!(frac(&spiral), 0.0);
    }

    #[test]
    fn elevated_layer_stops_at_first_failure_and_composites_use_caps() {
        let mut a = sounding(64);
        a[0].r = 0.001;
        a[0].t = 285.0;
        a[4].r = 0.0001;
        let sb = lift(&a, a[0]);
        assert!(sb.cape < 100.0);
        assert!(lift(&a[5..], a[5]).cape >= 100.0);
        let (bounds, _) = inflow(&a, sb);
        assert_eq!(bounds, Some((a[1].z, a[3].z)));
        let ml = Lift {
            cape: 1500.0,
            cin: -25.0,
            lcl: 900.0,
            el: 12000.0,
        };
        let mu = Lift { cape: 1000.0, ..ml };
        let indices = |base, shear| composites(ml, mu, base, 150.0, shear);
        assert_eq!(indices(0.0, 40.0), (1.5, 3.0));
        assert_eq!(indices(0.0, 12.5), (0.625, 1.875));
        assert_eq!(indices(0.0, 10.0), (0.0, 1.5));
        assert_eq!(indices(0.0, 9.9), (0.0, 0.0));
        assert_eq!(indices(1.0, 20.0), (0.0, 3.0));
        for suppressed in [Lift { cin: -200.0, ..ml }, Lift { lcl: 2000.0, ..ml }] {
            assert_eq!(composites(suppressed, mu, 0.0, 150.0, 25.0).0, 0.0);
        }
    }

    #[test]
    fn lcl_and_split_buoyancy_areas() {
        let a = sounding(49);
        for &l in &a {
            let (t, p) = l.condensation();
            assert!((rs(t, p) - l.r).abs() < 1e-10);
            assert!((t * (l.p / p).powf(KAPPA) - l.t).abs() < 1e-9);
        }
        let mut parcel = Lift {
            lcl: 500.0,
            ..Lift::default()
        };
        parcel.segment(0.0, 500.0, 0.0, -0.2);
        parcel.segment(500.0, 800.0, -0.2, 0.4);
        parcel.segment(800.0, 1000.0, 0.4, -0.4);
        assert!((parcel.cin + 60.0).abs() < 1e-9);
        assert!((parcel.cape - 60.0).abs() < 1e-9);
        assert_eq!(parcel.el, 900.0);
        let mut warm = Lift::default();
        warm.segment(0.0, 100.0, 0.1, -0.1);
        assert_eq!(warm.cin, 0.0);
        assert!((warm.cape - 2.5).abs() < 1e-9);
    }

    #[test]
    fn dry_elevated_mixed_layer_and_saturated_neutral_descent() {
        let mut dry = sounding(80);
        for l in &mut dry {
            if (2000.0..5000.0).contains(&l.z) {
                l.r = 0.001;
                l.t = 288.0 - 0.009 * (l.z - 2000.0);
            }
        }
        let d = downdraft(&dry);
        assert!(d > 800.0, "DCAPE={d}");
        let mut wet = sounding(80);
        wet[0].r = rs(wet[0].t, wet[0].p);
        for j in 1..wet.len() {
            let prev = wet[j - 1];
            wet[j].t = moist_step(prev.t, prev.p, wet[j].p);
            wet[j].r = rs(wet[j].t, wet[j].p);
        }
        assert!(downdraft(&wet) < 1.0);
        // Exercise descent from aloft even when the minimum theta-e in
        // a neutral column would otherwise be at the surface.
        let mut t = wet[35].t;
        for j in (0..35).rev() {
            t = moist_step(t, wet[j + 1].p, wet[j].p);
        }
        assert!((t - wet[0].t).abs() < 0.001);
    }

    #[test]
    fn dryline_flux_and_frontogenesis_use_local_metric_and_units() {
        let mut w = frame(7, 5, 8);
        w.dx_m = 3000.0;
        for i in 0..35 {
            let x = (i % 7) as f32 - 3.0;
            let y = (i / 7) as f32 - 2.0;
            w.lats[i] = (y * 2000.0 / 6371000.0).to_degrees();
            w.lons[i] = (x * 1000.0 / 6371000.0).to_degrees();
            w.u10_mps[i] = -5.0 * x.clamp(-1.0, 1.0);
            w.v10_mps[i] = 0.0;
            w.q2_kgkg[i] = 0.012 + 0.004 * x.clamp(-1.0, 1.0);
        }
        let (mfc, frnt) = surface_forcing(&w, &metrics(&w));
        let i = 17;
        assert!((mfc[i] - 216.0).abs() < 0.01, "MFC={}", mfc[i]);
        let expected =
            (surface(&w, i + 1).theta_e() - surface(&w, i - 1).theta_e()) / 2000.0 * 0.005 * 1.08e9;
        assert!(expected > 1000.0 && (frnt[i] as f64 / expected - 1.0).abs() < 1e-5);
        assert!(frnt[i] > frnt[i - 1] && frnt[i] > frnt[i + 1]);
        assert_eq!(frnt[i - 2], 0.0);
    }

    fn add_vortex(w: &mut WrfFullState3D) {
        let n = w.nx * w.ny;
        for j in 0..n * w.nz {
            let x = (j % w.nx) as f32 - (w.nx / 2) as f32;
            let y = ((j % n) / w.nx) as f32 - (w.ny / 2) as f32;
            let z = w.z_agl_m[j];
            let rotation = 7.5
                * (4.0 / (x * x + y * y).sqrt().max(4.0)).powi(2)
                * (1.0 - (z - 3000.0).abs() / 3000.0).max(0.0);
            w.u_mps[j] -= rotation * y;
            w.v_mps[j] += rotation * x;
        }
    }

    #[test]
    fn full_velocity_gradient_on_sloping_levels() {
        let mut w = frame(5, 5, 5);
        // Traceless linear velocity field A (10^-3 /s), with all three
        // off-diagonal products nonzero. Its trace(A²) is -56e-6 /s².
        // A = [1 2 3; -4 5 6; 7 -12 -6].
        for i in 0..25 {
            let x = (i % 5) as f32 * 500.0;
            let y = (i / 5) as f32 * 500.0;
            w.hgt_m[i] = 0.05 * x - 0.03 * y;
            for k in 0..5 {
                let j = k * 25 + i;
                let z = w.z_agl_m[j] + w.hgt_m[i];
                w.u_mps[j] = (x + 2.0 * y + 3.0 * z) * 0.001;
                w.v_mps[j] = (-4.0 * x + 5.0 * y + 6.0 * z) * 0.001;
                w.w_mps[j] = (7.0 * x - 12.0 * y - 6.0 * z) * 0.001;
            }
        }
        let g = metrics(&w);
        for j in 0..125 {
            let rhs = pressure_source(&w, g[j % 25], j).0;
            assert!(
                (rhs / density(&w, j) - 56e-6).abs() < 5e-10,
                "j={j}, rhs={rhs}"
            );
        }
    }

    #[test]
    fn neumann_flux_matches_integrated_source() {
        // Independent one-dimensional solution: w = 0.01 z gives
        // RHS = -1e-4 rho. The lower boundary flux is zero, so each
        // successive face flux is the cumulative compatible source.
        let mut w = frame(1, 1, 5);
        w.z_agl_m = vec![100.0, 300.0, 700.0, 1300.0, 2100.0];
        w.w_mps = vec![1.0, 3.0, 7.0, 13.0, 21.0];
        let dz = [200.0, 300.0, 500.0, 700.0, 800.0];
        let p = dynamic_pressure(&w, &metrics(&w)).unwrap();
        let mean = (0..5).map(|j| density(&w, j) * dz[j]).sum::<f64>() / 2500.0;
        let mut flux = 0.0;
        let mut gauge = 0.0;
        for (k, depth) in dz.into_iter().enumerate() {
            flux += 1e-4 * (mean - density(&w, k)) * depth;
            gauge += p.at(0, k) * depth;
            if k + 1 < w.nz {
                let actual =
                    (p.at(0, k + 1) - p.at(0, k)) / (w.z_agl_m[k + 1] - w.z_agl_m[k]) as f64;
                assert!((actual - flux).abs() < 1e-5, "k={k}: {actual} vs {flux}");
            }
        }
        assert!(flux.abs() < 1e-10);
        assert!((gauge / 2500.0).abs() < 1e-5);
    }

    #[test]
    fn rankine_pressure_deficit_and_upward_acceleration_on_stretched_mesh() {
        let mut w = frame(33, 31, 25);
        let n = w.nx * w.ny;
        let center = n / 2;
        for k in 0..w.nz {
            w.z_agl_m[k * n..(k + 1) * n].fill((150 * k + 6 * k * k) as f32);
        }
        // Put the peak exactly at 3 km.
        w.z_agl_m[13 * n..14 * n].fill(3000.0);
        w.u_mps.fill(0.0);
        w.v_mps.fill(0.0);
        add_vortex(&mut w);
        let g = metrics(&w);
        let peak = 13 * n + center;
        let rhs = pressure_source(&w, g[center], peak).0;
        let expected = 2.0 * density(&w, peak) * (7.5_f64 / 500.0).powi(2);
        assert!((rhs / expected - 1.0).abs() < 1e-8);
        assert_eq!(pressure_source(&w, g[center], center).0, 0.0);
        let p = dynamic_pressure(&w, &g).unwrap();
        let suction = acceleration(&w, &p, center);
        assert!(p.at(center, 13) < -1.0);
        assert!(p.at(center, 13) < p.at(center, 0));
        assert!(suction > 0.1, "VPPGF={suction}");
        assert!((p.at(center - 1, 13) - p.at(center + 1, 13)).abs() < 0.01);
    }

    #[test]
    fn grid_and_point_agree_and_horizontal_uniformity_has_no_forcing() {
        let w = frame(6, 4, 49);
        let g = compute_sota_meso(&w);
        let p = compute_sota_point_diagnostics(&w, 7);
        for (grid, value) in [
            (&g.ecape, p.ecape),
            (&g.srh05, p.srh05),
            (&g.esrh, p.esrh),
            (&g.stp_eff, p.stp_eff),
            (&g.scp, p.scp),
            (&g.dcape, p.dcape),
            (&g.streamwise_frac, p.streamwise_frac),
            (&g.mfc, 0.0),
            (&g.frontogenesis, 0.0),
            (&g.vppgf, 0.0),
        ] {
            assert_eq!(grid.len(), 24);
            assert!(grid.iter().all(|&v| v.is_finite() && v == value));
        }
        assert!(p.ecape > 0.0 && p.esrh > 0.0 && p.srh05 > 0.0);
        assert!((0.0..=180.0).contains(&p.critical_angle_deg));
    }

    #[test]
    #[ignore = "release timing, 32 workers, synthetic WRF mass grid"]
    fn benchmark_240x240x49() {
        let mut w = frame(240, 240, 49);
        add_vortex(&mut w);
        for i in 0..w.nx * w.ny {
            let x = (i % w.nx) as f32 - 120.0;
            let y = (i / w.nx) as f32 - 120.0;
            w.lats[i] = 35.0 + (y * w.dx_m / 6371000.0).to_degrees();
            w.lons[i] =
                -97.0 + (x * w.dx_m / (6371000.0 * 35.0_f32.to_radians().cos())).to_degrees();
            w.q2_kgkg[i] += 0.002 * (x / 10.0).tanh();
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(32)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(rayon::current_num_threads(), 32);
            for run in 1..=3 {
                let start = std::time::Instant::now();
                let fields = compute_sota_meso(std::hint::black_box(&w));
                let elapsed = start.elapsed();
                assert_eq!(fields.ecape.len(), 57600);
                assert!(fields.vppgf.iter().all(|v| v.is_finite()));
                assert!(fields.vppgf[120 * 240 + 120] > 0.0);
                eprintln!("240x240x49, 32 threads, run {run}: {elapsed:?}");
                std::hint::black_box(fields);
            }
        });
    }
}
