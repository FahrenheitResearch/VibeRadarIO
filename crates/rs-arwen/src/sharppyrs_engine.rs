//! Single-column sounding diagnostics. Internal units are K, hPa, m AGL,
//! kg/kg and m/s. Conversion to display units happens at the API boundary.

use crate::wrfout_thermo::WrfFullState3D;
use rs_core::{
    SharpHazardType, SharpHodographMetrics, SharpLevel, SharpParcelKind, SharpParcelTrace,
    SharpSoundingAnalysis, SoundingLevel, SoundingProfile,
};

const G: f64 = 9.80665;
const RD: f64 = 287.05;
const CP: f64 = 1004.0;
const KAPPA: f64 = RD / CP;
const EPS: f64 = 0.622;
const LV: f64 = 2.501e6;
const K: f64 = 273.15;
const KT: f64 = 3600.0 / 1852.0;

fn es(t: f64) -> f64 {
    6.112 * (17.67 * (t - K) / (t - 29.65)).exp()
}

fn mixing(p: f64, t: f64) -> f64 {
    let e = es(t).min(0.99 * p);
    EPS * e / (p - e)
}

fn dewpoint(p: f64, w: f64) -> f64 {
    let x = (p * w.max(1e-12) / (EPS + w.max(1e-12)) / 6.112).ln();
    K + 243.5 * x / (17.67 - x)
}

fn specific(w: f64) -> f64 {
    w / (1. + w)
}
fn virtual_t(t: f64, w: f64) -> f64 {
    t * (1. + 0.61 * w)
}

fn t_lcl(t: f64, td: f64) -> f64 {
    56. + 1. / (1. / (td - 56.) + (t / td).ln() / 800.)
}

// Bolton (1980), eq. 39, with mixing ratio in kg/kg.
fn theta_e(p: f64, t: f64, td: f64) -> f64 {
    let w = mixing(p, td);
    t * (1000. / p).powf(0.2854 * (1. - 0.28 * w))
        * ((3376. / t_lcl(t, td) - 2.54) * w * (1. + 0.81 * w)).exp()
}

// At constant height and pressure, solve cp Tw + Lv qs(Tw) = cp T + Lv q.
// Analytic derivative of the Bolton curve. The root lies between Td and T.
fn wet_bulb(p: f64, t: f64, td: f64) -> f64 {
    let q = specific(mixing(p, td));
    let mut tw = t;
    for _ in 0..24 {
        let e = es(tw);
        let denom = p - (1. - EPS) * e;
        let qs = EPS * e / denom;
        let slope = qs * p / denom * 17.67 * 243.5 / (tw - 29.65).powi(2);
        let delta = (CP * (tw - t) + LV * (qs - q)) / (CP + LV * slope);
        tw = (tw - delta).clamp(td, t);
        if delta.abs() < 1e-7 {
            break;
        }
    }
    tw
}

// Saturated pseudoadiabat in pressure coordinates. Signed steps allow
// the same integrator to follow the evaporatively cooled downdraft.
fn moist_step(mut t: f64, mut p: f64, end: f64) -> f64 {
    #[inline]
    fn slope(p: f64, t: f64) -> f64 {
        let w = mixing(p, t);
        (RD * t + LV * w) / (p * (CP + EPS * LV * LV * w / (RD * t * t)))
    }
    let n = ((end - p).abs() / (0.04 * p.min(end))).ceil().max(1.) as usize;
    let h = (end - p) / n as f64;
    for _ in 0..n {
        let a = slope(p, t);
        let b = slope(p + h * 0.5, t + a * h * 0.5);
        let c = slope(p + h * 0.5, t + b * h * 0.5);
        let d = slope(p + h, t + c * h);
        t += h * (a + 2. * (b + c) + d) / 6.;
        p += h;
    }
    t
}

#[derive(Clone, Copy, Default, Debug)]
struct Wind(f64, f64);
impl Wind {
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
    fn scale(self, f: f64) -> Self {
        Self(self.0 * f, self.1 * f)
    }
    fn dot(self, b: Self) -> f64 {
        self.0 * b.0 + self.1 * b.1
    }
    fn speed(self) -> f64 {
        self.dot(self).sqrt()
    }
    fn direction(self) -> f64 {
        (-self.0).atan2(-self.1).to_degrees().rem_euclid(360.)
    }
    fn knots(self) -> (f32, f32) {
        ((self.0 * KT) as f32, (self.1 * KT) as f32)
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Air {
    z: f64,
    p: f64,
    t: f64,
    td: f64,
    wind: Wind,
    w: f64,
    tv: f64,
    theta: f64,
    rh: f64,
}

fn lerp(a: f64, b: f64, f: f64) -> f64 {
    a + (b - a) * f
}

impl Air {
    fn new(z: f64, p: f64, t: f64, td: f64, wind: Wind) -> Self {
        let td = td.min(t);
        let w = mixing(p, td);
        Self {
            z,
            p,
            t,
            td,
            wind,
            w,
            tv: virtual_t(t, w),
            theta: t * (1000. / p).powf(KAPPA),
            rh: 100. * es(td) / es(t),
        }
    }
    fn between(self, b: Self, f: f64) -> Self {
        Self::new(
            lerp(self.z, b.z, f),
            self.p * (b.p / self.p).powf(f),
            lerp(self.t, b.t, f),
            lerp(self.td, b.td, f),
            self.wind.add(b.wind.sub(self.wind).scale(f)),
        )
    }
    fn equivalent(self) -> f64 {
        theta_e(self.p, self.t, self.td)
    }
}

fn at_z(a: &[Air], z: f64) -> Air {
    let i = a.partition_point(|x| x.z < z);
    if i == 0 || i == a.len() {
        return a[i.saturating_sub(1)];
    }
    let (x, y) = (a[i - 1], a[i]);
    if y.z == z {
        return y;
    }
    x.between(y, (z - x.z) / (y.z - x.z))
}

fn at_p(a: &[Air], p: f64) -> Air {
    let i = a.partition_point(|x| x.p > p);
    if i == 0 || i == a.len() {
        return a[i.saturating_sub(1)];
    }
    let (x, y) = (a[i - 1], a[i]);
    if y.p == p {
        return y;
    }
    let mut air = x.between(y, (p / x.p).ln() / (y.p / x.p).ln());
    air.p = p;
    air
}

// Clip each end independently so shallow layers and partial cells contribute
// their true depths, even if both boundaries are inside a single model layer.
fn segments(a: &[Air], lo: f64, hi: f64, mut visit: impl FnMut(Air, Air)) {
    let mut prev = at_z(a, lo);
    let hi = hi.min(a[a.len() - 1].z);
    if hi <= prev.z {
        return;
    }
    for &x in &a[a.partition_point(|x| x.z <= lo)..] {
        if x.z >= hi {
            visit(prev, at_z(a, hi));
            break;
        }
        visit(prev, x);
        prev = x;
    }
}

fn mean_parcel(a: &[Air], base: Air, top: Air) -> Air {
    if base.p <= top.p {
        return base;
    }
    let mut theta = 0.;
    let mut w = 0.;
    segments(a, base.z, top.z, |x, y| {
        let wt = 0.5 * (x.p - y.p);
        theta += wt * (x.theta + y.theta);
        w += wt * (x.w + y.w);
    });
    let dp = base.p - top.p;
    Air::new(
        base.z,
        base.p,
        theta / dp * (base.p / 1000.).powf(KAPPA),
        dewpoint(base.p, w / dp),
        base.wind,
    )
}

fn isotherm(a: &[Air], tc: f64) -> Option<f64> {
    let t = tc + K;
    if a[0].t <= t {
        return Some(a[0].z);
    }
    a.windows(2).find_map(|pair| {
        let (x, y) = (pair[0], pair[1]);
        (y.t <= t && x.t > t).then(|| lerp(x.z, y.z, (t - x.t) / (y.t - x.t)))
    })
}

fn lapse(x: Air, y: Air) -> f64 {
    if y.z > x.z {
        // The SPC sounding convention uses virtual temperatures here.
        1000. * (x.tv - y.tv) / (y.z - x.z)
    } else {
        0.
    }
}

#[derive(Default)]
struct Lift {
    trace: SharpParcelTrace,
    cape: f64,
    cin: f64,
    low: f64,
    hail: f64,
    lcl: f64,
    lfc: Option<f64>,
    el: Option<f64>,
}

#[derive(Clone, Copy)]
struct Sample {
    env: Air,
    t: f64,
    tv: f64,
    b: f64,
}

impl Sample {
    fn new(env: Air, t: f64, w: f64) -> Self {
        let tv = virtual_t(t, w);
        Self {
            env,
            t,
            tv,
            b: G * (tv - env.tv) / env.tv,
        }
    }
    fn push(self, out: &mut SharpParcelTrace) {
        let p = self.env.p as f32;
        if out.trace_p_hpa.last() == Some(&p) {
            return;
        }
        out.trace_p_hpa.push(p);
        out.trace_t_c.push((self.t - K) as f32);
        out.trace_tv_c.push((self.tv - K) as f32);
    }
}

// Integral over a subinterval of a linear buoyancy segment.
fn area(a: f64, b: f64, dz: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        return 0.;
    }
    dz * (hi - lo) * lerp(a, b, 0.5 * (lo + hi))
}

impl Lift {
    fn integrate<const TRACE: bool>(&mut self, x: Sample, y: Sample, saturated: bool) {
        let dz = y.env.z - x.env.z;
        let (a, b) = (x.b, y.b);
        let crosses = a * b < 0.;
        if crosses && saturated {
            // Locate the neutral parcel on the actual moist curve. Splitting
            // here also makes CIN, CAPE and the partial integrals share it.
            let mut left = x;
            let mut right = y;
            for _ in 0..12 {
                let f = left.b / (left.b - right.b);
                let env = left.env.between(right.env, f);
                let t = moist_step(x.t, x.env.p, env.p);
                let mut mid = Sample::new(env, t, mixing(env.p, t));
                if mid.b.abs() < 1e-9 || right.env.z - left.env.z < 0.001 {
                    mid.b = 0.;
                    self.integrate::<TRACE>(x, mid, true);
                    if TRACE {
                        mid.push(&mut self.trace)
                    }
                    self.integrate::<TRACE>(mid, y, true);
                    return;
                }
                if mid.b.signum() == a.signum() {
                    left = mid
                } else {
                    right = mid
                }
            }
        }
        let f = if crosses { a / (a - b) } else { 0. };
        if self.lfc.is_none() {
            let lo = if a > 0. { f } else { 0. };
            let hi = if b > 0. { f } else { 1. };
            if a.min(b) < 0. {
                self.cin += area(a, b, dz, lo, hi)
            }
        }
        if !saturated || a.max(b) <= 0. {
            return;
        }
        let lo = if a < 0. { f } else { 0. };
        let hi = if b < 0. { f } else { 1. };
        self.lfc.get_or_insert(x.env.z + lo * dz);
        self.el = (b <= 0.).then_some(x.env.z + hi * dz);
        self.cape += area(a, b, dz, lo, hi);
        if !TRACE {
            return;
        }
        if crosses {
            let env = x.env.between(y.env, f);
            Sample {
                env,
                t: lerp(x.t, y.t, f),
                tv: env.tv,
                b: 0.,
            }
            .push(&mut self.trace);
        }
        self.low += area(a, b, dz, lo, hi.min((3000. - x.env.z) / dz));
        // Clip on temperature, including inversions and repeated crossings.
        let dt = y.env.t - x.env.t;
        if dt.abs() > 1e-10 {
            let f1 = (K - 10. - x.env.t) / dt;
            let f2 = (K - 30. - x.env.t) / dt;
            self.hail += area(a, b, dz, lo.max(f1.min(f2)), hi.min(f1.max(f2)));
        } else if (K - 30.0..=K - 10.0).contains(&x.env.t) {
            self.hail += area(a, b, dz, lo, hi);
        }
    }
    fn qualifies(&self) -> bool {
        self.cape >= 100. && self.cin >= -250.
    }
}

// The inflow search uses exactly the same lift as the displayed parcels,
// with all trace storage and ancillary integrals compiled out.
fn lift<const TRACE: bool>(a: &[Air], start: Air) -> Lift {
    let mut out = Lift::default();
    let tl = t_lcl(start.t, start.td).min(start.t);
    let pl = start.p * (tl / start.t).powf(1. / KAPPA);
    let mut prev = Sample::new(at_z(a, start.z), start.t, start.w);
    if TRACE {
        out.trace.start_p_hpa = start.p as f32;
        out.trace.start_t_c = (start.t - K) as f32;
        out.trace.start_td_c = (start.td - K) as f32;
        out.trace.lcl_hpa = pl as f32;
        let top = a[a.len() - 1];
        out.lcl = if pl < top.p {
            top.z + RD * top.tv / G * (top.p / pl).ln()
        } else {
            at_p(a, pl).z
        };
        out.trace.lcl_m_agl = out.lcl as f32;
        let n = a.len() + 5;
        out.trace.trace_p_hpa.reserve(n);
        out.trace.trace_t_c.reserve(n);
        out.trace.trace_tv_c.reserve(n);
        prev.push(&mut out.trace);
    }
    let mut saturated = pl >= start.p;
    for &env in &a[a.partition_point(|x| x.z <= start.z)..] {
        if !saturated && env.p <= pl {
            let cloud = Sample::new(at_p(a, pl), tl, mixing(pl, tl));
            out.integrate::<TRACE>(prev, cloud, false);
            if TRACE {
                cloud.push(&mut out.trace);
                if pl == 500. {
                    out.trace.li_500_c = (cloud.env.tv - cloud.tv) as f32
                }
            }
            saturated = true;
            prev = cloud;
            if env.p == pl {
                continue;
            }
        }
        let current = if saturated {
            let t = moist_step(prev.t, prev.env.p, env.p);
            Sample::new(env, t, mixing(env.p, t))
        } else {
            Sample::new(env, start.t * (env.p / start.p).powf(KAPPA), start.w)
        };
        out.integrate::<TRACE>(prev, current, saturated);
        if TRACE {
            current.push(&mut out.trace);
            if env.p == 500. {
                out.trace.li_500_c = (env.tv - current.tv) as f32
            }
        } else if out.cin < -250. || out.qualifies() {
            break;
        }
        prev = current;
    }
    out
}

// First contiguous qualifying layer. Refine the transition between sampled
// source levels by lifting intermediate parcels to sub-metre resolution.
fn inflow(a: &[Air]) -> Option<(Air, Air)> {
    let mut base = None;
    let mut prev = a[0];
    for &x in a {
        let good = lift::<false>(a, x).qualifies();
        if good != base.is_some() {
            let (mut lo, mut hi) = (prev, x);
            while hi.z - lo.z > 0.5 {
                let mid = lo.between(hi, 0.5);
                if lift::<false>(a, mid).qualifies() == good {
                    hi = mid
                } else {
                    lo = mid
                }
            }
            if let Some(bottom) = base {
                return Some((bottom, lo));
            }
            base = Some(hi);
        }
        prev = x;
    }
    base.map(|bottom| (bottom, prev))
}

// Peters et al. (2023), Eqs. 52-55. Integrate the saturated environmental
// moist static energy deficit relative to the running mean from the surface.
fn dilution(a: &[Air]) -> Vec<f64> {
    let mut sum = 0.;
    let mut last = a[0].z;
    let mut previous = 0.;
    a.iter()
        .map(|x| {
            let dry = CP * x.t + G * x.z;
            let mse = dry + LV * specific(x.w);
            sum += 0.5 * (x.z - last) * (mse + previous);
            last = x.z;
            previous = mse;
            let mean = if x.z > a[0].z {
                sum / (x.z - a[0].z)
            } else {
                mse
            };
            G * (dry + LV * specific(mixing(x.p, x.t)) - mean) / (CP * x.t)
        })
        .collect()
}

fn ecape(a: &[Air], deficit: &[f64], l: &Lift, speed: f64) -> f64 {
    let Some(lfc) = l.lfc else { return 0. };
    let el = l.el.unwrap_or(a[a.len() - 1].z);
    if speed < 1e-8 || el <= lfc {
        return 0.;
    }
    let mut ncape = 0.;
    for (pair, d) in a.windows(2).zip(deficit.windows(2)) {
        let z = pair[0].z;
        let dz = pair[1].z - z;
        ncape += area(
            d[0],
            d[1],
            dz,
            ((lfc - z) / dz).max(0.),
            ((el - z) / dz).min(1.),
        );
    }
    let ncape = ncape.max(0.);
    let psi =
        0.18 * 0.8 * 0.8 * std::f64::consts::PI.powi(2) * 120. / (4. * (1. / 3.) * 1.1 * 1.1 * el);
    let v2 = speed * speed;
    let b = 1. + psi + 2. * psi * ncape / v2;
    let c = l.cape - psi * ncape;
    // Rationalized positive root avoids subtracting almost equal numbers.
    (0.5 * v2 + 2. * c / (b + (b * b + 8. * psi * c / v2).max(0.).sqrt())).max(0.)
}

fn parcel(a: &[Air], deficit: &[f64], start: Air, kind: SharpParcelKind, speed: f64) -> Lift {
    let mut l = lift::<true>(a, start);
    l.trace.kind = kind;
    l.trace.cape_jkg = l.cape as f32;
    l.trace.cin_jkg = l.cin as f32;
    l.trace.cape_0_3km_jkg = l.low as f32;
    l.trace.cape_hgz_jkg = l.hail as f32;
    l.trace.ecape_jkg = ecape(a, deficit, &l, speed) as f32;
    if let Some(z) = l.lfc {
        l.trace.lfc_m_agl = z as f32;
        l.trace.lfc_hpa = at_z(a, z).p as f32;
    }
    if let Some(z) = l.el {
        l.trace.el_m_agl = z as f32;
        l.trace.el_hpa = at_z(a, z).p as f32;
    }
    l
}

fn descent(a: &[Air], source: Air) -> (f64, f64) {
    let mut t = wet_bulb(source.p, source.t, source.td);
    let mut prev = source;
    let acceleration = |x: Air, t: f64| G * (x.tv - virtual_t(t, mixing(x.p, t))) / x.tv;
    let mut b = acceleration(prev, t);
    let mut energy = 0.;
    for &env in a[..a.partition_point(|x| x.z < source.z)].iter().rev() {
        t = moist_step(t, prev.p, env.p);
        let next = acceleration(env, t);
        energy += 0.5 * (b + next) * (prev.z - env.z);
        prev = env;
        b = next;
    }
    (energy.max(0.), t - K)
}

// Pressure-weighted mean wind. The integral is over dp, not sample count.
fn mean_wind(a: &[Air], lo: f64, hi: f64) -> Wind {
    let mut wind = Wind::default();
    let mut dp = 0.;
    segments(a, lo, hi, |x, y| {
        // Integrate a linear wind in log-pressure exactly. Use the
        // expansion of 1/r - 1/expm1(r) near a vanishing layer thickness.
        let r = (x.p / y.p).ln();
        let f = if r.abs() < 1e-4 {
            0.5 - r / 12.
        } else {
            1. / r - y.p / (x.p - y.p)
        };
        wind = wind.add(x.wind.add(y.wind.sub(x.wind).scale(f)).scale(x.p - y.p));
        dp += x.p - y.p;
    });
    if dp > 0. {
        wind.scale(1. / dp)
    } else {
        at_z(a, lo).wind
    }
}

#[derive(Default)]
struct Relative {
    srh: f64,
    streamwise: f64,
    speed: f64,
}

fn relative(a: &[Air], lo: f64, hi: f64, storm: Wind) -> Relative {
    let mut r = Relative::default();
    let mut length = 0.;
    let mut depth = 0.;
    segments(a, lo, hi, |x, y| {
        let u = x.wind.sub(storm);
        let v = y.wind.sub(storm);
        let shear = v.sub(u);
        let ds = shear.speed();
        let dz = y.z - x.z;
        let helicity = u.1 * v.0 - u.0 * v.1;
        r.srh += helicity;
        length += ds;
        depth += dz;
        if ds < 1e-9 {
            r.speed += dz * u.speed();
            return;
        }
        // Exact line integrals of |V-C| and of the component of horizontal
        // vorticity parallel to V-C. Resolve the wind along and across shear.
        let s = u.dot(shear) / ds;
        let e = s + ds;
        let h = helicity / ds;
        let arc = if h.abs() > 1e-10 {
            (e / h.abs()).asinh() - (s / h.abs()).asinh()
        } else {
            0.
        };
        r.speed += dz * (e * v.speed() - s * u.speed() + h * h * arc) / (2. * ds);
        r.streamwise += h * arc;
    });
    if depth > 0. {
        r.speed /= depth
    }
    if length > 0. {
        r.streamwise = (100. * r.streamwise / length).clamp(-100., 100.)
    }
    r
}

struct Motion {
    mean: Wind,
    right: Wind,
    left: Wind,
    up: Wind,
    down: Wind,
    shallow: Relative,
    one: Relative,
    three: Relative,
    shear: f64,
}

fn motions(a: &[Air]) -> Motion {
    let mean = mean_wind(a, 0., 6000.);
    let delta = mean_wind(a, 5500., 6000.).sub(mean_wind(a, 0., 500.));
    let offset = if delta.speed() > 1e-8 {
        Wind(delta.1, -delta.0).scale(7.5 / delta.speed())
    } else {
        Wind::default()
    };
    let right = mean.add(offset);
    let cloud = mean_wind(a, at_p(a, 850.).z, at_p(a, 300.).z);
    let mut jet = a[0].wind;
    segments(a, 0., 1500., |_, y| {
        if y.wind.speed() > jet.speed() {
            jet = y.wind
        }
    });
    let up = cloud.sub(jet);
    Motion {
        mean,
        right,
        left: mean.sub(offset),
        up,
        down: cloud.add(up),
        shallow: relative(a, 0., 500., right),
        one: relative(a, 0., 1000., right),
        three: relative(a, 0., 3000., right),
        shear: at_z(a, 6000.).wind.sub(a[0].wind).speed(),
    }
}

fn hodograph(
    a: &[Air],
    m: &Motion,
    eil: Option<(Air, Air)>,
    mu: &Lift,
) -> (SharpHodographMetrics, f64, f64) {
    let mut out = SharpHodographMetrics::without_effective_inflow();
    (out.bunkers_rm_u_kt, out.bunkers_rm_v_kt) = m.right.knots();
    (out.bunkers_lm_u_kt, out.bunkers_lm_v_kt) = m.left.knots();
    (out.mean_wind_0_6_u_kt, out.mean_wind_0_6_v_kt) = m.mean.knots();
    (out.corfidi_up_u_kt, out.corfidi_up_v_kt) = m.up.knots();
    (out.corfidi_dn_u_kt, out.corfidi_dn_v_kt) = m.down.knots();
    out.srh_0_500m = m.shallow.srh as f32;
    out.srh_0_1km = m.one.srh as f32;
    out.srh_0_3km = m.three.srh as f32;
    out.streamwise_0_500m_pct = m.shallow.streamwise as f32;
    out.storm_rel_inflow_kt = (m.one.speed * KT) as f32;
    let shear = |z| at_z(a, z).wind.sub(a[0].wind);
    out.shear_0_1km_kt = (shear(1000.).speed() * KT) as f32;
    out.shear_0_3km_kt = (shear(3000.).speed() * KT) as f32;
    out.shear_0_6km_kt = (m.shear * KT) as f32;
    let incoming = m.right.sub(a[0].wind);
    let low = shear(500.);
    let norm = incoming.speed() * low.speed();
    if norm > 1e-9 {
        out.critical_angle_deg = (incoming.dot(low) / norm)
            .clamp(-1., 1.)
            .acos()
            .to_degrees() as f32;
    }
    let Some((base, top)) = eil else {
        return (out, 0., 0.);
    };
    out.eil_base_m = base.z as f32;
    out.eil_top_m = top.z as f32;
    out.eil_base_hpa = base.p as f32;
    out.eil_top_hpa = top.p as f32;
    let eff = relative(a, base.z, top.z, m.right);
    out.srh_eff = eff.srh as f32;
    out.streamwise_eil_pct = eff.streamwise as f32;
    let ebwd = mu.el.filter(|&el| el > base.z).map_or(0., |el| {
        at_z(a, (base.z + el) * 0.5).wind.sub(base.wind).speed()
    });
    out.ebwd_kt = (ebwd * KT) as f32;
    (out, eff.srh, ebwd)
}

fn mean_rh(a: &[Air], lo: f64, hi: f64) -> f64 {
    let mut sum = 0.;
    let mut weight = 0.;
    segments(a, lo, hi, |x, y| {
        sum += 0.5 * (x.rh + y.rh) * (x.p - y.p);
        weight += x.p - y.p;
    });
    if weight > 0. { sum / weight } else { 0. }
}

fn sweat(low: Air, high: Air, tt: f64) -> f64 {
    let (d1, d2) = (low.wind.direction(), high.wind.direction());
    let (s1, s2) = (low.wind.speed() * KT, high.wind.speed() * KT);
    let turn = if (130.0..=250.).contains(&d1)
        && (210.0..=310.).contains(&d2)
        && d2 > d1
        && s1 >= 15.
        && s2 >= 15.
    {
        125. * ((d2 - d1).to_radians().sin() + 0.2)
    } else {
        0.
    };
    12. * (low.td - K).max(0.) + 20. * (tt - 49.).max(0.) + 2. * s1 + s2 + turn
}

fn stp(l: &Lift, srh: f64, shear: f64) -> f64 {
    if shear < 12.5 {
        return 0.;
    }
    l.cape / 1500. * (srh / 150.) * (shear / 20.).min(1.5) * ((2000. - l.lcl) / 1000.).clamp(0., 1.)
}

fn ship(cape: f64, w: f64, lr: f64, t500: f64, shear: f64, freeze: f64) -> f64 {
    let moisture = (w * 1000.).clamp(11., 13.6);
    let raw = cape * moisture * lr.max(0.) * (-t500).max(5.5) * shear.clamp(7., 27.) / 42_000_000.;
    raw * (cape / 1300.).min(1.) * (lr / 5.8).clamp(0., 1.) * (freeze / 2400.).clamp(0., 1.)
}

#[derive(Default)]
struct Ingredients {
    stp: f64,
    srh500: f64,
    srh1: f64,
    esrh: f64,
    lcl: f64,
    cin: f64,
    ml: f64,
    mu: f64,
    scp: f64,
    ship: f64,
    dcp: f64,
    shear_kt: f64,
    dcape: f64,
    pwat: f64,
    up_kt: f64,
}

fn classify(i: &Ingredients) -> (SharpHazardType, String) {
    use SharpHazardType::*;
    if i.stp >= 3. && i.srh500 >= 150. && i.lcl <= 1200. && i.cin >= -50. {
        (
            PdsTor,
            format!(
                "Effective STP {:.1}, 0-500 m SRH {:.0} m²/s², ML LCL {:.0} m and CIN {:.0} J/kg.",
                i.stp, i.srh500, i.lcl, i.cin
            ),
        )
    } else if i.stp >= 1. && i.esrh >= 100. && i.lcl <= 1500. && i.cin >= -75. {
        (
            Tor,
            format!(
                "Effective STP {:.1} and SRH {:.0} m²/s² with a low cloud base and weak inhibition.",
                i.stp, i.esrh
            ),
        )
    } else if i.stp >= 0.5 || (i.srh1 >= 100. && i.ml >= 500. && i.lcl <= 1500.) {
        (
            MrglTor,
            format!(
                "Effective STP {:.1}, 0-1 km SRH {:.0} m²/s² and MLCAPE {:.0} J/kg.",
                i.stp, i.srh1, i.ml
            ),
        )
    } else if i.scp >= 2. || i.ship >= 1. || i.dcp >= 1.5 || (i.mu >= 1000. && i.shear_kt >= 35.) {
        (
            Svr,
            format!(
                "SCP {:.1}, SHIP {:.1}, DCP {:.1}, MUCAPE {:.0} J/kg and deep shear {:.0} kt.",
                i.scp, i.ship, i.dcp, i.mu, i.shear_kt
            ),
        )
    } else if i.mu >= 500. && (i.shear_kt >= 25. || i.dcape >= 800.) {
        (
            MrglSvr,
            format!(
                "MUCAPE {:.0} J/kg, deep shear {:.0} kt and DCAPE {:.0} J/kg.",
                i.mu, i.shear_kt, i.dcape
            ),
        )
    } else if i.pwat >= 1.75 && i.up_kt <= 15. && i.ml >= 500. {
        (
            FlashFlood,
            format!(
                "PWAT {:.2} in and slow upshear propagation of {:.0} kt favor repeated heavy rain.",
                i.pwat, i.up_kt
            ),
        )
    } else {
        (None, "No convective hazard threshold met.".into())
    }
}

fn level(x: Air, omega: f64) -> SharpLevel {
    let (u_kt, v_kt) = x.wind.knots();
    SharpLevel {
        p_hpa: x.p as f32,
        z_agl_m: x.z as f32,
        t_c: (x.t - K) as f32,
        td_c: (x.td - K) as f32,
        tv_c: (x.tv - K) as f32,
        tw_c: (wet_bulb(x.p, x.t, x.td) - K) as f32,
        theta_k: x.theta as f32,
        theta_e_k: x.equivalent() as f32,
        qv_gkg: (x.w * 1000.) as f32,
        rh_pct: x.rh as f32,
        u_kt,
        v_kt,
        wind_dir_deg: if x.wind.speed() > 0. {
            x.wind.direction() as f32
        } else {
            0.
        },
        wind_spd_kt: (x.wind.speed() * KT) as f32,
        omega_pa_s: omega as f32,
    }
}

// Preserve every observed level. Insert mandatory pressures and subdivide
// deep gaps for the quadratures without inventing extra observations.
fn integration_grid(raw: &[(Air, f64)]) -> Vec<Air> {
    let mut grid = Vec::with_capacity(raw.len() + 100);
    grid.push(raw[0].0);
    for pair in raw.windows(2) {
        let (x, y) = (pair[0].0, pair[1].0);
        let n = ((y.z - x.z) / 200.).ceil() as usize;
        for i in 1..n {
            grid.push(x.between(y, i as f64 / n as f64))
        }
        grid.push(y);
    }
    let p0 = grid[0].p;
    for p in [p0 - 100., p0 - 300., p0 - 400., 850., 700., 500., 300.] {
        let idx = grid.partition_point(|x| x.p > p);
        if idx > 0 && idx < grid.len() && grid[idx].p != p {
            grid.insert(idx, at_p(&grid, p));
        }
    }
    grid
}

fn analyze(mut raw: Vec<(Air, f64)>, mut out: SharpSoundingAnalysis) -> SharpSoundingAnalysis {
    use SharpParcelKind::*;
    raw.retain(|(x, _)| {
        (0.0..=60000.).contains(&x.z)
            && (1.0..=1150.).contains(&x.p)
            && (140.0..=350.).contains(&x.t)
            && (90.0..=350.).contains(&x.td)
    });
    raw.sort_by(|a, b| a.0.z.total_cmp(&b.0.z));
    let mut last = (-1., f64::INFINITY);
    raw.retain(|(x, _)| {
        if x.z <= last.0 || x.p >= last.1 {
            return false;
        }
        last = (x.z, x.p);
        true
    });
    // Radiosondes often report temperature and wind at different heights.
    // Retain thermodynamic levels even when the wind observation is missing.
    let mut i = 0;
    while i < raw.len() {
        if raw[i].0.wind.speed() < 300. {
            i += 1;
            continue;
        }
        let start = i;
        while i < raw.len() && !(0.0..300.).contains(&raw[i].0.wind.speed()) {
            i += 1
        }
        let below = start.checked_sub(1).map(|j| raw[j].0);
        let above = raw.get(i).map(|x| x.0);
        for (x, _) in &mut raw[start..i] {
            x.wind = match (below, above) {
                (Some(l), Some(h)) => l
                    .wind
                    .add(h.wind.sub(l.wind).scale((x.z - l.z) / (h.z - l.z))),
                (Some(only), None) | (None, Some(only)) => only.wind,
                _ => Wind::default(),
            }
        }
    }
    out.levels = raw.iter().map(|&(x, omega)| level(x, omega)).collect();
    out.hodo = SharpHodographMetrics::without_effective_inflow();
    out.ml_parcel.kind = MixedLayer100hPa;
    out.mu_parcel.kind = MostUnstable;
    out.eff_parcel.kind = EffectiveInflow;
    if raw.len() < 2 {
        out.hazard_reason = "Insufficient valid sounding levels.".into();
        return out;
    }
    let a = &integration_grid(&raw);
    let sfc = a[0];
    let top = a[a.len() - 1];
    let mut unstable = sfc;
    let mut dry = sfc;
    let mut highest = sfc.equivalent();
    let mut lowest = highest;
    for &x in a.iter().take_while(|x| x.p >= sfc.p - 400.) {
        let theta = x.equivalent();
        if theta > highest && x.p >= sfc.p - 300. {
            unstable = x;
            highest = theta;
        }
        if theta < lowest {
            dry = x;
            lowest = theta;
        }
    }
    let mixed = mean_parcel(a, sfc, at_p(a, sfc.p - 100.));
    let m = motions(a);
    let deficit = dilution(a);
    let ascend = |start, kind| parcel(a, &deficit, start, kind, m.one.speed);
    let sb = ascend(sfc, Surface);
    let ml = ascend(mixed, MixedLayer100hPa);
    let mu = ascend(unstable, MostUnstable);
    let eil = inflow(a);
    if let Some((base, top)) = eil {
        out.eff_parcel = ascend(mean_parcel(a, base, top), EffectiveInflow).trace;
    }
    let (hodo, esrh, ebwd) = hodograph(a, &m, eil, &mu);
    out.hodo = hodo;
    let (dcape, down) = descent(a, dry);
    out.dcape_jkg = dcape as f32;
    out.downdraft_t_c = down as f32;
    let pwat = a
        .windows(2)
        .map(|pair| {
            let (x, y) = (pair[0], pair[1]);
            0.5 * (specific(x.w) + specific(y.w)) * (x.p - y.p)
        })
        .sum::<f64>()
        * 100.
        / (G * 25.4);
    out.pwat_in = pwat as f32;
    out.mean_rh_0_1 = mean_rh(a, 0., 1000.) as f32;
    out.mean_rh_1_3 = mean_rh(a, 1000., 3000.) as f32;
    out.mean_rh_3_6 = mean_rh(a, 3000., 6000.) as f32;
    out.lr_0_1_ckm = lapse(sfc, at_z(a, 1000.)) as f32;
    out.lr_0_3_ckm = lapse(sfc, at_z(a, 3000.)) as f32;
    let (low, mid, high) = (at_p(a, 850.), at_p(a, 700.), at_p(a, 500.));
    let lr = if sfc.p >= 700. && top.p <= 500. {
        lapse(mid, high)
    } else {
        0.
    };
    out.lr_700_500_ckm = lr as f32;
    if sfc.p >= 850. && top.p <= 500. {
        let tt = low.t + low.td - 2. * high.t;
        out.k_index = (low.t - high.t + (low.td - K) - (mid.t - mid.td)) as f32;
        out.total_totals = tt as f32;
        out.sweat = sweat(low, high, tt) as f32;
    }
    let freeze = isotherm(a, 0.).unwrap_or(0.);
    out.freezing_level_m = freeze as f32;
    out.hgz_bottom_m = isotherm(a, -10.).unwrap_or(0.) as f32;
    out.hgz_top_m = isotherm(a, -30.).unwrap_or(0.) as f32;

    let stp_eff = stp(&ml, esrh, ebwd).max(0.) * ((200. + ml.cin) / 150.).clamp(0., 1.);
    let scp = if ebwd < 10. {
        0.
    } else {
        mu.cape / 1000. * (esrh / 50.) * (ebwd / 20.).min(1.)
    };
    let hail = ship(mu.cape, unstable.w, lr, high.t - K, m.shear, freeze);
    let dcp = dcape / 980. * (mu.cape / 2000.) * (m.shear * KT / 20.) * (m.mean.speed() * KT / 16.);
    out.stp_fixed = stp(&sb, m.one.srh, m.shear) as f32;
    out.stp_eff = stp_eff as f32;
    out.scp = scp as f32;
    out.ship = hail as f32;
    out.dcp = dcp as f32;
    out.ehi_0_1 = (sb.cape * m.one.srh / 160_000.) as f32;
    out.ehi_0_3 = (sb.cape * m.three.srh / 160_000.) as f32;
    (out.hazard, out.hazard_reason) = classify(&Ingredients {
        stp: stp_eff,
        srh500: m.shallow.srh,
        srh1: m.one.srh,
        esrh,
        lcl: ml.lcl,
        cin: ml.cin,
        ml: ml.cape,
        mu: mu.cape,
        scp,
        ship: hail,
        dcp,
        shear_kt: m.shear * KT,
        dcape,
        pwat,
        up_kt: m.up.speed() * KT,
    });
    out.sb_parcel = sb.trace;
    out.ml_parcel = ml.trace;
    out.mu_parcel = mu.trace;
    out
}

/// Recompute from the observations alone. Profiles lack station identity
/// and terrain height, so use coordinates as the station label and 0 m MSL.
pub fn analyze_sounding_from_profile(
    profile: &SoundingProfile,
    source_label: &str,
) -> SharpSoundingAnalysis {
    analyze_sounding_from_levels(
        &profile.levels,
        &format!("{:.4}, {:.4}", profile.lat, profile.lon),
        source_label,
        &profile.timestamp_utc.to_rfc3339(),
        profile.lat,
        profile.lon,
        0.,
    )
}

/// Analyze height-ordered or unordered observations. Missing scalar
/// diagnostics use zero, while missing EIL boundaries follow the core NaN convention.
pub fn analyze_sounding_from_levels(
    levels: &[SoundingLevel],
    station_label: &str,
    source_label: &str,
    valid_utc: &str,
    lat: f64,
    lon: f64,
    elev_m: f32,
) -> SharpSoundingAnalysis {
    let raw = levels
        .iter()
        .filter(|x| x.td_c.is_finite())
        .map(|x| {
            (
                Air::new(
                    x.z_agl_m as f64,
                    x.p_hpa as f64,
                    K + x.t_c as f64,
                    K + x.td_c as f64,
                    Wind(x.u_mps as f64, x.v_mps as f64),
                ),
                0.,
            )
        })
        .collect();
    analyze(
        raw,
        SharpSoundingAnalysis {
            station_label: station_label.into(),
            source_label: source_label.into(),
            valid_utc: valid_utc.into(),
            lat,
            lon,
            elev_m,
            ..Default::default()
        },
    )
}

fn longitude_delta(d: f64) -> f64 {
    if d.abs() <= 180. {
        d
    } else {
        (d + 180.).rem_euclid(360.) - 180.
    }
}

fn nearest(w: &WrfFullState3D, lat: f64, lon: f64) -> Option<usize> {
    let n = w.nx.checked_mul(w.ny)?;
    if n == 0
        || w.lats.len() != n
        || w.lons.len() != n
        || !(-90.0..=90.).contains(&lat)
        || !lon.is_finite()
    {
        return None;
    }
    let (lat, lon) = (lat as f32 as f64, lon as f32 as f64);
    let cos = lat.to_radians().cos();
    let point = |i: usize| {
        Wind(
            longitude_delta(w.lons[i] as f64 - lon),
            w.lats[i] as f64 - lat,
        )
    };
    let row = n - w.nx;
    let edge = (0..w.nx)
        .chain((1..w.ny).map(|j| (j + 1) * w.nx - 1))
        .chain((0..w.nx - 1).rev().map(|i| row + i))
        .chain((1..w.ny - 1).rev().map(|j| j * w.nx))
        .chain(std::iter::once(0));
    let mut prev = point(0);
    let mut inside = false;
    for i in edge {
        let next = point(i);
        let cross = prev.0 * next.1 - prev.1 * next.0;
        if (prev.0 - next.0).abs() > 180. {
            return None;
        }
        if cross.abs() < 1e-12 && prev.dot(next) <= 0. {
            inside = true;
            break;
        }
        if (prev.1 > 0.) != (next.1 > 0.) && (cross > 0.) == (next.1 > prev.1) {
            inside = !inside
        }
        prev = next;
    }
    if !inside {
        return None;
    }
    let mut best = f64::INFINITY;
    let mut index = None;
    for i in 0..n {
        let d = point(i);
        if d.1 * d.1 > best {
            continue;
        }
        let distance = d.1 * d.1 + (d.0 * cos).powi(2);
        if distance < best {
            best = distance;
            index = Some(i)
        }
    }
    index
}

/// Pick the closest in-domain mass point. Use 2 m thermodynamics and 10 m
/// winds at the surface, then mass-level data. Infer grid convergence from
/// the local tangent to the grid row and convert vertical velocity to omega.
pub fn analyze_sounding_from_wrf(
    wrf: &WrfFullState3D,
    lat: f64,
    lon: f64,
    valid_utc: &str,
) -> Option<SharpSoundingAnalysis> {
    let i = nearest(wrf, lat, lon)?;
    let n = wrf.nx * wrf.ny;
    let size = n.checked_mul(wrf.nz)?;
    if wrf.nz == 0
        || [
            &wrf.z_agl_m,
            &wrf.p_pa,
            &wrf.t_k,
            &wrf.qv_kgkg,
            &wrf.u_mps,
            &wrf.v_mps,
        ]
        .iter()
        .any(|x| x.len() != size)
    {
        return None;
    }
    let lat = wrf.lats[i] as f64;
    let lon = wrf.lons[i] as f64;
    let left = if i % wrf.nx > 0 { i - 1 } else { i };
    let right = if i % wrf.nx + 1 < wrf.nx { i + 1 } else { i };
    let dx =
        longitude_delta(wrf.lons[right] as f64 - wrf.lons[left] as f64) * lat.to_radians().cos();
    let dy = wrf.lats[right] as f64 - wrf.lats[left] as f64;
    let (sin, cos) = dy.atan2(dx).sin_cos();
    let rotate = |u: f32, v: f32| {
        Wind(
            cos * u as f64 - sin * v as f64,
            sin * u as f64 + cos * v as f64,
        )
    };
    let mut raw = Vec::with_capacity(wrf.nz + 1);
    let p = *wrf.psfc_pa.get(i)? as f64 / 100.;
    let q = *wrf.q2_kgkg.get(i)? as f64;
    if q.is_finite() {
        raw.push((
            Air::new(
                0.,
                p,
                *wrf.t2_k.get(i)? as f64,
                dewpoint(p, q),
                rotate(*wrf.u10_mps.get(i)?, *wrf.v10_mps.get(i)?),
            ),
            0.,
        ));
    }
    for j in (i..size).step_by(n) {
        let p = wrf.p_pa[j] as f64 / 100.;
        let q = wrf.qv_kgkg[j] as f64;
        if !q.is_finite() {
            continue;
        }
        let x = Air::new(
            wrf.z_agl_m[j] as f64,
            p,
            wrf.t_k[j] as f64,
            dewpoint(p, q),
            rotate(wrf.u_mps[j], wrf.v_mps[j]),
        );
        let vertical = wrf
            .w_mps
            .get(j)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or_default();
        raw.push((x, -100. * p * G / (RD * x.tv) * vertical as f64));
    }
    let out = analyze(
        raw,
        SharpSoundingAnalysis {
            station_label: format!("{lat:.4}, {lon:.4}"),
            source_label: wrf.source_label.clone(),
            valid_utc: valid_utc.into(),
            lat,
            lon,
            elev_m: *wrf.hgt_m.get(i)?,
            ..Default::default()
        },
    );
    (out.levels.len() >= 2).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sounding(rows: &[[f32; 6]]) -> Vec<SoundingLevel> {
        rows.iter()
            .map(|&[z_agl_m, p_hpa, t_c, td_c, u_mps, v_mps]| SoundingLevel {
                z_agl_m,
                p_hpa,
                t_c,
                td_c,
                u_mps,
                v_mps,
            })
            .collect()
    }

    fn plains() -> Vec<SoundingLevel> {
        sounding(&[
            [0., 1000., 30., 24., -6., 7.],
            [250., 972., 27.6, 23., -7., 13.],
            [500., 945., 25.3, 22.5, -6., 19.],
            [1000., 892., 21., 20., 1., 21.],
            [1500., 842., 17., 15., 8., 20.],
            [2000., 794., 13., 9., 13., 19.],
            [3000., 704., 5., -4., 19., 17.],
            [4000., 622., -2., -14., 22., 17.],
            [5000., 548., -10., -24., 26., 18.],
            [6000., 480., -18., -30., 29., 18.],
            [7500., 391., -30., -45., 34., 18.],
            [9000., 315., -42., -55., 38., 19.],
            [11000., 232., -56., -65., 42., 19.],
            [13000., 169., -63., -72., 47., 20.],
            [15000., 122., -59., -77., 48., 20.],
            [17000., 89., -55., -80., 50., 22.],
        ])
    }

    fn run(levels: &[SoundingLevel]) -> SharpSoundingAnalysis {
        analyze_sounding_from_levels(
            levels,
            "TEST",
            "Synthetic",
            "2025-05-01T00:00:00Z",
            35.,
            -97.,
            320.,
        )
    }

    #[test]
    fn plains_supercell() {
        let a = run(&plains());
        assert_eq!(
            a.hazard,
            SharpHazardType::PdsTor,
            "{} ML={:?} hodo={:?}",
            a.hazard_reason,
            a.ml_parcel.cape_jkg,
            a.hodo
        );
        assert!(a.stp_eff >= 3.);
        assert!(a.hodo.srh_0_500m > 150.);
        assert!(
            (80.0..=100.).contains(&a.hodo.critical_angle_deg),
            "{:?}",
            a.hodo
        );
        assert_eq!(a.hodo.eil_base_m, 0.);
        assert!(a.hodo.eil_top_m > 500.);
        assert!(a.hodo.ebwd_kt > 35.);
        assert!(a.hodo.streamwise_0_500m_pct > 85.);
        for p in [&a.sb_parcel, &a.ml_parcel, &a.mu_parcel, &a.eff_parcel] {
            assert!(p.ecape_jkg > 0. && p.ecape_jkg < p.cape_jkg);
            assert!(p.cape_0_3km_jkg > 0. && p.cape_hgz_jkg > 0.);
            assert!(p.lcl_m_agl <= p.lfc_m_agl && p.lfc_m_agl < p.el_m_agl);
            assert!(p.cin_jkg <= 0. && p.li_500_c < 0.);
            assert_eq!(p.trace_p_hpa.len(), p.trace_tv_c.len());
            assert_eq!(p.trace_p_hpa.len(), p.trace_t_c.len());
            assert!(p.trace_p_hpa.windows(2).all(|w| w[0] > w[1]));
            for pressure in [p.lcl_hpa, p.lfc_hpa, p.el_hpa].into_iter().chain(
                a.levels
                    .iter()
                    .map(|x| x.p_hpa)
                    .filter(|&v| v <= p.start_p_hpa),
            ) {
                assert!(
                    p.trace_p_hpa.contains(&pressure),
                    "missing {pressure} in {:?}",
                    p.kind
                );
            }
        }
    }

    #[test]
    fn inverted_v() {
        let a = run(&sounding(&[
            [0., 950., 39., 5., 3., 3.],
            [1000., 849., 29., 3., 7., 4.],
            [2000., 756., 19., 2., 11., 5.],
            [3000., 671., 9., 1., 15., 6.],
            [3500., 631., 4., 0., 16., 7.],
            [4000., 593., -1., -35., 18., 7.],
            [5000., 522., -10., -38., 21., 8.],
            [6000., 457., -19., -40., 25., 9.],
            [8000., 346., -36., -50., 30., 10.],
            [10000., 256., -52., -64., 32., 10.],
            [12000., 187., -54., -70., 35., 10.],
            [14000., 137., -50., -75., 39., 10.],
        ]));
        assert!(a.dcape_jkg > 1000., "DCAPE {}", a.dcape_jkg);
        assert!(a.pwat_in < 1., "PWAT {}", a.pwat_in);
        assert!(a.downdraft_t_c < 30.);
        assert!(a.sb_parcel.lcl_m_agl > 3000.);
        assert!(
            matches!(a.hazard, SharpHazardType::Svr | SharpHazardType::MrglSvr),
            "{} MU {}",
            a.hazard_reason,
            a.mu_parcel.cape_jkg
        );
    }

    #[test]
    fn cool_inversion() {
        let mut levels = plains();
        for x in &mut levels {
            x.t_c = if x.z_agl_m < 1000. {
                2. + x.z_agl_m * 0.006
            } else {
                8. - 0.004 * (x.z_agl_m - 1000.)
            };
            x.td_c = x.t_c - 10.;
        }
        let a = run(&levels);
        for p in [&a.sb_parcel, &a.ml_parcel, &a.mu_parcel, &a.eff_parcel] {
            assert_eq!(p.cape_jkg, 0.);
            assert_eq!(p.ecape_jkg, 0.);
        }
        assert!(a.hodo.eil_base_m.is_nan() && a.hodo.eil_top_hpa.is_nan());
        assert_eq!(a.hazard, SharpHazardType::None);
    }

    #[test]
    fn thermodynamic_residuals() {
        assert!((es(K) - 6.112).abs() < 1e-10);
        assert!((es(K + 30.) - 42.456).abs() < 0.01);
        for (p, t, td) in [
            (1000., 35., 4.),
            (850., 21., 21.),
            (500., -8., -31.),
            (300., -48., -66.),
        ] {
            let (t, td) = (t + K, td + K);
            let tw = wet_bulb(p, t, td);
            assert!((td..=t).contains(&tw));
            let residual = tw - t + LV / CP * (specific(mixing(p, tw)) - specific(mixing(p, td)));
            assert!(residual.abs() < 1e-4);
            assert!((dewpoint(p, mixing(p, td)) - td).abs() < 1e-8);
        }
        let t = moist_step(295., 900., 500.);
        assert!((moist_step(t, 500., 900.) - 295.).abs() < 1e-4);
    }

    #[test]
    fn elevated_inflow() {
        let mut levels = plains();
        for x in &mut levels[..3] {
            x.t_c = 9. + 0.012 * x.z_agl_m;
            x.td_c = 2. + 0.012 * x.z_agl_m;
        }
        let a = run(&levels);
        assert_eq!(a.sb_parcel.cape_jkg, 0.);
        assert!(a.mu_parcel.cape_jkg > 1000.);
        assert!(a.hodo.eil_base_m > 500. && a.hodo.eil_base_m < 1000.);
        assert_eq!(a.eff_parcel.start_p_hpa, a.hodo.eil_base_hpa);
        assert!(a.hodo.srh_eff < a.hodo.srh_0_3km);
        assert!(a.hodo.ebwd_kt > 0.);
    }

    #[test]
    fn threshold_priority_and_caps() {
        use SharpHazardType::*;
        let mut i = Ingredients {
            ml: 500.,
            pwat: 1.75,
            up_kt: 15.,
            ..Default::default()
        };
        assert_eq!(classify(&i).0, FlashFlood);
        i.mu = 500.;
        i.dcape = 800.;
        assert_eq!(classify(&i).0, MrglSvr);
        i.dcp = 1.5;
        assert_eq!(classify(&i).0, Svr);
        i.srh1 = 100.;
        i.lcl = 1500.;
        assert_eq!(classify(&i).0, MrglTor);
        i.stp = 1.;
        i.esrh = 100.;
        i.cin = -75.;
        assert_eq!(classify(&i).0, Tor);
        i.stp = 3.;
        i.srh500 = 150.;
        i.lcl = 1200.;
        i.cin = -50.;
        assert_eq!(classify(&i).0, PdsTor);
        let mut l = Lift {
            cape: 1500.,
            lcl: 500.,
            ..Default::default()
        };
        assert_eq!(stp(&l, 150., 12.49), 0.);
        assert_eq!(stp(&l, 150., 40.), 1.5);
        l.lcl = 1500.;
        assert_eq!(stp(&l, 150., 20.), 0.5);
        l.lcl = 2100.;
        assert_eq!(stp(&l, 150., 20.), 0.);
    }

    #[test]
    fn hodograph_partial_segments() {
        let a = [
            Air::new(0., 1000., 300., 290., Wind(0., 10.)),
            Air::new(1000., 890., 291., 286., Wind(20., 10.)),
        ];
        let r = relative(&a, 100., 600., Wind(2., 0.));
        assert!((r.srh - 100.).abs() < 1e-9);
        assert!((r.streamwise - 100. * 1_f64.asinh()).abs() < 1e-9);
        assert!((r.speed - 5. * (2_f64.sqrt() + 1_f64.asinh())).abs() < 1e-9);
        let a = run(&plains());
        let h = a.hodo;
        let dev = Wind(
            (h.bunkers_lm_u_kt - h.bunkers_rm_u_kt) as f64,
            (h.bunkers_lm_v_kt - h.bunkers_rm_v_kt) as f64,
        );
        assert!((dev.speed() / KT - 15.).abs() < 1e-5);
    }

    #[test]
    fn profile_recomputes_and_preserves_observations() {
        let mut levels = plains();
        levels[1].u_mps = f32::NAN;
        let profile = SoundingProfile {
            lat: 35.,
            lon: -97.,
            timestamp_utc: Default::default(),
            source_label: "old".into(),
            levels,
            sbcape: -1.,
            sbcin: 0.,
            mlcape: 0.,
            mlcin: 0.,
            lcl_m: 0.,
            lfc_m: 0.,
            srh01: 0.,
            srh03: 0.,
            shear06_kt: 0.,
            stp: 0.,
            uh25: 0.,
            t2_f: 0.,
            td2_f: 0.,
            bunkers_rm_uv: (0., 0.),
            ecape: 0.,
            srh05: 0.,
            esrh: 0.,
            stp_eff: 0.,
            scp: 0.,
            dcape: 0.,
            streamwise_frac: 0.,
            critical_angle_deg: 0.,
        };
        let a = analyze_sounding_from_profile(&profile, "new");
        assert_eq!(a.levels.len(), profile.levels.len());
        assert_eq!(a.source_label, "new");
        assert_eq!(a.valid_utc, profile.timestamp_utc.to_rfc3339());
        assert_eq!((a.lat, a.lon), (profile.lat, profile.lon));
        assert!(a.sb_parcel.cape_jkg > 1000.);
        assert_eq!(a.levels[1].u_kt, a.levels[0].u_kt);
        assert!((a.levels[1].v_kt - 13. * KT as f32).abs() < 1e-5);
    }

    #[test]
    fn wrf_surface_and_volume() {
        let mut w = WrfFullState3D {
            nx: 2,
            ny: 2,
            nz: 2,
            dx_m: 3000.,
            timestamp_utc: Default::default(),
            source_label: "WRF".into(),
            lats: vec![35., 35., 36., 36.],
            lons: vec![-98., -97., -98., -97.],
            hgt_m: vec![1., 2., 3., 400.],
            t2_k: vec![300.; 4],
            q2_kgkg: vec![0.015; 4],
            psfc_pa: vec![96000.; 4],
            u10_mps: vec![5.; 4],
            v10_mps: vec![2.; 4],
            z_agl_m: vec![500., 500., 500., 500., 1000., 1000., 1000., 1000.],
            p_pa: vec![
                90500., 90500., 90500., 90500., 85000., 85000., 85000., 85000.,
            ],
            t_k: vec![295., 295., 295., 295., 290., 290., 290., 290.],
            qv_kgkg: vec![0.012; 8],
            qr_kgkg: vec![],
            qg_kgkg: vec![],
            qh_kgkg: vec![],
            u_mps: vec![8.; 8],
            v_mps: vec![4.; 8],
            w_mps: vec![1.; 8],
            refl_dbz: vec![],
            zdr_db: None,
            cc: None,
        };
        let a = analyze_sounding_from_wrf(&w, 35.9, -97.1, "time").unwrap();
        assert_eq!((a.lat, a.lon, a.elev_m), (36., -97., 400.));
        assert_eq!(a.levels.len(), 3);
        assert_eq!(a.levels[0].p_hpa, 960.);
        assert!((a.levels[0].qv_gkg - 15.).abs() < 1e-5);
        assert!(a.levels[1].omega_pa_s < 0.);
        assert!(analyze_sounding_from_wrf(&w, 40., -97., "").is_none());
        w.t_k.pop();
        assert!(analyze_sounding_from_wrf(&w, 35., -98., "").is_none());
    }

    #[test]
    fn order_duplicates_missing_and_indices() {
        assert!(run(&[]).levels.is_empty());
        let mut levels = plains();
        let original = run(&levels);
        let mut invalid = levels[2];
        invalid.td_c = f32::NAN;
        levels.extend([levels[4], invalid]);
        levels.reverse();
        assert_eq!(run(&levels), original);
        let expected = original.levels[0].tv_c - original.levels[3].tv_c;
        assert!((original.lr_0_1_ckm - expected).abs() < 1e-5);
        assert!((original.freezing_level_m - 3714.286).abs() < 0.1);
        assert_eq!(original.hgz_bottom_m, 5000.);
        assert_eq!(original.hgz_top_m, 7500.);
        assert!(original.k_index > 30. && original.total_totals > 50. && original.sweat > 300.);
        assert!(original.pwat_in > 1. && original.pwat_in < 2.5);
        assert!(original.mean_rh_0_1 > original.mean_rh_3_6);
    }

    #[test]
    fn speed_per_profile() {
        use std::{hint::black_box, time::Instant};
        let dense = integration_grid(
            &plains()
                .iter()
                .map(|x| {
                    (
                        Air::new(
                            x.z_agl_m as f64,
                            x.p_hpa as f64,
                            K + x.t_c as f64,
                            K + x.td_c as f64,
                            Wind(x.u_mps as f64, x.v_mps as f64),
                        ),
                        0.,
                    )
                })
                .collect::<Vec<_>>(),
        );
        let levels: Vec<_> = dense
            .iter()
            .map(|x| SoundingLevel {
                z_agl_m: x.z as f32,
                p_hpa: x.p as f32,
                t_c: (x.t - K) as f32,
                td_c: (x.td - K) as f32,
                u_mps: x.wind.0 as f32,
                v_mps: x.wind.1 as f32,
            })
            .collect();
        black_box(run(&levels));
        let start = Instant::now();
        for _ in 0..200 {
            black_box(run(black_box(&levels)));
        }
        let elapsed = start.elapsed() / 200;
        eprintln!("Mean time per {}-level sounding {elapsed:?}", levels.len());
        if !cfg!(debug_assertions) {
            assert!(elapsed < std::time::Duration::from_millis(1));
        }
    }
}
