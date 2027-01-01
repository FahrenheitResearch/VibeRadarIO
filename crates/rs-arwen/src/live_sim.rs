//! Idealized convective cells driven by evolving bulk storm parameters.
//! This is a kinematic simulator, not a numerical weather prediction model.
//! All views use the same 3-D mass points and the same radar operator.

use std::sync::Arc;

use chrono::{DateTime, TimeDelta, Utc};
use rayon::prelude::*;
use rs_core::{ArwenRunConfig, CompactFrame};

use crate::forward_op::{ForwardGridRef, simulate_nexrad_volume};

pub const SCENARIO_NAMES: &[&str] = &[
    "Classic EF5 Supercell (Hook + TDS)",
    "Splitting Supercell Pair (Left/Right Movers)",
    "Derecho Bow Echo & Bookend Vortices",
];

const N: usize = 128;
const LEVELS: [f32; 24] = [
    0., 250., 500., 750., 1000., 1500., 2000., 3000., 4000., 5000., 6000., 7000., 8000., 9000.,
    10000., 11000., 12000., 13000., 14000., 15000., 16000., 17000., 18000., 20000.,
];
const TILTS: &[f32] = &[0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8.0, 12.5, 15.6];
const SIZE: usize = N * N * LEVELS.len();

pub struct LiveWeatherSimulator {
    site_id: String,
    lat: f64,
    lon: f64,
    scenario: usize,
    start: DateTime<Utc>,
    interval: f32,
    steps: usize,
    storm: Storm,
    refl: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
    zdr: Vec<f32>,
    cc: Vec<f32>,
}

// Track coordinates are km east and north of the site. Age is in minutes.
// Start with an established updraft so even the first scan has a deep echo.
#[derive(Clone, Copy)]
struct Storm {
    age: f32,
    x: f32,
    y: f32,
    spin: f32,
    helicity: f32,
    split: f32,
    cold_pool: f32,
    tornado: f32,
    debris_top: f32,
    anvil: f32,
}

impl Storm {
    fn new(scenario: usize) -> Self {
        let (x, y) = match scenario {
            1 => (-63., 16.),
            2 => (-81., 0.),
            _ => (-47., 39.),
        };
        Self {
            age: 0.,
            x,
            y,
            spin: 0.68,
            helicity: 280.,
            split: 0.,
            cold_pool: 0.35,
            tornado: 0.,
            debris_top: 0.,
            anvil: 18.,
        }
    }

    fn advance(&mut self, scenario: usize, dt: f32) {
        // Bring in a fresh storm when the leading one leaves the domain.
        if self.x > 106. || self.y > 103. {
            *self = Self::new(scenario);
        }
        self.age += dt;
        let t = self.age;
        let pulse = 0.5 + 0.5 * (t * 0.16).sin();
        let relax = |tau: f32| 1.0 - (-dt / tau).exp();
        self.cold_pool += (0.65 + 0.35 * pulse - self.cold_pool) * relax(12.);
        self.spin += (0.65 + 0.48 * pulse - self.spin) * relax(6.);
        // Bulk 2-5 km updraft helicity (m²/s²), using w times vertical vorticity.
        self.helicity = 3000. * (24. + 14. * pulse) * 0.004 * self.spin;
        self.anvil += (48. + 16. * self.cold_pool - self.anvil) * relax(22.);
        match scenario {
            1 => {
                self.split = smooth((t - 3.) / 32.);
                self.x += 0.86 * dt;
                self.y += 0.31 * dt;
            }
            2 => self.x += (1.05 + 0.55 * self.cold_pool) * dt,
            _ => {
                self.x += 0.75 * dt;
                self.y += 0.36 * dt;
                let touchdown = smooth((self.helicity - 225.) / 150.) * smooth((t - 5.) / 6.);
                self.tornado += (touchdown - self.tornado) * relax(2.);
                self.debris_top += (3.5 * self.tornado - self.debris_top) * relax(3.);
            }
        }
    }
}

fn smooth(t: f32) -> f32 {
    let a = t.clamp(0., 1.);
    a * a * (3. - 2. * a)
}

fn sq(x: f32) -> f32 {
    x * x
}

fn blob(x: f32, y: f32) -> f32 {
    (-(sq(x) + sq(y))).exp()
}

#[derive(Default)]
struct Perturbation {
    dbz: f32,
    u: f32,
    v: f32,
    w: f32,
    debris: f32,
}

// Squared distance to the nearest point on a precipitation band.
fn band(x: f32, y: f32, dx: f32, dy: f32) -> f32 {
    let t = ((x * dx + y * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
    sq(x - t * dx) + sq(y - t * dy)
}

impl Storm {
    fn cell(&self, x: f32, y: f32, z: f32, sign: f32) -> Perturbation {
        let y = y * sign;
        let low = (-sq(z / 3.8)).exp();
        let mid = (-sq((z - 5.) / 5.)).exp();
        let strength = self.helicity / 450.;
        let top = 16.7 + strength;
        let tilt = 0.45 * z;
        let cx = x - tilt;
        let cy = y - 0.28 * z;

        // Reflectivity envelopes in dBZ. The hail shaft slopes over the
        // inflow notch, with a weak-echo vault below the strongest ascent.
        let rising = blob(cx / 5.5, (cy - 3.) / 5.);
        let vault = 38. * rising * (-sq((z - 3.) / 3.0)).exp();
        let core = 61. + 8. * strength
            - 0.12 * sq(z - 4.)
            - 0.23 * sq(cx + 1.)
            - 0.29 * sq(cy - 11. + 0.34 * z)
            - vault;
        let flank = 50.
            - 0.14 * sq(z - 3.)
            - 0.044 * sq(cx - 10.)
            - 0.22 * sq(cy - 14. - 0.28 * cx)
            - vault;
        let tower = 57. - 0.18 * sq(z - 7.) - 0.48 * sq(cx) - 0.45 * sq(cy - 4.) - vault;
        let anvil = 35.
            - 2.7 * sq(z - 12.6)
            - 0.05 * sq(y - 9. - 0.26 * x)
            - 28. * sq((x - 0.55 * self.anvil) / self.anvil);
        let mut dbz = core.max(flank).max(tower).max(anvil);
        if z < 6. && x.abs() < 20. && y.abs() < 18. {
            // Rear flank wraps around the low-level circulation, ending
            // under the vault. The curl tightens as the vortex intensifies.
            let hx = x + 0.45 * z;
            let hy = y + 1.5 * (self.spin - 0.8);
            let d2 = band(hx + 5., hy - 11., -4., -9.)
                .min(band(hx + 9., hy - 2., 2., -5.))
                .min(band(hx + 7., hy + 3., 5., -1.))
                .min(band(hx + 2., hy + 4., 2., 4.));
            dbz = dbz.max(49. + 5. * self.spin - 2.6 * d2 - 2.3 * sq(z));
        }
        let r2 = sq(x) + sq(y);
        let debris = self.tornado * (-r2 / 6.).exp() * smooth((self.debris_top + 0.6 - z) / 0.8);
        dbz = dbz.max(98. * debris - 32.).min(28. + 20. * (top - z));
        // Regularized vortex, with a compact near-surface tornado nested
        // inside the broader mesocyclone. Mirroring reverses the left mover.
        let omega = 240. * self.spin * (0.7 * low + mid) / (36. + r2)
            + 155. * self.tornado * low / (3. + r2);
        let outflow = self.cold_pool * low * blob((x + 8.) / 12., (y - 4.) / 12.);
        Perturbation {
            dbz,
            u: -y * omega + 14. * outflow - 10. * low * rising,
            v: sign * (x * omega - 11. * outflow + 8. * low * rising),
            w: (41. + 18. * strength) * rising * (-sq((z - 7.) / 6.)).exp()
                - 12. * blob((cx + 5.) / 5., (cy - 10.) / 6.) * mid,
            debris,
        }
    }

    fn bow(&self, x: f32, y: f32, z: f32) -> Perturbation {
        let surge = self.cold_pool;
        let nose = (13. + 19. * surge) * (1. - sq(y / 75.)).max(0.);
        let front = x - nose + 0.65 * z;
        let cells = (y * 0.31 + self.age * 0.15).cos();
        let line = 57. + 7. * cells - 0.58 * sq(front) - 0.16 * sq(z - 4.);
        let shield = 37. - 0.025 * sq(front + 24.) - 0.27 * sq(z - 3.);
        let anvil = 30. - 2.8 * sq(z - 12.) - 24. * sq((front - 0.35 * self.anvil) / self.anvil);
        let mut dbz = line.max(shield).max(anvil) - 0.32 * sq((y.abs() - 72.).max(0.));
        let jet = blob((front + 8.) / 19., y / 40.) * (-sq((z - 1.5) / 3.5)).exp();
        let mut u = (23. + 22. * surge) * jet;
        let mut v = 0.;
        for sign in [-1., 1.] {
            let dy = y - 70. * sign;
            let dx = x + 3.;
            let spin = sign * 450. * surge * (-sq((z - 2.) / 5.)).exp() / (81. + sq(dx) + sq(dy));
            u -= dy * spin;
            v += dx * spin;
            dbz = dbz.max(52. - 0.21 * (sq(dx) + sq(dy)) - 0.32 * sq(z - 3.));
        }
        Perturbation {
            dbz: dbz.min(28. + 20. * (16.7 + cells - z)),
            u,
            v,
            w: (29. + 10. * cells) * blob(front / 5., (z - 6.) / 6.) - 10. * jet,
            debris: 0.,
        }
    }

    fn sample(&self, scenario: usize, east: f32, north: f32, z: f32) -> [f32; 6] {
        let x = east - self.x;
        let y = north - self.y;
        let p = if scenario == 2 {
            self.bow(x, y, z)
        } else if scenario == 1 && self.split > 0. {
            let right = self.cell(x, y + 26. * self.split, z, 1.);
            let left = self.cell(x + 7. * self.split, y - 26. * self.split, z, -1.);
            // Blend the emerging anticyclonic branch out of the parent.
            let mix = self.split * smooth(0.5 + (left.dbz - right.dbz) / 18.);
            Perturbation {
                dbz: right.dbz.max(left.dbz - 90. * sq(1. - self.split)),
                u: right.u + mix * (left.u - right.u),
                v: right.v + mix * (left.v - right.v),
                w: right.w + mix * (left.w - right.w),
                debris: 0.,
            }
        } else {
            self.cell(x, y, z, 1.)
        };
        let texture = 2.2 * (0.62 * x + 0.21 * y - 0.18 * self.age + 0.3 * z).sin()
            + 1.7 * (0.85 * y - 0.38 * x + 0.1 * self.age).cos();
        let dbz = (p.dbz + texture).clamp(-32., 74.);
        let hail = smooth((dbz - 50.) / 14.);
        let liquid = smooth((5. - z) / 2.5);
        let zdr = (0.2 + 2.8 * liquid * smooth((dbz - 15.) / 34.) * (1. - hail)) * (1. - p.debris)
            + 1.7 * smooth(p.w / 40.) * (-sq((z - 4.) / 2.)).exp();
        let cc = (0.995
            - 0.085 * hail
            - 0.52 * p.debris
            - 0.03 * blob((z - 3.5) / 0.8, (dbz - 36.) / 10.))
        .max(0.34);
        [dbz, 4. + 1.8 * z + p.u, 8. + 0.4 * z + p.v, p.w, zdr, cc]
    }
}

impl LiveWeatherSimulator {
    pub fn new(cfg: &ArwenRunConfig) -> Self {
        let scenario = if cfg.scenario_idx < SCENARIO_NAMES.len() {
            cfg.scenario_idx
        } else {
            0
        };
        Self {
            site_id: cfg.site_id.clone(),
            lat: cfg.center_lat,
            lon: cfg.center_lon,
            scenario,
            start: Utc::now(),
            interval: cfg.scan_interval_min,
            steps: 0,
            storm: Storm::new(scenario),
            refl: vec![-32.; SIZE],
            u: vec![0.; SIZE],
            v: vec![0.; SIZE],
            w: vec![0.; SIZE],
            zdr: vec![0.; SIZE],
            cc: vec![1.; SIZE],
        }
    }

    pub fn lead_minutes(&self) -> f32 {
        self.steps as f32 * self.interval
    }
    pub fn step_count(&self) -> usize {
        self.steps
    }

    fn advance(&mut self) {
        self.steps += 1;
        self.storm.advance(self.scenario, self.interval);
        let storm = &self.storm;
        let scenario = self.scenario;
        (
            &mut self.refl,
            &mut self.u,
            &mut self.v,
            &mut self.w,
            &mut self.zdr,
            &mut self.cc,
        )
            .into_par_iter()
            .enumerate()
            .with_min_len(1024)
            .for_each(|(i, (refl, u, v, w, zdr, cc))| {
                let east = 2. * (i % N) as f32 - 127.;
                let north = 2. * ((i / N) % N) as f32 - 127.;
                let height = LEVELS[i / (N * N)] * 0.001;
                [*refl, *u, *v, *w, *zdr, *cc] = storm.sample(scenario, east, north, height);
            });
    }

    fn grid(&self) -> ForwardGridRef<'_> {
        ForwardGridRef {
            nx: N,
            ny: N,
            nz: LEVELS.len(),
            dx_m: 2000.,
            center_lat: self.lat,
            center_lon: self.lon,
            timestamp_utc: self.start
                + TimeDelta::milliseconds((self.lead_minutes() as f64 * 60000.).round() as i64),
            z_levels_m: &LEVELS,
            refl_dbz: &self.refl,
            u_mps: &self.u,
            v_mps: &self.v,
            w_mps: &self.w,
            zdr_db: Some(&self.zdr),
            cc: Some(&self.cc),
        }
    }

    /// The built-in domain has flat terrain and a zero-meter site datum.
    pub fn step_and_scan(&mut self) -> Arc<CompactFrame> {
        self.advance();
        Arc::new(simulate_nexrad_volume(
            &self.grid(),
            &self.site_id,
            self.lat,
            self.lon,
            0.,
            TILTS,
            SCENARIO_NAMES[self.scenario],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::{GateSample, Product, beam_height_m_43};

    fn simulator(scenario_idx: usize) -> LiveWeatherSimulator {
        LiveWeatherSimulator::new(&ArwenRunConfig {
            scenario_idx,
            scan_interval_min: 2.0,
            ..Default::default()
        })
    }

    #[test]
    fn evolving_dual_pol_volumes_have_deep_echoes() {
        for scenario in 0..SCENARIO_NAMES.len() {
            let mut sim = simulator(scenario);
            let first = sim.step_and_scan();
            let second = sim.step_and_scan();
            assert_eq!(sim.step_count(), 2);
            assert_eq!(sim.lead_minutes(), 4.);
            assert_eq!(
                second.timestamp_utc - first.timestamp_utc,
                TimeDelta::minutes(2)
            );
            assert_ne!(first.id, second.id);
            assert!(first.sweeps[0].gates != second.sweeps[0].gates);
            assert_eq!(second.sweeps.len(), 60);
            for product in [
                Product::Reflectivity,
                Product::Velocity,
                Product::CorrelationCoefficient,
                Product::DifferentialReflectivity,
                Product::SpectrumWidth,
            ] {
                assert_eq!(second.available_tilts(product), TILTS);
            }
            for s in &second.sweeps {
                assert_eq!((s.num_radials, s.num_gates), (360, 640));
                assert_eq!(s.gates.len(), 360 * 640);
                assert_eq!(s.max_range_m(), 160000.);
                assert!(s.gates.iter().any(|&c| c >= 2));
            }
            assert!(
                second
                    .sweeps
                    .iter()
                    .filter(|s| s.product == Product::Reflectivity)
                    .any(|s| {
                        let threshold = s.encode_value(18.);
                        s.gates.iter().enumerate().any(|(i, &code)| {
                            code >= threshold
                                && beam_height_m_43(
                                    125. + (i % 640) as f64 * 250.,
                                    s.elevation_deg as f64,
                                    0.,
                                )
                                .1 >= 15000.
                        })
                    }),
                "scenario {scenario} has no sampled 15 km echo"
            );
        }
    }

    #[test]
    fn cyclonic_hook_couplet_and_debris_at_touchdown() {
        let mut sim = simulator(0);
        for _ in 0..6 {
            sim.advance();
        }
        let f = sim.step_and_scan();
        let sample = |product, dx: f32, dy: f32| {
            let (x, y) = (sim.storm.x + dx, sim.storm.y + dy);
            let s = f.sweep_for(product, 0.5).unwrap();
            let GateSample::Value(v) = s.sample_at(x.atan2(y).to_degrees(), x.hypot(y) * 1000.)
            else {
                panic!("missing {product:?} at {x},{y}");
            };
            v
        };
        // The rear flank curls south and back toward the debris ball.
        let z = |x, y| sample(Product::Reflectivity, x, y);
        assert!(z(-9., 3.) > 42. && z(-4., -4.) > 42. && z(0., 0.) > 40.);
        assert!(z(0., 3.) < 35. && z(0., 12.) > 60.);
        assert!(sample(Product::CorrelationCoefficient, 0., 0.) < 0.8);
        assert!(sample(Product::Velocity, -1.52, -1.26) < -30.);
        assert!(sample(Product::Velocity, 1.52, 1.26) > 30.);
    }

    #[test]
    fn opposite_rotations_and_rear_inflow() {
        let mut pair = Storm::new(1);
        let mut line = Storm::new(2);
        for _ in 0..18 {
            pair.advance(1, 2.);
            line.advance(2, 2.);
        }
        let at = |x, y| pair.sample(1, pair.x + x, pair.y + y, 1.);
        assert!(at(0., -15.)[0] > 55. && at(-7., 15.)[0] > 55.);
        assert!(at(3., -26.)[2] > at(-3., -26.)[2] + 20.);
        assert!(at(-4., 26.)[2] < at(-10., 26.)[2] - 20.);
        let bow = |x, y| line.sample(2, line.x + x, line.y + y, 1.);
        let apex = 13. + 19. * line.cold_pool;
        assert!(bow(apex, 0.)[0] > 45. && bow(apex, 70.)[0] < 30.);
        assert!(bow(apex - 8., 0.)[1] > 35.);
        assert!(bow(5., 70.)[2] > bow(-11., 70.)[2] + 20.);
        assert!(bow(5., -70.)[2] < bow(-11., -70.)[2] - 20.);
    }
}
