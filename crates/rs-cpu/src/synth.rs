use std::f32::consts::TAU;
use std::sync::Arc;

use chrono::{Duration, Utc};
use rayon::prelude::*;
use rs_core::frame::next_frame_id;
use rs_core::{CompactFrame, CompactSweep, Product, beam_height_m_43};

// Storm coordinates in km. Along is downshear (ENE), across is to the left (NNW).
const EAST: f32 = 0.9063078;
const NORTH: f32 = 0.42261827;

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// Continuous storm-relative texture shared by precipitation and winds.
fn noise(x: f32, y: f32) -> f32 {
    let hash = |i: i32, j: i32| {
        let mut n = (i as u32).wrapping_mul(0x9e3779b9) ^ (j as u32).wrapping_mul(0x85ebca6b);
        n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
        n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
        n as f32 * (2.0 / u32::MAX as f32) - 1.0
    };
    let i = x.floor() as i32;
    let j = y.floor() as i32;
    let u = smooth(x - i as f32);
    let v = smooth(y - j as f32);
    lerp(
        lerp(hash(i, j), hash(i + 1, j), u),
        lerp(hash(i, j + 1), hash(i + 1, j + 1), u),
        v,
    )
}

// The slow-changing part of each storm. Cache physical fields, including the
// weak tails below detection, so interpolation never mixes data and sentinels.
#[derive(Clone, Copy)]
struct Shield {
    rain: f32,
    ice: f32,
    hail: f32,
    arc: f32,
    texture: f32,
}

impl Shield {
    fn new(x: f32, y: f32, phase: f32, wetness: f32) -> Self {
        let n = |scale: f32| noise(x / scale + phase, y / scale - phase);
        let broad = n(12.0);
        let fine = n(4.5);
        let tex = 6.5 * broad + 4.5 * fine + 3.0 * n(1.8) + 1.8 * n(0.9);
        let u = x + 2.8 * broad;
        let v = y + 1.6 * fine + 2.2 * n(8.0);
        let echo = |cx: f32, cy: f32, a: f32, b: f32, peak: f32| {
            peak - a * (u - cx).powi(2) - b * (v - cy).powi(2)
        };

        // Forward flank, with a sharper upwind gradient, and a broken
        // flanking line feeding in from the rear of the mesocyclone.
        // Vary from a sparse southern cell to a rain-wrapped northern
        // complex with embedded convection and a secondary forward lobe.
        let ffd = echo(
            24.0,
            10.0,
            0.031,
            0.19 - 0.05 * wetness,
            48.0 + 4.0 * wetness,
        ) - 0.11 * (14.0 - u).max(0.0).powi(2);
        let flank = echo(-14.0, 2.0, 0.27, 0.83, 42.0)
            .max(echo(-25.0, 5.0 * wetness, 0.42, 0.94, 37.0 - 9.0 * wetness))
            .max(echo(
                -32.0,
                -3.0 + 6.0 * wetness,
                0.77,
                1.1,
                28.0 - 12.0 * wetness,
            ))
            .max(echo(
                -13.0 + 10.0 * wetness,
                21.0,
                0.24,
                0.56,
                37.0 + 15.0 * wetness,
            ));
        let feeder = echo(44.0, 3.0, 0.12, 0.41, 31.0 + 19.0 * wetness);
        let stratiform = echo(15.0, 12.0, 0.017, 0.09, 24.0 + 6.0 * wetness);
        let neck = echo(3.0, 11.0, 0.19, 0.95, 50.0 + 4.0 * wetness);
        let rain = ffd.max(flank).max(feeder).max(stratiform).max(neck) + tex;

        // Broad ice canopy downwind of a narrower, elevated hail shaft.
        let ice = echo(35.0, 10.0, 0.024, 0.095, 34.0).max(echo(14.0, 9.0, 0.055, 0.13, 36.0))
            + 0.53 * tex;
        let hail =
            69.5 - 0.38 * (x - 12.5 + broad).powi(2) - 0.65 * (y - 9.5 + fine).powi(2) + 0.54 * tex;
        // Size sorting along the curved southern edge of the rain shield.
        let dx = x - 29.0;
        let dy = y + 0.6 - 0.009 * dx * dx - broad;
        let arc = (-(dx / 18.0).powi(2) - (dy / 3.2).powi(2)).exp();
        Self {
            rain,
            ice,
            hail,
            arc,
            texture: tex,
        }
    }

    fn mix(self, other: Self, t: f32) -> Self {
        Self {
            rain: lerp(self.rain, other.rain, t),
            ice: lerp(self.ice, other.ice, t),
            hail: lerp(self.hail, other.hail, t),
            arc: lerp(self.arc, other.arc, t),
            texture: lerp(self.texture, other.texture, t),
        }
    }
}

const X_MIN: f32 = -48.0;
const X_MAX: f32 = 88.0;
const Y_MIN: f32 = -24.0;
const Y_MAX: f32 = 40.0;
const STEP_KM: f32 = 0.5;
const WIDTH: usize = ((X_MAX - X_MIN) / STEP_KM) as usize + 1;
const HEIGHT: usize = ((Y_MAX - Y_MIN) / STEP_KM) as usize + 1;

struct Template(Vec<Shield>);

impl Template {
    fn new(phase: f32, wetness: f32) -> Self {
        Self(
            (0..WIDTH * HEIGHT)
                .into_par_iter()
                .map(|i| {
                    let x = X_MIN + (i % WIDTH) as f32 * STEP_KM;
                    let y = Y_MIN + (i / WIDTH) as f32 * STEP_KM;
                    Shield::new(x, y, phase, wetness)
                })
                .collect(),
        )
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> Shield {
        let u = (x - X_MIN) / STEP_KM;
        let v = (y - Y_MIN) / STEP_KM;
        // Subtraction can round the outermost coordinate up to the last grid point.
        let i = (u as usize).min(WIDTH - 2);
        let j = (v as usize).min(HEIGHT - 2);
        let p = j * WIDTH + i;
        let t = u - i as f32;
        let a = self.0[p].mix(self.0[p + 1], t);
        let b = self.0[p + WIDTH].mix(self.0[p + WIDTH + 1], t);
        a.mix(b, v - j as f32)
    }
}

struct Storm<'a> {
    template: &'a Template,
    along: f32,
    across: f32,
    size: f32,
    maturity: f32,
    spin: f32,
    pulse: f32,
    skew: f32,
}

// Precompute height-dependent weights once per slant gate, using the same
// refracted beam as the cursor probe. The cap slopes away from the updraft.
struct Beam {
    range: f32,
    height: f32,
    low: f32,
    anvil: f32,
    cap_loss: f32,
}

struct Scan {
    elevation: f32,
    azimuths: Vec<f32>,
    rays: Vec<(f32, f32)>,
    spacing_m: f32,
    beams: Vec<Beam>,
}

impl Scan {
    fn new(elevation: f32, nr: usize, ng: usize, spacing_m: f32) -> Self {
        let azimuths: Vec<_> = (0..nr)
            .map(|r| (r as f32 + 0.5) * (360.0 / nr as f32))
            .collect();
        let rays = azimuths
            .iter()
            .map(|az| {
                let (east, north) = az.to_radians().sin_cos();
                (east * EAST + north * NORTH, north * EAST - east * NORTH)
            })
            .collect();
        let beams = (0..ng)
            .map(|g| {
                let slant = (g as f32 + 0.5) * spacing_m;
                let height = beam_height_m_43(slant as f64, elevation as f64, 0.0).1 as f32 * 0.001;
                Beam {
                    range: slant * elevation.to_radians().cos() * 0.001,
                    height,
                    low: 1.0 - smooth((height - 1.4) / 4.2),
                    anvil: smooth((height - 4.0) / 6.0),
                    cap_loss: 3.1 * (height - 14.0).max(0.0).powi(2),
                }
            })
            .collect();
        Self {
            elevation,
            azimuths,
            rays,
            spacing_m,
            beams,
        }
    }

    fn sweep(&self, product: Product) -> CompactSweep {
        let (scale, offset) = product.quantization();
        CompactSweep {
            product,
            elevation_deg: self.elevation,
            // The model produces unfolded radial velocities.
            nyquist_mps: if product == Product::Velocity {
                64.0
            } else {
                0.0
            },
            num_radials: self.rays.len() as u32,
            num_gates: self.beams.len() as u32,
            first_gate_m: 0.0,
            gate_spacing_m: self.spacing_m,
            scale,
            offset,
            azimuths_deg: self.azimuths.clone(),
            gates: vec![0; self.rays.len() * self.beams.len()],
        }
    }

    fn sample(&self, storms: &[Storm]) -> [CompactSweep; 4] {
        let mut sweeps = PRODUCTS.map(|p| self.sweep(p));
        let ng = self.beams.len();
        let horizontal = self.elevation.to_radians().cos();
        let step = self.spacing_m * 0.001 * horizontal;
        for storm in storms {
            let inv_size = storm.size.recip();
            let x0 = storm.along + X_MIN * storm.size;
            let x1 = storm.along + X_MAX * storm.size + 10.0; // allow for shear aloft
            let y0 =
                storm.across + (Y_MIN + (storm.skew * X_MIN).min(storm.skew * X_MAX)) * storm.size;
            let y1 =
                storm.across + (Y_MAX + (storm.skew * X_MIN).max(storm.skew * X_MAX)) * storm.size;
            for (r, &(dx, dy)) in self.rays.iter().enumerate() {
                // Intersect the ray with the template's empty margins. No
                // radial mask: all echoes decay inside the sampled domain.
                let (xa, xb) = (x0 / dx, x1 / dx);
                let (ya, yb) = (y0 / dy, y1 / dy);
                let start = (xa.min(xb).max(ya.min(yb)) / step) as usize;
                let end = ((xa.max(xb).min(ya.max(yb)) / step).ceil() as usize).min(ng);
                if start >= end {
                    continue;
                }
                let along = dx * horizontal;
                let across = dy * horizontal;
                for (g, beam) in self.beams[start..end].iter().enumerate() {
                    let x = (beam.range * dx - storm.along - 0.55 * beam.height) * inv_size;
                    let y = (beam.range * dy - storm.across) * inv_size - storm.skew * x;
                    if !(X_MIN..X_MAX).contains(&x) || !(Y_MIN..Y_MAX).contains(&y) {
                        continue;
                    }
                    let Some(codes) = storm.evaluate(x, y, beam, along, across) else {
                        continue;
                    };
                    let idx = r * ng + start + g;
                    if codes[0] > sweeps[0].gates[idx] {
                        for (sweep, code) in sweeps.iter_mut().zip(codes) {
                            sweep.gates[idx] = code;
                        }
                    }
                }
            }
        }
        Self::remove_isolated_returns(&mut sweeps);
        sweeps
    }

    // A single weak return can cross the dual-pol threshold between
    // radials. Require support from at least one of its eight neighbors.
    fn remove_isolated_returns(sweeps: &mut [CompactSweep; 4]) {
        let [_, vel, cc, zdr] = sweeps;
        let ng = vel.num_gates as usize;
        let n = vel.gates.len();
        for row in (0..n).step_by(ng) {
            let before = (row + n - ng) % n;
            let after = (row + ng) % n;
            for g in 1..ng - 1 {
                let i = row + g;
                if vel.gates[i] != 0
                    && vel.gates[i - 1] == 0
                    && vel.gates[i + 1] == 0
                    && vel.gates[before + g - 1..=before + g + 1] == [0; 3]
                    && vel.gates[after + g - 1..=after + g + 1] == [0; 3]
                {
                    vel.gates[i] = 0;
                    cc.gates[i] = 0;
                    zdr.gates[i] = 0;
                }
            }
        }
    }
}

const PRODUCTS: [Product; 4] = [
    Product::Reflectivity,
    Product::Velocity,
    Product::CorrelationCoefficient,
    Product::DifferentialReflectivity,
];

fn encode(product: Product, value: f32) -> u8 {
    let (scale, offset) = product.quantization();
    ((value - offset) * scale.recip() + 0.5).clamp(2.0, 255.0) as u8
}

impl Storm<'_> {
    #[inline]
    fn evaluate(&self, x: f32, y: f32, beam: &Beam, dx: f32, dy: f32) -> Option<[u8; 4]> {
        let shield = self.template.sample(x, y);
        let z = beam.height;
        let low = beam.low;
        let upper = beam.anvil;
        let life_loss = 82.0 * (1.0 - self.maturity);
        let mut dbz = (shield.rain - 0.26 * z * z + 0.22 * self.pulse * shield.texture)
            .max(shield.ice - 29.0 * (1.0 - upper));
        let hail = shield.hail + 3.5 * self.pulse - 0.26 * (z - 3.0).powi(2);
        dbz = dbz.max(hail);

        let r2 = x * x + y * y;
        let mut debris = 0.0;
        if r2 < 400.0 {
            // The rear flank curls around the updraft and tightens as the
            // vortex spins up. Leave an open inflow notch on the SE side.
            let radius = 5.7 - 1.6 * self.spin;
            let ring = ((x + 0.18 * y).powi(2) + (y - radius).powi(2)).sqrt() - radius
                + 0.08 * shield.texture;
            let hook = 41.0 + 6.0 * self.spin + 0.7 * shield.texture
                - (4.0 - 0.22 * y).max(1.2) * ring * ring
                - 3.0 * (x + 0.5 - 0.22 * y).max(0.0).powi(2);
            let ball = 52.0 + 7.0 * self.spin - 3.2 * r2;
            dbz = dbz.max(hook.max(ball) - 0.85 * z * z);
            // Weak echo vault capped by a reflectivity overhang aloft.
            let vault = smooth(1.0 - ((x - 3.8).powi(2) + (y - 3.2).powi(2)) / 36.0);
            dbz *= 1.0 - 0.92 * low * vault * smooth((r2 - 4.0) / 9.0);
            let bridge =
                56.0 - 0.57 * ((x - 5.0).powi(2) + (y - 5.0).powi(2)) - 1.6 * (z - 6.5).powi(2);
            dbz = dbz.max(bridge);
            // Lofted debris spreads as its concentration falls with height.
            debris =
                smooth((8.0 + 1.6 * z - r2 * self.size * self.size) / 6.7) * low * self.maturity;
        }
        dbz -= life_loss + beam.cap_loss;
        if dbz < -4.0 {
            return None;
        }

        let mut codes = [encode(Product::Reflectivity, dbz), 0, 0, 0];
        if dbz < 6.0 {
            return Some(codes);
        }

        // Rankine vortex (solid-body core, inverse-radius exterior), low-level
        // convergence and rear-flank surge, projected onto the moving beam.
        let core = 2.9 - 0.8 * self.spin + 0.18 * z;
        let vmax = (30.0 + 14.0 * self.spin) * (1.0 - 0.048 * z) * self.maturity;
        let omega = vmax * core / r2.max(core * core);
        let inflow = 0.55 * low / (1.0 + 0.004 * r2);
        let surge = 8.0 * low * smooth(1.0 - ((x + 6.0).powi(2) + (y + 4.0).powi(2)) / 150.0);
        let u = 12.0 + 1.55 * z + surge - y * omega - x * inflow + 0.25 * shield.texture;
        let v = -2.0 + 0.45 * z - 0.4 * surge + x * omega - y * inflow - 0.16 * shield.texture;
        codes[1] = encode(Product::Velocity, u * dx + v * dy);

        // Mixed hail lowers CC slightly. Only lofted debris produces a deep
        // depression. Align both polarimetric masks with measurable returns.
        let hail_fraction = smooth((hail - life_loss - 43.0) / 26.0);
        let rain = smooth((dbz - 8.0) / 38.0);
        let cc = 0.988 - 0.012 * rain - 0.090 * hail_fraction - (0.36 + 0.15 * self.spin) * debris;
        let arc = shield.arc * low * smooth((dbz + 2.0) / 18.0);
        let drops = (0.45 + 1.35 * rain + 3.05 * arc).min(4.45);
        let zdr = lerp(lerp(drops, 0.18, hail_fraction), -0.65, debris);
        codes[2] = encode(Product::CorrelationCoefficient, cc);
        codes[3] = encode(Product::DifferentialReflectivity, zdr * (1.0 - 0.8 * upper));
        Some(codes)
    }
}

/// High-resolution, four-tilt single storm SW of the radar for the offline demo.
pub fn synthesize_demo_supercell(site_id: &str, site_lat: f64, site_lon: f64) -> Arc<CompactFrame> {
    let template = Template::new(0.0, 0.0);
    let storm = Storm {
        template: &template,
        along: -24.0 * EAST - 18.0 * NORTH,
        across: 24.0 * NORTH - 18.0 * EAST,
        size: 1.0,
        maturity: 1.0,
        spin: 0.9,
        pulse: 0.5,
        skew: 0.0,
    };
    let sweeps = [0.5, 1.5, 2.4, 3.4]
        .into_par_iter()
        .flat_map_iter(|tilt| Scan::new(tilt, 720, 600, 250.0).sample(std::slice::from_ref(&storm)))
        .collect();

    Arc::new(CompactFrame {
        id: next_frame_id(),
        site_id: site_id.to_string(),
        site_lat,
        site_lon,
        site_elev_m: 370.0,
        timestamp_utc: Utc::now(),
        source_label: "Synthetic EF5 Supercell Demo".to_string(),
        vcp: Some(212),
        sweeps,
    })
}

fn outbreak(templates: &[Template; 3], time: f32) -> Vec<Storm<'_>> {
    // Successive dryline initiations overlap for 30 km. A new cell grows
    // upstream while its predecessor decays well inside the radar domain.
    // Three 108 km tracks per lane in 2,000 x 15 seconds = 10.8 m/s.
    let mut storms = Vec::with_capacity(6);
    // Cross-track offset (km), spatial scale, initial distance (km), and shear.
    for (i, (across, size, offset, skew)) in [
        (-80.0, 0.82, 28.0, 0.18),
        (-18.0, 1.0, 64.0, -0.02),
        (46.0, 0.91, 100.0, -0.23),
    ]
    .into_iter()
    .enumerate()
    {
        let drift = TAU * time + 2.0 * i as f32;
        let distance = (324.0 * time + offset + 9.0 * drift.sin()).rem_euclid(108.0);
        for age in [distance, distance + 108.0] {
            if age >= 138.0 {
                continue;
            }
            let phase = TAU * (age / 42.0 + i as f32 * 0.28) + 1.5 * drift.cos();
            storms.push(Storm {
                template: &templates[i],
                along: age - 99.0,
                across: across + 1.5 * (phase * 0.4).sin(),
                size: size * (1.0 + 0.06 * drift.cos()),
                maturity: smooth(age.min(138.0 - age) / 30.0),
                spin: 0.5 + 0.5 * phase.sin(),
                pulse: (1.3 * phase + 0.8).sin(),
                skew: skew + 0.05 * (0.6 * phase).cos(),
            });
        }
    }
    storms
}

/// Periodic ENE-moving outbreak. The seed anchors the site and clock only.
/// All moments and elevations come from the same evolving physical fields.
pub fn synthesize_stress_loop(
    seed_frame: Option<&CompactFrame>,
    num_frames: usize,
    site_id: &str,
    site_lat: f64,
    site_lon: f64,
) -> Vec<Arc<CompactFrame>> {
    if num_frames == 0 {
        return Vec::new();
    }

    let (site_id, site_lat, site_lon, site_elev_m, start, vcp) = match seed_frame {
        Some(seed) => (
            seed.site_id.as_str(),
            seed.site_lat,
            seed.site_lon,
            seed.site_elev_m,
            seed.timestamp_utc,
            seed.vcp,
        ),
        None => (
            site_id,
            site_lat,
            site_lon,
            370.0,
            Utc::now() - Duration::seconds(15 * (num_frames - 1) as i64),
            Some(212),
        ),
    };

    // Spend most gates on the low-level couplet. The two steepest scans
    // reach the 16 km anvil at shorter ranges, so need fewer slant gates.
    let scans = [
        Scan::new(0.5, 360, 176, 1000.0),
        Scan::new(1.5, 216, 144, 1250.0),
        Scan::new(3.1, 168, 120, 1500.0),
        Scan::new(5.1, 168, 120, 1500.0),
        Scan::new(9.9, 144, 80, 1400.0),
        Scan::new(16.7, 144, 56, 1250.0),
    ];
    let templates = [
        Template::new(17.0, -1.0),
        Template::new(0.0, 0.0),
        Template::new(33.0, 1.0),
    ];
    (0..num_frames)
        .into_par_iter()
        .map(|i| {
            let storms = outbreak(&templates, i as f32 / num_frames as f32);
            let mut sweeps = Vec::with_capacity(scans.len() * PRODUCTS.len());
            for scan in &scans {
                sweeps.extend(scan.sample(&storms));
            }
            Arc::new(CompactFrame {
                id: next_frame_id(),
                site_id: site_id.to_string(),
                site_lat,
                site_lon,
                site_elev_m,
                timestamp_utc: start + Duration::seconds(15 * i as i64),
                source_label: "Synthetic Dryline Supercells".to_string(),
                vcp,
                sweeps,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_supplies_metadata_only() {
        let mut seed = synthesize_demo_supercell("KTLX", 35.3331, -97.2778);
        let source = Arc::get_mut(&mut seed).unwrap();
        source.site_elev_m = 420.0;
        for sweep in &mut source.sweeps {
            for (i, gate) in sweep.gates.iter_mut().enumerate() {
                *gate = if i % 2 == 0 { 2 } else { 255 };
            }
        }
        let seeded = synthesize_stress_loop(Some(&seed), 1, "OTHER", 0.0, 0.0);
        let plain = synthesize_stress_loop(None, 1, "KTLX", 35.3331, -97.2778);
        let f = &seeded[0];
        assert_eq!(f.site_id, seed.site_id);
        assert_eq!((f.site_lat, f.site_lon), (seed.site_lat, seed.site_lon));
        assert_eq!(f.site_elev_m, seed.site_elev_m);
        assert_eq!(f.timestamp_utc, seed.timestamp_utc);
        assert_eq!(f.sweeps.len(), plain[0].sweeps.len());
        for (a, b) in f.sweeps.iter().zip(&plain[0].sweeps) {
            assert_eq!(a.gates, b.gates);
        }
    }

    // Compare with the entire neighborhood so steep, coherent gradients
    // at the debris ball and the arc don't register as isolated spikes.
    fn check_neighbors(s: &CompactSweep, limit: f32) {
        let ng = s.num_gates as usize;
        let n = s.gates.len();
        for (i, &gate) in s.gates.iter().enumerate() {
            if gate == 0 || i % ng == 0 || i % ng == ng - 1 {
                continue;
            }
            let prev = (i + n - ng) % n;
            let next = (i + ng) % n;
            let neighbors = [
                prev - 1,
                prev,
                prev + 1,
                i - 1,
                i + 1,
                next - 1,
                next,
                next + 1,
            ]
            .map(|j| s.gates[j]);
            let min = *neighbors.iter().min().unwrap();
            let max = *neighbors.iter().max().unwrap();
            assert!(max >= 2, "isolated {:?} return at {i}", s.product);
            if min >= 2 {
                let spike = gate.abs_diff(gate.clamp(min, max)) as f32 * s.scale;
                assert!(spike <= limit, "{:?} spike {spike} at {i}", s.product);
            }
        }
    }

    #[test]
    fn storm_volume_has_clean_dual_pol_and_empty_range_edges() {
        let frames = synthesize_stress_loop(None, 24, "KTLX", 35.3331, -97.2778);
        let mut shield = Vec::new();
        let mut top_m: f64 = 0.0;
        for frame in &frames {
            assert!(frame.byte_size() * 2000 < 1_500_000_000);
            for product in PRODUCTS {
                assert!(
                    frame
                        .available_tilts(product)
                        .starts_with(&[0.5, 1.5, 3.1, 5.1])
                );
            }
            for [refl, _, cc, zdr] in frame.sweeps.as_chunks::<4>().0 {
                let ng = refl.num_gates as usize;
                let mut high_gate = 0;
                let rain = refl.encode_value(15.0)..=refl.encode_value(45.0);
                for (i, &code) in refl.gates.iter().enumerate() {
                    if code == 0 {
                        continue;
                    }
                    assert!(i % ng < ng - 2, "echo at range boundary");
                    if code >= refl.encode_value(18.0) {
                        high_gate = high_gate.max(i % ng);
                    }
                    if rain.contains(&code) && cc.gates[i] >= 2 {
                        shield.push(cc.gates[i]);
                    }
                }
                let slant = (high_gate as f64 + 0.5) * refl.gate_spacing_m as f64;
                top_m = top_m.max(beam_height_m_43(slant, refl.elevation_deg as f64, 0.0).1);
                check_neighbors(cc, 0.05);
                check_neighbors(zdr, 0.8);
                if refl.elevation_deg == 0.5 {
                    assert!(
                        cc.gates
                            .iter()
                            .any(|c| (cc.encode_value(0.45)..=cc.encode_value(0.65)).contains(c))
                    );
                    assert!(
                        (zdr.encode_value(2.5)..=zdr.encode_value(4.5))
                            .contains(zdr.gates.iter().max().unwrap())
                    );
                }
            }
        }
        let mid = shield.len() / 2;
        let median = *shield.select_nth_unstable(mid).1;
        let cc = &frames[0].sweeps[2];
        eprintln!(
            "Shield CC median {:.3}, peak 18 dBZ echo top {:.2} km",
            median as f32 * cc.scale + cc.offset,
            top_m / 1000.0
        );
        assert!(median > cc.encode_value(0.94));
        assert!((15_500.0..17_000.0).contains(&top_m));
    }
}
