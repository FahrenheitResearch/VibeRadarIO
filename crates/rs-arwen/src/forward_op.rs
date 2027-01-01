//! Polar observation operator for a local east/north Cartesian atmosphere.

use crate::DEFAULT_NEXRAD_TILTS as VCP12;
use chrono::{DateTime, Utc};
use rayon::prelude::*;
use rs_core::{
    CompactFrame, CompactSweep, Product, beam_height_m_43, frame::next_frame_id,
    haversine_bearing_km,
};
use std::sync::{LazyLock, OnceLock};

const RAYS: usize = 360;
const GATES: usize = 640;
const SPACING: f32 = 250.0;
const PRODUCTS: [Product; 5] = [
    Product::Reflectivity,
    Product::Velocity,
    Product::CorrelationCoefficient,
    Product::DifferentialReflectivity,
    Product::SpectrumWidth,
];

/// Mass-point fields in [height][north][east] order, east varying fastest.
/// The center lies midway between the outermost samples. Heights are meters
/// MSL, strictly increasing. Values below the REF encoding floor are clear air.
pub struct ForwardGridRef<'a> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub center_lat: f64,
    pub center_lon: f64,
    pub dx_m: f32,
    pub timestamp_utc: DateTime<Utc>,
    pub z_levels_m: &'a [f32],
    pub refl_dbz: &'a [f32],
    pub u_mps: &'a [f32],
    pub v_mps: &'a [f32],
    pub w_mps: &'a [f32],
    pub zdr_db: Option<&'a [f32]>,
    pub cc: Option<&'a [f32]>,
}

static AZIMUTHS: LazyLock<[(f32, f32); RAYS]> =
    LazyLock::new(|| std::array::from_fn(|ray| (ray as f32).to_radians().sin_cos()));

struct BeamPoint {
    ground_m: f64,
    above_site_m: f64,
}

// Cache only the fixed scan. Custom tilt lists cannot grow this table.
static STANDARD_BEAMS: [OnceLock<Box<[BeamPoint]>>; VCP12.len()] =
    [const { OnceLock::new() }; VCP12.len()];

fn beam_points(elevation: f32) -> impl Iterator<Item = BeamPoint> {
    const EARTH43: f64 = 6_371_008.8 * 4.0 / 3.0;
    let (sin, cos) = (elevation as f64).to_radians().sin_cos();
    (0..GATES).map(move |i| {
        let r = (i as f64 + 0.5) * SPACING as f64;
        BeamPoint {
            ground_m: EARTH43 * (r * cos).atan2(EARTH43 + r * sin),
            above_site_m: beam_height_m_43(r, elevation as f64, 0.0).1,
        }
    })
}

struct Gate {
    index: usize,
    ground_cells: f32,
    plane_offset: usize,
    fraction: f32,
}

// Vertical brackets and Earth curvature are independent of azimuth.
fn beam(grid: &ForwardGridRef<'_>, elevation: f32, altitude: f32) -> Vec<Gate> {
    let levels = grid.z_levels_m;
    let mut gates = Vec::with_capacity(GATES);
    let mut bracket = |(index, point): (usize, &BeamPoint)| {
        let z = (point.above_site_m + altitude as f64) as f32;
        let k = levels.partition_point(|&h| h < z).clamp(1, grid.nz - 1) - 1;
        let fraction = (z - levels[k]) / (levels[k + 1] - levels[k]);
        if (0.0..=1.0).contains(&fraction) {
            gates.push(Gate {
                index,
                ground_cells: (point.ground_m / grid.dx_m as f64) as f32,
                plane_offset: k * grid.nx * grid.ny,
                fraction,
            });
        }
    };
    if let Some(i) = VCP12.iter().position(|&el| el == elevation) {
        let points = STANDARD_BEAMS[i].get_or_init(|| beam_points(elevation).collect());
        points.iter().enumerate().for_each(bracket);
    } else {
        for (i, point) in beam_points(elevation).enumerate() {
            bracket((i, &point));
        }
    }
    gates
}

#[inline]
fn encode(product: Product, value: f32) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    let (scale, offset) = product.quantization();
    (((value - offset) * scale.recip() + 0.5) as u8).max(2)
}

/// Simulate a synchronized set of moments. An empty tilt list selects VCP-12.
/// Invalid shapes produce an empty frame. Out-of-domain gates are no-data.
pub fn simulate_nexrad_volume(
    grid: &ForwardGridRef<'_>,
    site_id: &str,
    radar_lat: f64,
    radar_lon: f64,
    radar_elev_m: f32,
    tilts_deg: &[f32],
    source_label: &str,
) -> CompactFrame {
    let tilts = if tilts_deg.is_empty() {
        VCP12
    } else {
        tilts_deg
    };
    let mut frame = CompactFrame {
        id: next_frame_id(),
        site_id: site_id.into(),
        site_lat: radar_lat,
        site_lon: radar_lon,
        site_elev_m: radar_elev_m,
        timestamp_utc: grid.timestamp_utc,
        source_label: source_label.into(),
        vcp: (tilts == VCP12).then_some(12),
        sweeps: Vec::new(),
    };
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let Some(n) = nx.checked_mul(ny).and_then(|p| p.checked_mul(nz)) else {
        return frame;
    };
    if nx < 2
        || ny < 2
        || nz < 2
        || !grid.dx_m.is_finite()
        || grid.dx_m <= 0.0
        || grid.z_levels_m.len() != nz
        || !grid.z_levels_m.iter().all(|z| z.is_finite())
        || !grid.z_levels_m.windows(2).all(|z| z[0] < z[1])
        || [grid.refl_dbz, grid.u_mps, grid.v_mps, grid.w_mps]
            .iter()
            .any(|a| a.len() != n)
        || grid.cc.is_some_and(|a| a.len() != n)
        || grid.zdr_db.is_some_and(|a| a.len() != n)
    {
        return frame;
    }

    let (km, bearing) =
        haversine_bearing_km(grid.center_lat, grid.center_lon, radar_lat, radar_lon);
    let (east, north) = bearing.to_radians().sin_cos();
    let cells = km * 1000.0 / grid.dx_m as f64;
    let x0 = (nx - 1) as f32 * 0.5 + (cells * east) as f32;
    let y0 = (ny - 1) as f32 * 0.5 + (cells * north) as f32;
    let inside =
        |x, y| (0.0..=(nx - 1) as f32).contains(&x) && (0.0..=(ny - 1) as f32).contains(&y);
    let starts_inside = inside(x0, y0);
    let azimuths = &*AZIMUTHS;
    let plane = nx * ny;

    let volumes: Vec<_> = tilts
        .par_iter()
        .map(|&el| {
            let gates = beam(grid, el, radar_elev_m);
            let (se, ce) = el.to_radians().sin_cos();
            let mut sweeps = PRODUCTS.map(|product| {
                let (scale, offset) = product.quantization();
                CompactSweep {
                    product,
                    scale,
                    offset,
                    elevation_deg: el,
                    nyquist_mps: if product.is_velocity() { 64.0 } else { 0.0 },
                    num_radials: RAYS as u32,
                    num_gates: GATES as u32,
                    first_gate_m: 0.0,
                    gate_spacing_m: SPACING,
                    azimuths_deg: (0..RAYS).map(|i| i as f32).collect(),
                    gates: vec![0; RAYS * GATES],
                }
            });
            // Fill final quantized rows in place. No polar float volumes or sorting.
            let [refl, vel, cc, zdr, sw] = sweeps.each_mut().map(|s| s.gates.par_chunks_mut(GATES));
            (refl, vel, cc, zdr, sw)
                .into_par_iter()
                .enumerate()
                .with_min_len(8)
                .for_each(|(ray, (refl, vel, cc, zdr, sw))| {
                    let (sa, ca) = azimuths[ray];
                    for gate in &gates {
                        let i = gate.index;
                        let z = gate.fraction;
                        let x = x0 + sa * gate.ground_cells;
                        let y = y0 + ca * gate.ground_cells;
                        if !inside(x, y) {
                            // A ray from inside a rectangular grid exits only once.
                            if starts_inside {
                                break;
                            }
                            continue;
                        }
                        let ix = (x as usize).min(nx - 2);
                        let iy = (y as usize).min(ny - 2);
                        let base = gate.plane_offset + iy * nx + ix;
                        let (fx, fy) = (x - ix as f32, y - iy as f32);
                        let sample = |a: &[f32]| {
                            let row = |j: usize| {
                                let [left, right] = *a[j..].first_chunk::<2>().unwrap();
                                left * (1.0 - fx) + right * fx
                            };
                            let level = |j| row(j) * (1.0 - fy) + row(j + nx) * fy;
                            level(base) * (1.0 - z) + level(base + plane) * z
                        };
                        let dbz = sample(grid.refl_dbz);
                        if !dbz.is_finite() || dbz < Product::Reflectivity.value_range().0 {
                            continue;
                        }
                        let w = sample(grid.w_mps);
                        // Sun & Crook (1997), positive Doppler away from the site.
                        let vt = 5.40 * 10.0_f32.powf(0.125 * (dbz - 43.1) / 17.5);
                        let vr = sample(grid.u_mps) * sa * ce
                            + sample(grid.v_mps) * ca * ce
                            + (w - vt) * se;
                        // Rain proxies when the input has no polarimetric fields.
                        let rho = grid.cc.map_or(0.99, sample);
                        let dr = grid
                            .zdr_db
                            .map_or_else(|| ((dbz - 15.0) * 0.05).clamp(0.0, 2.0), sample);
                        // Sub-grid spectrum width proxy for turbulence and mixed scatterers.
                        let width = 0.6 + 0.12 * w.abs() + 14.0 * (1.0 - rho).max(0.0);
                        refl[i] = encode(Product::Reflectivity, dbz);
                        vel[i] = encode(Product::Velocity, vr);
                        cc[i] = encode(Product::CorrelationCoefficient, rho);
                        zdr[i] = encode(Product::DifferentialReflectivity, dr);
                        sw[i] = encode(Product::SpectrumWidth, width);
                    }
                });
            sweeps
        })
        .collect();
    frame.sweeps = volumes.into_flattened();
    frame
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::GateSample;

    /// Run with cargo test --release -p rs-arwen --lib bench_vcp12 -- --ignored --nocapture
    #[cfg(not(debug_assertions))]
    #[test]
    #[ignore = "release timing, run on an idle machine"]
    fn bench_vcp12_240x240x49() {
        use std::{
            hash::{DefaultHasher, Hasher},
            hint::black_box,
            time::Instant,
        };
        let levels = std::array::from_fn::<_, 49, _>(|k| k as f32 * 400.0);
        let field = |lo: f32, span: f32| {
            (0..240 * 240 * levels.len())
                .map(|i| lo + span * (i % 997) as f32 / 997.0)
                .collect::<Vec<_>>()
        };
        // Dense echoes and six distinct input volumes exercise every moment.
        let grid = ForwardGridRef {
            nx: 240,
            ny: 240,
            nz: levels.len(),
            center_lat: 35.,
            center_lon: -97.,
            dx_m: 1000.,
            timestamp_utc: Utc::now(),
            z_levels_m: &levels,
            refl_dbz: &field(5., 60.),
            u_mps: &field(-10., 35.),
            v_mps: &field(20., -28.),
            w_mps: &field(-5., 18.),
            zdr_db: Some(&field(-1., 4.)),
            cc: Some(&field(0.87, 0.13)),
        };
        let scan =
            || simulate_nexrad_volume(black_box(&grid), "TEST", 35., -97., 300., &[], "bench");
        let warm = scan();
        assert_eq!(warm.sweeps.len(), 70);
        assert!(
            warm.sweeps
                .iter()
                .all(|s| s.gates.len() == RAYS * GATES && s.gates[0] >= 2)
        );
        let mut hash = DefaultHasher::new();
        for s in &warm.sweeps {
            hash.write(&s.gates);
        }
        eprintln!("gate hash {:x}", hash.finish());
        drop(warm);
        let mut ms = [0.0; 31];
        for t in &mut ms {
            let start = Instant::now();
            let frame = black_box(scan());
            *t = start.elapsed().as_secs_f64() * 1e3;
            drop(frame);
        }
        ms.sort_unstable_by(f64::total_cmp);
        eprintln!(
            "VCP-12, {} threads, 31 volumes: min {:.3}, median {:.3}, p90 {:.3} ms (median target <15 ms)",
            rayon::current_num_threads(),
            ms[0],
            ms[15],
            ms[27]
        );
    }

    #[test]
    fn off_center_beam_interpolates_all_axes_and_projects_fall_speed() {
        let levels = [0., 400., 1400.];
        // An affine field has an exact trilinear solution, even between
        // uneven vertical levels and with the radar displaced from center.
        let mut field = Vec::new();
        for z in levels {
            for y in -1..=1 {
                for x in -1..=1 {
                    field.push(3. * x as f32 + 2. * y as f32 + z / 100.);
                }
            }
        }
        let cols =
            |offset: f32, scale: f32| field.iter().map(|v| offset + scale * v).collect::<Vec<_>>();
        let grid = ForwardGridRef {
            nx: 3,
            ny: 3,
            nz: 3,
            center_lat: 35.,
            center_lon: -97.,
            dx_m: 2000.,
            timestamp_utc: Utc::now(),
            z_levels_m: &levels,
            refl_dbz: &cols(40., 1.),
            u_mps: &cols(5., 1.),
            v_mps: &cols(-12., 0.5),
            w_mps: &cols(2., 0.7),
            zdr_db: Some(&cols(0., 0.2)),
            cc: Some(&cols(0.99, -0.01)),
        };
        let (lat, lon) = rs_core::destination_lat_lon(35., -97., 0.5, 90.);
        let frame = simulate_nexrad_volume(&grid, "TEST", lat, lon, 150., &[30.], "analytic");
        assert_eq!(frame.sweeps.len(), 5);
        let (se, ce) = 30f32.to_radians().sin_cos();
        let z = beam_height_m_43(1125., 30., 150.).0 as f32;
        for az in [0f32, 45., 90., 180., 270.] {
            let (sa, ca) = az.to_radians().sin_cos();
            let a = 3. * (500. + 1125. * ce * sa) / 2000. + 2. * 1125. * ce * ca / 2000. + z / 100.;
            let dbz = 40. + a;
            let vt = 5.4 * 10f32.powf((dbz - 43.1) / 140.);
            let vr = ((5. + a) * sa + (-12. + 0.5 * a) * ca) * ce + (2. + 0.7 * a - vt) * se;
            for (s, expected) in frame.sweeps.iter().zip([dbz, vr, 0.99 - 0.01 * a, 0.2 * a]) {
                let GateSample::Value(actual) = s.sample_at(az, 1125.) else {
                    panic!("missing gate")
                };
                assert!(
                    (actual - expected).abs() <= s.scale * 0.51,
                    "{az} {:?} {actual} vs {expected}",
                    s.product
                );
                assert_eq!(s.sample_at(az, 3125.), GateSample::NoData);
            }
        }
    }

    #[test]
    fn radar_outside_grid_can_enter_after_missing_gates() {
        let grid = ForwardGridRef {
            nx: 2,
            ny: 2,
            nz: 2,
            center_lat: 35.,
            center_lon: -97.,
            dx_m: 2000.,
            timestamp_utc: Utc::now(),
            z_levels_m: &[100., 2000.],
            refl_dbz: &[43.1; 8],
            u_mps: &[15.; 8],
            v_mps: &[0.; 8],
            w_mps: &[5.4; 8],
            zdr_db: None,
            cc: None,
        };
        let (lat, lon) = rs_core::destination_lat_lon(35., -97., 3., 270.);
        for altitude in [0., 300.] {
            let f = simulate_nexrad_volume(&grid, "TEST", lat, lon, altitude, &[2.4], "test");
            let ray = &f.sweeps[0].gates[90 * GATES..91 * GATES];
            assert_eq!(ray[0], 0);
            assert_eq!(ray[8] != 0, altitude > 0.);
            assert_eq!(ray[12], encode(Product::Reflectivity, 43.1));
            assert_eq!(ray[17], 0);
        }
    }

    #[test]
    fn default_scan_and_invalid_shape() {
        let mut grid = ForwardGridRef {
            nx: 2,
            ny: 2,
            nz: 2,
            center_lat: 0.,
            center_lon: 0.,
            dx_m: 2000.,
            timestamp_utc: Utc::now(),
            z_levels_m: &[0., 2000.],
            refl_dbz: &[43.1; 8],
            u_mps: &[0.; 8],
            v_mps: &[0.; 8],
            w_mps: &[5.4; 8],
            zdr_db: None,
            cc: None,
        };
        let scan =
            |g: &ForwardGridRef<'_>| simulate_nexrad_volume(g, "TEST", 0., 0., 0., &[], "test");
        let f = scan(&grid);
        assert_eq!(f.vcp, Some(12));
        assert_eq!(f.sweeps.len(), 70);
        for p in PRODUCTS {
            assert_eq!(f.available_tilts(p), VCP12);
        }
        assert!(
            f.sweeps
                .iter()
                .all(|s| s.gates[0] >= 2 && s.gates[GATES - 1] == 0)
        );
        grid.w_mps = &[];
        assert!(scan(&grid).sweeps.is_empty());
    }
}
