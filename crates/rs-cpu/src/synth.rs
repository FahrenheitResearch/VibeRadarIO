use std::f32::consts::TAU;
use std::sync::Arc;

use chrono::{Duration, Utc};
use rayon::prelude::*;
use rs_core::frame::next_frame_id;
use rs_core::{CompactFrame, CompactSweep, Product};

const TEMPLATE_N: usize = 320;
const TEMPLATE_HALF_KM: f32 = 80.0;
const TEMPLATE_STEP_KM: f32 = (2.0 * TEMPLATE_HALF_KM) / (TEMPLATE_N as f32);
const INV_TEMPLATE_STEP_KM: f32 = 1.0 / TEMPLATE_STEP_KM;
const STORM_BOUND_RADIUS_KM: f32 = 79.5;

const SEED_GRID_N: usize = 512;

/// Compact 8-byte L2-cache-friendly storm template cell holding all 4 products at once.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct StormCell {
    ref_code: u8,
    cc_code: u8,
    zdr_code: u8,
    /// bit 0: valid velocity, bit 1: TDS core, bit 2: hail core
    flags: u8,
    /// Horizontal wind u_east in cm/s (`v_mps * 100.0`).
    u_cmps: i16,
    /// Horizontal wind v_north in cm/s (`v_mps * 100.0`).
    v_cmps: i16,
}

const FLAG_HAS_VEL: u8 = 1 << 0;
const FLAG_TDS_CORE: u8 = 1 << 1;

#[inline]
fn encode_u8(val: f32, scale: f32, offset: f32) -> u8 {
    if !val.is_finite() {
        0
    } else {
        ((val - offset) / scale).round().clamp(2.0, 255.0) as u8
    }
}

#[inline]
fn gaussian2d(dx: f32, dy: f32, sx: f32, sy: f32) -> f32 {
    let nx = dx / sx;
    let ny = dy / sy;
    (-(nx * nx + ny * ny)).exp()
}

/// Evaluate the analytic Classic EF5 Supercell at local storm coordinates `(lx, ly)` in km,
/// where `(0, 0)` is the tornado / mesocyclone center, and `tilt_deg` modulates vertical overhang
/// and debris lofting.
fn eval_supercell_point(lx: f32, ly: f32, tilt_deg: f32) -> StormCell {
    // Subtle realistic vertical wind-shear tilt with elevation (storm leans slightly NNE aloft).
    let tilt_shift = (tilt_deg - 0.5).max(0.0);
    let x = lx - 1.1 * tilt_shift;
    let y = ly - 1.4 * tilt_shift;

    // 1. Multi-octave deterministic convective cellular texture.
    let tex = 4.2 * (0.24 * x + 0.19 * y).sin() * (0.21 * y - 0.16 * x).cos()
        + 2.6 * (0.58 * x - 0.49 * y).sin()
        + 1.6 * (0.95 * x + 0.87 * y).cos();

    // 2. Tornado debris ball at (0, 0) & cyclonic hook appendage.
    let r_tor = x.hypot(y);
    let debris_ball = (55.5 - 3.0 * tilt_shift).max(40.0) * (-(r_tor / 3.3).powi(2)).exp();

    let hook_a = 54.0 * gaussian2d(x + 2.8, y - 3.6, 3.0, 4.2);
    let hook_b = 56.0 * gaussian2d(x + 3.2, y - 8.6, 3.8, 4.5);
    let hook_c = 58.0 * gaussian2d(x - 0.5, y - 12.2, 5.2, 4.6);

    // 3. Main intense hail core (68-70 dBZ) centered at (+7, +14) km NNE of the tornado.
    let r_hail = (x - 7.0).hypot(y - 14.0);
    let hail_core = 69.5 * (-(r_hail / 8.8).powi(2)).exp();

    // 4. Broad Forward-Flank Downdraft (FFD) rain shield rotated along ENE (24 deg above East).
    let cos_f = 0.913545_f32;
    let sin_f = 0.406737_f32;
    let fx = x - 21.0;
    let fy = y - 19.0;
    let u_ffd = fx * cos_f + fy * sin_f;
    let v_ffd = -fx * sin_f + fy * cos_f;
    let ffd_shield = 52.0 * gaussian2d(u_ffd, v_ffd, 36.0, 16.5);
    let ffd_anvil = 31.0 * gaussian2d(u_ffd - 14.0, v_ffd - 1.5, 44.0, 23.0);

    // 5. Rear-flank / flanking line convection extending WSW + secondary cell NW.
    let flank_a = 45.0 * gaussian2d(x + 14.0, y + 3.0, 11.0, 6.5);
    let flank_b = 38.0 * gaussian2d(x + 28.0, y + 12.0, 13.0, 7.5);
    let sec_cell = 53.0 * gaussian2d(x + 31.0, y - 27.0, 9.5, 8.0);

    let mut ref_dbz = debris_ball
        .max(hook_a)
        .max(hook_b)
        .max(hook_c)
        .max(hail_core)
        .max(ffd_shield)
        .max(ffd_anvil)
        .max(flank_a)
        .max(flank_b)
        .max(sec_cell);

    // Carve classic Bounded Weak Echo Region (BWER) / inflow notch SE of the hook.
    if r_tor > 2.6 {
        let notch_strength = (0.88 - 0.12 * tilt_shift).clamp(0.35, 0.90);
        let notch = notch_strength
            * gaussian2d(x - 6.2, y - 2.2, 4.6, 5.2).max(gaussian2d(x - 11.0, y + 2.0, 6.5, 5.5));
        ref_dbz *= 1.0 - notch;
    }

    if ref_dbz > 6.0 {
        ref_dbz += tex * (ref_dbz / 55.0).clamp(0.2, 1.0);
    }

    if ref_dbz < 2.0 {
        return StormCell::default();
    }
    let ref_dbz = ref_dbz.clamp(-10.0, 76.0);

    let (ref_s, ref_o) = Product::Reflectivity.quantization();
    let (cc_s, cc_o) = Product::CorrelationCoefficient.quantization();
    let (zdr_s, zdr_o) = Product::DifferentialReflectivity.quantization();

    // 6. Correlation Coefficient (CC): high in rain, slight hail dip, deep TDS debris ball!
    let mut cc = 0.978 - 0.004 * (tex * 0.2).abs();
    // Slight hail depression (stays ~0.87-0.91, safely above 0.80 TDS cutoff).
    let hail_factor = (-(r_hail / 5.5).powi(2)).exp();
    cc -= 0.095 * hail_factor;
    // Textbook Tornado Debris Signature (TDS) right at (0, 0), strongest at low tilts.
    let tds_depth = (0.53 - 0.11 * tilt_shift).max(0.08);
    let tds_factor = (-(r_tor / 2.6).powi(2)).exp();
    cc -= tds_depth * tds_factor;
    // Mild low-reflectivity edge noisiness.
    if ref_dbz < 18.0 {
        cc -= (18.0 - ref_dbz) * 0.004;
    }
    let cc = cc.clamp(0.25, 1.02);

    // 7. Differential Reflectivity (ZDR): classic ZDR Arc along SE edge of FFD + low in hail/TDS.
    let mut zdr = 0.6 + 0.032 * (ref_dbz - 15.0).max(0.0);
    // Bright ZDR Arc along southern inflow edge of FFD shield.
    let zdr_arc = 3.8 * gaussian2d(u_ffd - 5.0, v_ffd + 10.5, 18.0, 3.6);
    zdr += zdr_arc;
    // Tumbling hailstones -> near-zero ZDR in hail core.
    zdr = zdr * (1.0 - 0.85 * hail_factor) + 0.15 * hail_factor;
    // Randomly oriented tornado debris -> negative/zero ZDR.
    zdr = zdr * (1.0 - 0.95 * tds_factor) - 0.8 * tds_factor;
    let zdr = zdr.clamp(-3.5, 7.2);

    // 8. 2D Horizontal Wind Field (u_east, v_north) in m/s.
    // Cyclonic (CCW) Rankine-combined mesocyclone vortex centered at (0, 0).
    let r_core = 2.2_f32 + 0.35 * tilt_shift;
    let v_max = (39.0 - 3.5 * tilt_shift).max(20.0);
    let (u_rot, v_rot, u_in, v_in) = if r_tor > 1e-4 {
        let vt = if r_tor < r_core {
            v_max * (r_tor / r_core)
        } else {
            v_max * (r_core / r_tor).powf(0.75) * (-((r_tor - r_core) / 18.0).powi(2)).exp()
        };
        // Cyclonic (counterclockwise): u = -vt * y/r, v = +vt * x/r
        let inv_r = 1.0 / r_tor;
        let ur = -vt * y * inv_r;
        let vr = vt * x * inv_r;
        // Convergent low-level inflow into updraft.
        let v_rad = -5.5 * (r_tor / (r_tor + 2.5)) * (-(r_tor / 20.0).powi(2)).exp();
        (ur, vr, v_rad * x * inv_r, v_rad * y * inv_r)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    // Rear-flank downdraft (RFD) surge wrapping south of the tornado + ENE environmental flow.
    let rfd_surge = 9.0 * gaussian2d(x + 4.0, y + 6.0, 9.0, 7.0);
    let u_env = 11.5 + rfd_surge + 1.8 * (0.12 * y).sin();
    let v_env = 5.5 - 0.3 * rfd_surge + 1.5 * (0.12 * x).cos();

    let u_tot = (u_env + u_rot + u_in).clamp(-58.0, 58.0);
    let v_tot = (v_env + v_rot + v_in).clamp(-58.0, 58.0);

    let has_vel = ref_dbz >= 6.0 || r_tor <= 12.0;
    let has_dualpol = ref_dbz >= 7.0;
    let mut flags = 0u8;
    if has_vel {
        flags |= FLAG_HAS_VEL;
    }
    if tds_factor > 0.35 {
        flags |= FLAG_TDS_CORE;
    }

    StormCell {
        ref_code: encode_u8(ref_dbz, ref_s, ref_o),
        cc_code: if has_dualpol {
            encode_u8(cc, cc_s, cc_o)
        } else {
            0
        },
        zdr_code: if has_dualpol {
            encode_u8(zdr, zdr_s, zdr_o)
        } else {
            0
        },
        flags,
        u_cmps: (u_tot * 100.0).round().clamp(-30_000.0, 30_000.0) as i16,
        v_cmps: (v_tot * 100.0).round().clamp(-30_000.0, 30_000.0) as i16,
    }
}

fn build_supercell_template(tilt_deg: f32) -> Vec<StormCell> {
    let mut grid = vec![StormCell::default(); TEMPLATE_N * TEMPLATE_N];
    grid.par_chunks_exact_mut(TEMPLATE_N)
        .enumerate()
        .for_each(|(iy, row)| {
            let ly = -TEMPLATE_HALF_KM + (iy as f32 + 0.5) * TEMPLATE_STEP_KM;
            for (ix, slot) in row.iter_mut().enumerate() {
                let lx = -TEMPLATE_HALF_KM + (ix as f32 + 0.5) * TEMPLATE_STEP_KM;
                *slot = eval_supercell_point(lx, ly, tilt_deg);
            }
        });
    grid
}

struct PolarTrig {
    azimuths_deg: Vec<f32>,
    sin_az: Vec<f32>,
    cos_az: Vec<f32>,
}

impl PolarTrig {
    fn new(nr: usize) -> Self {
        let mut azimuths_deg = Vec::with_capacity(nr);
        let mut sin_az = Vec::with_capacity(nr);
        let mut cos_az = Vec::with_capacity(nr);
        let step = 360.0 / (nr as f32);
        for r in 0..nr {
            let az = (r as f32 + 0.5) * step;
            let rad = az.to_radians();
            azimuths_deg.push(az);
            sin_az.push(rad.sin());
            cos_az.push(rad.cos());
        }
        Self {
            azimuths_deg,
            sin_az,
            cos_az,
        }
    }
}

/// Sample the cached 2D supercell template onto a 4-product polar tilt (`REF`, `VEL`, `CC`, `ZDR`)
/// using analytic ray-circle interval clipping and linear stepping.
#[allow(clippy::too_many_arguments)]
fn sample_supercell_sweeps(
    template: &[StormCell],
    trig: &PolarTrig,
    ng: usize,
    first_gate_m: f32,
    gate_spacing_m: f32,
    elevation_deg: f32,
    cx_km: f32,
    cy_km: f32,
    rot_rad: f32,
    ref_delta_codes: i16,
    vel_scale: f32,
    tds_cc_delta: i16,
) -> [CompactSweep; 4] {
    let nr = trig.azimuths_deg.len();
    let total = nr * ng;
    let mut ref_gates = vec![0u8; total];
    let mut vel_gates = vec![0u8; total];
    let mut cc_gates = vec![0u8; total];
    let mut zdr_gates = vec![0u8; total];

    let (ref_s, ref_o) = Product::Reflectivity.quantization();
    let (vel_s, vel_o) = Product::Velocity.quantization();
    let (cc_s, cc_o) = Product::CorrelationCoefficient.quantization();
    let (zdr_s, zdr_o) = Product::DifferentialReflectivity.quantization();
    let inv_vel_s = 1.0 / vel_s;

    let cos_elev = elevation_deg.to_radians().cos().max(0.1);
    let first_km = (first_gate_m * 0.001) * cos_elev;
    let step_km = (gate_spacing_m * 0.001) * cos_elev;
    let inv_step_km = 1.0 / step_km;
    let max_km = first_km + (ng as f32) * step_km;

    let c_sq = cx_km * cx_km + cy_km * cy_km;
    let r_bound_sq = STORM_BOUND_RADIUS_KM * STORM_BOUND_RADIUS_KM;
    let cos_rot = rot_rad.cos();
    let sin_rot = rot_rad.sin();
    let vel_factor = vel_scale * 0.01; // converts cm/s * vel_scale -> m/s

    for r in 0..nr {
        let sx = trig.sin_az[r];
        let sy = trig.cos_az[r];

        // Analytic ray-circle intersection with storm bounding circle.
        let proj = cx_km * sx + cy_km * sy;
        let perp_sq = c_sq - proj * proj;
        if perp_sq >= r_bound_sq {
            continue;
        }
        let half_chord = (r_bound_sq - perp_sq).sqrt();
        let d_min = (proj - half_chord).max(first_km);
        let d_max = (proj + half_chord).min(max_km);
        if d_min >= d_max {
            continue;
        }

        let g_start = (((d_min - first_km) * inv_step_km).floor().max(0.0) as usize).min(ng);
        let g_end = (((d_max - first_km) * inv_step_km).ceil().max(0.0) as usize).min(ng);
        if g_start >= g_end {
            continue;
        }

        // Starting local storm coordinates at g_start (rotated by -rot_rad).
        let d0 = first_km + (g_start as f32 + 0.5) * step_km;
        let rx0 = d0 * sx - cx_km;
        let ry0 = d0 * sy - cy_km;
        let mut lx = rx0 * cos_rot + ry0 * sin_rot;
        let mut ly = -rx0 * sin_rot + ry0 * cos_rot;

        let step_lx = (step_km * sx) * cos_rot + (step_km * sy) * sin_rot;
        let step_ly = -(step_km * sx) * sin_rot + (step_km * sy) * cos_rot;

        // Beam unit vector rotated into template frame for exact radial Doppler projection.
        let bsx = (sx * cos_rot + sy * sin_rot) * vel_factor;
        let bsy = (-sx * sin_rot + sy * cos_rot) * vel_factor;

        let row_base = r * ng;
        for g in g_start..g_end {
            let gx = ((lx + TEMPLATE_HALF_KM) * INV_TEMPLATE_STEP_KM) as isize;
            let gy = ((ly + TEMPLATE_HALF_KM) * INV_TEMPLATE_STEP_KM) as isize;
            lx += step_lx;
            ly += step_ly;

            if gx < 0 || gx >= TEMPLATE_N as isize || gy < 0 || gy >= TEMPLATE_N as isize {
                continue;
            }
            let cell = template[(gy as usize) * TEMPLATE_N + (gx as usize)];
            if cell.ref_code == 0 {
                continue;
            }

            let idx = row_base + g;
            let rc = (cell.ref_code as i16 + ref_delta_codes).clamp(2, 255) as u8;
            ref_gates[idx] = rc;

            if (cell.flags & FLAG_HAS_VEL) != 0 {
                let vr = (cell.u_cmps as f32) * bsx + (cell.v_cmps as f32) * bsy;
                vel_gates[idx] = ((vr - vel_o) * inv_vel_s).round().clamp(2.0, 255.0) as u8;
            }

            if cell.cc_code >= 2 {
                let cc_c = if (cell.flags & FLAG_TDS_CORE) != 0 {
                    (cell.cc_code as i16 + tds_cc_delta).clamp(2, 255) as u8
                } else {
                    cell.cc_code
                };
                cc_gates[idx] = cc_c;
            }
            zdr_gates[idx] = cell.zdr_code;
        }
    }

    let make_sweep = |product: Product, scale: f32, offset: f32, nyq: f32, gates: Vec<u8>| {
        CompactSweep {
            product,
            elevation_deg,
            nyquist_mps: nyq,
            num_radials: nr as u32,
            num_gates: ng as u32,
            first_gate_m,
            gate_spacing_m,
            scale,
            offset,
            azimuths_deg: trig.azimuths_deg.clone(),
            gates,
        }
    };

    [
        make_sweep(Product::Reflectivity, ref_s, ref_o, 0.0, ref_gates),
        make_sweep(Product::Velocity, vel_s, vel_o, 32.0, vel_gates),
        make_sweep(Product::CorrelationCoefficient, cc_s, cc_o, 0.0, cc_gates),
        make_sweep(Product::DifferentialReflectivity, zdr_s, zdr_o, 0.0, zdr_gates),
    ]
}

/// Instant, high-resolution, multi-tilt realistic Classic EF5 Supercell frame.
///
/// Features a classic hook echo, 69 dBZ hail core, intense cyclonic velocity couplet,
/// textbook Tornado Debris Signature (TDS) debris ball, and ZDR arc across 4 tilts
/// (`0.5°`, `1.5°`, `2.4°`, `3.4°`). Ideal for immediate offline rendering and signature tests.
pub fn synthesize_demo_supercell(site_id: &str, site_lat: f64, site_lon: f64) -> Arc<CompactFrame> {
    let nr = 720usize;
    let ng = 600usize;
    let first_gate_m = 1_000.0f32;
    let gate_spacing_m = 250.0f32;
    let trig = PolarTrig::new(nr);
    let tilts = [0.5f32, 1.5, 2.4, 3.4];

    // Prime viewing position ~30 km SW of radar site (classic Moore/Norman approach into KTLX).
    let cx_km = -24.0f32;
    let cy_km = -18.0f32;

    let sweep_groups: Vec<[CompactSweep; 4]> = tilts
        .par_iter()
        .map(|&tilt| {
            let template = build_supercell_template(tilt);
            sample_supercell_sweeps(
                &template,
                &trig,
                ng,
                first_gate_m,
                gate_spacing_m,
                tilt,
                cx_km,
                cy_km,
                0.0,
                0,
                1.0,
                0,
            )
        })
        .collect();

    let mut sweeps = Vec::with_capacity(tilts.len() * 4);
    for group in sweep_groups {
        sweeps.extend(group);
    }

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

/// Pre-rasterized Cartesian cache for ultra-fast seeded advection of a real NEXRAD sweep.
struct SeededProductGrid {
    product: Product,
    elevation_deg: f32,
    nyquist_mps: f32,
    scale: f32,
    offset: f32,
    first_gate_m: f32,
    gate_spacing_m: f32,
    half_extent_km: f32,
    grid: Vec<u8>,
}

fn rasterize_seed_sweep(sweep: &CompactSweep, target_ng: usize) -> SeededProductGrid {
    let max_range_km = (sweep.max_range_m() * 0.001).max(50.0);
    let half_extent_km = max_range_km;
    let step_km = (2.0 * half_extent_km) / (SEED_GRID_N as f32);
    let cos_elev = (sweep.elevation_deg as f64).to_radians().cos().max(0.1) as f32;
    let inv_cos_elev = 1.0 / cos_elev;
    let first_gate_m = sweep.first_gate_m;
    let orig_spacing = sweep.gate_spacing_m.max(1.0);
    let orig_ng = sweep.num_gates as usize;
    let orig_nr = sweep.num_radials as usize;

    let mut grid = vec![0u8; SEED_GRID_N * SEED_GRID_N];
    if orig_nr > 0 && orig_ng > 0 {
        grid.par_chunks_exact_mut(SEED_GRID_N)
            .enumerate()
            .for_each(|(iy, row)| {
                let y_km = -half_extent_km + (iy as f32 + 0.5) * step_km;
                for (ix, slot) in row.iter_mut().enumerate() {
                    let x_km = -half_extent_km + (ix as f32 + 0.5) * step_km;
                    let ground_r_m = x_km.hypot(y_km) * 1000.0;
                    let slant_m = ground_r_m * inv_cos_elev;
                    if slant_m < first_gate_m {
                        continue;
                    }
                    let g = ((slant_m - first_gate_m) / orig_spacing) as usize;
                    if g >= orig_ng {
                        continue;
                    }
                    let az = x_km.atan2(y_km).to_degrees().rem_euclid(360.0);
                    if let Some(r) = sweep.nearest_radial(az) {
                        *slot = sweep.gates[r * orig_ng + g];
                    }
                }
            });
    }

    let out_spacing = ((sweep.max_range_m() - first_gate_m).max(1000.0)) / (target_ng.max(1) as f32);
    SeededProductGrid {
        product: sweep.product,
        elevation_deg: sweep.elevation_deg,
        nyquist_mps: sweep.nyquist_mps,
        scale: sweep.scale,
        offset: sweep.offset,
        first_gate_m,
        gate_spacing_m: out_spacing,
        half_extent_km,
        grid,
    }
}

fn advect_seeded_sweep(
    cached: &SeededProductGrid,
    trig: &PolarTrig,
    ng: usize,
    shift_x_km: f32,
    shift_y_km: f32,
    ref_delta_codes: i16,
) -> CompactSweep {
    let nr = trig.azimuths_deg.len();
    let mut gates = vec![0u8; nr * ng];
    let cos_elev = cached.elevation_deg.to_radians().cos().max(0.1);
    let first_km = (cached.first_gate_m * 0.001) * cos_elev;
    let step_km = (cached.gate_spacing_m * 0.001) * cos_elev;
    let half = cached.half_extent_km;
    let inv_cell = (SEED_GRID_N as f32) / (2.0 * half);
    let is_ref = cached.product == Product::Reflectivity;

    for r in 0..nr {
        let sx = trig.sin_az[r];
        let sy = trig.cos_az[r];
        let d0 = first_km + 0.5 * step_km;
        let mut src_x = d0 * sx - shift_x_km;
        let mut src_y = d0 * sy - shift_y_km;
        let dx = step_km * sx;
        let dy = step_km * sy;
        let base = r * ng;

        for g in 0..ng {
            let ix = ((src_x + half) * inv_cell) as isize;
            let iy = ((src_y + half) * inv_cell) as isize;
            src_x += dx;
            src_y += dy;

            if ix >= 0 && ix < SEED_GRID_N as isize && iy >= 0 && iy < SEED_GRID_N as isize {
                let c = cached.grid[(iy as usize) * SEED_GRID_N + (ix as usize)];
                if c >= 2 && is_ref && ref_delta_codes != 0 {
                    gates[base + g] = (c as i16 + ref_delta_codes).clamp(2, 255) as u8;
                } else {
                    gates[base + g] = c;
                }
            }
        }
    }

    CompactSweep {
        product: cached.product,
        elevation_deg: cached.elevation_deg,
        nyquist_mps: cached.nyquist_mps,
        num_radials: nr as u32,
        num_gates: ng as u32,
        first_gate_m: cached.first_gate_m,
        gate_spacing_m: cached.gate_spacing_m,
        scale: cached.scale,
        offset: cached.offset,
        azimuths_deg: trig.azimuths_deg.clone(),
        gates,
    }
}

/// Ultra-fast Rayon storm loop synthesizer generating `num_frames` (e.g. 1,000–4,000) compact
/// radar volumes in parallel (< 1.5s for 2,000 frames).
///
/// - When `seed_frame` is `Some`, smoothly advects and evolves the real radar sweeps ENE across
///   `num_frames` timestamps.
/// - When `seed_frame` is `None`, synthesizes a Classic EF5 Supercell (hook echo, 68+ dBZ hail
///   core, cyclonic velocity couplet, TDS debris ball, ZDR arc) propagating ENE across the radar.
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

    // Balance resolution & RAM so 2,000 frames fit in ~1.0 GB RAM and build in < 0.6 s.
    let (nr, ng, first_gate_m, gate_spacing_m) = if num_frames > 64 {
        (360usize, 360usize, 2_000.0f32, 500.0f32)
    } else {
        (540usize, 480usize, 1_500.0f32, 350.0f32)
    };
    let trig = PolarTrig::new(nr);

    if let Some(seed) = seed_frame {
        // Select lowest tilt (~0.5 deg) for up to 4 primary products from the seed volume.
        let preferred = [
            Product::Reflectivity,
            Product::Velocity,
            Product::CorrelationCoefficient,
            Product::DifferentialReflectivity,
        ];
        let mut selected: Vec<&CompactSweep> = Vec::with_capacity(4);
        for &p in &preferred {
            if let Some(s) = seed.sweep_for(p, 0.5) {
                selected.push(s);
            }
        }
        if selected.is_empty()
            && let Some(first) = seed.sweeps.first()
        {
            selected.push(first);
        }

        let cached_grids: Vec<SeededProductGrid> = selected
            .iter()
            .map(|s| rasterize_seed_sweep(s, ng))
            .collect();

        let base_time = seed.timestamp_utc;
        let elev_m = seed.site_elev_m;
        let vcp = seed.vcp;
        let base_label = if seed.source_label.is_empty() {
            "Seeded NEXRAD Loop".to_string()
        } else {
            format!("{} (Evolved)", seed.source_label)
        };
        let denom = (num_frames.saturating_sub(1)).max(1) as f32;

        return (0..num_frames)
            .into_par_iter()
            .map(|i| {
                let frac = if num_frames == 1 {
                    0.5
                } else {
                    i as f32 / denom
                };
                // Smooth ENE propagation centered around the seed's native position.
                let travel_km = (frac - 0.5) * 90.0;
                let shift_x = travel_km * 0.9063; // sin(65 deg)
                let shift_y = travel_km * 0.4226; // cos(65 deg)
                let pulse = (frac * TAU * 3.0).sin();
                let ref_delta = (pulse * 3.0).round() as i16;

                let sweeps: Vec<CompactSweep> = cached_grids
                    .iter()
                    .map(|g| advect_seeded_sweep(g, &trig, ng, shift_x, shift_y, ref_delta))
                    .collect();

                Arc::new(CompactFrame {
                    id: next_frame_id(),
                    site_id: site_id.to_string(),
                    site_lat,
                    site_lon,
                    site_elev_m: elev_m,
                    timestamp_utc: base_time + Duration::seconds((i as i64) * 15),
                    source_label: base_label.clone(),
                    vcp,
                    sweeps,
                })
            })
            .collect();
    }

    // Analytic Classic Supercell stress loop using L2-cached 2D storm template.
    let template = build_supercell_template(0.5);
    let end_time = Utc::now();
    let step_secs = 15i64;
    let start_time = end_time - Duration::seconds(step_secs * (num_frames.saturating_sub(1) as i64));
    let denom = (num_frames.saturating_sub(1)).max(1) as f32;

    (0..num_frames)
        .into_par_iter()
        .map(|i| {
            let frac = if num_frames == 1 {
                0.32
            } else {
                i as f32 / denom
            };
            // Classic ENE supercell track sweeping across the radar domain (-68,-42 -> +68,+42 km).
            let cx_km = -68.0 + 136.0 * frac;
            let cy_km = -42.0 + 84.0 * frac + 3.5 * (frac * TAU * 2.0).sin();
            let rot_rad = 0.08 * (frac * TAU * 2.5).sin();
            let cycle = (frac * TAU * 4.0).sin();
            let ref_delta = (cycle * 3.0).round() as i16;
            let vel_scale = 0.92 + 0.14 * (frac * TAU * 3.0).cos();
            let tds_delta = (cycle * 6.0).round() as i16;

            let sweeps = sample_supercell_sweeps(
                &template,
                &trig,
                ng,
                first_gate_m,
                gate_spacing_m,
                0.5,
                cx_km,
                cy_km,
                rot_rad,
                ref_delta,
                vel_scale,
                tds_delta,
            );

            Arc::new(CompactFrame {
                id: next_frame_id(),
                site_id: site_id.to_string(),
                site_lat,
                site_lon,
                site_elev_m: 370.0,
                timestamp_utc: start_time + Duration::seconds((i as i64) * step_secs),
                source_label: "Synthetic EF5 Supercell Loop".to_string(),
                vcp: Some(212),
                sweeps: sweeps.into(),
            })
        })
        .collect()
}
