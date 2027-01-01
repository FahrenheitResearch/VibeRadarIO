use std::borrow::Cow;
use std::f64::consts::PI;
use std::time::Instant;

use rayon::prelude::*;
use rs_core::colortable::{lut_for_product_with_palette, sample_stops_with_palette};
use rs_core::{
    CompactFrame, CompactSweep, MercatorCamera, Product, RenderParams, merc_norm_to_lat_lon,
    range_folded_color,
};

use crate::dealias::dealias_sweep_cpu;

const EARTH_RADIUS_M: f64 = 6_371_008.8;
const MAX_AZ_GAP_DEG: f32 = 3.0;
const AZ_BUCKETS: usize = 3600;
const FINE_LUT_LEN: usize = 1024;

/// Compact O(1)-average exact azimuth index over sorted `azimuths_deg` in `[0, 360)`.
struct AzimuthIndex<'a> {
    azimuths: &'a [f32],
    bucket_start: [u32; AZ_BUCKETS + 1],
}

impl<'a> AzimuthIndex<'a> {
    fn new(azimuths: &'a [f32]) -> Self {
        let mut bucket_start = [0u32; AZ_BUCKETS + 1];
        let n = azimuths.len();
        let mut cursor = 0usize;
        for (b, slot) in bucket_start.iter_mut().enumerate().take(AZ_BUCKETS) {
            let threshold = (b as f32) * 0.1;
            while cursor < n && azimuths[cursor] < threshold {
                cursor += 1;
            }
            *slot = cursor as u32;
        }
        bucket_start[AZ_BUCKETS] = n as u32;
        Self {
            azimuths,
            bucket_start,
        }
    }

    /// Exact `partition_point(|&a| a < az_deg)` for `az_deg` in `[0, 360)`.
    #[inline]
    fn partition_point(&self, az_deg: f32) -> usize {
        let b = ((az_deg * 10.0) as usize).min(AZ_BUCKETS - 1);
        let mut lo = self.bucket_start[b] as usize;
        let hi = self.bucket_start[b + 1] as usize;
        while lo < hi && self.azimuths[lo] < az_deg {
            lo += 1;
        }
        lo
    }

    /// Locate bracketing radials `(r_lo, r_hi, d_lo, d_hi, span)` around `az_deg` in `[0, 360)`.
    #[inline]
    fn bracket(&self, az_deg: f32) -> (usize, usize, f32, f32, f32) {
        let n = self.azimuths.len();
        let idx = self.partition_point(az_deg);
        let r_hi = if idx >= n { 0 } else { idx };
        let r_lo = if idx == 0 { n - 1 } else { idx - 1 };
        let az_lo = self.azimuths[r_lo];
        let az_hi = self.azimuths[r_hi];
        let d_lo = (az_deg - az_lo).rem_euclid(360.0);
        let d_hi = (az_hi - az_deg).rem_euclid(360.0);
        let span = if n == 1 {
            360.0
        } else {
            (az_hi - az_lo).rem_euclid(360.0)
        };
        (r_lo, r_hi, d_lo, d_hi, span)
    }
}

/// Pre-baked 1024-entry RGBA ramp spanning `product.value_range()` with opacity baked into alpha.
struct FineLut {
    lo: f32,
    inv_span: f32,
    table: [[u8; 4]; FINE_LUT_LEN],
}

impl FineLut {
    fn new(product: Product, opacity: f32, arwen_palette: bool) -> Self {
        let (lo, hi) = product.value_range();
        let span = (hi - lo).max(1e-6);
        let mut table = [[0u8; 4]; FINE_LUT_LEN];
        let denom = (FINE_LUT_LEN - 1) as f32;
        for (i, slot) in table.iter_mut().enumerate() {
            let v = lo + span * (i as f32 / denom);
            let mut c = sample_stops_with_palette(product, v, arwen_palette);
            c[3] = scale_alpha(c[3], opacity);
            *slot = c;
        }
        Self {
            lo,
            inv_span: denom / span,
            table,
        }
    }

    #[inline]
    fn sample(&self, value: f32) -> [u8; 4] {
        let idx = ((value - self.lo) * self.inv_span)
            .round()
            .clamp(0.0, (FINE_LUT_LEN - 1) as f32) as usize;
        self.table[idx]
    }
}

#[inline]
fn scale_alpha(a: u8, opacity: f32) -> u8 {
    ((a as f32) * opacity).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn lerp_rgba(c0: [u8; 4], c1: [u8; 4], t: f32) -> [u8; 4] {
    [
        (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * t) as u8,
        (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * t) as u8,
        (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * t) as u8,
        (c0[3] as f32 + (c1[3] as f32 - c0[3] as f32) * t) as u8,
    ]
}

#[inline]
fn compute_az_shear_gate(sweep: &CompactSweep, r: usize, g: usize) -> Option<f32> {
    let nr = sweep.num_radials as usize;
    let ng = sweep.num_gates as usize;
    if nr < 3 || g >= ng {
        return None;
    }
    let r_prev = if r == 0 { nr - 1 } else { r - 1 };
    let r_next = if r + 1 >= nr { 0 } else { r + 1 };
    let c_prev = sweep.gates[r_prev * ng + g];
    let c_next = sweep.gates[r_next * ng + g];
    if c_prev < 2 || c_next < 2 {
        return None;
    }
    let az_span_deg = (sweep.azimuths_deg[r_next] - sweep.azimuths_deg[r_prev]).rem_euclid(360.0);
    if az_span_deg <= 1e-4 || az_span_deg > 2.0 * MAX_AZ_GAP_DEG {
        return None;
    }
    let v_prev = (c_prev as f32) * sweep.scale + sweep.offset;
    let v_next = (c_next as f32) * sweep.scale + sweep.offset;
    let range_m = (sweep.first_gate_m + (g as f32 + 0.5) * sweep.gate_spacing_m).max(1000.0);
    let two_d_az_rad = az_span_deg.to_radians();
    Some((v_next - v_prev) / (two_d_az_rad * range_m) * 1000.0)
}

#[inline]
fn sample_code_bilinear(
    gates: &[u8],
    ng: usize,
    r_lo: usize,
    r_hi: usize,
    t_az: f32,
    gate_f: f32,
    allow_az_interp: bool,
) -> (u8, Option<f32>) {
    let g_nearest = (gate_f as usize).min(ng - 1);
    let r_nearest = if t_az <= 0.5 { r_lo } else { r_hi };
    let center_code = gates[r_nearest * ng + g_nearest];
    if center_code == 1 {
        return (1, None);
    }

    let g_center = gate_f - 0.5;
    let g0_i = g_center.floor() as isize;
    let t_g = (g_center - g0_i as f32).clamp(0.0, 1.0);
    let g0 = g0_i.clamp(0, ng as isize - 1) as usize;
    let g1 = (g0_i + 1).clamp(0, ng as isize - 1) as usize;

    let mut weighted_code = 0.0f32;
    let mut valid_w = 0.0f32;

    if allow_az_interp {
        let w_lo = 1.0 - t_az;
        let w_hi = t_az;
        let w_g0 = 1.0 - t_g;
        let w_g1 = t_g;

        let samples = [
            (gates[r_lo * ng + g0], w_lo * w_g0),
            (gates[r_lo * ng + g1], w_lo * w_g1),
            (gates[r_hi * ng + g0], w_hi * w_g0),
            (gates[r_hi * ng + g1], w_hi * w_g1),
        ];
        for (c, w) in samples {
            if c >= 2 {
                weighted_code += (c as f32) * w;
                valid_w += w;
            }
        }
    } else {
        let row = r_nearest * ng;
        let c0 = gates[row + g0];
        let c1 = gates[row + g1];
        if c0 >= 2 {
            weighted_code += (c0 as f32) * (1.0 - t_g);
            valid_w += 1.0 - t_g;
        }
        if c1 >= 2 {
            weighted_code += (c1 as f32) * t_g;
            valid_w += t_g;
        }
    }

    if valid_w >= 0.5 {
        (2, Some(weighted_code / valid_w))
    } else {
        (0, None)
    }
}

/// Render a polar `CompactSweep` directly into a Web Mercator RGBA8 pixel buffer using Rayon.
///
/// Matches the `rs-cuda` PTX polar-to-Mercator projection 1:1. Returns elapsed time in microseconds.
pub fn render_sweep_cpu(
    frame: &CompactFrame,
    sweep: &CompactSweep,
    camera: &MercatorCamera,
    params: &RenderParams,
    out_rgba: &mut Vec<u8>,
) -> f64 {
    let start = Instant::now();
    let width = params.width as usize;
    let height = params.height as usize;
    let byte_len = width.saturating_mul(height).saturating_mul(4);
    out_rgba.resize(byte_len, 0);
    if width == 0 || height == 0 {
        return start.elapsed().as_secs_f64() * 1_000_000.0;
    }

    let nr = sweep.num_radials as usize;
    let ng = sweep.num_gates as usize;
    if nr == 0
        || ng == 0
        || sweep.azimuths_deg.len() < nr
        || sweep.gates.len() < nr.saturating_mul(ng)
    {
        out_rgba.fill(0);
        return start.elapsed().as_secs_f64() * 1_000_000.0;
    }

    let active_sweep: Cow<'_, CompactSweep> = if params.dealias
        && sweep.product == Product::Velocity
        && sweep.nyquist_mps.is_finite()
        && sweep.nyquist_mps > 1.0
    {
        Cow::Owned(dealias_sweep_cpu(sweep))
    } else {
        Cow::Borrowed(sweep)
    };
    let sweep = active_sweep.as_ref();

    let opacity = params.opacity.clamp(0.0, 1.0);
    let bounds = camera.viewport_bounds(width as f64, height as f64);
    let inv_world_px = 1.0 / bounds.world_px.max(1e-9);

    let mut row_lat_rad = Vec::with_capacity(height);
    for y in 0..height {
        let my = bounds.my_min + (y as f64 + 0.5) * inv_world_px;
        let (lat_deg, _) = merc_norm_to_lat_lon(0.5, my);
        row_lat_rad.push(lat_deg.to_radians());
    }

    let mut col_lon_rad = Vec::with_capacity(width);
    for x in 0..width {
        let mx = bounds.mx_min + (x as f64 + 0.5) * inv_world_px;
        let (_, lon_deg) = merc_norm_to_lat_lon(mx, 0.5);
        col_lon_rad.push(lon_deg.to_radians());
    }

    let site_lat_rad = frame.site_lat.to_radians();
    let site_lon_rad = frame.site_lon.to_radians();
    let elev_rad = (sweep.elevation_deg as f64).to_radians();
    let cos_elev = elev_rad.cos().max(1e-4);
    let inv_cos_elev = 1.0 / cos_elev;
    let first_gate_m = sweep.first_gate_m;
    let gate_spacing_m = sweep.gate_spacing_m.max(1.0);
    let inv_gate_spacing = 1.0 / gate_spacing_m;
    let max_range_m = sweep.max_range_m();
    let max_ground_r = (max_range_m as f64) * cos_elev;
    let max_ground_r_sq = max_ground_r * max_ground_r;
    let min_ground_r = (first_gate_m.max(0.0) as f64) * cos_elev;
    let min_ground_r_sq = min_ground_r * min_ground_r;

    let az_index = AzimuthIndex::new(&sweep.azimuths_deg[..nr]);
    let gates = &sweep.gates[..nr * ng];
    let smooth = params.smooth_bilinear;

    let mut rf_rgba = range_folded_color();
    rf_rgba[3] = scale_alpha(rf_rgba[3], opacity);

    let product = params.product;
    let is_srv = product == Product::StormRelativeVelocity;
    let is_azs = product == Product::AzimuthalShear;

    let arwen_palette = frame.is_arwen_model();
    let mut direct_lut =
        lut_for_product_with_palette(product, sweep.scale, sweep.offset, arwen_palette);
    for entry in &mut direct_lut {
        entry[3] = scale_alpha(entry[3], opacity);
    }
    let fine_lut = if is_srv || is_azs {
        Some(FineLut::new(product, opacity, arwen_palette))
    } else {
        None
    };

    let (storm_u, storm_v) = params.storm_motion.uv_mps();
    let storm_u = storm_u as f64;
    let storm_v = storm_v as f64;
    let scale = sweep.scale;
    let offset = sweep.offset;
    let ng_f = ng as f32;

    out_rgba
        .par_chunks_exact_mut(width * 4)
        .enumerate()
        .for_each(|(y, row_rgba)| {
            let lat = row_lat_rad[y];
            let dy = (lat - site_lat_rad) * EARTH_RADIUS_M;
            let dy_sq = dy * dy;
            if dy_sq > max_ground_r_sq {
                row_rgba.fill(0);
                return;
            }
            let lon_scale = EARTH_RADIUS_M * (0.5 * (lat + site_lat_rad)).cos();

            for (x, &col_lon) in col_lon_rad.iter().enumerate() {
                let px = x * 4;
                let mut dlon = col_lon - site_lon_rad;
                if dlon > PI {
                    dlon -= 2.0 * PI;
                } else if dlon < -PI {
                    dlon += 2.0 * PI;
                }
                let dx = dlon * lon_scale;
                let ground_r_sq = dx * dx + dy_sq;
                if ground_r_sq > max_ground_r_sq || ground_r_sq < min_ground_r_sq {
                    row_rgba[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                    continue;
                }

                let ground_r = ground_r_sq.sqrt();
                let slant_range_m = (ground_r * inv_cos_elev) as f32;
                let gate_f = (slant_range_m - first_gate_m) * inv_gate_spacing;
                if gate_f < 0.0 || gate_f >= ng_f {
                    row_rgba[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                    continue;
                }

                let mut az_deg = dx.atan2(dy).to_degrees().rem_euclid(360.0) as f32;
                if az_deg >= 360.0 || !az_deg.is_finite() {
                    az_deg = 0.0;
                }

                let (r_lo, r_hi, d_lo, d_hi, span) = az_index.bracket(az_deg);
                let best_d = d_lo.min(d_hi);
                if best_d > MAX_AZ_GAP_DEG {
                    row_rgba[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                    continue;
                }

                let rgba: [u8; 4] = if is_azs {
                    let Some(lut) = fine_lut.as_ref() else {
                        row_rgba[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        continue;
                    };
                    if !smooth {
                        let r = if d_lo <= d_hi { r_lo } else { r_hi };
                        let g = gate_f as usize;
                        match compute_az_shear_gate(sweep, r, g) {
                            Some(shear) => lut.sample(shear),
                            None => [0, 0, 0, 0],
                        }
                    } else {
                        let allow_az = span <= MAX_AZ_GAP_DEG && span > 1e-5;
                        let t_az = if allow_az {
                            (d_lo / span).clamp(0.0, 1.0)
                        } else if d_lo <= d_hi {
                            0.0
                        } else {
                            1.0
                        };
                        let g_center = gate_f - 0.5;
                        let g0_i = g_center.floor() as isize;
                        let t_g = (g_center - g0_i as f32).clamp(0.0, 1.0);
                        let g0 = g0_i.clamp(0, ng as isize - 1) as usize;
                        let g1 = (g0_i + 1).clamp(0, ng as isize - 1) as usize;

                        let mut sum = 0.0f32;
                        let mut w_sum = 0.0f32;
                        if allow_az {
                            let corners = [
                                (r_lo, g0, (1.0 - t_az) * (1.0 - t_g)),
                                (r_lo, g1, (1.0 - t_az) * t_g),
                                (r_hi, g0, t_az * (1.0 - t_g)),
                                (r_hi, g1, t_az * t_g),
                            ];
                            for (cr, cg, w) in corners {
                                if let Some(sh) = compute_az_shear_gate(sweep, cr, cg) {
                                    sum += sh * w;
                                    w_sum += w;
                                }
                            }
                        } else {
                            let r = if d_lo <= d_hi { r_lo } else { r_hi };
                            if let Some(sh) = compute_az_shear_gate(sweep, r, g0) {
                                sum += sh * (1.0 - t_g);
                                w_sum += 1.0 - t_g;
                            }
                            if let Some(sh) = compute_az_shear_gate(sweep, r, g1) {
                                sum += sh * t_g;
                                w_sum += t_g;
                            }
                        }
                        if w_sum >= 0.5 {
                            lut.sample(sum / w_sum)
                        } else {
                            [0, 0, 0, 0]
                        }
                    }
                } else if is_srv {
                    let Some(lut) = fine_lut.as_ref() else {
                        row_rgba[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                        continue;
                    };
                    let storm_rad = if ground_r > 1e-6 {
                        ((storm_u * dx + storm_v * dy) / ground_r) as f32
                    } else {
                        params.storm_motion.radial_component_mps(az_deg)
                    };
                    if !smooth {
                        let r = if d_lo <= d_hi { r_lo } else { r_hi };
                        let g = gate_f as usize;
                        match gates[r * ng + g] {
                            0 => [0, 0, 0, 0],
                            1 => rf_rgba,
                            c => {
                                let vel = (c as f32) * scale + offset;
                                lut.sample(vel - storm_rad)
                            }
                        }
                    } else {
                        let allow_az = span <= MAX_AZ_GAP_DEG && span > 1e-5;
                        let t_az = if allow_az {
                            (d_lo / span).clamp(0.0, 1.0)
                        } else if d_lo <= d_hi {
                            0.0
                        } else {
                            1.0
                        };
                        match sample_code_bilinear(gates, ng, r_lo, r_hi, t_az, gate_f, allow_az) {
                            (1, _) => rf_rgba,
                            (_, Some(code_f)) => {
                                let vel = code_f * scale + offset;
                                lut.sample(vel - storm_rad)
                            }
                            _ => [0, 0, 0, 0],
                        }
                    }
                } else if !smooth {
                    let r = if d_lo <= d_hi { r_lo } else { r_hi };
                    let g = gate_f as usize;
                    direct_lut[gates[r * ng + g] as usize]
                } else {
                    let allow_az = span <= MAX_AZ_GAP_DEG && span > 1e-5;
                    let t_az = if allow_az {
                        (d_lo / span).clamp(0.0, 1.0)
                    } else if d_lo <= d_hi {
                        0.0
                    } else {
                        1.0
                    };
                    match sample_code_bilinear(gates, ng, r_lo, r_hi, t_az, gate_f, allow_az) {
                        (1, _) => rf_rgba,
                        (_, Some(code_f)) => {
                            let c0 = (code_f.floor() as usize).clamp(2, 255);
                            let c1 = (c0 + 1).min(255);
                            let frac = (code_f - c0 as f32).clamp(0.0, 1.0);
                            lerp_rgba(direct_lut[c0], direct_lut[c1], frac)
                        }
                        _ => [0, 0, 0, 0],
                    }
                };

                row_rgba[px..px + 4].copy_from_slice(&rgba);
            }
        });

    start.elapsed().as_secs_f64() * 1_000_000.0
}
