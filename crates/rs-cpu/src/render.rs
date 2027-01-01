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
const FINE_LUT_LEN: u16 = 1024;
type Rgba = [u8; 4];
const CLEAR: Rgba = [0; 4];

// Gate and radial counts come from u32 sweep dimensions. The floating point
// projection must round to f32 before looking up gates, as in the GPU path.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "match compact sweep precision"
)]
fn compact(value: f64) -> f32 {
    value as f32
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "nonnegative pixel and gate indices truncate toward zero"
)]
fn index(value: f32) -> usize {
    value as usize
}

#[inline]
fn wrap_delta(delta: f32) -> f32 {
    // Both azimuths are in [0, 360), so only one correction is needed.
    if delta < 0.0 { delta + 360.0 } else { delta }
}

/// Compact O(1)-average exact azimuth index over sorted `azimuths_deg` in `[0, 360)`.
struct AzimuthIndex<'a> {
    azimuths: &'a [f32],
    bucket_start: [u32; AZ_BUCKETS + 1],
}

impl<'a> AzimuthIndex<'a> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "at most num_radials (u32) elements and 3600 buckets"
    )]
    fn new(azimuths: &'a [f32]) -> Self {
        let mut bucket_start = [0u32; AZ_BUCKETS + 1];
        let n = azimuths.len();
        let mut cursor = 0usize;
        for (b, slot) in bucket_start.iter_mut().enumerate().take(AZ_BUCKETS) {
            let threshold = f32::from(b as u16) * 0.1;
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
        let b = index(az_deg * 10.0).min(AZ_BUCKETS - 1);
        let mut lo = self.bucket_start[b] as usize;
        let hi = self.bucket_start[b + 1] as usize;
        while lo < hi && self.azimuths[lo] < az_deg {
            lo += 1;
        }
        lo
    }

    #[inline]
    fn bracket(&self, az_deg: f32) -> Option<Bracket> {
        let n = self.azimuths.len();
        let idx = self.partition_point(az_deg);
        let hi = if idx == n { 0 } else { idx };
        let lo = if idx == 0 { n - 1 } else { idx - 1 };
        let az_lo = self.azimuths[lo];
        let az_hi = self.azimuths[hi];
        let d_lo = wrap_delta(az_deg - az_lo);
        let d_hi = wrap_delta(az_hi - az_deg);
        if d_lo.min(d_hi) > MAX_AZ_GAP_DEG {
            return None;
        }
        Some(Bracket {
            lo,
            hi,
            d_lo,
            nearest: if d_lo <= d_hi { lo } else { hi },
            span: wrap_delta(az_hi - az_lo),
        })
    }
}

struct Bracket {
    lo: usize,
    hi: usize,
    nearest: usize,
    d_lo: f32,
    span: f32,
}

struct Bilinear {
    lo: usize,
    hi: usize,
    t_az: f32,
    g0: usize,
    g1: usize,
    t_g: f32,
}

impl Bilinear {
    #[inline]
    fn new(b: &Bracket, gate: f32, ng: usize) -> Self {
        // A single radial or a sector gap permits range interpolation only.
        let (lo, hi, t_az) = if b.span > 1e-5 && b.span <= MAX_AZ_GAP_DEG {
            (b.lo, b.hi, (b.d_lo / b.span).clamp(0.0, 1.0))
        } else {
            (b.nearest, b.nearest, 0.0)
        };
        let center = gate - 0.5;
        let base = center.floor();
        Self {
            lo,
            hi,
            t_az,
            g0: index(base.max(0.0)),
            g1: index(base + 1.0).min(ng - 1),
            t_g: center - base,
        }
    }

    #[inline]
    fn interpolate(&self, row: impl Fn(usize) -> [Option<f32>; 2]) -> Option<f32> {
        let mut sum = 0.0;
        let mut weight = 0.0;
        // Keep the original corner order and denominator even for four valid
        // gates. Reassociating the weights can change the final RGBA rounding.
        let mut add_row = |r, w: f32| {
            let [left, right] = row(r);
            if let Some(v) = left {
                let dw = w * (1.0 - self.t_g);
                sum += v * dw;
                weight += dw;
            }
            if let Some(v) = right {
                let dw = w * self.t_g;
                sum += v * dw;
                weight += dw;
            }
        };
        add_row(self.lo, 1.0 - self.t_az);
        if self.lo != self.hi {
            add_row(self.hi, self.t_az);
        }
        (weight >= 0.5).then(|| sum / weight)
    }
}

/// RGBA ramp spanning `product.value_range()` with opacity baked into alpha.
struct FineLut {
    lo: f32,
    inv_span: f32,
    table: [[u8; 4]; FINE_LUT_LEN as usize],
}

impl FineLut {
    fn new(product: Product, opacity: f32, arwen_palette: bool) -> Self {
        let (lo, hi) = product.value_range();
        let span = (hi - lo).max(1e-6);
        let mut table = [[0u8; 4]; FINE_LUT_LEN as usize];
        let denom = f32::from(FINE_LUT_LEN - 1);
        for (i, slot) in (0..FINE_LUT_LEN).zip(&mut table) {
            let v = lo + span * (f32::from(i) / denom);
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
        let idx = index(
            ((value - self.lo) * self.inv_span)
                .round()
                .clamp(0.0, f32::from(FINE_LUT_LEN - 1)),
        );
        self.table[idx]
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "RGBA conversion truncates and saturates to a byte"
)]
fn channel(value: f32) -> u8 {
    value as u8
}

#[inline]
fn scale_alpha(a: u8, opacity: f32) -> u8 {
    channel((f32::from(a) * opacity).round())
}

#[inline]
fn lerp_rgba(c0: Rgba, c1: Rgba, t: f32) -> Rgba {
    std::array::from_fn(|i| {
        let a = f32::from(c0[i]);
        channel(a + (f32::from(c1[i]) - a) * t)
    })
}

/// Neighbor offsets and angular separation shared by both range samples.
struct ShearPair {
    prev: usize,
    next: usize,
    span_rad: f32,
}

impl ShearPair {
    #[inline]
    fn new(sweep: &CompactSweep, r: usize) -> Option<Self> {
        let nr = sweep.num_radials as usize;
        let ng = sweep.num_gates as usize;
        if nr < 3 {
            return None;
        }
        let prev = if r == 0 { nr - 1 } else { r - 1 };
        let next = if r + 1 == nr { 0 } else { r + 1 };
        let span = wrap_delta(sweep.azimuths_deg[next] - sweep.azimuths_deg[prev]);
        if span <= 1e-4 || span > 2.0 * MAX_AZ_GAP_DEG {
            return None;
        }
        Some(Self {
            prev: prev * ng,
            next: next * ng,
            span_rad: span.to_radians(),
        })
    }

    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "gate centers use the sweep's f32 grid"
    )]
    fn sample(&self, sweep: &CompactSweep, g: usize) -> Option<f32> {
        let prev = sweep.gates[self.prev + g];
        let next = sweep.gates[self.next + g];
        if prev < 2 || next < 2 {
            return None;
        }
        let v_prev = f32::from(prev) * sweep.scale + sweep.offset;
        let v_next = f32::from(next) * sweep.scale + sweep.offset;
        let range = (sweep.first_gate_m + (g as f32 + 0.5) * sweep.gate_spacing_m).max(1000.0);
        Some((v_next - v_prev) / (self.span_rad * range) * 1000.0)
    }
}

struct Pixel {
    bracket: Bracket,
    gate: f32,
    az_deg: f32,
    dx: f64,
    dy: f64,
    ground_r: f64,
}

impl Pixel {
    #[inline]
    fn shear(&self, sweep: &CompactSweep, smooth: bool) -> Option<f32> {
        if !smooth {
            return ShearPair::new(sweep, self.bracket.nearest)?.sample(sweep, index(self.gate));
        }
        let b = Bilinear::new(&self.bracket, self.gate, sweep.num_gates as usize);
        b.interpolate(|r| {
            let Some(pair) = ShearPair::new(sweep, r) else {
                return [None; 2];
            };
            [pair.sample(sweep, b.g0), pair.sample(sweep, b.g1)]
        })
    }

    #[inline]
    fn bilinear_code(&self, gates: &[u8], ng: usize) -> Option<f32> {
        let b = Bilinear::new(&self.bracket, self.gate, ng);
        let nearest = if b.t_az <= 0.5 { b.lo } else { b.hi };
        if gates[nearest * ng + index(self.gate)] == 1 {
            return Some(1.0);
        }
        b.interpolate(|r| {
            let row = r * ng;
            [gates[row + b.g0], gates[row + b.g1]].map(|c| (c >= 2).then_some(f32::from(c)))
        })
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "gate limit uses f32 to match the projected gate coordinate"
)]
fn draw(
    frame: &CompactFrame,
    sweep: &CompactSweep,
    camera: &MercatorCamera,
    params: &RenderParams,
    out: &mut [u8],
    color: impl Fn(Pixel) -> Rgba + Sync,
) {
    // Bounded stack scratch, even for unusually wide viewports.
    const TILE: usize = 2048;
    let mut deltas = [0.0; TILE];
    let bounds = camera.viewport_bounds(f64::from(params.width), f64::from(params.height));
    let inv_world_px = 1.0 / bounds.world_px.max(1e-9);
    let site_lat = frame.site_lat.to_radians();
    let site_lon = frame.site_lon.to_radians();
    let cos_elev = f64::from(sweep.elevation_deg).to_radians().cos().max(1e-4);
    let inv_cos_elev = 1.0 / cos_elev;
    let first_gate = sweep.first_gate_m;
    let inv_spacing = 1.0 / sweep.gate_spacing_m.max(1.0);
    let max_sq = (f64::from(sweep.max_range_m()) * cos_elev).powi(2);
    let min_sq = (f64::from(first_gate.max(0.0)) * cos_elev).powi(2);
    let ng = sweep.num_gates as f32;
    let az = AzimuthIndex::new(&sweep.azimuths_deg[..sweep.num_radials as usize]);
    let stride = params.width as usize * 4;

    for start in (0..params.width).step_by(TILE) {
        let count = ((params.width - start) as usize).min(TILE);
        let cols = &mut deltas[..count];
        for (slot, x) in cols.iter_mut().zip(start..) {
            let mx = bounds.mx_min + (f64::from(x) + 0.5) * inv_world_px;
            let lon = merc_norm_to_lat_lon(mx, 0.5).1.to_radians();
            let d = lon - site_lon;
            *slot = if d > PI {
                d - 2.0 * PI
            } else if d < -PI {
                d + 2.0 * PI
            } else {
                d
            };
        }
        let offset = start as usize * 4;
        out.par_chunks_exact_mut(stride)
            .zip(0..params.height)
            .for_each(|(row, y)| {
                let row = &mut row[offset..offset + count * 4];
                let my = bounds.my_min + (f64::from(y) + 0.5) * inv_world_px;
                let lat = merc_norm_to_lat_lon(0.5, my).0.to_radians();
                let dy = (lat - site_lat) * EARTH_RADIUS_M;
                let dy_sq = dy * dy;
                if dy_sq > max_sq {
                    row.fill(0);
                    return;
                }
                let lon_scale = EARTH_RADIUS_M * (0.5 * (lat + site_lat)).cos();
                for (px, &dlon) in row.as_chunks_mut::<4>().0.iter_mut().zip(cols.iter()) {
                    let dx = dlon * lon_scale;
                    let ground_sq = dx * dx + dy_sq;
                    if ground_sq > max_sq || ground_sq < min_sq {
                        *px = CLEAR;
                        continue;
                    }
                    let ground_r = ground_sq.sqrt();
                    let slant = compact(ground_r * inv_cos_elev);
                    let gate = (slant - first_gate) * inv_spacing;
                    if !(0.0..ng).contains(&gate) {
                        *px = CLEAR;
                        continue;
                    }
                    // atan2 is bounded by +/-180 degrees. Wrap before rounding to f32.
                    let deg = dx.atan2(dy).to_degrees();
                    let mut az_deg = compact(if deg < 0.0 { deg + 360.0 } else { deg });
                    if az_deg >= 360.0 || !az_deg.is_finite() {
                        az_deg = 0.0;
                    }
                    *px = match az.bracket(az_deg) {
                        Some(bracket) => color(Pixel {
                            bracket,
                            gate,
                            az_deg,
                            dx,
                            dy,
                            ground_r,
                        }),
                        None => CLEAR,
                    };
                }
            });
    }
}

/// Check the same adjacent pairs and threshold as the region dealiaser, but
/// on compact gates. Clean sweeps need neither a decoded grid nor a clone.
/// Callers validate the sweep dimensions before entering this fast path.
pub(super) fn velocity_for_sampling(sweep: &CompactSweep) -> Cow<'_, CompactSweep> {
    let nyquist = sweep.nyquist_mps;
    if sweep.product != Product::Velocity || !nyquist.is_finite() || nyquist <= 1.0 {
        return Cow::Borrowed(sweep);
    }
    let nr = sweep.num_radials as usize;
    let ng = sweep.num_gates as usize;
    let threshold = 0.9 * nyquist;
    let jump = |a: u8, b: u8| {
        if a < 2 || b < 2 {
            return false;
        }
        let a = f32::from(a) * sweep.scale + sweep.offset;
        let b = f32::from(b) * sweep.scale + sweep.offset;
        a.is_finite() && b.is_finite() && (a - b).abs() > threshold
    };
    let folded = (0..nr).into_par_iter().any(|r| {
        let row = &sweep.gates[r * ng..(r + 1) * ng];
        let next = if r + 1 == nr { 0 } else { r + 1 };
        let gap = (sweep.azimuths_deg[next] - sweep.azimuths_deg[r]).rem_euclid(360.0);
        if nr > 1 && gap <= MAX_AZ_GAP_DEG {
            let neighbor = &sweep.gates[next * ng..(next + 1) * ng];
            if row.iter().zip(neighbor).any(|(&a, &b)| jump(a, b)) {
                return true;
            }
        }
        row.array_windows().any(|&[a, b]| jump(a, b))
    });
    if folded {
        Cow::Owned(dealias_sweep_cpu(sweep))
    } else {
        Cow::Borrowed(sweep)
    }
}

/// Render a polar sweep into a Web Mercator RGBA8 pixel buffer using Rayon.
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

    let active = if params.dealias {
        velocity_for_sampling(sweep)
    } else {
        Cow::Borrowed(sweep)
    };
    let sweep = active.as_ref();
    let opacity = params.opacity.clamp(0.0, 1.0);
    let product = params.product;
    let arwen = frame.is_arwen_model();
    let smooth = params.smooth_bilinear;
    let gates = &sweep.gates[..nr * ng];
    match product {
        Product::AzimuthalShear => {
            let lut = FineLut::new(product, opacity, arwen);
            draw(frame, sweep, camera, params, out_rgba, |p| {
                p.shear(sweep, smooth).map_or(CLEAR, |v| lut.sample(v))
            });
        }
        Product::StormRelativeVelocity => {
            let lut = FineLut::new(product, opacity, arwen);
            let mut folded = range_folded_color();
            folded[3] = scale_alpha(folded[3], opacity);
            let (u, v) = params.storm_motion.uv_mps();
            let (u, v) = (f64::from(u), f64::from(v));
            draw(frame, sweep, camera, params, out_rgba, |p| {
                let code = if smooth {
                    p.bilinear_code(gates, ng).unwrap_or(0.0)
                } else {
                    f32::from(gates[p.bracket.nearest * ng + index(p.gate)])
                };
                match code {
                    0.0 => CLEAR,
                    1.0 => folded,
                    _ => {
                        let radial = if p.ground_r > 1e-6 {
                            compact((u * p.dx + v * p.dy) / p.ground_r)
                        } else {
                            params.storm_motion.radial_component_mps(p.az_deg)
                        };
                        lut.sample(code * sweep.scale + sweep.offset - radial)
                    }
                }
            });
        }
        _ => {
            let mut lut = lut_for_product_with_palette(product, sweep.scale, sweep.offset, arwen);
            for entry in &mut lut {
                entry[3] = scale_alpha(entry[3], opacity);
            }
            if smooth {
                draw(frame, sweep, camera, params, out_rgba, |p| {
                    match p.bilinear_code(gates, ng) {
                        None => CLEAR,
                        Some(1.0) => lut[1],
                        Some(code) => {
                            let c = channel(code).max(2);
                            let t = (code - f32::from(c)).clamp(0.0, 1.0);
                            lerp_rgba(
                                lut[usize::from(c)],
                                lut[usize::from(c.saturating_add(1))],
                                t,
                            )
                        }
                    }
                });
            } else {
                draw(frame, sweep, camera, params, out_rgba, |p| {
                    lut[usize::from(gates[p.bracket.nearest * ng + index(p.gate)])]
                });
            }
        }
    }
    start.elapsed().as_secs_f64() * 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_sweeps_are_borrowed_but_fold_jumps_are_unfolded() {
        let mut sweep = CompactSweep {
            product: Product::Velocity,
            elevation_deg: 0.5,
            nyquist_mps: 20.0,
            num_radials: 3,
            num_gates: 2,
            first_gate_m: 0.0,
            gate_spacing_m: 250.0,
            scale: 1.0,
            offset: -30.0,
            azimuths_deg: vec![0.0, 90.0, 359.5],
            gates: vec![20, 0, 50, 1, 38, 38],
        };
        // Exactly 0.9 Nyquist across north. Ignore the large sector gap.
        assert!(matches!(velocity_for_sampling(&sweep), Cow::Borrowed(_)));
        sweep.gates[4] = 39;
        assert!(matches!(velocity_for_sampling(&sweep), Cow::Owned(_)));
        sweep.gates[4] = 38;
        sweep.gates[3] = 20;
        assert!(matches!(velocity_for_sampling(&sweep), Cow::Owned(_)));
    }

    #[test]
    fn bilinear_wrap_preserves_folded_center_and_half_weight_cutoff() {
        let az = AzimuthIndex::new(&[0.5, 359.5]);
        let sample = |angle, gate, gates: &[u8]| {
            let p = Pixel {
                bracket: az.bracket(angle).unwrap(),
                gate,
                az_deg: angle,
                dx: 0.0,
                dy: 0.0,
                ground_r: 0.0,
            };
            p.bilinear_code(gates, 2).map(f32::to_bits)
        };
        assert_eq!(sample(0.0, 0.0, &[50, 0, 1, 0]), Some(1.0_f32.to_bits()));
        assert_eq!(sample(0.0, 0.0, &[50, 0, 0, 0]), Some(50.0_f32.to_bits()));
        assert_eq!(sample(359.875, 0.0, &[50, 0, 0, 0]), None);
        assert_eq!(sample(0.0, 1.75, &[0, 40, 0, 20]), Some(30.0_f32.to_bits()));
    }
}
