//! Cartesian radar volumes and vertical sections. Heights here are above the radar.

use std::borrow::Cow;
use std::sync::LazyLock;
use std::time::Instant;

use rayon::prelude::*;
use rs_core::colortable::sample_stops_with_palette;
use rs_core::{
    Camera3D, CompactFrame, CompactSweep, CrossSectionLine, CrossSectionParams, Product,
    VOL3D_HEIGHT_KM, VOL3D_RANGE_KM, VOL3D_XY, VOL3D_Z, Volume3DParams, destination_lat_lon,
    haversine_bearing_km,
};

use crate::dealias_sweep_cpu;

const N: usize = VOL3D_XY as usize;
const NZ: usize = VOL3D_Z as usize;
const PLANE: usize = N * N;
const DX: f32 = 2.0 * VOL3D_RANGE_KM / N as f32;
const DZ: f32 = VOL3D_HEIGHT_KM / NZ as f32;
pub(super) const EARTH_M: f64 = 6_371_008.8;
const R: f64 = EARTH_M * (4.0 / 3.0);

// Reuse the application's Rayon workers when possible. Never change its global pool.
pub(super) fn parallel<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(32)
            .build()
            .expect("radar worker pool")
    });
    if rayon::current_num_threads() == 32 {
        work()
    } else {
        POOL.install(work)
    }
}

pub(super) fn usable(s: &CompactSweep) -> bool {
    let n = s.num_radials as usize;
    n > 0
        && s.num_gates > 0
        && s.gate_spacing_m > 0.0
        && s.elevation_deg.is_finite()
        && s.azimuths_deg.len() == n
        && s.gates.len() >= n.saturating_mul(s.num_gates as usize)
}

/// A vertical column at surface arc distance d. Keep curvature terms in f64,
/// since subtracting two Earth radii in f32 loses sub-metre beam heights.
#[derive(Clone, Copy)]
pub(super) struct Ground {
    sin: f64,
    cos: f64,
    sag_m: f64,
}

impl Ground {
    pub(super) fn new(distance_m: f64) -> Self {
        let (sin, cos) = (distance_m / R).sin_cos();
        Self {
            sin,
            cos,
            sag_m: R * (1.0 - cos),
        }
    }

    fn elevation(self, height_m: f32) -> f32 {
        let h = height_m as f64;
        ((h * self.cos - self.sag_m).atan2((R + h) * self.sin)).to_degrees() as f32
    }
}

pub(super) struct Tilt<'a> {
    sweep: Cow<'a, CompactSweep>,
    sin: f64,
    cos: f64,
}

impl<'a> Tilt<'a> {
    pub(super) fn sorted(frame: &'a CompactFrame, product: Product, dealias: bool) -> Vec<Self> {
        let mut tilts: Vec<_> = frame
            .sweeps
            .iter()
            .filter(|s| s.product == product.source_product() && usable(s))
            .map(|s| {
                let (sin, cos) = (s.elevation_deg as f64).to_radians().sin_cos();
                let sweep = if dealias
                    && s.product == Product::Velocity
                    && s.nyquist_mps.is_finite()
                    && s.nyquist_mps > 1.0
                {
                    Cow::Owned(dealias_sweep_cpu(s))
                } else {
                    Cow::Borrowed(s)
                };
                Self { sweep, sin, cos }
            })
            .collect();
        tilts.sort_by(|a, b| a.sweep.elevation_deg.total_cmp(&b.sweep.elevation_deg));
        tilts
    }

    /// Intersect the ray at elevation e with the column at angle a = d/R.
    /// Slant range is R sin(a) / cos(e+a), and (R+h) cos(a) = R + slant sin(e).
    #[inline]
    pub(super) fn sample(&self, ground: Ground, az: f32, smooth: bool) -> (f32, f32) {
        let slant = R * ground.sin / (self.cos * ground.cos - self.sin * ground.sin);
        let height = (slant * self.sin + ground.sag_m) / ground.cos;
        (
            height as f32,
            sample_polar(&self.sweep, az, slant as f32, smooth),
        )
    }
}

// NaN denotes unobserved space throughout gridding. Folded gates never enter an average.
#[inline]
fn sample_polar(s: &CompactSweep, az: f32, range: f32, smooth: bool) -> f32 {
    let gate = (range - s.first_gate_m) / s.gate_spacing_m;
    let ng = s.num_gates as usize;
    if !(0.0..ng as f32).contains(&gate) {
        return f32::NAN;
    }
    let a = &s.azimuths_deg;
    let i = a.partition_point(|&v| v < az);
    let lo = if i == 0 { a.len() - 1 } else { i - 1 };
    let hi = if i == a.len() { 0 } else { i };
    let dl = az - a[lo] + if i == 0 { 360.0 } else { 0.0 };
    let dh = a[hi] - az + if i == a.len() { 360.0 } else { 0.0 };
    if dl.min(dh) > 3.0 {
        return f32::NAN;
    }
    let nearest = if dl <= dh { lo } else { hi };
    let code = s.gates[nearest * ng + gate as usize];
    if !smooth || code == 1 {
        return if code >= 2 {
            code as f32 * s.scale + s.offset
        } else {
            f32::NAN
        };
    }
    let t = if dl + dh > 3.0 || dl + dh == 0.0 {
        if nearest == lo { 0.0 } else { 1.0 }
    } else {
        dl / (dl + dh)
    };
    let g = (gate - 0.5).clamp(0.0, (ng - 1) as f32);
    let left = g as usize;
    let f = g - left as f32;
    let mut sum = 0.0;
    let mut weight = 0.0;
    for (r, w) in [(lo, 1.0 - t), (hi, t)] {
        for (j, u) in [(left, 1.0 - f), ((left + 1).min(ng - 1), f)] {
            let c = s.gates[r * ng + j];
            if c >= 2 {
                sum += c as f32 * (w * u);
                weight += w * u;
            }
        }
    }
    if weight >= 0.5 {
        sum / weight * s.scale + s.offset
    } else {
        f32::NAN
    }
}

/// Sample each tilt only once per horizontal position, even for tall RHIs.
struct Profiles {
    columns: Vec<(Ground, f32)>,
    levels: Vec<(f32, Vec<f32>)>,
}

impl Profiles {
    fn new(columns: Vec<(Ground, f32)>, tilts: &[Tilt<'_>], smooth: bool) -> Self {
        let levels = tilts
            .par_iter()
            .map(|tilt| {
                let values = columns
                    .par_iter()
                    .map(|&(ground, az)| tilt.sample(ground, az, smooth).1)
                    .collect();
                (tilt.sweep.elevation_deg, values)
            })
            .collect();
        Self { columns, levels }
    }

    fn value(&self, i: usize, height_m: f32) -> f32 {
        let elevation = self.columns[i].0.elevation(height_m);
        let k = self.levels.partition_point(|(e, _)| *e < elevation);
        // Allow half a nominal one-degree beam beyond the outer tilts.
        // In particular, leave the cone of silence above the top beam empty.
        if k == 0 || k == self.levels.len() {
            let (e, v) = &self.levels[k.saturating_sub(1)];
            return if (elevation - e).abs() <= 0.5 {
                v[i]
            } else {
                f32::NAN
            };
        }
        let (a, low) = &self.levels[k - 1];
        let (b, high) = &self.levels[k];
        let t = (elevation - a) / (b - a);
        let (u, v) = (low[i], high[i]);
        if u.is_finite() && v.is_finite() {
            u + (v - u) * t
        } else if t < 0.5 {
            u
        } else {
            v
        }
    }
}

/// Render a great-circle section from left to right, with ground at the bottom.
/// Column products display their underlying sweep field. Returns microseconds.
pub fn render_cross_section_cpu(
    frame: &CompactFrame,
    line: &CrossSectionLine,
    params: &CrossSectionParams,
    out_rgba: &mut Vec<u8>,
) -> f64 {
    let start = Instant::now();
    let (w, h) = (params.width as usize, params.height as usize);
    out_rgba.resize(w * h * 4, 0);
    parallel(|| {
        let product = params.product.source_product();
        let tilts = Tilt::sorted(frame, product, params.dealias);
        if out_rgba.is_empty() || tilts.is_empty() || params.max_height_km <= 0.0 {
            out_rgba.fill(0);
            return;
        }
        let (length, bearing) =
            haversine_bearing_km(line.start_lat, line.start_lon, line.end_lat, line.end_lon);
        let columns = (0..w)
            .map(|x| {
                let t = if w == 1 {
                    0.5
                } else {
                    x as f64 / (w - 1) as f64
                };
                let (lat, lon) =
                    destination_lat_lon(line.start_lat, line.start_lon, t * length, bearing);
                let (km, az) = haversine_bearing_km(frame.site_lat, frame.site_lon, lat, lon);
                (Ground::new(km * 1000.0), az as f32)
            })
            .collect();
        let profiles = Profiles::new(columns, &tilts, params.smooth_bilinear);
        out_rgba
            .par_chunks_mut(4 * w)
            .enumerate()
            .for_each(|(y, row)| {
                let height = params.max_height_km * 1000.0 * (1.0 - (y as f32 + 0.5) / h as f32);
                for (x, pixel) in row.chunks_exact_mut(4).enumerate() {
                    let value = profiles.value(x, height);
                    let rgba = if value.is_finite() {
                        sample_stops_with_palette(product, value, frame.is_arwen_model())
                    } else {
                        [0; 4]
                    };
                    pixel.copy_from_slice(&rgba);
                }
            });
    });
    start.elapsed().as_secs_f64() * 1e6
}

/// One frame's physical samples, independent of camera, clipping and transfer function.
#[derive(Default)]
pub struct CpuVolume3dCache {
    key: Option<(u64, Product, u32)>,
    voxels: Vec<f32>,
    // Occupied voxel bounds, with exclusive upper edges.
    bounds: Option<([usize; 3], [usize; 3])>,
}

impl CpuVolume3dCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn update(&mut self, frame: &CompactFrame, params: &Volume3DParams) {
        let key = (frame.id, params.product, params.smooth_passes);
        if self.key == Some(key) {
            return;
        }
        let tilts = Tilt::sorted(frame, params.product, false);
        self.bounds = None;
        if tilts.is_empty() {
            self.voxels.clear();
            self.key = Some(key);
            return;
        }
        let columns = (0..PLANE)
            .into_par_iter()
            .map(|i| {
                let x = (i % N) as f32 * DX + 0.5 * DX - VOL3D_RANGE_KM;
                let y = (i / N) as f32 * DX + 0.5 * DX - VOL3D_RANGE_KM;
                (
                    Ground::new(x.hypot(y) as f64 * 1000.0),
                    x.atan2(y).to_degrees().rem_euclid(360.0),
                )
            })
            .collect();
        let profiles = Profiles::new(columns, &tilts, true);
        self.voxels.resize(PLANE * NZ, f32::NAN);
        self.bounds = self
            .voxels
            .par_chunks_mut(PLANE)
            .enumerate()
            .filter_map(|(z, slice)| {
                let h = (z as f32 + 0.5) * DZ * 1000.0;
                let mut lo = [N, N, z];
                let mut hi = [0, 0, z + 1];
                for (i, v) in slice.iter_mut().enumerate() {
                    *v = profiles.value(i, h);
                    if v.is_finite() {
                        lo[0] = lo[0].min(i % N);
                        lo[1] = lo[1].min(i / N);
                        hi[0] = hi[0].max(i % N + 1);
                        hi[1] = hi[1].max(i / N + 1);
                    }
                }
                (hi[0] > 0).then_some((lo, hi))
            })
            .reduce_with(|(a, b), (c, d)| {
                (
                    std::array::from_fn(|i| a[i].min(c[i])),
                    std::array::from_fn(|i| b[i].max(d[i])),
                )
            });
        if self.bounds.is_some() && params.smooth_passes > 0 {
            let mut scratch = vec![f32::NAN; self.voxels.len()];
            for _ in 0..params.smooth_passes.min(2) {
                smooth_grid(&self.voxels, &mut scratch);
                std::mem::swap(&mut self.voxels, &mut scratch);
            }
        }
        self.key = Some(key);
    }
}

// A normalized 3x3x3 box over observed neighbors. Preserve the observed footprint.
fn smooth_grid(src: &[f32], dst: &mut [f32]) {
    dst.par_chunks_mut(PLANE)
        .enumerate()
        .for_each(|(z, slice)| {
            for (i, out) in slice.iter_mut().enumerate() {
                if !src[z * PLANE + i].is_finite() {
                    continue;
                }
                let (x, y) = (i % N, i / N);
                let (mut sum, mut count) = (0.0, 0);
                for k in z.saturating_sub(1)..=(z + 1).min(NZ - 1) {
                    for j in y.saturating_sub(1)..=(y + 1).min(N - 1) {
                        let base = k * PLANE + j * N;
                        for &v in &src[base + x.saturating_sub(1)..=base + (x + 1).min(N - 1)] {
                            if v.is_finite() {
                                sum += v;
                                count += 1;
                            }
                        }
                    }
                }
                *out = sum / count as f32;
            }
        });
}

type Vec3 = [f32; 3];

/// All ray coordinates are in voxel units, with t measured in exaggerated scene km.
struct Scene<'a> {
    grid: &'a [f32],
    lower: Vec3,
    upper: Vec3,
    spacing: Vec3,
    product: Product,
    arwen_palette: bool,
    threshold: f32,
    density: f32,
    step: f32,
    grid_visible: bool,
}

impl Scene<'_> {
    fn interval(&self, eye: Vec3, dir: Vec3) -> Option<(f32, f32)> {
        let (mut near, mut far) = (0.0f32, f32::INFINITY);
        for i in 0..3 {
            if self.lower[i] >= self.upper[i] {
                return None;
            }
            if dir[i].abs() < 1e-8 {
                if eye[i] < self.lower[i] || eye[i] >= self.upper[i] {
                    return None;
                }
                continue;
            }
            let a = (self.lower[i] - eye[i]) / dir[i];
            let b = (self.upper[i] - eye[i]) / dir[i];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        (near < far).then_some((near, far))
    }

    // Central differences in scene space, illuminated from the northwest and above.
    fn light(&self, index: usize, xyz: [usize; 3], v: f32) -> f32 {
        let neighbor = |i| {
            let value: f32 = self.grid[i];
            if value.is_finite() { value } else { v }
        };
        let mut normal = [0.0; 3];
        for (axis, stride) in [1, N, PLANE].into_iter().enumerate() {
            let a = if xyz[axis] > 0 {
                neighbor(index - stride)
            } else {
                v
            };
            let b = if xyz[axis] + 1 < [N, N, NZ][axis] {
                neighbor(index + stride)
            } else {
                v
            };
            normal[axis] = (a - b) / self.spacing[axis];
        }
        let [x, y, z] = normal;
        let cosine = (-0.48 * x + 0.36 * y + 0.8 * z) / (x * x + y * y + z * z + 1e-8).sqrt();
        0.78 + 0.35 * cosine
    }

    fn trace(&self, eye: Vec3, dir: Vec3) -> [u8; 4] {
        let mut rgb = [0.0; 3];
        let mut transmission = 1.0;
        if let Some((mut t, end)) = self.interval(eye, dir) {
            let max = self.product.value_range().1;
            while t < end && transmission > 0.005 {
                let ds = self.step.min(end - t);
                let mid = t + 0.5 * ds;
                t += self.step;
                let [x, y, z] = std::array::from_fn(|i| (eye[i] + mid * dir[i]) as usize);
                if x >= N || y >= N || z >= NZ {
                    continue;
                }
                let index = z * PLANE + y * N + x;
                let value = self.grid[index];
                let strength = if self.product.is_velocity() {
                    value.abs()
                } else {
                    value
                };
                if !value.is_finite() || strength < self.threshold {
                    continue;
                }
                let color = sample_stops_with_palette(self.product, value, self.arwen_palette);
                let f = ((strength - self.threshold) / (max - self.threshold).max(1e-6))
                    .clamp(0.0, 1.0);
                let extinction = self.density * (0.025 + 0.7 * f * f) * (color[3] as f32 / 255.0);
                let alpha = 1.0 - (-extinction * ds).exp();
                let weight = transmission * alpha * self.light(index, [x, y, z], value);
                for i in 0..3 {
                    rgb[i] += weight * color[i] as f32;
                }
                transmission *= 1.0 - alpha;
            }
        }
        if self.grid_visible && dir[2] < -1e-6 {
            let t = -eye[2] / dir[2];
            let x = (eye[0] + t * dir[0]) * DX - VOL3D_RANGE_KM;
            let y = (eye[1] + t * dir[1]) * DX - VOL3D_RANGE_KM;
            let r = x.hypot(y);
            if r <= VOL3D_RANGE_KM {
                let line = |d: f32| (d - (d / 20.0).round() * 20.0).abs();
                let alpha = if line(r) < 0.42 || x.abs().min(y.abs()) < 0.32 {
                    0.48
                } else if line(x).min(line(y)) < 0.22 {
                    0.19
                } else {
                    0.0
                };
                for i in 0..3 {
                    rgb[i] += transmission * alpha * [108.0, 174.0, 212.0][i];
                }
                transmission *= 1.0 - alpha;
            }
        }
        // Convert accumulated premultiplied radiance to the renderer's straight RGBA.
        let alpha = 1.0 - transmission;
        if alpha < 0.5 / 255.0 {
            return [0; 4];
        }
        let [r, g, b] = rgb.map(|c| (c / alpha).round() as u8);
        [r, g, b, (255.0 * alpha).round() as u8]
    }
}

/// Render the source sweep field through a perspective orbit camera. Returns microseconds.
pub fn render_volume_3d_cpu(
    cache: &mut CpuVolume3dCache,
    frame: &CompactFrame,
    camera: &Camera3D,
    params: &Volume3DParams,
    out_rgba: &mut Vec<u8>,
) -> f64 {
    let start = Instant::now();
    let (w, h) = (params.width as usize, params.height as usize);
    out_rgba.resize(w * h * 4, 0);
    if out_rgba.is_empty() {
        return start.elapsed().as_secs_f64() * 1e6;
    }
    parallel(|| {
        cache.update(frame, params);
        let (lower, upper) = cache.bounds.unwrap_or(([0; 3], [0; 3]));
        let clip = [params.clip_x, params.clip_y, params.clip_z];
        let exaggeration = params.z_exaggeration.clamp(1.0, 12.0);
        let spacing = [DX, DX, DZ * exaggeration];
        let scene = Scene {
            grid: &cache.voxels,
            lower: lower.map(|c| c as f32),
            upper: std::array::from_fn(|i| {
                (upper[i] as f32).min(clip[i].clamp(0.0, 1.0) * [N, N, NZ][i] as f32)
            }),
            spacing,
            product: params.product.source_product(),
            arwen_palette: frame.is_arwen_model(),
            threshold: params.min_threshold,
            density: params.density.max(0.0),
            step: params.ray_step_km.clamp(0.4, 2.0),
            grid_visible: params.show_ground_grid,
        };
        let (sy, cy) = camera.orbit_deg.to_radians().sin_cos();
        let (sp, cp) = camera.tilt_deg.to_radians().sin_cos();
        let forward = [-sy * cp, cy * cp, -sp];
        let right = [cy, sy, 0.0];
        let up = [-sy * sp, cy * sp, cp];
        let target = [
            camera.target_x_km + VOL3D_RANGE_KM,
            camera.target_y_km + VOL3D_RANGE_KM,
            camera.target_z_km * exaggeration,
        ];
        let eye =
            std::array::from_fn(|i| (target[i] - camera.distance_km * forward[i]) / spacing[i]);
        let pixel = 2.0 * 25.0f32.to_radians().tan() / h as f32;
        out_rgba
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (h as f32 * 0.5 - y as f32 - 0.5) * pixel;
                for (x, px) in row.chunks_exact_mut(4).enumerate() {
                    let u = (x as f32 + 0.5 - w as f32 * 0.5) * pixel;
                    let len = (1.0 + u * u + v * v).sqrt();
                    let dir = std::array::from_fn(|i| {
                        (forward[i] + u * right[i] + v * up[i]) / (len * spacing[i])
                    });
                    px.copy_from_slice(&scene.trace(eye, dir));
                }
            });
    });
    start.elapsed().as_secs_f64() * 1e6
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesize_demo_supercell;
    use rs_core::beam_height_m_43;

    #[test]
    fn beam_geometry_and_elevation_interpolation() {
        let mut s = CompactSweep::from_f32_grid(
            Product::Reflectivity,
            4.5,
            0.0,
            0.0,
            1000.0,
            &[359.0, 1.0],
            &vec![40.0; 400],
            None,
        );
        let distance = 120_000.0;
        let e = (s.elevation_deg as f64).to_radians();
        let ground = Ground::new(R * (distance * e.cos()).atan2(R + distance * e.sin()));
        let h = beam_height_m_43(distance, 4.5, 0.0).1 as f32;
        assert!((ground.elevation(h) - 4.5).abs() < 1e-5);
        let profiles = Profiles {
            columns: vec![(ground, 0.0)],
            levels: vec![(2.5, vec![10.0]), (6.5, vec![50.0])],
        };
        assert!((profiles.value(0, h) - 30.0).abs() < 1e-4);
        let tilt = Tilt {
            sweep: Cow::Borrowed(&s),
            sin: e.sin(),
            cos: e.cos(),
        };
        let (beam, value) = tilt.sample(ground, 0.0, true);
        assert!((beam - h).abs() < 0.01 && (value - 40.0).abs() < 0.2);
        assert!(tilt.sample(ground, 180.0, true).1.is_nan());
        s.gates.fill(1);
        assert!(sample_polar(&s, 0.0, 120_000.0, true).is_nan());
    }

    #[test]
    fn section_follows_line_and_leaves_sky_transparent() {
        let frame = synthesize_demo_supercell("KTLX", 35.3331, -97.2778);
        let (lat, lon) = destination_lat_lon(frame.site_lat, frame.site_lon, 30.0, 233.13);
        let mut line = CrossSectionLine {
            start_lat: lat,
            start_lon: lon,
            end_lat: frame.site_lat,
            end_lon: frame.site_lon,
        };
        let mut pixels = Vec::new();
        for smooth_bilinear in [false, true] {
            let p = CrossSectionParams {
                width: 80,
                height: 80,
                max_height_km: 8.0,
                smooth_bilinear,
                ..Default::default()
            };
            let us = render_cross_section_cpu(&frame, &line, &p, &mut pixels);
            assert!(us.is_finite() && us >= 0.0);
            assert_eq!(pixels.len(), 80 * 80 * 4);
            assert!(pixels[..40 * 80 * 4].iter().all(|&v| v == 0));
            assert!(pixels.chunks_exact(80 * 4).any(|row| row[3] > 0));
            assert!(pixels.chunks_exact(80 * 4).all(|row| row[80 * 4 - 1] == 0));
        }
        std::mem::swap(&mut line.start_lat, &mut line.end_lat);
        std::mem::swap(&mut line.start_lon, &mut line.end_lon);
        let p = CrossSectionParams {
            width: 80,
            height: 80,
            max_height_km: 8.0,
            ..Default::default()
        };
        render_cross_section_cpu(&frame, &line, &p, &mut pixels);
        assert!(pixels.chunks_exact(80 * 4).any(|row| row[80 * 4 - 1] > 0));
    }

    #[test]
    fn volume_orbit_cache_cutaways_and_grid() {
        let frame = synthesize_demo_supercell("KTLX", 35.3331, -97.2778);
        let mut cache = CpuVolume3dCache::default();
        let mut camera = Camera3D {
            target_x_km: -24.0,
            target_y_km: -18.0,
            target_z_km: 1.0,
            distance_km: 85.0,
            ..Default::default()
        };
        let mut p = Volume3DParams {
            width: 240,
            height: 160,
            show_ground_grid: false,
            ..Default::default()
        };
        let mut pixels = Vec::new();
        let cold = render_volume_3d_cpu(&mut cache, &frame, &camera, &p, &mut pixels);
        assert_eq!(cache.voxels.len(), 256 * 256 * 96);
        assert_eq!(pixels.len(), 240 * 160 * 4);
        assert!(pixels.chunks_exact(4).filter(|c| c[3] > 0).count() > 100);
        let first = pixels.clone();
        let ptr = cache.voxels.as_ptr();
        camera.orbit(65.0, 10.0);
        let warm = render_volume_3d_cpu(&mut cache, &frame, &camera, &p, &mut pixels);
        eprintln!("240x160 volume build + render {cold:.0} us, orbit {warm:.0} us");
        assert_eq!(ptr, cache.voxels.as_ptr());
        assert_ne!(pixels, first);
        let smoothed = pixels.clone();
        p.smooth_passes = 0;
        render_volume_3d_cpu(&mut cache, &frame, &camera, &p, &mut pixels);
        assert_ne!(pixels, smoothed);
        assert!(pixels.chunks_exact(4).any(|c| c[3] > 0));
        for [x, y, z] in [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]] {
            let cut = Volume3DParams {
                clip_x: x,
                clip_y: y,
                clip_z: z,
                ..p
            };
            render_volume_3d_cpu(&mut cache, &frame, &camera, &cut, &mut pixels);
            assert!(pixels.iter().all(|&c| c == 0));
        }
        p.min_threshold = 100.0;
        render_volume_3d_cpu(&mut cache, &frame, &camera, &p, &mut pixels);
        assert!(pixels.iter().all(|&c| c == 0));
        p.show_ground_grid = true;
        render_volume_3d_cpu(&mut cache, &frame, &camera, &p, &mut pixels);
        assert!(pixels.chunks_exact(4).any(|c| c[3] > 0 && c[3] < 255));
        let mut next = std::sync::Arc::try_unwrap(frame).unwrap();
        next.id = rs_core::frame::next_frame_id();
        next.sweeps.retain(|s| s.product == Product::Velocity);
        p.show_ground_grid = false;
        p.min_threshold = 1.0;
        render_volume_3d_cpu(&mut cache, &next, &camera, &p, &mut pixels);
        assert!(cache.bounds.is_none());
        assert!(pixels.iter().all(|&c| c == 0));
        p.product = Product::Velocity;
        render_volume_3d_cpu(&mut cache, &next, &camera, &p, &mut pixels);
        assert!(cache.bounds.is_some());
        assert!(pixels.chunks_exact(4).any(|c| c[3] > 0));
    }
}
