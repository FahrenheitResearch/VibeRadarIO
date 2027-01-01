//! FlashDA polar radar observations on the WRF mass grid.
//!
//! Super-obbing averages the observation and its collocated forward simulation
//! over exactly the same gates. This preserves the mean departure even across
//! a sharp reflectivity gradient. Different sites, frames and moments never mix.

use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use rs_core::{CompactFrame, CompactSweep, Product, beam_height_m_43};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u32)]
pub enum ObsKind {
    ReflectivityDbz = 0,
    RadialVelocityMps = 1,
    ClearAirZeroDbz = 2,
}

/// 48 bytes per record. Indices refer to unstaggered mass points.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct RadarSuperOb {
    pub ix: f32,
    pub iy: f32,
    pub iz: f32,
    pub obs_val: f32,
    pub bg_val: f32,
    pub innovation: f32,
    pub obs_err_var: f32,
    /// East, north and up components of the outward unit beam.
    pub beam_ux: f32,
    pub beam_uy: f32,
    pub beam_uz: f32,
    pub time_slot: u32,
    /// Numeric discriminant of [ObsKind].
    pub kind: u32,
}

#[derive(Clone, Debug, Default)]
pub struct SuperObBatch {
    pub obs: Vec<RadarSuperOb>,
    /// Unique contributing sites in input order.
    pub radar_sites: Vec<String>,
    pub refl_count: usize,
    pub vel_count: usize,
    pub clear_air_count: usize,
    /// RMS of accepted, bounded reflectivity innovations, including clear air.
    pub bg_refl_rms: f32,
    pub bg_vel_rms: f32,
}

// Keep all longitudes on the same branch as the southwest corner.
#[inline]
fn lon_delta(lon: f64, origin: f64) -> f64 {
    let d = lon - origin;
    if d > 180.0 {
        d - 360.0
    } else if d < -180.0 {
        d + 360.0
    } else {
        d
    }
}

struct Grid<'a> {
    wrf: &'a WrfFullState3D,
    plane: usize,
    lon0: f64,
    lat0: f64,
    // Inverse of the mean grid Jacobian, in cells per degree.
    dx: [f64; 2],
    dy: [f64; 2],
    handedness: f32,
}

impl<'a> Grid<'a> {
    fn new(wrf: &'a WrfFullState3D) -> Option<Self> {
        let (nx, ny, nz) = (wrf.nx, wrf.ny, wrf.nz);
        let plane = nx.checked_mul(ny)?;
        let n = plane.checked_mul(nz)?;
        if nx < 2
            || ny < 2
            || nz < 2
            || [&wrf.lats, &wrf.lons, &wrf.hgt_m]
                .iter()
                .any(|a| a.len() != plane)
            || wrf.z_agl_m.len() != n
            || wrf.refl_dbz.len() != n
        {
            return None;
        }
        let lon0 = wrf.lons[0] as f64;
        let lat0 = wrf.lats[0] as f64;
        let east = nx - 1;
        let north = plane - nx;
        let ax = lon_delta(wrf.lons[east] as f64, lon0) / east as f64;
        let ay = lon_delta(wrf.lons[north] as f64, lon0) / (ny - 1) as f64;
        let bx = (wrf.lats[east] as f64 - lat0) / east as f64;
        let by = (wrf.lats[north] as f64 - lat0) / (ny - 1) as f64;
        let det = ax * by - ay * bx;
        if !det.is_finite() || det == 0.0 {
            return None;
        }
        Some(Self {
            wrf,
            plane,
            lon0,
            lat0,
            dx: [by / det, -ay / det],
            dy: [-bx / det, ax / det],
            handedness: det.signum() as f32,
        })
    }

    /// Affine seed followed by two Newton steps on the actual local
    /// bilinear lat/lon patch. Only the patch address is clamped during
    /// iteration, so an exterior gate cannot stick to the domain boundary.
    #[inline]
    fn inverse(&self, lat: f64, lon: f64) -> Option<(f32, f32)> {
        let w = self.wrf;
        let a = lon_delta(lon, self.lon0);
        let b = lat - self.lat0;
        let mut x = self.dx[0] * a + self.dx[1] * b;
        let mut y = self.dy[0] * a + self.dy[1] * b;
        for _ in 0..2 {
            let i = (x as usize).min(w.nx - 2);
            let j = (y as usize).min(w.ny - 2);
            let p = j * w.nx + i;
            let (u, v) = (x - i as f64, y - j as f64);
            let patch = |q00: f64, q10: f64, q01: f64, q11: f64| {
                let cross = (q11 - q01) - (q10 - q00);
                let du = q10 - q00 + cross * v;
                let dv = q01 - q00 + cross * u;
                (q00 + u * du + v * (q01 - q00), du, dv)
            };
            let lng = |k: usize| lon_delta(w.lons[k] as f64, self.lon0);
            let phi = |k: usize| w.lats[k] as f64;
            let q = p + w.nx;
            let (l, lx, ly) = patch(lng(p), lng(p + 1), lng(q), lng(q + 1));
            let (f, fx, fy) = patch(phi(p), phi(p + 1), phi(q), phi(q + 1));
            let inv = (lx * fy - ly * fx).recip();
            x += ((a - l) * fy - (lat - f) * ly) * inv;
            y += ((lat - f) * lx - (a - l) * fx) * inv;
        }
        if (0.0..=(w.nx - 1) as f64).contains(&x) && (0.0..=(w.ny - 1) as f64).contains(&y) {
            Some((x as f32, y as f32))
        } else {
            None
        }
    }

    /// Follow the previous gate's vertical bracket along a ray. Both
    /// terrain and level heights vary horizontally on a terrain-following grid.
    #[inline]
    fn sample(
        &self,
        x: f32,
        y: f32,
        msl: f32,
        k: &mut usize,
        beam: [f32; 3],
        velocity: bool,
    ) -> Option<(f32, f32)> {
        let w = self.wrf;
        let i = (x as usize).min(w.nx - 2);
        let j = (y as usize).min(w.ny - 2);
        let p = j * w.nx + i;
        let (fx, fy) = (x - i as f32, y - j as f32);
        let level = |a: &[f32], z: usize| {
            let row = |r: usize| a[r] + (a[r + 1] - a[r]) * fx;
            let r = p + self.plane * z;
            let lo = row(r);
            lo + (row(r + w.nx) - lo) * fy
        };
        let agl = msl - level(&w.hgt_m, 0);
        if agl < 0.0 || !agl.is_finite() {
            return None;
        }
        let mut lo = level(&w.z_agl_m, *k);
        while agl < lo && *k > 0 {
            *k -= 1;
            lo = level(&w.z_agl_m, *k);
        }
        let mut hi = level(&w.z_agl_m, *k + 1);
        while agl > hi {
            if *k + 2 >= w.nz {
                return None;
            }
            *k += 1;
            lo = hi;
            hi = level(&w.z_agl_m, *k + 1);
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return None;
        }
        // Between terrain and the first mass level, use the lowest sample.
        let fz = ((agl - lo) / (hi - lo)).max(0.0);
        let tri = |a: &[f32]| {
            let lower = level(a, *k);
            lower + (level(a, *k + 1) - lower) * fz
        };
        let dbz = tri(&w.refl_dbz);
        let bg = if velocity {
            // WRF winds are grid-relative. On a conformal Lambert grid the
            // local +j direction is perpendicular to the +i tangent. Rotate
            // into east/north here, keeping the exported beam earth-relative.
            let dlon = |r: usize| lon_delta(w.lons[r + 1] as f64, w.lons[r] as f64) as f32;
            let dlat = |r: usize| w.lats[r + 1] - w.lats[r];
            let along_y = |a: f32, b: f32| a + (b - a) * fy;
            let east = along_y(dlon(p), dlon(p + w.nx)) * level(&w.lats, 0).to_radians().cos();
            let north = along_y(dlat(p), dlat(p + w.nx));
            let length = (east * east + north * north).sqrt();
            let (cos, sin) = (east / length, north / length);
            let u = tri(&w.u_mps);
            let v = tri(&w.v_mps) * self.handedness;
            let u_east = u * cos - v * sin;
            let v_north = u * sin + v * cos;
            // Same Sun & Crook relation as ArWen's forward_op. Positive
            // Doppler is away from the site, particles fall relative to air.
            let vt = 5.4 * 10.0_f32.powf((dbz - 43.1) / 140.0);
            beam[0] * u_east + beam[1] * v_north + beam[2] * (tri(&w.w_mps) - vt)
        } else {
            dbz
        };
        bg.is_finite().then_some((*k as f32 + fz, bg))
    }
}

// Slant range, MSL and great-circle arc are shared by all rays of a tilt.
struct Gate {
    index: usize,
    msl: f32,
    sin_arc: f64,
    cos_arc: f64,
    clear_range: bool,
    cc_index: Option<usize>,
}

struct Tilt<'a> {
    sweep: &'a CompactSweep,
    cc: Option<&'a CompactSweep>,
    gates: Vec<Gate>,
    sin_el: f32,
    cos_el: f32,
}

fn valid_sweep(s: &CompactSweep) -> bool {
    s.num_gates > 0
        && s.num_radials > 0
        && s.azimuths_deg.len() == s.num_radials as usize
        && (s.num_radials as usize).checked_mul(s.num_gates as usize) == Some(s.gates.len())
        && s.gate_spacing_m.is_finite()
        && s.gate_spacing_m > 0.0
        && s.first_gate_m.is_finite()
        && s.elevation_deg.is_finite()
        && s.scale.is_finite()
        && s.offset.is_finite()
}

impl<'a> Tilt<'a> {
    fn new(frame: &'a CompactFrame, sweep: &'a CompactSweep) -> Self {
        const EARTH: f64 = 6_371_008.8;
        const EFFECTIVE: f64 = EARTH * 4.0 / 3.0;
        let el = sweep.elevation_deg as f64;
        let (sin, cos) = el.to_radians().sin_cos();
        let cc = frame
            .sweep_for(Product::CorrelationCoefficient, sweep.elevation_deg)
            .filter(|s| (s.elevation_deg - sweep.elevation_deg).abs() <= 0.15 && valid_sweep(s));
        let gates = (0..sweep.num_gates as usize)
            .filter_map(|index| {
                // CompactSweep's first_gate_m is the near edge of gate zero.
                let r =
                    sweep.first_gate_m as f64 + (index as f64 + 0.5) * sweep.gate_spacing_m as f64;
                if !(4000.0..=230_000.0).contains(&r) {
                    return None;
                }
                let msl = beam_height_m_43(r, el, frame.site_elev_m as f64).0 as f32;
                let arc = EFFECTIVE * (r * cos).atan2(EFFECTIVE + r * sin) / EARTH;
                let (sin_arc, cos_arc) = arc.sin_cos();
                let cc_index = cc.and_then(|s| {
                    let g = (r - s.first_gate_m as f64) / s.gate_spacing_m as f64;
                    (0.0..s.num_gates as f64).contains(&g).then_some(g as usize)
                });
                Some(Gate {
                    index,
                    msl,
                    sin_arc,
                    cos_arc,
                    clear_range: (10_000.0..=180_000.0).contains(&r),
                    cc_index,
                })
            })
            .collect();
        Self {
            sweep,
            cc,
            gates,
            sin_el: sin as f32,
            cos_el: cos as f32,
        }
    }
}

// Fixed partitions allow all tilts to merge in parallel without locks or a
// dense nx * ny * nz scratch volume per worker. Preserve input order in each.
const PARTITIONS: usize = 64;
const RAYS_PER_TASK: usize = 32;
type Partials = [Vec<Sum>; PARTITIONS];

#[derive(Clone, Copy)]
struct Sum {
    key: usize,
    kind: ObsKind,
    count: usize,
    first_beam: [f32; 3],
    // x, y, z, observed, simulated, beam east, north, up
    values: [f64; 8],
}

impl Sum {
    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        for (a, b) in self.values.iter_mut().zip(other.values) {
            *a += b;
        }
    }

    fn finish(self, time_slot: u32) -> Option<RadarSuperOb> {
        let [ix, iy, iz, obs_val, bg_val, ux, uy, uz] =
            self.values.map(|v| (v / self.count as f64) as f32);
        let norm = (ux * ux + uy * uy + uz * uz).sqrt();
        let [beam_ux, beam_uy, beam_uz] = if norm >= 1e-6 {
            [ux / norm, uy / norm, uz / norm]
        } else if self.kind == ObsKind::RadialVelocityMps {
            // Opposite rays have no single meaningful radial projection.
            return None;
        } else {
            // Reflectivity is scalar. Retain an actual contributing beam.
            self.first_beam
        };
        let obs_err_var = match self.kind {
            ObsKind::ReflectivityDbz => 4.0,
            ObsKind::RadialVelocityMps => 2.25,
            ObsKind::ClearAirZeroDbz => 9.0,
        };
        Some(RadarSuperOb {
            ix,
            iy,
            iz,
            obs_val,
            bg_val,
            innovation: (obs_val - bg_val).clamp(-55.0, 55.0),
            obs_err_var,
            beam_ux,
            beam_uy,
            beam_uz,
            time_slot,
            kind: self.kind as u32,
        })
    }
}

struct Operator<'a> {
    grid: Grid<'a>,
    stride: usize,
    clear_air: bool,
}

impl Operator<'_> {
    fn sector(&self, frame: &CompactFrame, tilt: &Tilt<'_>, first: usize) -> Partials {
        let mut parts: Partials = std::array::from_fn(|_| Vec::new());
        let w = self.grid.wrf;
        let cols = w.nx.div_ceil(self.stride);
        let rows = w.ny.div_ceil(self.stride);
        let (sin_lat, cos_lat) = frame.site_lat.to_radians().sin_cos();
        let s = tilt.sweep;
        let velocity = s.product == Product::Velocity;
        let ng = s.num_gates as usize;
        for ray in first..(first + RAYS_PER_TASK).min(s.num_radials as usize) {
            let az = s.azimuths_deg[ray];
            if !az.is_finite() {
                continue;
            }
            let (sa, ca) = (az as f64).to_radians().sin_cos();
            let beam = [
                sa as f32 * tilt.cos_el,
                ca as f32 * tilt.cos_el,
                tilt.sin_el,
            ];
            let data = &s.gates[ray * ng..(ray + 1) * ng];
            let rho = tilt.cc.and_then(|cc| {
                let r = cc.nearest_radial(az)?;
                let len = cc.num_gates as usize;
                Some((cc, &cc.gates[r * len..(r + 1) * len]))
            });
            let mut k = 0;
            for gate in &tilt.gates {
                let code = data[gate.index];
                if code < 2 {
                    continue;
                }
                let val = code as f32 * s.scale + s.offset;
                if !val.is_finite() {
                    continue;
                }
                let clear = !velocity && val < 5.0;
                if clear && !(self.clear_air && gate.clear_range) {
                    continue;
                }
                // Only veto a colocated, measured low rho_hv. Missing CC
                // should not mask single-pol data or imply a clear return.
                if let (Some((cc, row)), Some(g)) = (rho, gate.cc_index)
                    && row[g] >= 2
                    && row[g] as f32 * cc.scale + cc.offset < 0.7
                {
                    continue;
                }
                // Spherical destination_lat_lon with the per-gate and
                // per-ray trigonometric terms hoisted out of the hot loop.
                let phi = (sin_lat * gate.cos_arc + cos_lat * gate.sin_arc * ca).clamp(-1.0, 1.0);
                let lat = phi.asin().to_degrees();
                let lon = frame.site_lon
                    + (sa * gate.sin_arc * cos_lat)
                        .atan2(gate.cos_arc - sin_lat * phi)
                        .to_degrees();
                let Some((x, y)) = self.grid.inverse(lat, lon) else {
                    continue;
                };
                let Some((z, bg)) = self.grid.sample(x, y, gate.msl, &mut k, beam, velocity) else {
                    continue;
                };
                let (kind, obs) = if velocity {
                    if (val - bg).abs() > 35.0 {
                        continue;
                    }
                    (ObsKind::RadialVelocityMps, val)
                } else if clear {
                    if bg < 18.0 {
                        continue;
                    }
                    (ObsKind::ClearAirZeroDbz, 0.0)
                } else {
                    (ObsKind::ReflectivityDbz, val)
                };
                let cell = (z.round() as usize * rows + y as usize / self.stride) * cols
                    + x as usize / self.stride;
                let key = cell * 3 + kind as usize;
                let sum = Sum {
                    key,
                    kind,
                    count: 1,
                    first_beam: beam,
                    values: [x, y, z, obs, bg, beam[0], beam[1], beam[2]].map(f64::from),
                };
                // Adjacent range gates frequently share a bucket.
                let part = &mut parts[key % PARTITIONS];
                if let Some(last) = part.last_mut()
                    && last.key == key
                {
                    last.merge(&sum);
                } else {
                    part.push(sum);
                }
            }
        }
        parts
    }

    fn append_frame(&self, frame: &CompactFrame, slot: u32, out: &mut Vec<RadarSuperOb>) {
        let w = self.grid.wrf;
        let winds = [&w.u_mps, &w.v_mps, &w.w_mps]
            .iter()
            .all(|a| a.len() == self.grid.plane * w.nz);
        let tilts: Vec<_> = frame
            .sweeps
            .iter()
            .filter(|s| {
                (s.product == Product::Reflectivity || (winds && s.product == Product::Velocity))
                    && valid_sweep(s)
            })
            .map(|s| Tilt::new(frame, s))
            .collect();
        let tasks: Vec<_> = tilts
            .iter()
            .flat_map(|t| {
                (0..t.sweep.num_radials as usize)
                    .step_by(RAYS_PER_TASK)
                    .map(move |r| (t, r))
            })
            .collect();
        if tasks.is_empty() {
            return;
        }
        let sectors: Vec<_> = tasks
            .into_par_iter()
            .map(|(t, r)| self.sector(frame, t, r))
            .collect();
        let groups: Vec<_> = (0..PARTITIONS)
            .into_par_iter()
            .map(|p| {
                let mut lookup = HashMap::new();
                let mut sums: Vec<Sum> = Vec::new();
                for partial in sectors.iter().flat_map(|s| &s[p]) {
                    lookup
                        .entry(partial.key)
                        .and_modify(|idx: &mut usize| sums[*idx].merge(partial))
                        .or_insert_with(|| {
                            sums.push(*partial);
                            sums.len() - 1
                        });
                }
                sums.into_iter()
                    .filter_map(|s| s.finish(slot))
                    .collect::<Vec<_>>()
            })
            .collect();
        out.reserve(groups.iter().map(Vec::len).sum());
        for group in groups {
            out.extend(group);
        }
    }
}

/// Build independent super-obs per frame, product, horizontal stride tile and
/// nearest mass level. A zero stride means one cell. Slots outside 0..=3 are
/// ignored. Only measured weak echoes can generate clear-air constraints.
/// Frames stream through Rayon one at a time to bound peak scratch memory.
pub fn build_superobs_for_wrf(
    frames: &[(u32, &CompactFrame)],
    wrf: &WrfFullState3D,
    superob_stride_cells: usize,
    clear_air_suppression: bool,
) -> SuperObBatch {
    let mut batch = SuperObBatch::default();
    let Some(grid) = Grid::new(wrf) else {
        return batch;
    };
    let op = Operator {
        grid,
        stride: superob_stride_cells.max(1),
        clear_air: clear_air_suppression,
    };
    for &(slot, frame) in frames {
        if slot > 3
            || !frame.site_lat.is_finite()
            || !frame.site_lon.is_finite()
            || !frame.site_elev_m.is_finite()
        {
            continue;
        }
        let start = batch.obs.len();
        op.append_frame(frame, slot, &mut batch.obs);
        if batch.obs.len() > start && !batch.radar_sites.contains(&frame.site_id) {
            batch.radar_sites.push(frame.site_id.clone());
        }
    }
    let (mut refl_sq, mut vel_sq) = (0.0, 0.0);
    for ob in &batch.obs {
        let sq = (ob.innovation as f64).powi(2);
        if ob.kind == ObsKind::RadialVelocityMps as u32 {
            batch.vel_count += 1;
            vel_sq += sq;
        } else {
            if ob.kind == ObsKind::ClearAirZeroDbz as u32 {
                batch.clear_air_count += 1;
            } else {
                batch.refl_count += 1;
            }
            refl_sq += sq;
        }
    }
    batch.bg_refl_rms =
        (refl_sq / (batch.refl_count + batch.clear_air_count).max(1) as f64).sqrt() as f32;
    batch.bg_vel_rms = (vel_sq / batch.vel_count.max(1) as f64).sqrt() as f32;
    batch
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::destination_lat_lon;

    fn model(n: usize, levels: &[f32]) -> WrfFullState3D {
        let plane = n * n;
        let volume = plane * levels.len();
        let offset = |i: usize| (i as f32 - (n / 2) as f32) / 32.0;
        WrfFullState3D {
            nx: n,
            ny: n,
            nz: levels.len(),
            dx_m: 3200.0,
            timestamp_utc: Default::default(),
            source_label: "analytic".into(),
            lats: (0..plane).map(|p| 35.0 + offset(p / n)).collect(),
            lons: (0..plane).map(|p| -97.0 + offset(p % n)).collect(),
            hgt_m: vec![200.0; plane],
            z_agl_m: levels
                .iter()
                .flat_map(|&z| std::iter::repeat_n(z, plane))
                .collect(),
            u_mps: vec![10.0; volume],
            v_mps: vec![-4.0; volume],
            w_mps: vec![2.0; volume],
            refl_dbz: vec![32.0; volume],
            t2_k: vec![],
            q2_kgkg: vec![],
            psfc_pa: vec![],
            u10_mps: vec![],
            v10_mps: vec![],
            p_pa: vec![],
            t_k: vec![],
            qv_kgkg: vec![],
            qr_kgkg: vec![],
            qg_kgkg: vec![],
            qh_kgkg: vec![],
            zdr_db: None,
            cc: None,
        }
    }

    fn frame(sweeps: Vec<CompactSweep>) -> CompactFrame {
        CompactFrame {
            id: 1,
            site_id: "KAAA".into(),
            site_lat: 35.0,
            site_lon: -97.0,
            site_elev_m: 200.0,
            timestamp_utc: Default::default(),
            source_label: "synthetic".into(),
            vcp: None,
            sweeps,
        }
    }

    // Integer-valued moments keep the analytic tests free of quantization error.
    fn sweep(
        product: Product,
        el: f32,
        az: &[f32],
        first_center: f32,
        values: &[i8],
    ) -> CompactSweep {
        CompactSweep {
            product,
            elevation_deg: el,
            nyquist_mps: 64.0,
            num_radials: az.len() as u32,
            num_gates: (values.len() / az.len()) as u32,
            first_gate_m: first_center - 125.0,
            gate_spacing_m: 250.0,
            scale: 1.0,
            offset: -128.0,
            azimuths_deg: az.to_vec(),
            gates: values.iter().map(|&x| (x as i16 + 128) as u8).collect(),
        }
    }

    fn near(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 2e-5, "{actual} vs {expected}");
    }

    #[test]
    fn synthetic_supercell_terrain_interpolation_and_gate_means() {
        let mut w = model(17, &[0.0, 500.0, 1700.0, 4000.0]);
        // Piecewise linear storm core, tilted winds and a sloping surface.
        let core = |x: f32, y: f32, z: f32| {
            58.0 - 3.0 * (x - 12.0).abs() - 4.0 * (y - 11.0).abs() - 2.0 * z
        };
        for p in 0..w.hgt_m.len() {
            let x = (p % w.nx) as f32;
            let y = (p / w.nx) as f32;
            w.hgt_m[p] += 2.0 * x + y;
            for k in 0..w.nz {
                let q = p + k * w.nx * w.ny;
                let z = k as f32;
                w.z_agl_m[q] += x + 2.0 * y;
                w.refl_dbz[q] = core(x, y, z);
                w.u_mps[q] = x + z;
                w.v_mps[q] = y - 12.0;
                w.w_mps[q] = 2.0 * z;
            }
        }
        let f = frame(vec![
            sweep(Product::Reflectivity, 6.0, &[45.0], 10_000.0, &[48, 52]),
            sweep(Product::Velocity, 6.0, &[45.0], 10_000.0, &[9, 13]),
        ]);
        let batch = build_superobs_for_wrf(&[(2, &f)], &w, 4, false);
        assert_eq!(
            (batch.refl_count, batch.vel_count, batch.obs.len()),
            (1, 1, 2)
        );
        let refl = batch.obs.iter().find(|o| o.kind == 0).unwrap();
        let vel = batch.obs.iter().find(|o| o.kind == 1).unwrap();
        let (se, ce) = 6.0_f64.to_radians().sin_cos();
        let mut mean = [0.0; 5];
        for r in [10_000.0, 10_250.0] {
            let radius = 6_371_008.8 * 4.0 / 3.0;
            let km = radius * (r * ce).atan2(radius + r * se) / 1000.0;
            let (lat, lon) = destination_lat_lon(35.0, -97.0, km, 45.0);
            let x = (8.0 + (lon + 97.0) * 32.0) as f32;
            let y = (8.0 + (lat - 35.0) * 32.0) as f32;
            let height = beam_height_m_43(r, 6.0, 200.0).0 as f32;
            let z = 1.0 + (height - 700.0 - 3.0 * (x + y)) / 1200.0;
            let dbz = core(x, y, z);
            let fall = 5.4 * 10f32.powf((dbz - 43.1) / 140.0);
            let vr = (x + z + y - 12.0) * ce as f32 / 2f32.sqrt() + (2.0 * z - fall) * se as f32;
            for (m, value) in mean.iter_mut().zip([x, y, z, dbz, vr]) {
                *m += value * 0.5;
            }
        }
        for o in &batch.obs {
            near(o.ix, mean[0]);
            near(o.iy, mean[1]);
            near(o.iz, mean[2]);
            assert_eq!(o.time_slot, 2);
        }
        assert_eq!((refl.obs_val, refl.obs_err_var), (50.0, 4.0));
        assert_eq!((vel.obs_val, vel.obs_err_var), (11.0, 2.25));
        near(refl.bg_val, mean[3]);
        near(vel.bg_val, mean[4]);
        near(batch.bg_refl_rms, (50.0 - mean[3]).abs());
        near(batch.bg_vel_rms, (11.0 - mean[4]).abs());
    }

    #[test]
    fn curvilinear_inverse_crosses_dateline_and_rejects_exterior() {
        let mut w = model(11, &[0.0, 1000.0]);
        for p in 0..w.lats.len() {
            let x = (p % w.nx) as f32;
            let y = (p / w.nx) as f32;
            w.lats[p] = 35.0 + y / 32.0 + x / 256.0 + x * y / 4096.0;
            let lon = 179.875 + x / 32.0 - y / 256.0 + x * y / 2048.0;
            w.lons[p] = if lon >= 180.0 { lon - 360.0 } else { lon };
        }
        let grid = Grid::new(&w).unwrap();
        let (x, y) = (7.75, 6.125);
        let lat = 35.0 + y / 32.0 + x / 256.0 + x * y / 4096.0;
        let lon = -180.125 + x / 32.0 - y / 256.0 + x * y / 2048.0;
        let (i, j) = grid.inverse(lat, lon).unwrap();
        near(i, x as f32);
        near(j, y as f32);
        assert!(grid.inverse(34.0, lon).is_none());
    }

    #[test]
    fn cardinal_beams_and_normalized_azimuth_average() {
        assert_eq!(std::mem::size_of::<RadarSuperOb>(), 48);
        let w = model(21, &[0.0, 6000.0, 12_000.0]);
        let f = frame(vec![sweep(
            Product::Velocity,
            30.0,
            &[1., 90., 180., 270., 359.],
            10_000.,
            &[0; 5],
        )]);
        let b = build_superobs_for_wrf(&[(0, &f)], &w, 4, false);
        assert_eq!(b.vel_count, 4);
        for o in &b.obs {
            let (x, y, z) = (o.beam_ux, o.beam_uy, o.beam_uz);
            near(x * x + y * y + z * z, 1.0);
            let c = 30f32.to_radians().cos();
            if o.iy > 11.0 {
                let h = c * 1f32.to_radians().cos();
                near(x, 0.0);
                near(y, h / h.hypot(0.5));
                near(z, 0.5 / h.hypot(0.5));
            } else {
                let (east, north) = if o.ix > 11.0 {
                    (c, 0.0)
                } else if o.ix < 9.0 {
                    (-c, 0.0)
                } else {
                    (0.0, -c)
                };
                near(x, east);
                near(y, north);
                near(z, 0.5);
            }
        }
    }

    #[test]
    fn opposing_beams_keep_scalar_echoes_without_a_false_doppler_direction() {
        let w = model(11, &[0., 1000.]);
        let f = frame(vec![
            sweep(Product::Reflectivity, 0., &[0., 180.], 5000., &[30, 44]),
            sweep(Product::Velocity, 0., &[0., 180.], 5000., &[-4, 4]),
        ]);
        let batch = build_superobs_for_wrf(&[(0, &f)], &w, 11, false);
        assert_eq!((batch.refl_count, batch.vel_count), (1, 0));
        assert_eq!(batch.obs[0].obs_val, 37.0);
        near(batch.obs[0].beam_uy, 1.0);
    }

    #[test]
    fn rotated_grid_winds_project_onto_earth_relative_beams() {
        let mut w = model(17, &[0.0, 1000.0]);
        for p in 0..w.lats.len() {
            // +i is north, +j is west, so (u, v) = (10, -4) gives
            // 4 m/s east and 10 m/s north.
            w.lats[p] = 35.0 + (p % w.nx) as f32 / 32.0 - 0.25;
            w.lons[p] = -97.0 - (p / w.nx) as f32 / 32.0 + 0.25;
        }
        let f = frame(vec![sweep(
            Product::Velocity,
            0.0,
            &[0.0, 90.0],
            10_000.,
            &[10, 4],
        )]);
        let batch = build_superobs_for_wrf(&[(0, &f)], &w, 1, false);
        assert_eq!(batch.vel_count, 2);
        for o in batch.obs {
            near(o.bg_val, 4.0 * o.beam_ux + 10.0 * o.beam_uy);
            near(o.innovation, 0.0);
        }
    }

    #[test]
    fn clear_air_requires_valid_coverage_and_spurious_background() {
        let mut w = model(145, &[0., 12_000.]);
        let mut weak = sweep(Product::Reflectivity, 0.5, &[0.], 10_000., &[4, 3, -2]);
        weak.gates[1] = 0;
        weak.gates[2] = 1;
        let f = frame(vec![
            weak,
            sweep(Product::Reflectivity, 0.5, &[0.], 9999., &[0]),
            sweep(Product::Reflectivity, 0.5, &[0.], 180_000., &[0]),
            sweep(Product::Reflectivity, 0.5, &[0.], 180_001., &[0]),
        ]);
        assert!(
            build_superobs_for_wrf(&[(0, &f)], &w, 0, false)
                .obs
                .is_empty()
        );
        let b = build_superobs_for_wrf(&[(0, &f)], &w, 0, true);
        assert_eq!((b.clear_air_count, b.refl_count, b.vel_count), (2, 0, 0));
        for o in b.obs {
            assert_eq!(
                (o.kind, o.obs_err_var, o.obs_val, o.innovation),
                (2, 9.0, 0.0, -32.0)
            );
        }
        assert_eq!((b.bg_refl_rms, b.bg_vel_rms), (32.0, 0.0));
        w.refl_dbz.fill(17.99);
        assert!(
            build_superobs_for_wrf(&[(0, &f)], &w, 1, true)
                .obs
                .is_empty()
        );
        w.refl_dbz.fill(18.0);
        assert_eq!(
            build_superobs_for_wrf(&[(0, &f)], &w, 1, true).clear_air_count,
            2
        );
    }

    #[test]
    fn gate_qc_precedes_averaging_and_reflectivity_is_bounded() {
        let mut w = model(145, &[0., 6000.]);
        w.refl_dbz.fill(-40.0);
        let mut refl = sweep(
            Product::Reflectivity,
            0.,
            &[0.],
            3750.,
            &[22, 60, 30, 40, 20],
        );
        refl.gates[2] = 0;
        refl.gates[3] = 1;
        let mut cc = sweep(
            Product::CorrelationCoefficient,
            0.,
            &[0.],
            3750.,
            &[99, 99, 99, 99, 40],
        );
        cc.scale = 0.01;
        cc.offset = -1.28;
        let f = frame(vec![
            refl,
            cc,
            sweep(Product::Velocity, 0., &[90.], 5000., &[45, 46, -26]),
            sweep(Product::Reflectivity, 0., &[0.], 230_000., &[5, 45]),
            sweep(Product::SpectrumWidth, 0., &[0.], 6000., &[10]),
        ]);
        let b = build_superobs_for_wrf(&[(1, &f)], &w, 145, true);
        // Earth curvature puts the 230 km echo above the half-level.
        assert_eq!((b.refl_count, b.vel_count), (2, 1));
        let r = b.obs.iter().find(|o| o.kind == 0 && o.iz < 0.5).unwrap();
        let far = b.obs.iter().find(|o| o.kind == 0 && o.iz > 0.5).unwrap();
        let v = b.obs.iter().find(|o| o.kind == 1).unwrap();
        assert_eq!((r.obs_val, r.bg_val, r.innovation), (60.0, -40.0, 55.0));
        assert_eq!((far.obs_val, far.innovation), (5.0, 45.0));
        assert_eq!((v.obs_val, v.bg_val, v.innovation), (45.0, 10.0, 35.0));
        near(b.bg_refl_rms, 2525f32.sqrt());
        near(b.bg_vel_rms, 35.0);
    }

    #[test]
    fn multi_radar_slots_and_cross_sector_reduction_are_reproducible() {
        let w = model(21, &[0., 2000.]);
        let mut az = vec![45.0; 64];
        az[32..].fill(46.0);
        let mut values = vec![30; 64];
        values[32..].fill(40);
        let a = frame(vec![
            sweep(Product::Reflectivity, 0.5, &az, 5000., &values),
            sweep(Product::Reflectivity, 1.0, &[45.], 5000., &[35]),
            sweep(Product::Velocity, 0.5, &[45.], 5000., &[7]),
        ]);
        let mut b = frame(vec![sweep(
            Product::Reflectivity,
            0.5,
            &[225.],
            5000.,
            &[52],
        )]);
        b.site_id = "KBBB".into();
        b.site_lat += 0.06;
        b.site_lon += 0.08;
        let frames = [(0, &a), (0, &b), (1, &a), (2, &b), (3, &a), (4, &b)];
        let build = || build_superobs_for_wrf(&frames, &w, 21, true);
        let batch = build();
        let serial = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(build);
        assert_eq!(batch.obs, serial.obs);
        assert_eq!(batch.radar_sites, ["KAAA", "KBBB"]);
        assert_eq!(
            (batch.refl_count, batch.vel_count, batch.clear_air_count),
            (5, 3, 0)
        );
        assert_eq!(batch.obs.iter().filter(|o| o.obs_val == 35.0).count(), 3);
        assert_eq!(batch.obs.iter().filter(|o| o.obs_val == 52.0).count(), 2);
        for (slot, expected) in [3, 2, 1, 2].into_iter().enumerate() {
            assert_eq!(
                batch
                    .obs
                    .iter()
                    .filter(|o| o.time_slot == slot as u32)
                    .count(),
                expected
            );
        }
    }

    #[test]
    fn out_of_domain_invalid_shapes_and_missing_winds() {
        let mut w = model(9, &[0., 500.]);
        let f = frame(vec![
            sweep(Product::Reflectivity, 0., &[0.], 5000., &[22]),
            sweep(Product::Reflectivity, 30., &[0.], 5000., &[33]),
            sweep(Product::Reflectivity, 0., &[0.], 100_000., &[44]),
            sweep(Product::Velocity, 0., &[0.], 5000., &[0]),
        ]);
        w.u_mps.clear();
        let b = build_superobs_for_wrf(&[(0, &f)], &w, 0, true);
        assert_eq!(b.obs.len(), 1);
        assert_eq!(b.obs[0].obs_val, 22.0);
        w.hgt_m.fill(400.);
        assert!(
            build_superobs_for_wrf(&[(0, &f)], &w, 1, true)
                .obs
                .is_empty()
        );
        w.hgt_m.clear();
        assert!(
            build_superobs_for_wrf(&[(0, &f)], &w, 1, true)
                .obs
                .is_empty()
        );
    }

    /// Run with release optimizations and --ignored --nocapture. Exclude
    /// synthetic input construction and keep wall-clock limits out of CI.
    #[test]
    #[ignore = "multi-volume throughput benchmark"]
    fn two_radar_four_slot_throughput() {
        let levels: Vec<_> = (0..41).map(|z| z as f32 * 500.0).collect();
        let w = model(171, &levels);
        let az: Vec<_> = (0..360).map(|i| i as f32).collect();
        let mut a = frame(Vec::new());
        for el in [
            0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8., 10., 12.5, 15.6, 19.5,
        ] {
            for (product, val) in [(Product::Reflectivity, 40), (Product::Velocity, 8)] {
                a.sweeps
                    .push(sweep(product, el, &az, 125., &vec![val; 360 * 640]));
            }
        }
        let mut b = a.clone();
        b.site_id = "KBBB".into();
        b.site_lon += 0.6;
        let frames = [(0, &a), (1, &b), (2, &a), (3, &b)];
        let start = std::time::Instant::now();
        let batch = build_superobs_for_wrf(&frames, &w, 3, true);
        let elapsed = start.elapsed();
        assert_eq!(batch.radar_sites.len(), 2);
        assert!(batch.refl_count > 0);
        assert_eq!(batch.refl_count, batch.vel_count);
        eprintln!(
            "{} gates to {} records in {elapsed:?} on {} threads",
            360 * 640 * a.sweeps.len() * frames.len(),
            batch.obs.len(),
            rayon::current_num_threads()
        );
    }
}
