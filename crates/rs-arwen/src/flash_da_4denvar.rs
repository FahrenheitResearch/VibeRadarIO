//! Stage 2 FlashDA. The trajectory is represented by borrowed WRF frames and
//! reproducible member coefficients. Only radar projections and local controls
//! need to survive between passes. All computation and storage are on the host.
//!
//! Build once with [build_compact_ensemble], then call [solve_4denvar] with
//! innovations relative to the background at each gate's own time.

use crate::wrfout_thermo::WrfFullState3D;
use rayon::prelude::*;
use std::time::Instant;

const MAX_K: usize = 24;
const SLOT_SECONDS: f32 = 300.0;
type Fields = [f32; 6]; // u, v, w, temperature, water vapor, reflectivity
type Control = [f32; MAX_K];

#[derive(Clone, Copy, Debug)]
pub struct FourDEnVarConfig {
    pub ensemble_size: usize,
    pub time_slots: usize,
    pub localization_h_cells: f32,
    pub localization_z_levels: f32,
    pub max_cg_iters: usize,
    /// Relative residual tolerance for each local normal equation.
    pub cg_tol: f32,
    /// Multiplicative inflation of the observation error variance R.
    pub obs_inflation: f32,
}

impl Default for FourDEnVarConfig {
    fn default() -> Self {
        Self {
            ensemble_size: 10,
            time_slots: 4,
            localization_h_cells: 18.0,
            localization_z_levels: 6.0,
            max_cg_iters: 25,
            cg_tol: 1e-3,
            obs_inflation: 1.05,
        }
    }
}

/// Fractional mass-grid coordinates. Velocity beams are unit vectors in the
/// native grid basis. Reflectivity and its innovation are in dBZ.
#[derive(Clone, Copy, Debug)]
pub struct FourDEnVarObs {
    pub ix: f32,
    pub iy: f32,
    pub iz: f32,
    pub time_slot: usize,
    pub innovation: f32,
    pub obs_err_var: f32,
    pub is_velocity: bool,
    pub beam_ux: f32,
    pub beam_uy: f32,
    pub beam_uz: f32,
}

/// One centered, sample-normalized member at one time in WRF `[z][y][x]` order.
#[derive(Clone, Debug)]
pub struct EnsemblePerturbation {
    pub du: Vec<f32>,
    pub dv: Vec<f32>,
    pub dw: Vec<f32>,
    pub dt: Vec<f32>,
    pub dqv: Vec<f32>,
    pub drefl: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct FourDEnVarResult {
    pub du: Vec<f32>,
    pub dv: Vec<f32>,
    pub dw: Vec<f32>,
    pub dt: Vec<f32>,
    pub dqv: Vec<f32>,
    pub drefl: Vec<f32>,
    /// Largest iteration count among the independent patch solves.
    pub iterations: u32,
    /// Sums of the localized patch objectives before and after optimization.
    pub initial_cost: f32,
    pub final_cost: f32,
    /// Unweighted gate RMS over the whole window, counting each gate once.
    pub bg_refl_rms: f32,
    pub an_refl_rms: f32,
    pub bg_vel_rms: f32,
    pub an_vel_rms: f32,
    /// Maximum over levels of prior sample standard deviation in dBZ.
    pub spread_refl_2d: Vec<f32>,
    pub elapsed_ms: f32,
}

/// Fifth-order Gaspari-Cohn correlation with half-support radius c.
pub fn gaspari_cohn(dist: f32, cutoff_c: f32) -> f32 {
    if dist == 0.0 {
        return 1.0;
    }
    if cutoff_c <= 0.0 {
        return 0.0;
    }
    let r = f64::from(dist.abs()) / f64::from(cutoff_c);
    if r <= 1.0 {
        (1.0 + r * r * (-5.0 / 3.0 + r * (5.0 / 8.0 + r * (0.5 - r / 4.0)))) as f32
    } else if r < 2.0 {
        // Factored to retain precision near the edge of support.
        ((2.0 - r).powi(4) * (2.0 * r * r + 4.0 * r - 1.0) / (24.0 * r)) as f32
    } else {
        0.0
    }
}

/// Lazy 4D ensemble. Storage beyond the caller's frames scales with K alone.
/// Members keep their identities through all slots, including extrapolated ones.
#[derive(Debug)]
pub struct CompactEnsemble<'a> {
    background: &'a WrfFullState3D,
    previous: &'a [WrfFullState3D],
    config: FourDEnVarConfig,
    modes: Vec<[f32; 9]>,
}

/// Frames are five minutes apart, oldest first, ending immediately before the
/// background. Missing early frames are extrapolated using frozen flow.
/// All six fields must be finite, on the same nonempty mass grid.
pub fn build_compact_ensemble<'a>(
    background: &'a WrfFullState3D,
    previous: Option<&'a [WrfFullState3D]>,
    mut config: FourDEnVarConfig,
) -> CompactEnsemble<'a> {
    config.ensemble_size = config.ensemble_size.clamp(4, MAX_K);
    config.time_slots = config.time_slots.max(1);
    for value in [
        config.localization_h_cells,
        config.localization_z_levels,
        config.obs_inflation,
    ] {
        assert!(value.is_finite() && value > 0.0);
    }
    assert!(config.cg_tol.is_finite() && config.cg_tol >= 0.0);
    let previous = previous.unwrap_or_default();
    let shape = (background.nx, background.ny, background.nz);
    let n = shape.0 * shape.1 * shape.2;
    assert!(n > 0 && background.dx_m.is_finite() && background.dx_m > 0.0);
    for frame in std::iter::once(background).chain(previous.iter().rev().take(config.time_slots)) {
        assert_eq!((frame.nx, frame.ny, frame.nz), shape);
        assert_eq!(frame.dx_m, background.dx_m);
        for field in [
            &frame.u_mps,
            &frame.v_mps,
            &frame.w_mps,
            &frame.t_k,
            &frame.qv_kgkg,
            &frame.refl_dbz,
        ] {
            assert_eq!(field.len(), n);
        }
    }

    // Nonconstant DCT columns have zero mean and unit sample variance after
    // scaling. For small ensembles, reuse frequencies across physical modes.
    let k = config.ensemble_size;
    let scale = (2.0 * (k - 1) as f32 / k as f32).sqrt();
    let modes = (0..k)
        .map(|member| {
            let phase = std::f32::consts::PI * (member as f32 + 0.5) / k as f32;
            std::array::from_fn(|j| scale * (phase * (1 + j % (k - 1)) as f32).cos())
        })
        .collect();
    CompactEnsemble {
        background,
        previous,
        config,
        modes,
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

/// Bilinear horizontal displacement with constant extension at the edges.
#[inline]
fn shifted(frame: &WrfFullState3D, x: f32, y: f32, z: usize) -> Fields {
    let x = x.clamp(0.0, (frame.nx - 1) as f32);
    let y = y.clamp(0.0, (frame.ny - 1) as f32);
    let (i, j) = (x as usize, y as usize);
    let (tx, ty) = (x - i as f32, y - j as f32);
    let p = (z * frame.ny + j) * frame.nx + i;
    let dx = usize::from(i + 1 < frame.nx);
    let dy = if j + 1 < frame.ny { frame.nx } else { 0 };
    let sample = |a: &[f32]| {
        lerp(
            lerp(a[p], a[p + dx], tx),
            lerp(a[p + dy], a[p + dy + dx], tx),
            ty,
        )
    };
    [
        sample(&frame.u_mps),
        sample(&frame.v_mps),
        sample(&frame.w_mps),
        sample(&frame.t_k),
        sample(&frame.qv_kgkg),
        sample(&frame.refl_dbz),
    ]
}

impl CompactEnsemble<'_> {
    pub fn config(&self) -> FourDEnVarConfig {
        self.config
    }

    /// Optional dense export for one member. The solver uses the same generator
    /// in grid-point order and never allocates a volume per member or slot.
    pub fn member_at(&self, slot: usize, member: usize) -> EnsemblePerturbation {
        assert!(slot < self.config.time_slots && member < self.modes.len());
        let bg = self.background;
        let n = bg.nx * bg.ny * bg.nz;
        let mut out = EnsemblePerturbation {
            du: vec![0.0; n],
            dv: vec![0.0; n],
            dw: vec![0.0; n],
            dt: vec![0.0; n],
            dqv: vec![0.0; n],
            drefl: vec![0.0; n],
        };
        (
            &mut out.du,
            &mut out.dv,
            &mut out.dw,
            &mut out.dt,
            &mut out.dqv,
            &mut out.drefl,
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (u, v, w, t, q, r))| {
                let mut points = [[0.0; 6]; MAX_K];
                self.point(
                    slot,
                    i % bg.nx,
                    i / bg.nx % bg.ny,
                    i / (bg.nx * bg.ny),
                    &mut points,
                );
                [*u, *v, *w, *t, *q, *r] = points[member];
            });
        out
    }

    fn frame(&self, lag: usize) -> &WrfFullState3D {
        if lag == 0 {
            self.background
        } else {
            &self.previous[self.previous.len() - lag]
        }
    }

    /// Simultaneously evaluate all six fields to share advection, centering
    /// and mode calculations across the observation and analysis operators.
    fn point(&self, slot: usize, i: usize, j: usize, z: usize, out: &mut [Fields; MAX_K]) {
        let lag = self.config.time_slots - 1 - slot;
        let known = lag.min(self.previous.len());
        let frame = self.frame(known);
        let index = (z * frame.ny + j) * frame.nx + i;
        let cells = SLOT_SECONDS / frame.dx_m;
        let (u, v) = (frame.u_mps[index], frame.v_mps[index]);
        let missing = (lag - known) as f32;
        let x = i as f32 + missing * cells * u;
        let y = j as f32 + missing * cells * v;
        let base = shifted(frame, x, y, z);
        // Estimate the material tendency after removing a slot of translation.
        let old = if known < self.previous.len() {
            shifted(self.frame(known + 1), x - cells * u, y - cells * v, z)
        } else {
            base
        };
        let tendency: Fields = std::array::from_fn(|a| base[a] - old[a]);
        // A timing displacement along the local steering wind and an
        // independent cross-stream error. Limit shifts on fine grids.
        let shift =
            ((0.25 + 0.04 * lag as f32) * cells).min(3.0 / (u * u + v * v).sqrt().max(0.01));
        let (sx, sy) = (shift * u, shift * v);
        let height = z as f32;
        let (s, c) = (0.11 * x + 0.07 * y + 0.17 * height + 0.12 * lag as f32).sin_cos();
        let small = (0.28 * x - 0.21 * y + 0.36 * height - 0.2 * lag as f32).sin();
        let echo = ((base[5] + 20.0) / 50.0).clamp(0.1, 1.0);
        let k = self.modes.len();
        let mut mean = [0.0; 6];
        for (point, &[along, across, east, north, lift, heat, wave1, wave2, growth]) in
            out.iter_mut().zip(&self.modes)
        {
            // A wind error also displaces the echo, even in calm conditions.
            let dx = sx * along - 0.6 * sy * across - 0.35 * east;
            let dy = sy * along + 0.6 * sx * across - 0.35 * north;
            let displaced = shifted(frame, x + dx, y + dy, z);
            let conv = echo * (growth + 0.35 * small * lift);
            // Coupled updraft, moistening and echo intensification, plus a
            // rotating mesoscale horizontal wind mode. Units are SI and dBZ.
            let mode = [
                1.6 * east + 0.8 * (c * wave1 - s * wave2),
                1.6 * north + 0.8 * (s * wave1 + c * wave2),
                0.65 * lift + 0.45 * conv,
                0.7 * heat + 0.25 * conv,
                0.00035 * heat + 0.00025 * conv,
                4.0 * conv,
            ];
            for a in 0..6 {
                point[a] = displaced[a] - base[a] - 0.25 * along * tendency[a] + mode[a];
                mean[a] += point[a];
            }
        }
        for m in &mut mean {
            *m /= k as f32;
        }
        let norm = 1.0 / ((k - 1) as f32).sqrt();
        for point in &mut out[..k] {
            for a in 0..6 {
                point[a] = (point[a] - mean[a]) * norm;
            }
        }
    }
}

impl FourDEnVarObs {
    fn valid(&self, ensemble: &CompactEnsemble<'_>) -> bool {
        let bg = ensemble.background;
        self.time_slot < ensemble.config.time_slots
            && (0.0..=(bg.nx - 1) as f32).contains(&self.ix)
            && (0.0..=(bg.ny - 1) as f32).contains(&self.iy)
            && (0.0..=(bg.nz - 1) as f32).contains(&self.iz)
            && self.innovation.is_finite()
            && self.obs_err_var.is_finite()
            && self.obs_err_var > 0.0
            && (!self.is_velocity
                || (self.beam_ux.is_finite()
                    && self.beam_uy.is_finite()
                    && self.beam_uz.is_finite()
                    && (self.beam_ux != 0.0 || self.beam_uy != 0.0 || self.beam_uz != 0.0)))
    }

    fn project(&self, a: &Fields) -> f32 {
        if self.is_velocity {
            self.beam_ux * a[0] + self.beam_uy * a[1] + self.beam_uz * a[2]
        } else {
            a[5]
        }
    }

    /// Apply the same trilinear stencil to X and to the reconstructed fields.
    fn corners(&self, mut visit: impl FnMut(usize, usize, usize, f32)) {
        let axis = |x: f32| {
            let i = x as usize;
            let t = x - i as f32;
            [(i, 1.0 - t), (i + 1, t)]
        };
        for (z, wz) in axis(self.iz) {
            for (y, wy) in axis(self.iy) {
                for (x, wx) in axis(self.ix) {
                    let weight = wz * wy * wx;
                    if weight > 0.0 {
                        visit(x, y, z, weight);
                    }
                }
            }
        }
    }
}

struct Projected<'a> {
    obs: &'a FourDEnVarObs,
    y: Control,
}

fn project_gate<'a>(ensemble: &CompactEnsemble<'_>, obs: &'a FourDEnVarObs) -> Projected<'a> {
    let mut points = [[0.0; 6]; MAX_K];
    let mut y = [0.0; MAX_K];
    obs.corners(|ix, iy, iz, weight| {
        ensemble.point(obs.time_slot, ix, iy, iz, &mut points);
        for (a, point) in y.iter_mut().zip(&points[..ensemble.modes.len()]) {
            *a += weight * obs.project(point);
        }
    });
    Projected { obs, y }
}

#[derive(Clone, Copy)]
struct Blend {
    lo: usize,
    hi: usize,
    fraction: f32,
}

struct Axis {
    last: usize,
    stride: usize,
    count: usize,
    blend: Vec<Blend>,
}

impl Axis {
    fn new(len: usize, radius: f32, max_stride: usize) -> Self {
        let last = len - 1;
        let stride = (radius as usize).clamp(1, max_stride);
        let count = last.div_ceil(stride) + 1;
        let blend = (0..len)
            .map(|i| {
                let lo = i / stride;
                let hi = (lo + 1).min(count - 1);
                let left = lo * stride;
                let right = (hi * stride).min(last);
                // Two normalized GC tapers per axis give a C1 partition of
                // unity, also in the shortened interval next to the boundary.
                let radius = 0.5 * (right - left) as f32;
                let a = gaspari_cohn((i - left) as f32, radius);
                let b = gaspari_cohn((right - i) as f32, radius);
                Blend {
                    lo,
                    hi,
                    fraction: if lo == hi { 0.0 } else { b / (a + b) },
                }
            })
            .collect();
        Self {
            last,
            stride,
            count,
            blend,
        }
    }

    fn center(&self, node: usize) -> f32 {
        (node * self.stride).min(self.last) as f32
    }

    fn nearby(&self, center: f32, radius: f32) -> std::ops::RangeInclusive<usize> {
        let lo = (center - 2.0 * radius).max(0.0) as usize / self.stride;
        let hi = ((center + 2.0 * radius) as usize).min(self.last) / self.stride;
        lo..=hi
    }
}

struct Grid {
    x: Axis,
    y: Axis,
    z: Axis,
}

impl Grid {
    fn new(ensemble: &CompactEnsemble<'_>) -> Self {
        let bg = ensemble.background;
        let cfg = ensemble.config;
        Self {
            x: Axis::new(bg.nx, cfg.localization_h_cells, 16),
            y: Axis::new(bg.ny, cfg.localization_h_cells, 16),
            z: Axis::new(bg.nz, cfg.localization_z_levels, 6),
        }
    }

    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.y.count + y) * self.x.count + x
    }

    fn bin(&self, obs: &FourDEnVarObs) -> usize {
        self.index(
            obs.ix as usize / self.x.stride,
            obs.iy as usize / self.y.stride,
            obs.iz as usize / self.z.stride,
        )
    }

    fn control(&self, patches: &[Patch], x: usize, y: usize, z: usize, k: usize) -> Control {
        let bx = self.x.blend[x];
        let by = self.y.blend[y];
        let bz = self.z.blend[z];
        let row = |j, l| {
            (
                &patches[self.index(bx.lo, j, l)].w,
                &patches[self.index(bx.hi, j, l)].w,
            )
        };
        let (a, b) = row(by.lo, bz.lo);
        let (c, d) = row(by.hi, bz.lo);
        let (e, f) = row(by.lo, bz.hi);
        let (g, h) = row(by.hi, bz.hi);
        let mut w = [0.0; MAX_K];
        for m in 0..k {
            let lower = lerp(
                lerp(a[m], b[m], bx.fraction),
                lerp(c[m], d[m], bx.fraction),
                by.fraction,
            );
            let upper = lerp(
                lerp(e[m], f[m], bx.fraction),
                lerp(g[m], h[m], bx.fraction),
                by.fraction,
            );
            w[m] = lerp(lower, upper, bz.fraction);
        }
        w
    }
}

#[derive(Default)]
struct Patch {
    w: Control,
    iterations: u32,
    initial: f64,
    final_cost: f64,
}

type Vector = [f64; MAX_K];
type Matrix = [Vector; MAX_K];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn multiply(a: &Matrix, x: &Vector, k: usize) -> Vector {
    let mut ax = [0.0; MAX_K];
    for i in 0..k {
        ax[i] = dot(&a[i][..k], x);
    }
    ax
}

/// Jacobi-preconditioned CG with zero initial control. The prior I makes A
/// strictly positive definite even with redundant or centered ensemble columns.
fn pcg(a: &Matrix, b: Vector, d2: f64, cfg: FourDEnVarConfig) -> Patch {
    let k = cfg.ensemble_size;
    let mut x = [0.0; MAX_K];
    let mut r = b;
    let mut z = [0.0; MAX_K];
    for i in 0..k {
        z[i] = r[i] / a[i][i];
    }
    let mut p = z;
    let mut rz = dot(&r[..k], &z);
    let stop = f64::from(cfg.cg_tol).powi(2) * dot(&b[..k], &b);
    let mut iterations = 0;
    while iterations < cfg.max_cg_iters && rz > 0.0 && dot(&r[..k], &r) > stop {
        let ap = multiply(a, &p, k);
        let curvature = dot(&p[..k], &ap);
        if curvature <= 0.0 || !curvature.is_finite() {
            break;
        }
        let alpha = rz / curvature;
        for i in 0..k {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = r[i] / a[i][i];
        }
        let next = dot(&r[..k], &z);
        let beta = next / rz;
        for i in 0..k {
            p[i] = z[i] + beta * p[i];
        }
        rz = next;
        iterations += 1;
    }

    // Evaluate J at the actual f32 control using the same sufficient statistics.
    let w = x.map(|v| v as f32);
    let x = w.map(f64::from);
    let final_cost = 0.5 * (d2 - 2.0 * dot(&x[..k], &b) + dot(&x[..k], &multiply(a, &x, k)));
    Patch {
        w,
        iterations: iterations as u32,
        initial: 0.5 * d2,
        final_cost,
    }
}

fn solve_patch(
    index: usize,
    grid: &Grid,
    bins: &[Vec<Projected<'_>>],
    cfg: FourDEnVarConfig,
) -> Patch {
    let k = cfg.ensemble_size;
    let cx = grid.x.center(index % grid.x.count);
    let cy = grid.y.center(index / grid.x.count % grid.y.count);
    let cz = grid.z.center(index / (grid.x.count * grid.y.count));
    let h = cfg.localization_h_cells;
    let v = cfg.localization_z_levels;
    let mut a = [[0.0; MAX_K]; MAX_K];
    let mut b = [0.0; MAX_K];
    let mut d2 = 0.0;
    for iz in grid.z.nearby(cz, v) {
        for iy in grid.y.nearby(cy, h) {
            for ix in grid.x.nearby(cx, h) {
                for gate in &bins[grid.index(ix, iy, iz)] {
                    let obs = gate.obs;
                    let dx = (obs.ix - cx) / h;
                    let dy = (obs.iy - cy) / h;
                    let dz = (obs.iz - cz) / v;
                    let radius2 = dx * dx + dy * dy + dz * dz;
                    if radius2 >= 4.0 {
                        continue;
                    }
                    let precision = f64::from(gaspari_cohn(radius2.sqrt(), 1.0))
                        / (f64::from(obs.obs_err_var) * f64::from(cfg.obs_inflation));
                    let d = f64::from(obs.innovation);
                    d2 += precision * d * d;
                    for i in 0..k {
                        let yi = precision * f64::from(gate.y[i]);
                        b[i] += yi * d;
                        for (entry, &yj) in a[i][..=i].iter_mut().zip(&gate.y) {
                            *entry += yi * f64::from(yj);
                        }
                    }
                }
            }
        }
    }
    if d2 == 0.0 {
        return Patch::default();
    }
    for i in 0..k {
        let (above, rest) = a.split_at_mut(i);
        let row = &mut rest[0];
        row[i] += 1.0;
        for (other, &entry) in above.iter_mut().zip(&row[..i]) {
            other[i] = entry;
        }
    }
    pcg(&a, b, d2, cfg)
}

/// X_t w, with the partition of unity applied to the controls before
/// multiplication. This is equivalent to blending the patch increments.
fn reconstruct(
    ensemble: &CompactEnsemble<'_>,
    grid: &Grid,
    patches: &[Patch],
    slot: usize,
    [x, y, z]: [usize; 3],
) -> (Fields, f32) {
    let k = ensemble.modes.len();
    let w = grid.control(patches, x, y, z, k);
    let mut points = [[0.0; 6]; MAX_K];
    ensemble.point(slot, x, y, z, &mut points);
    let mut increment = [0.0; 6];
    let mut variance = 0.0;
    for (point, weight) in points[..k].iter().zip(w) {
        for a in 0..6 {
            increment[a] += weight * point[a];
        }
        // The sample denominator is already in the perturbations.
        variance += point[5] * point[5];
    }
    (increment, variance)
}

#[derive(Default, Clone, Copy)]
struct Errors {
    background: f64,
    analysis: f64,
    count: usize,
}

impl Errors {
    fn rms(self) -> (f32, f32) {
        let n = self.count.max(1) as f64;
        (
            (self.background / n).sqrt() as f32,
            (self.analysis / n).sqrt() as f32,
        )
    }
}

fn diagnostics(
    ensemble: &CompactEnsemble<'_>,
    grid: &Grid,
    patches: &[Patch],
    bins: &[Vec<Projected<'_>>],
    result: &FourDEnVarResult,
) -> [Errors; 2] {
    let bg = ensemble.background;
    let current = ensemble.config.time_slots - 1;
    bins.par_iter()
        .map(|bin| {
            let mut errors = [Errors::default(); 2];
            for gate in bin {
                let obs = gate.obs;
                let mut change = 0.0;
                // H of the blended analysis: the eight corners generally have
                // different controls. A single dot product at the gate is inexact.
                obs.corners(|x, y, z, weight| {
                    let fields = if obs.time_slot == current {
                        let i = (z * bg.ny + y) * bg.nx + x;
                        [
                            result.du[i],
                            result.dv[i],
                            result.dw[i],
                            result.dt[i],
                            result.dqv[i],
                            result.drefl[i],
                        ]
                    } else {
                        reconstruct(ensemble, grid, patches, obs.time_slot, [x, y, z]).0
                    };
                    change += f64::from(weight) * f64::from(obs.project(&fields));
                });
                let d = f64::from(obs.innovation);
                let err = &mut errors[usize::from(obs.is_velocity)];
                err.background += d * d;
                err.analysis += (d - change).powi(2);
                err.count += 1;
            }
            errors
        })
        .reduce(
            || [Errors::default(); 2],
            |mut total, local| {
                for (sum, part) in total.iter_mut().zip(local) {
                    sum.background += part.background;
                    sum.analysis += part.analysis;
                    sum.count += part.count;
                }
                total
            },
        )
}

/// Minimize 1/2 (w'w + sum L (Yw - d)^2 / (inflation R)) independently at
/// each patch center with one shared control across all time slots. Gate rows
/// are trilinear samples of X_t, projected onto the beam for radial velocity.
/// Out-of-window, off-grid, nonfinite or invalid-variance gates are ignored.
/// The returned fields are increments at the last slot. RMS includes all slots.
///
/// Workspace is linear in gate count and grid size. At 300 x 300 x 49 the
/// output and temporary spread volume together occupy about 124 MB. There is
/// one projected row per valid gate and one small normal matrix per worker.
pub fn solve_4denvar(
    ensemble: &CompactEnsemble<'_>,
    observations: &[FourDEnVarObs],
) -> FourDEnVarResult {
    let start = Instant::now();
    let cfg = ensemble.config;
    let grid = Grid::new(ensemble);
    let count = grid.x.count * grid.y.count * grid.z.count;
    let mut bins: Vec<Vec<Projected<'_>>> = (0..count).map(|_| Vec::new()).collect();
    for obs in observations.iter().filter(|obs| obs.valid(ensemble)) {
        bins[grid.bin(obs)].push(Projected {
            obs,
            y: [0.0; MAX_K],
        });
    }
    bins.par_iter_mut().flatten().for_each(|gate| {
        *gate = project_gate(ensemble, gate.obs);
    });
    let patches: Vec<_> = (0..count)
        .into_par_iter()
        .map(|i| solve_patch(i, &grid, &bins, cfg))
        .collect();
    let bg = ensemble.background;
    let plane = bg.nx * bg.ny;
    let n = plane * bg.nz;
    let mut result = FourDEnVarResult {
        du: vec![0.0; n],
        dv: vec![0.0; n],
        dw: vec![0.0; n],
        dt: vec![0.0; n],
        dqv: vec![0.0; n],
        drefl: vec![0.0; n],
        iterations: patches.iter().map(|p| p.iterations).max().unwrap_or(0),
        initial_cost: patches.iter().map(|p| p.initial).sum::<f64>() as f32,
        final_cost: patches.iter().map(|p| p.final_cost).sum::<f64>() as f32,
        spread_refl_2d: vec![0.0; plane],
        ..Default::default()
    };
    let mut variance = vec![0.0; n];
    (
        result.du.par_chunks_mut(bg.nx),
        result.dv.par_chunks_mut(bg.nx),
        result.dw.par_chunks_mut(bg.nx),
        result.dt.par_chunks_mut(bg.nx),
        result.dqv.par_chunks_mut(bg.nx),
        result.drefl.par_chunks_mut(bg.nx),
        variance.par_chunks_mut(bg.nx),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(row, (u, v, w, t, q, r, s))| {
            let y = row % bg.ny;
            let z = row / bg.ny;
            for x in 0..bg.nx {
                let (fields, var) =
                    reconstruct(ensemble, &grid, &patches, cfg.time_slots - 1, [x, y, z]);
                [u[x], v[x], w[x], t[x], q[x], r[x]] = fields;
                s[x] = var;
            }
        });
    result
        .spread_refl_2d
        .par_chunks_mut(bg.nx)
        .enumerate()
        .for_each(|(j, row)| {
            for level in variance.chunks_exact(plane) {
                for (maximum, &var) in row.iter_mut().zip(&level[j * bg.nx..]) {
                    *maximum = maximum.max(var);
                }
            }
            for value in row {
                *value = value.sqrt();
            }
        });
    let [refl, vel] = diagnostics(ensemble, &grid, &patches, &bins, &result);
    (result.bg_refl_rms, result.an_refl_rms) = refl.rms();
    (result.bg_vel_rms, result.an_vel_rms) = vel.rms();
    result.elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn storm(nx: usize, ny: usize, nz: usize, lag: usize) -> WrfFullState3D {
        let n = nx * ny * nz;
        let mut frame = WrfFullState3D {
            nx,
            ny,
            nz,
            dx_m: 1000.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![],
            lons: vec![],
            hgt_m: vec![],
            t2_k: vec![],
            q2_kgkg: vec![],
            psfc_pa: vec![],
            u10_mps: vec![],
            v10_mps: vec![],
            z_agl_m: vec![],
            p_pa: vec![],
            t_k: Vec::with_capacity(n),
            qv_kgkg: Vec::with_capacity(n),
            qr_kgkg: vec![0.0; n],
            qg_kgkg: vec![0.0; n],
            qh_kgkg: vec![0.0; n],
            u_mps: Vec::with_capacity(n),
            v_mps: Vec::with_capacity(n),
            w_mps: Vec::with_capacity(n),
            refl_dbz: Vec::with_capacity(n),
            zdr_db: None,
            cc: None,
        };
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let dx = x as f32 - 0.5 * nx as f32 + 3.0 * lag as f32;
                    let dy = y as f32 - 0.5 * ny as f32 + 1.2 * lag as f32;
                    let dz = z as f32 - 0.4 * nz as f32;
                    let core = (-0.006 * (dx * dx + dy * dy) - 0.04 * dz * dz).exp();
                    frame.u_mps.push(10.0 - 0.4 * dy * core);
                    frame.v_mps.push(4.0 + 0.4 * dx * core);
                    frame.w_mps.push(8.0 * core);
                    frame.t_k.push(299.0 - 3.0 * z as f32 + 2.0 * core);
                    frame.qv_kgkg.push(0.01 + 0.002 * core);
                    frame.refl_dbz.push(5.0 + (48.0 - lag as f32) * core);
                }
            }
        }
        frame
    }

    fn gate(ix: f32, iy: f32, iz: f32, time_slot: usize, is_velocity: bool) -> FourDEnVarObs {
        let (s, c) = (ix * 0.08 + iy * 0.03).sin_cos();
        let (beam_ux, beam_uy, beam_uz) = (0.96 * c, 0.96 * s, 0.28);
        FourDEnVarObs {
            ix,
            iy,
            iz,
            time_slot,
            is_velocity,
            beam_ux,
            beam_uy,
            beam_uz,
            innovation: if is_velocity {
                1.4 * beam_ux - 0.8 * beam_uy + 0.3 * beam_uz
            } else {
                3.0
            },
            obs_err_var: if is_velocity { 1.0 } else { 4.0 },
        }
    }

    #[test]
    fn gaspari_cohn_support_and_monotonicity() {
        for c in [0.25, 1.0, 6.0, 18.0] {
            assert_eq!(gaspari_cohn(0.0, c), 1.0);
            assert_eq!(gaspari_cohn(c, c), 5.0 / 24.0);
            assert_eq!(gaspari_cohn(2.0 * c, c), 0.0);
            assert_eq!(gaspari_cohn(3.0 * c, c), 0.0);
            let mut prev = 1.0;
            for i in 1..=8192 {
                let d = c * i as f32 / 4096.0;
                let rho = gaspari_cohn(d, c);
                assert!((0.0..=prev).contains(&rho));
                assert_eq!(rho, gaspari_cohn(-d, c));
                prev = rho;
            }
        }
    }

    #[test]
    fn centered_members_spread_and_time_dependence() {
        let bg = storm(7, 5, 3, 0);
        let prev = [storm(7, 5, 3, 1)];
        for (requested, k) in [(0, 4), (10, 10), (32, 24)] {
            let cfg = FourDEnVarConfig {
                ensemble_size: requested,
                ..Default::default()
            };
            let ens = build_compact_ensemble(&bg, Some(&prev), cfg);
            assert_eq!(ens.config().ensemble_size, k);
            let mut sums = vec![[0.0_f32; 6]; 105];
            let mut variance = vec![0.0; 105];
            for m in 0..k {
                let member = ens.member_at(3, m);
                for (i, sum) in sums.iter_mut().enumerate() {
                    let a = [
                        member.du[i],
                        member.dv[i],
                        member.dw[i],
                        member.dt[i],
                        member.dqv[i],
                        member.drefl[i],
                    ];
                    for j in 0..6 {
                        sum[j] += a[j];
                    }
                    variance[i] += a[5] * a[5];
                }
            }
            assert!(sums.iter().flatten().all(|v| v.abs() < 1e-5));
            let result = solve_4denvar(&ens, &[]);
            assert_eq!(result.iterations, 0);
            assert!(result.du.iter().all(|&x| x == 0.0));
            for (i, &spread) in result.spread_refl_2d.iter().enumerate() {
                let expected = variance[i..]
                    .iter()
                    .step_by(35)
                    .copied()
                    .fold(0.0, f32::max)
                    .sqrt();
                assert!((spread - expected).abs() < 1e-5 && spread > 0.0);
            }
            let extrapolated = build_compact_ensemble(&bg, None, cfg);
            assert_ne!(
                ens.member_at(2, 0).drefl,
                extrapolated.member_at(2, 0).drefl
            );
            assert_ne!(ens.member_at(0, 0).du, ens.member_at(3, 0).du);
        }
    }

    #[test]
    fn single_gate_matches_analytic_cross_time_covariance() {
        let bg = storm(1, 1, 1, 0);
        let prev = [storm(1, 1, 1, 1)];
        let cfg = FourDEnVarConfig {
            cg_tol: 1e-7,
            ..Default::default()
        };
        let ensemble = build_compact_ensemble(&bg, Some(&prev), cfg);
        let obs = gate(0.0, 0.0, 0.0, 2, false);
        let mut variance = 0.0;
        let mut cross = 0.0;
        for m in 0..cfg.ensemble_size {
            let earlier = ensemble.member_at(2, m).drefl[0];
            let now = ensemble.member_at(3, m).drefl[0];
            variance += earlier * earlier;
            cross += earlier * now;
        }
        let r = obs.obs_err_var * cfg.obs_inflation;
        let gain = obs.innovation / (r + variance);
        let result = solve_4denvar(&ensemble, &[obs]);
        assert!((result.initial_cost - 0.5 * obs.innovation.powi(2) / r).abs() < 1e-5);
        assert!((result.final_cost - 0.5 * obs.innovation * gain).abs() < 1e-5);
        assert!((result.drefl[0] - cross * gain).abs() < 1e-5);
        assert!((result.an_refl_rms - r * gain).abs() < 1e-5);
    }

    #[test]
    fn four_slot_storm_reduces_cost_and_both_innovations() {
        let bg = storm(49, 37, 9, 0);
        let history = [
            storm(49, 37, 9, 3),
            storm(49, 37, 9, 2),
            storm(49, 37, 9, 1),
        ];
        let ensemble = build_compact_ensemble(&bg, Some(&history), Default::default());
        let mut obs = Vec::new();
        for slot in 0..4 {
            for z in [1.5, 4.0, 6.25] {
                for y in (3..36).step_by(5) {
                    for x in (2..48).step_by(4) {
                        for velocity in [true, false] {
                            obs.push(gate(x as f32 + 0.25, y as f32 + 0.5, z, slot, velocity));
                        }
                    }
                }
            }
        }
        let r = solve_4denvar(&ensemble, &obs);
        assert!((1..=25).contains(&r.iterations));
        assert!(r.final_cost > 0.0 && r.final_cost < r.initial_cost);
        assert!(r.an_refl_rms < r.bg_refl_rms);
        assert!(r.an_vel_rms < r.bg_vel_rms);
        for field in [&r.du, &r.dv, &r.dw, &r.dt, &r.dqv, &r.drefl] {
            assert_eq!(field.len(), 49 * 37 * 9);
            assert!(field.iter().all(|x| x.is_finite()));
            assert!(field.iter().any(|x| x.abs() > 1e-7));
        }
        eprintln!(
            "cost {} -> {}, dBZ RMS {} -> {}, velocity RMS {} -> {}",
            r.initial_cost, r.final_cost, r.bg_refl_rms, r.an_refl_rms, r.bg_vel_rms, r.an_vel_rms
        );
    }

    #[test]
    fn fractional_gate_rms_uses_returned_fields_and_skips_bad_data() {
        let bg = storm(35, 13, 4, 0);
        let ensemble = build_compact_ensemble(&bg, None, Default::default());
        let obs = gate(15.5, 6.5, 1.5, 3, true);
        let bad = [
            FourDEnVarObs {
                time_slot: 4,
                ..obs
            },
            FourDEnVarObs { ix: -1.0, ..obs },
            FourDEnVarObs {
                obs_err_var: 0.0,
                ..obs
            },
            FourDEnVarObs {
                innovation: f32::NAN,
                ..obs
            },
            FourDEnVarObs {
                beam_uz: f32::INFINITY,
                ..obs
            },
        ];
        let mut gates = vec![obs];
        gates.extend(bad);
        let r = solve_4denvar(&ensemble, &gates);
        let mut projection = 0.0;
        for z in 1..=2 {
            for y in 6..=7 {
                for x in 15..=16 {
                    let i = (z * 13 + y) * 35 + x;
                    projection +=
                        (r.du[i] * obs.beam_ux + r.dv[i] * obs.beam_uy + r.dw[i] * obs.beam_uz)
                            / 8.0;
                }
            }
        }
        assert_eq!(r.bg_vel_rms, obs.innovation.abs());
        assert!((r.an_vel_rms - (obs.innovation - projection).abs()).abs() < 1e-6);
        assert_eq!(
            r.initial_cost,
            solve_4denvar(&ensemble, &[obs]).initial_cost
        );
    }

    #[test]
    fn anisotropic_localization_and_iteration_limit() {
        let bg = storm(33, 1, 13, 0);
        let cfg = FourDEnVarConfig {
            localization_h_cells: 16.0,
            localization_z_levels: 6.0,
            ..Default::default()
        };
        let obs = gate(0.0, 0.0, 0.0, 3, false);
        let ensemble = build_compact_ensemble(&bg, None, cfg);
        let r = solve_4denvar(&ensemble, &[obs]);
        // Only four centers in the 3 x 1 x 3 lattice are inside support.
        let sum = 1.0 + 2.0 * (5.0 / 24.0) + gaspari_cohn(2.0_f32.sqrt(), 1.0);
        let initial = 0.5 * obs.innovation.powi(2) * sum / (obs.obs_err_var * cfg.obs_inflation);
        assert!((r.initial_cost - initial).abs() < 1e-6);
        assert!(r.drefl[0] > 0.0);
        assert_eq!(r.drefl[32], 0.0);
        assert_eq!(r.drefl[12 * 33], 0.0);

        let disabled = FourDEnVarConfig {
            max_cg_iters: 0,
            ..cfg
        };
        let zero = solve_4denvar(&build_compact_ensemble(&bg, None, disabled), &[obs]);
        assert_eq!(zero.iterations, 0);
        assert_eq!(zero.initial_cost, zero.final_cost);
        assert_eq!(zero.bg_refl_rms, zero.an_refl_rms);
        assert!(zero.drefl.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn continuous_partition_across_patch_boundaries() {
        let bg = storm(49, 34, 13, 0);
        let ensemble = build_compact_ensemble(&bg, None, Default::default());
        let grid = Grid::new(&ensemble);
        let count = grid.x.count * grid.y.count * grid.z.count;
        let patches: Vec<_> = (0..count)
            .map(|i| {
                let mut patch = Patch::default();
                patch.w[0] = (i % grid.x.count) as f32;
                patch.w[1] = 1.0;
                patch
            })
            .collect();
        let value = |x| grid.control(&patches, x, 33, 12, 2);
        for x in 0..49 {
            assert_eq!(value(x)[1], 1.0);
            if x > 0 {
                assert!(value(x)[0] >= value(x - 1)[0]);
            }
        }
        for edge in [16, 32] {
            let center = value(edge)[0];
            assert_eq!(center, (edge / 16) as f32);
            assert!((value(edge - 1)[0] - center).abs() < 0.001);
            assert!((value(edge + 1)[0] - center).abs() < 0.001);
        }
    }

    #[test]
    #[ignore = "full grid throughput benchmark, run in release mode"]
    fn benchmark_300x300x49() {
        let bg = storm(300, 300, 49, 0);
        let mut seed = 17_u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        };
        let obs: Vec<_> = (0..100_000)
            .map(|i| {
                gate(
                    299.0 * random(),
                    299.0 * random(),
                    48.0 * random(),
                    i % 4,
                    i % 8 < 4,
                )
            })
            .collect();
        let start = Instant::now();
        let ensemble = build_compact_ensemble(&bg, None, Default::default());
        let r = solve_4denvar(&ensemble, &obs);
        eprintln!(
            "300x300x49, K=10, 4 slots, {} gates, {} threads: {:.1} ms solve, {:?} including build",
            obs.len(),
            rayon::current_num_threads(),
            r.elapsed_ms,
            start.elapsed()
        );
        assert!(r.final_cost < r.initial_cost);
        assert_eq!(r.spread_refl_2d.len(), 90_000);
    }
}
