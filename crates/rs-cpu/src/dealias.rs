use std::collections::{HashMap, VecDeque};

use rayon::prelude::*;
use rs_core::{CompactSweep, Product};

const MAX_AZ_LINK_DEG: f32 = 3.0;
const MAX_FOLD: i32 = 3;

struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
    /// `rel_fold[x] = fold[x] - fold[parent[x]]`
    rel_fold: Vec<i32>,
}

impl UnionFind {
    fn new(sizes: &[u32]) -> Self {
        let n = sizes.len();
        Self {
            parent: (0..n as u32).collect(),
            size: sizes.to_vec(),
            rel_fold: vec![0; n],
        }
    }

    /// Returns `(root, fold[x] - fold[root])` with path compression.
    fn find(&mut self, x: usize) -> (usize, i32) {
        let mut path = Vec::new();
        let mut cur = x;
        while self.parent[cur] as usize != cur {
            path.push(cur);
            cur = self.parent[cur] as usize;
        }
        let root = cur;
        let mut acc = 0i32;
        for node in path.into_iter().rev() {
            acc += self.rel_fold[node];
            self.parent[node] = root as u32;
            self.rel_fold[node] = acc;
        }
        (root, acc)
    }

    /// Enforce `fold[hi] - fold[lo] = k` if `lo` and `hi` are not yet in the same component.
    fn unite(&mut self, lo: usize, hi: usize, k: i32) {
        let (r_lo, off_lo) = self.find(lo);
        let (r_hi, off_hi) = self.find(hi);
        if r_lo == r_hi {
            return;
        }
        let diff_roots = k + off_lo - off_hi; // desired fold[r_hi] - fold[r_lo]
        if self.size[r_lo] >= self.size[r_hi] {
            self.parent[r_hi] = r_lo as u32;
            self.rel_fold[r_hi] = diff_roots;
            self.size[r_lo] = self.size[r_lo].saturating_add(self.size[r_hi]);
        } else {
            self.parent[r_lo] = r_hi as u32;
            self.rel_fold[r_lo] = -diff_roots;
            self.size[r_hi] = self.size[r_hi].saturating_add(self.size[r_lo]);
        }
    }
}

#[inline]
fn median_small(vals: &mut [f32; 4], count: usize) -> f32 {
    vals[..count].sort_by(f32::total_cmp);
    vals[count / 2]
}

/// Fast deterministic Rayon region-based Doppler velocity dealiaser on `CompactSweep`.
///
/// Unfolds aliased velocity regions (including intense mesocyclone couplets and broad wind
/// maxima) without propagating errors down radials, followed by single-pass 4-neighbor
/// despeckling. Preserves `0` (nodata) and `1` (range-folded) gate sentinels.
pub fn dealias_sweep_cpu(sweep: &CompactSweep) -> CompactSweep {
    let nr = sweep.num_radials as usize;
    let ng = sweep.num_gates as usize;
    let nyq = sweep.nyquist_mps;
    if sweep.product != Product::Velocity
        || !nyq.is_finite()
        || nyq <= 1.0
        || nr == 0
        || ng == 0
        || sweep.azimuths_deg.len() < nr
        || sweep.gates.len() < nr.saturating_mul(ng)
    {
        return sweep.clone();
    }

    let total = nr * ng;
    let scale = sweep.scale;
    let offset = sweep.offset;

    // 1. Parallel decode into physical m/s (`NaN` for nodata / range-folded).
    let mut observed = vec![f32::NAN; total];
    observed
        .par_chunks_exact_mut(ng)
        .enumerate()
        .for_each(|(r, dst)| {
            let src = &sweep.gates[r * ng..(r + 1) * ng];
            for g in 0..ng {
                let c = src[g];
                if c >= 2 {
                    dst[g] = (c as f32) * scale + offset;
                }
            }
        });

    // Precompute whether each radial links azimuthally to the next radial (with wrap).
    let mut link_next = vec![false; nr];
    if nr >= 2 {
        for (r, slot) in link_next.iter_mut().enumerate() {
            let r_next = if r + 1 == nr { 0 } else { r + 1 };
            let gap = (sweep.azimuths_deg[r_next] - sweep.azimuths_deg[r]).rem_euclid(360.0);
            *slot = gap <= MAX_AZ_LINK_DEG;
        }
    }

    // 2. Fast parallel check: if no adjacent valid pair exceeds 0.9 * Nyquist, already clean!
    let jump_thresh = 0.9 * nyq;
    let has_fold_jump = (0..nr).into_par_iter().any(|r| {
        let row = &observed[r * ng..(r + 1) * ng];
        for g in 0..ng.saturating_sub(1) {
            let a = row[g];
            let b = row[g + 1];
            if a.is_finite() && b.is_finite() && (a - b).abs() > jump_thresh {
                return true;
            }
        }
        if link_next[r] {
            let r_next = if r + 1 == nr { 0 } else { r + 1 };
            let next_row = &observed[r_next * ng..(r_next + 1) * ng];
            for g in 0..ng {
                let a = row[g];
                let b = next_row[g];
                if a.is_finite() && b.is_finite() && (a - b).abs() > jump_thresh {
                    return true;
                }
            }
        }
        false
    });

    if !has_fold_jump {
        return sweep.clone();
    }

    // 3. Flood-fill coherent regions where 4-neighbors differ by < 0.65 * Nyquist.
    let seg_thresh = 0.65 * nyq;
    let mut region_of = vec![u32::MAX; total];
    let mut region_size: Vec<u32> = Vec::new();
    let mut region_sum_v: Vec<f64> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(4096);

    for seed in 0..total {
        if region_of[seed] != u32::MAX || !observed[seed].is_finite() {
            continue;
        }
        let rid = region_size.len() as u32;
        region_of[seed] = rid;
        queue.push_back(seed);
        let mut count = 0u32;
        let mut sum_v = 0.0f64;

        while let Some(idx) = queue.pop_front() {
            let v = observed[idx];
            count += 1;
            sum_v += v as f64;
            let r = idx / ng;
            let g = idx % ng;

            // Gate - 1
            if g > 0 {
                let nidx = idx - 1;
                if region_of[nidx] == u32::MAX {
                    let nv = observed[nidx];
                    if nv.is_finite() && (nv - v).abs() < seg_thresh {
                        region_of[nidx] = rid;
                        queue.push_back(nidx);
                    }
                }
            }
            // Gate + 1
            if g + 1 < ng {
                let nidx = idx + 1;
                if region_of[nidx] == u32::MAX {
                    let nv = observed[nidx];
                    if nv.is_finite() && (nv - v).abs() < seg_thresh {
                        region_of[nidx] = rid;
                        queue.push_back(nidx);
                    }
                }
            }
            // Radial + 1
            if link_next[r] {
                let r_next = if r + 1 == nr { 0 } else { r + 1 };
                let nidx = r_next * ng + g;
                if region_of[nidx] == u32::MAX {
                    let nv = observed[nidx];
                    if nv.is_finite() && (nv - v).abs() < seg_thresh {
                        region_of[nidx] = rid;
                        queue.push_back(nidx);
                    }
                }
            }
            // Radial - 1
            let r_prev = if r == 0 { nr - 1 } else { r - 1 };
            if nr >= 2 && link_next[r_prev] {
                let nidx = r_prev * ng + g;
                if region_of[nidx] == u32::MAX {
                    let nv = observed[nidx];
                    if nv.is_finite() && (nv - v).abs() < seg_thresh {
                        region_of[nidx] = rid;
                        queue.push_back(nidx);
                    }
                }
            }
        }

        region_size.push(count);
        region_sum_v.push(sum_v);
    }

    let num_regions = region_size.len();
    if num_regions <= 1 {
        return sweep.clone();
    }

    // 4. Parallel boundary fold-vote extraction across adjacent regions.
    let two_nyq = 2.0 * nyq;
    let inv_two_nyq = 1.0 / two_nyq;
    let residual_limit = 0.55 * nyq;

    let record_pair = |map: &mut HashMap<(u32, u32), [u32; 5]>,
                       ra: u32,
                       rb: u32,
                       va: f32,
                       vb: f32| {
        if ra == u32::MAX || rb == u32::MAX || ra == rb {
            return;
        }
        let (lo, hi, v_lo, v_hi) = if ra < rb {
            (ra, rb, va, vb)
        } else {
            (rb, ra, vb, va)
        };
        let diff = v_lo - v_hi;
        let k = (diff * inv_two_nyq).round() as i32;
        if k.abs() > 2 {
            return;
        }
        let residual = (diff - (k as f32) * two_nyq).abs();
        if residual > residual_limit {
            return;
        }
        let entry = map.entry((lo, hi)).or_insert([0u32; 5]);
        entry[(k + 2) as usize] += 1;
    };

    let edge_votes: HashMap<(u32, u32), [u32; 5]> = (0..nr)
        .into_par_iter()
        .fold(HashMap::new, |mut local_map, r| {
            let base = r * ng;
            for g in 0..ng.saturating_sub(1) {
                let idx = base + g;
                record_pair(
                    &mut local_map,
                    region_of[idx],
                    region_of[idx + 1],
                    observed[idx],
                    observed[idx + 1],
                );
            }
            if link_next[r] {
                let r_next = if r + 1 == nr { 0 } else { r + 1 };
                let next_base = r_next * ng;
                for g in 0..ng {
                    let idx_a = base + g;
                    let idx_b = next_base + g;
                    record_pair(
                        &mut local_map,
                        region_of[idx_a],
                        region_of[idx_b],
                        observed[idx_a],
                        observed[idx_b],
                    );
                }
            }
            local_map
        })
        .reduce(HashMap::new, |mut a, b| {
            for (key, hist) in b {
                let entry = a.entry(key).or_insert([0u32; 5]);
                for i in 0..5 {
                    entry[i] += hist[i];
                }
            }
            a
        });

    // 5. Sort edges strongest-consensus-first and resolve folds via weighted union-find.
    let mut edges: Vec<(u32, u32, u32, u32, i32)> = Vec::with_capacity(edge_votes.len());
    for ((lo, hi), hist) in edge_votes {
        let mut best_slot = 0usize;
        let mut best_votes = 0u32;
        let mut total_votes = 0u32;
        for (slot, &v) in hist.iter().enumerate() {
            total_votes += v;
            if v > best_votes {
                best_votes = v;
                best_slot = slot;
            }
        }
        if best_votes > 0 && best_votes * 10 >= total_votes * 6 {
            edges.push((best_votes, total_votes, lo, hi, best_slot as i32 - 2));
        }
    }

    edges.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut uf = UnionFind::new(&region_size);
    for &(_best_votes, _total_votes, lo, hi, k) in &edges {
        uf.unite(lo as usize, hi as usize, k);
    }

    // 6. Anchor each connected component so its largest region sits at fold 0.
    let mut root_of = vec![0usize; num_regions];
    let mut off_of = vec![0i32; num_regions];
    let mut comp_best_region: HashMap<usize, (u32, f64, i32)> = HashMap::new();

    for rid in 0..num_regions {
        let (root, off) = uf.find(rid);
        root_of[rid] = root;
        off_of[rid] = off;
        let sz = region_size[rid];
        let abs_mean = (region_sum_v[rid] / (sz.max(1) as f64)).abs();
        comp_best_region
            .entry(root)
            .and_modify(|best| {
                if sz > best.0 || (sz == best.0 && abs_mean < best.1) {
                    *best = (sz, abs_mean, off);
                }
            })
            .or_insert((sz, abs_mean, off));
    }

    let mut region_fold = vec![0i32; num_regions];
    for rid in 0..num_regions {
        let root_shift = comp_best_region
            .get(&root_of[rid])
            .map(|entry| -entry.2)
            .unwrap_or(0);
        region_fold[rid] = (off_of[rid] + root_shift).clamp(-MAX_FOLD, MAX_FOLD);
    }

    // 7. Apply folds in parallel.
    let mut unfolded = vec![f32::NAN; total];
    unfolded
        .par_chunks_exact_mut(ng)
        .enumerate()
        .for_each(|(r, dst)| {
            let base = r * ng;
            for (g, slot) in dst.iter_mut().enumerate() {
                let idx = base + g;
                let rid = region_of[idx];
                if rid != u32::MAX {
                    let f = region_fold[rid as usize];
                    *slot = observed[idx] + (f as f32) * two_nyq;
                }
            }
        });

    // 8. Single-pass parallel 4-neighbor despeckle for isolated single-gate outliers.
    let mut cleaned = unfolded.clone();
    cleaned
        .par_chunks_exact_mut(ng)
        .enumerate()
        .for_each(|(r, dst)| {
            let base = r * ng;
            let r_prev = if r == 0 { nr - 1 } else { r - 1 };
            let r_next = if r + 1 == nr { 0 } else { r + 1 };
            let has_prev = nr >= 2 && link_next[r_prev];
            let has_next = link_next[r];
            for (g, slot) in dst.iter_mut().enumerate() {
                let v = unfolded[base + g];
                if !v.is_finite() {
                    continue;
                }
                let mut neigh = [0.0f32; 4];
                let mut count = 0usize;
                if g > 0 {
                    let nv = unfolded[base + g - 1];
                    if nv.is_finite() {
                        neigh[count] = nv;
                        count += 1;
                    }
                }
                if g + 1 < ng {
                    let nv = unfolded[base + g + 1];
                    if nv.is_finite() {
                        neigh[count] = nv;
                        count += 1;
                    }
                }
                if has_prev {
                    let nv = unfolded[r_prev * ng + g];
                    if nv.is_finite() {
                        neigh[count] = nv;
                        count += 1;
                    }
                }
                if has_next {
                    let nv = unfolded[r_next * ng + g];
                    if nv.is_finite() {
                        neigh[count] = nv;
                        count += 1;
                    }
                }
                if count >= 3 {
                    let med = median_small(&mut neigh, count);
                    if (v - med).abs() > nyq {
                        let k = ((med - v) * inv_two_nyq).round();
                        *slot = v + k * two_nyq;
                    }
                }
            }
        });

    // 9. Determine output quantization (widen cleanly if unfolded range exceeds sweep's scale/offset).
    let cur_min = 2.0 * scale + offset;
    let cur_max = 255.0 * scale + offset;
    let max_abs = cleaned
        .par_iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .reduce(|| 0.0f32, f32::max);

    let (out_scale, out_offset) = if -max_abs < cur_min || max_abs > cur_max {
        let bound = max_abs.max(64.0).ceil();
        let s = (2.0 * bound) / 253.0;
        let o = -bound - 2.0 * s;
        (s, o)
    } else {
        (scale, offset)
    };
    let inv_out_scale = if out_scale.abs() > 1e-12 {
        1.0 / out_scale
    } else {
        1.0
    };

    // 10. Parallel encode back into compact `u8` gates, preserving `0` and `1` sentinels.
    let mut out_gates = vec![0u8; total];
    out_gates
        .par_chunks_exact_mut(ng)
        .enumerate()
        .for_each(|(r, dst)| {
            let base = r * ng;
            let src_raw = &sweep.gates[base..base + ng];
            let src_val = &cleaned[base..base + ng];
            for (g, slot) in dst.iter_mut().enumerate() {
                match src_raw[g] {
                    0 => *slot = 0,
                    1 => *slot = 1,
                    _ => {
                        let v = src_val[g];
                        *slot = if v.is_finite() {
                            ((v - out_offset) * inv_out_scale)
                                .round()
                                .clamp(2.0, 255.0) as u8
                        } else {
                            0
                        };
                    }
                }
            }
        });

    CompactSweep {
        product: sweep.product,
        elevation_deg: sweep.elevation_deg,
        nyquist_mps: sweep.nyquist_mps,
        num_radials: sweep.num_radials,
        num_gates: sweep.num_gates,
        first_gate_m: sweep.first_gate_m,
        gate_spacing_m: sweep.gate_spacing_m,
        scale: out_scale,
        offset: out_offset,
        azimuths_deg: sweep.azimuths_deg.clone(),
        gates: out_gates,
    }
}
