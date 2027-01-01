use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::geo::{beam_height_m_43, haversine_bearing_km};
use crate::product::Product;

static NEXT_FRAME_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a globally unique monotonically increasing frame ID (used for CUDA VRAM cache keys).
pub fn next_frame_id() -> u64 {
    NEXT_FRAME_ID.fetch_add(1, Ordering::Relaxed)
}

/// Decoded single-gate sample at a geographic cursor position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateSample {
    NoData,
    RangeFolded,
    Value(f32),
}

/// Compact quantized polar sweep (~0.5–1.3 MB) designed for holding thousands of frames
/// simultaneously in system RAM and RTX 3080 CUDA VRAM.
///
/// Radials are guaranteed to be sorted by ascending `azimuths_deg` in `[0, 360)`.
#[derive(Clone, Debug)]
pub struct CompactSweep {
    pub product: Product,
    pub elevation_deg: f32,
    pub nyquist_mps: f32,
    pub num_radials: u32,
    pub num_gates: u32,
    pub first_gate_m: f32,
    pub gate_spacing_m: f32,
    /// `physical = (code as f32) * scale + offset` for `code >= 2`.
    pub scale: f32,
    pub offset: f32,
    /// Sorted ascending `[0, 360)`, length = `num_radials`.
    pub azimuths_deg: Vec<f32>,
    /// Row-major `[radial * num_gates + gate]`: `0` = nodata, `1` = range-folded, `2..=255` = data.
    pub gates: Vec<u8>,
}

impl CompactSweep {
    /// Pack a row-major `f32` polar grid into a `CompactSweep`, sorting radials by ascending azimuth.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_grid(
        product: Product,
        elevation_deg: f32,
        nyquist_mps: f32,
        first_gate_m: f32,
        gate_spacing_m: f32,
        azimuths_deg: &[f32],
        values: &[f32],
        range_folded: Option<&[bool]>,
    ) -> Self {
        let nr = azimuths_deg.len();
        let ng = if nr > 0 { values.len() / nr } else { 0 };
        let (scale, offset) = product.quantization();
        let inv_scale = if scale.abs() > 1e-12 {
            1.0 / scale
        } else {
            1.0
        };

        let mut order: Vec<(f32, usize)> = azimuths_deg
            .iter()
            .enumerate()
            .map(|(i, &az)| {
                let norm = az.rem_euclid(360.0);
                (if norm.is_finite() { norm } else { 0.0 }, i)
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut sorted_az = Vec::with_capacity(nr);
        let mut packed = vec![0u8; nr * ng];
        for (dst_r, &(az, src_r)) in order.iter().enumerate() {
            sorted_az.push(az);
            let src_row = &values[src_r * ng..(src_r + 1) * ng];
            let dst_row = &mut packed[dst_r * ng..(dst_r + 1) * ng];
            let rf_row = range_folded.map(|rf| &rf[src_r * ng..(src_r + 1) * ng]);
            for g in 0..ng {
                if rf_row.is_some_and(|rf| rf[g]) {
                    dst_row[g] = 1;
                    continue;
                }
                let v = src_row[g];
                if !v.is_finite() {
                    dst_row[g] = 0;
                } else {
                    let q = ((v - offset) * inv_scale).round().clamp(2.0, 255.0) as u8;
                    dst_row[g] = q;
                }
            }
        }

        Self {
            product,
            elevation_deg,
            nyquist_mps,
            num_radials: nr as u32,
            num_gates: ng as u32,
            first_gate_m,
            gate_spacing_m: gate_spacing_m.max(1.0),
            scale,
            offset,
            azimuths_deg: sorted_az,
            gates: packed,
        }
    }

    #[inline]
    pub fn max_range_m(&self) -> f32 {
        self.first_gate_m + (self.num_gates as f32) * self.gate_spacing_m
    }

    #[inline]
    pub fn decode_code(&self, code: u8) -> GateSample {
        match code {
            0 => GateSample::NoData,
            1 => GateSample::RangeFolded,
            c => GateSample::Value((c as f32) * self.scale + self.offset),
        }
    }

    #[inline]
    pub fn encode_value(&self, value: f32) -> u8 {
        if !value.is_finite() {
            0
        } else {
            ((value - self.offset) / self.scale)
                .round()
                .clamp(2.0, 255.0) as u8
        }
    }

    /// Nearest-radial index via binary search over sorted `azimuths_deg` (circular wrap at 0/360).
    #[inline]
    pub fn nearest_radial(&self, az_deg: f32) -> Option<usize> {
        let n = self.azimuths_deg.len();
        if n == 0 {
            return None;
        }
        let az = az_deg.rem_euclid(360.0);
        let idx = self.azimuths_deg.partition_point(|&a| a < az);
        let r_hi = if idx >= n { 0 } else { idx };
        let r_lo = if idx == 0 { n - 1 } else { idx - 1 };
        let d_hi = circular_deg_diff(az, self.azimuths_deg[r_hi]);
        let d_lo = circular_deg_diff(az, self.azimuths_deg[r_lo]);
        let best = if d_lo <= d_hi { r_lo } else { r_hi };
        let best_d = d_lo.min(d_hi);
        // Reject large sector gaps (> 3.0 deg).
        if best_d > 3.0 { None } else { Some(best) }
    }

    /// Sample physical value at `(az_deg, slant_range_m)`.
    pub fn sample_at(&self, az_deg: f32, slant_range_m: f32) -> GateSample {
        if slant_range_m < self.first_gate_m || self.num_gates == 0 {
            return GateSample::NoData;
        }
        let g = ((slant_range_m - self.first_gate_m) / self.gate_spacing_m) as isize;
        if g < 0 || g >= self.num_gates as isize {
            return GateSample::NoData;
        }
        let Some(r) = self.nearest_radial(az_deg) else {
            return GateSample::NoData;
        };
        let code = self.gates[r * (self.num_gates as usize) + (g as usize)];
        self.decode_code(code)
    }

    /// Approximate memory footprint in bytes.
    pub fn byte_size(&self) -> usize {
        self.gates.len() + self.azimuths_deg.len() * std::mem::size_of::<f32>()
    }
}

#[inline]
fn circular_deg_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).abs();
    d.min(360.0 - d)
}

/// Storm motion vector for Storm-Relative Velocity (SRV).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StormMotion {
    /// Storm motion speed in m/s.
    pub speed_mps: f32,
    /// Direction storm is moving *toward* in degrees clockwise from north (e.g. 60 = ENE).
    pub heading_deg: f32,
}

impl Default for StormMotion {
    fn default() -> Self {
        Self {
            speed_mps: 15.0,
            heading_deg: 65.0,
        }
    }
}

impl StormMotion {
    /// `(u_east_mps, v_north_mps)` storm velocity components.
    #[inline]
    pub fn uv_mps(self) -> (f32, f32) {
        let rad = self.heading_deg.to_radians();
        (self.speed_mps * rad.sin(), self.speed_mps * rad.cos())
    }

    /// Radial component of storm motion along beam azimuth `az_deg` (clockwise from north).
    #[inline]
    pub fn radial_component_mps(self, az_deg: f32) -> f32 {
        let (u, v) = self.uv_mps();
        let rad = az_deg.to_radians();
        u * rad.sin() + v * rad.cos()
    }
}

/// One full radar volume (multiple products & elevation tilts) resident in the frame ring.
#[derive(Clone, Debug)]
pub struct CompactFrame {
    pub id: u64,
    pub site_id: String,
    pub site_lat: f64,
    pub site_lon: f64,
    pub site_elev_m: f32,
    pub timestamp_utc: DateTime<Utc>,
    pub source_label: String,
    pub vcp: Option<u16>,
    pub sweeps: Vec<CompactSweep>,
}

impl CompactFrame {
    /// Returns true when this frame originated from an ArWen / WOOF model run
    /// rather than actual weather radar observations (NEXRAD / TDWR / international).
    pub fn is_arwen_model(&self) -> bool {
        let s = self.source_label.as_str();
        s.starts_with("ArWen")
            || s.starts_with("arwen")
            || s.starts_with("wrfout_")
            || s.starts_with("WOOF")
            || s.contains("arwgrid")
    }

    /// Sorted unique elevation tilts available for `product`.
    pub fn available_tilts(&self, product: Product) -> Vec<f32> {
        let src = product.source_product();
        let mut tilts: Vec<f32> = self
            .sweeps
            .iter()
            .filter(|s| s.product == src)
            .map(|s| s.elevation_deg)
            .collect();
        tilts.sort_by(|a, b| a.total_cmp(b));
        tilts.dedup_by(|a, b| (*a - *b).abs() < 0.08);
        tilts
    }

    /// Best matching sweep index for `(product, target_tilt_deg)`.
    pub fn sweep_index_for(&self, product: Product, target_tilt_deg: f32) -> Option<usize> {
        let src = product.source_product();
        self.sweeps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.product == src)
            .min_by(|(_, a), (_, b)| {
                (a.elevation_deg - target_tilt_deg)
                    .abs()
                    .total_cmp(&(b.elevation_deg - target_tilt_deg).abs())
            })
            .map(|(idx, _)| idx)
    }

    pub fn sweep_for(&self, product: Product, target_tilt_deg: f32) -> Option<&CompactSweep> {
        self.sweep_index_for(product, target_tilt_deg)
            .map(|i| &self.sweeps[i])
    }

    pub fn byte_size(&self) -> usize {
        self.sweeps.iter().map(CompactSweep::byte_size).sum()
    }

    /// Sample all available products + beam geometry at cursor `(lat, lon)`.
    pub fn probe(
        &self,
        lat: f64,
        lon: f64,
        target_tilt_deg: f32,
        storm_motion: StormMotion,
    ) -> CursorProbe {
        let (range_km, az_deg) = haversine_bearing_km(self.site_lat, self.site_lon, lat, lon);
        let slant_m = range_km * 1000.0;
        let tilt = self
            .sweep_for(Product::Reflectivity, target_tilt_deg)
            .or_else(|| self.sweeps.first())
            .map(|s| s.elevation_deg)
            .unwrap_or(target_tilt_deg);
        let (beam_msl_m, beam_agl_m) =
            beam_height_m_43(slant_m, tilt as f64, self.site_elev_m as f64);

        let sample = |p: Product| -> GateSample {
            self.sweep_for(p, target_tilt_deg)
                .map(|s| s.sample_at(az_deg as f32, slant_m as f32))
                .unwrap_or(GateSample::NoData)
        };
        let vel = sample(Product::Velocity);
        let srv = match vel {
            GateSample::Value(v) => {
                GateSample::Value(v - storm_motion.radial_component_mps(az_deg as f32))
            }
            other => other,
        };

        CursorProbe {
            lat,
            lon,
            range_km,
            azimuth_deg: az_deg,
            elevation_deg: tilt,
            beam_msl_m,
            beam_agl_m,
            ref_dbz: sample(Product::Reflectivity),
            vel_mps: vel,
            srv_mps: srv,
            cc: sample(Product::CorrelationCoefficient),
            zdr_db: sample(Product::DifferentialReflectivity),
            phi_deg: sample(Product::DifferentialPhase),
            sw_mps: sample(Product::SpectrumWidth),
        }
    }
}

/// Multi-product live readout at the cursor position (RadarScope Pro Data Inspector).
#[derive(Clone, Copy, Debug)]
pub struct CursorProbe {
    pub lat: f64,
    pub lon: f64,
    pub range_km: f64,
    pub azimuth_deg: f64,
    pub elevation_deg: f32,
    pub beam_msl_m: f64,
    pub beam_agl_m: f64,
    pub ref_dbz: GateSample,
    pub vel_mps: GateSample,
    pub srv_mps: GateSample,
    pub cc: GateSample,
    pub zdr_db: GateSample,
    pub phi_deg: GateSample,
    pub sw_mps: GateSample,
}

/// High-capacity RAM frame ring holding up to thousands of `CompactFrame` volumes.
#[derive(Default)]
pub struct FrameRing {
    frames: Vec<Arc<CompactFrame>>,
    max_frames: usize,
}

impl FrameRing {
    pub fn new(max_frames: usize) -> Self {
        Self {
            frames: Vec::new(),
            max_frames: max_frames.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn capacity_limit(&self) -> usize {
        self.max_frames
    }

    pub fn get(&self, index: usize) -> Option<&Arc<CompactFrame>> {
        self.frames.get(index)
    }

    pub fn frames(&self) -> &[Arc<CompactFrame>] {
        &self.frames
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }

    /// Insert a frame in chronological order (deduping identical `(site_id, timestamp_utc, source_label)`).
    pub fn push_chronological(&mut self, frame: Arc<CompactFrame>) -> usize {
        if let Some(pos) = self.frames.iter().position(|f| {
            f.site_id == frame.site_id
                && f.timestamp_utc == frame.timestamp_utc
                && f.source_label == frame.source_label
        }) {
            self.frames[pos] = frame;
            return pos;
        }
        let pos = self
            .frames
            .partition_point(|f| f.timestamp_utc <= frame.timestamp_utc);
        self.frames.insert(pos, frame);
        if self.frames.len() > self.max_frames {
            let excess = self.frames.len() - self.max_frames;
            self.frames.drain(0..excess);
            return pos.saturating_sub(excess);
        }
        pos
    }

    /// Append a batch of already-ordered frames rapidly (ideal for 1,000–4,000 frame bulk/stress loads).
    pub fn replace_all(&mut self, mut batch: Vec<Arc<CompactFrame>>) {
        if batch.len() > self.max_frames {
            let keep_from = batch.len() - self.max_frames;
            batch.drain(0..keep_from);
        }
        self.frames = batch;
    }

    pub fn total_ram_bytes(&self) -> usize {
        self.frames.iter().map(|f| f.byte_size()).sum()
    }
}

/// Active rendering backend mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RenderMode {
    CudaPtx,
    CpuRayon,
}

/// Parameters controlling a single polar-to-Mercator radar render pass (shared by CUDA PTX and CPU).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderParams {
    pub width: u32,
    pub height: u32,
    pub product: Product,
    pub smooth_bilinear: bool,
    pub dealias: bool,
    pub opacity: f32,
    pub storm_motion: StormMotion,
}

/// Severe weather signature detected on GPU PTX or CPU Rayon.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DetectionKind {
    Tds,
    Mesocyclone,
    HailCore,
}

/// Geographic marker emitted by GPU/CPU storm signature detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectionMarker {
    pub kind: DetectionKind,
    pub lat: f64,
    pub lon: f64,
    pub strength: f32,
    pub ref_dbz: f32,
    pub cc: f32,
    pub shear_1e3: f32,
}

/// Select the strongest supported gates of one kind, optionally excluding
/// mesocyclones near retained debris signatures. Support includes the center.
pub fn nms_markers(
    mut candidates: Vec<DetectionMarker>,
    min_gates: usize,
    debris: &[DetectionMarker],
) -> Vec<DetectionMarker> {
    let Some(first) = candidates.first() else {
        return Vec::new();
    };
    let (radius_km, max_kept) = match first.kind {
        DetectionKind::Tds => (20.0, 2),
        DetectionKind::Mesocyclone => (30.0, 2),
        DetectionKind::HailCore => (28.0, 3),
    };
    candidates.sort_by(|a, b| {
        b.strength
            .total_cmp(&a.strength)
            .then_with(|| b.ref_dbz.total_cmp(&a.ref_dbz))
            .then_with(|| a.lat.total_cmp(&b.lat))
            .then_with(|| a.lon.total_cmp(&b.lon))
    });

    let mut kept: Vec<DetectionMarker> = Vec::new();
    for cand in &candidates {
        let distance = |other: &DetectionMarker| {
            haversine_bearing_km(cand.lat, cand.lon, other.lat, other.lon).0
        };
        if kept.iter().any(|m| distance(m) < radius_km) || debris.iter().any(|m| distance(m) < 18.0)
        {
            continue;
        }
        let support = candidates
            .iter()
            .filter(|m| distance(m) <= 4.5)
            .take(min_gates)
            .count();
        if support < min_gates {
            continue;
        }
        kept.push(*cand);
        if kept.len() >= max_kept {
            break;
        }
    }
    kept
}

/// Live telemetry surfaced in the RadarScope top HUD & acceleration drawer.
#[derive(Clone, Debug, Default)]
pub struct BackendTelemetry {
    pub cuda_available: bool,
    pub cuda_device_name: String,
    pub cuda_compute_cap: (i32, i32),
    pub vram_total_mb: u64,
    pub vram_free_mb: u64,
    pub vram_ring_used_mb: f64,
    pub vram_resident_sweeps: usize,
    pub vram_max_sweeps_est: usize,
    pub ptx_kernel_launches: u64,
    pub last_render_us: f64,
    pub last_detect_us: f64,
    pub last_error: Option<String>,
}
