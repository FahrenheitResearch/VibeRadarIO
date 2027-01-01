//! Multi-thousand-frame GPU VRAM polar sweep ring with automatic LRU eviction.
//!
//! Stores each radar sweep's sorted azimuth table and quantized `u8` polar gates inside a single
//! compact `CUdeviceptr` allocation (~0.5–1.3 MB per sweep). On a 10 GB RTX 3080 (75% free VRAM
//! budget ≈ 6.5 GB), this holds 5,000+ full NEXRAD sweeps simultaneously in VRAM for zero-upload
//! 144+ FPS timeline scrubbing.

use std::collections::{BTreeMap, HashMap};

use rs_core::{CompactFrame, CompactSweep};

use crate::driver::{CUDA_ERROR_OUT_OF_MEMORY, CUdeviceptr, CudaDriver, CudaError};

/// Cache key identifying a resident sweep in GPU VRAM.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SweepKey {
    pub frame_id: u64,
    pub sweep_index: usize,
    pub dealiased: bool,
}

impl SweepKey {
    #[inline]
    pub const fn raw(frame_id: u64, sweep_index: usize) -> Self {
        Self {
            frame_id,
            sweep_index,
            dealiased: false,
        }
    }

    #[inline]
    pub const fn dealiased(frame_id: u64, sweep_index: usize) -> Self {
        Self {
            frame_id,
            sweep_index,
            dealiased: true,
        }
    }
}

/// Lightweight handle to a VRAM-resident sweep buffer.
#[derive(Clone, Copy, Debug)]
pub struct ResidentSweepView {
    pub d_azimuths: CUdeviceptr,
    pub d_gates: CUdeviceptr,
    pub num_radials: u32,
    pub num_gates: u32,
    pub total_bytes: usize,
}

struct ResidentSweep {
    d_base: CUdeviceptr,
    d_azimuths: CUdeviceptr,
    d_gates: CUdeviceptr,
    num_radials: u32,
    num_gates: u32,
    total_bytes: usize,
    last_tick: u64,
}

impl ResidentSweep {
    #[inline]
    fn view(&self) -> ResidentSweepView {
        ResidentSweepView {
            d_azimuths: self.d_azimuths,
            d_gates: self.d_gates,
            num_radials: self.num_radials,
            num_gates: self.num_gates,
            total_bytes: self.total_bytes,
        }
    }
}

/// LRU-managed GPU VRAM cache for polar radar sweeps.
pub struct VramRing {
    entries: HashMap<SweepKey, ResidentSweep>,
    lru: BTreeMap<u64, SweepKey>,
    tick: u64,
    used_bytes: usize,
    budget_bytes: usize,
}

impl VramRing {
    /// Create a VRAM ring with the given maximum byte budget.
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(4096),
            lru: BTreeMap::new(),
            tick: 0,
            used_bytes: 0,
            budget_bytes: budget_bytes.max(64 * 1024 * 1024),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Estimate how many sweeps fit in the VRAM budget based on average resident sweep size
    /// (defaults to ~1.0 MB per sweep when empty).
    pub fn est_max_sweeps(&self) -> usize {
        let avg_bytes = if !self.entries.is_empty() && self.used_bytes > 0 {
            (self.used_bytes / self.entries.len()).max(64 * 1024)
        } else {
            1024 * 1024
        };
        self.budget_bytes / avg_bytes
    }

    #[inline]
    pub fn contains(&self, key: SweepKey) -> bool {
        self.entries.contains_key(&key)
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Look up a resident sweep and refresh its LRU recency.
    pub fn get(&mut self, key: SweepKey) -> Option<ResidentSweepView> {
        let new_tick = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&key) {
            let old_tick = entry.last_tick;
            entry.last_tick = new_tick;
            self.lru.remove(&old_tick);
            self.lru.insert(new_tick, key);
            Some(entry.view())
        } else {
            None
        }
    }

    /// Compute packed layout `(az_bytes, gates_offset, gates_bytes, total_bytes)` for a sweep.
    #[inline]
    pub fn packed_layout(num_radials: u32, num_gates: u32) -> (usize, usize, usize, usize) {
        let az_bytes = (num_radials as usize) * std::mem::size_of::<f32>();
        let gates_offset = (az_bytes + 15) & !15;
        let gates_bytes = (num_radials as usize) * (num_gates as usize);
        let total_bytes = (gates_offset + gates_bytes).max(16);
        (az_bytes, gates_offset, gates_bytes, total_bytes)
    }

    /// Evict oldest resident sweeps until at least `needed_bytes` fits within `budget_bytes`.
    fn evict_for_budget(&mut self, driver: &CudaDriver, needed_bytes: usize) {
        while self.used_bytes.saturating_add(needed_bytes) > self.budget_bytes {
            if !self.evict_one(driver) {
                break;
            }
        }
    }

    fn evict_one(&mut self, driver: &CudaDriver) -> bool {
        let Some((&oldest_tick, &oldest_key)) = self.lru.iter().next() else {
            return false;
        };
        self.lru.remove(&oldest_tick);
        if let Some(entry) = self.entries.remove(&oldest_key) {
            let _ = driver.mem_free(entry.d_base);
            self.used_bytes = self.used_bytes.saturating_sub(entry.total_bytes);
            true
        } else {
            false
        }
    }

    /// Allocate `bytes` in VRAM, evicting LRU entries if budget or device memory is tight.
    pub fn alloc_with_eviction(
        &mut self,
        driver: &CudaDriver,
        bytes: usize,
    ) -> Result<CUdeviceptr, CudaError> {
        self.evict_for_budget(driver, bytes);
        match driver.mem_alloc(bytes) {
            Ok(ptr) => Ok(ptr),
            Err(CudaError::Driver {
                code: CUDA_ERROR_OUT_OF_MEMORY,
                ..
            }) => {
                // Free additional resident entries under real OOM pressure and retry.
                for _ in 0..16 {
                    if !self.evict_one(driver) {
                        break;
                    }
                    if let Ok(ptr) = driver.mem_alloc(bytes) {
                        return Ok(ptr);
                    }
                }
                driver.mem_alloc(bytes)
            }
            Err(e) => Err(e),
        }
    }

    /// Register an already-populated device buffer under `key` (replacing any prior entry).
    #[allow(clippy::too_many_arguments)]
    pub fn insert_allocated(
        &mut self,
        driver: &CudaDriver,
        key: SweepKey,
        d_base: CUdeviceptr,
        d_azimuths: CUdeviceptr,
        d_gates: CUdeviceptr,
        num_radials: u32,
        num_gates: u32,
        total_bytes: usize,
    ) -> ResidentSweepView {
        if let Some(old) = self.entries.remove(&key) {
            self.lru.remove(&old.last_tick);
            let _ = driver.mem_free(old.d_base);
            self.used_bytes = self.used_bytes.saturating_sub(old.total_bytes);
        }
        let tick = self.next_tick();
        let entry = ResidentSweep {
            d_base,
            d_azimuths,
            d_gates,
            num_radials,
            num_gates,
            total_bytes,
            last_tick: tick,
        };
        let view = entry.view();
        self.entries.insert(key, entry);
        self.lru.insert(tick, key);
        self.used_bytes = self.used_bytes.saturating_add(total_bytes);
        view
    }

    /// Ensure `(key, sweep)` is resident in VRAM, uploading only on a cache miss.
    pub fn get_or_upload(
        &mut self,
        driver: &CudaDriver,
        key: SweepKey,
        sweep: &CompactSweep,
    ) -> Result<ResidentSweepView, CudaError> {
        if let Some(view) = self.get(key) {
            return Ok(view);
        }
        self.upload_sweep(driver, key, sweep)
    }

    /// Upload a single sweep into VRAM if not already resident.
    /// Returns `Ok(true)` if newly uploaded, `Ok(false)` if already resident.
    pub fn preload_sweep(
        &mut self,
        driver: &CudaDriver,
        frame_id: u64,
        sweep_index: usize,
        sweep: &CompactSweep,
    ) -> Result<bool, CudaError> {
        let key = SweepKey::raw(frame_id, sweep_index);
        if self.get(key).is_some() {
            return Ok(false);
        }
        self.upload_sweep(driver, key, sweep)?;
        Ok(true)
    }

    /// Preload all sweeps of `frame` into VRAM. Returns the number of sweeps now resident for `frame`.
    pub fn preload_frame(
        &mut self,
        driver: &CudaDriver,
        frame: &CompactFrame,
    ) -> Result<usize, CudaError> {
        let mut resident = 0usize;
        for (idx, sweep) in frame.sweeps.iter().enumerate() {
            if sweep.num_radials == 0 || sweep.num_gates == 0 {
                continue;
            }
            let _ = self.preload_sweep(driver, frame.id, idx, sweep)?;
            resident += 1;
        }
        Ok(resident)
    }

    fn upload_sweep(
        &mut self,
        driver: &CudaDriver,
        key: SweepKey,
        sweep: &CompactSweep,
    ) -> Result<ResidentSweepView, CudaError> {
        let expected_gates = (sweep.num_radials as usize).saturating_mul(sweep.num_gates as usize);
        if sweep.azimuths_deg.len() < sweep.num_radials as usize
            || sweep.gates.len() < expected_gates
        {
            return Err(CudaError::InvalidArgument(format!(
                "CompactSweep buffer length mismatch: radials={} (az len={}), gates={}x{} (gates len={})",
                sweep.num_radials,
                sweep.azimuths_deg.len(),
                sweep.num_radials,
                sweep.num_gates,
                sweep.gates.len(),
            )));
        }

        let (_, gates_offset, _, total_bytes) =
            Self::packed_layout(sweep.num_radials, sweep.num_gates);
        let d_base = self.alloc_with_eviction(driver, total_bytes)?;
        let d_azimuths = d_base;
        let d_gates = d_base + (gates_offset as u64);

        if let Err(e) = driver.memcpy_htod(
            d_azimuths,
            &sweep.azimuths_deg[..sweep.num_radials as usize],
        ) {
            let _ = driver.mem_free(d_base);
            return Err(e);
        }
        if let Err(e) = driver.memcpy_htod(d_gates, &sweep.gates[..expected_gates]) {
            let _ = driver.mem_free(d_base);
            return Err(e);
        }

        Ok(self.insert_allocated(
            driver,
            key,
            d_base,
            d_azimuths,
            d_gates,
            sweep.num_radials,
            sweep.num_gates,
            total_bytes,
        ))
    }

    /// Free all VRAM allocations held by the ring.
    pub fn clear(&mut self, driver: &CudaDriver) {
        for (_, entry) in self.entries.drain() {
            let _ = driver.mem_free(entry.d_base);
        }
        self.lru.clear();
        self.used_bytes = 0;
    }
}
