//! Non-blocking async slippy-map basemap tile cache with 6 HTTP worker threads,
//! local disk cache (`cache_dir/{style}/{z}/{x}/{y}.png`), and a 512-tile in-memory LRU.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use image::{ImageFormat, RgbaImage};
use parking_lot::{Condvar, Mutex};
use rs_core::ViewportBounds;
use serde::{Deserialize, Serialize};

const WORKER_COUNT: usize = 6;
const MAX_MEMORY_TILES: usize = 512;
const MAX_QUEUE_LEN: usize = 256;
const FAILURE_COOLDOWN: Duration = Duration::from_secs(30);
const USER_AGENT: &str = "VibeRadarIO/0.1 (weather radar workstation)";
const IMAGERY_DARKEN_FACTOR: f32 = 0.68;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Available slippy-map basemap styles (100% zero-API-key providers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BasemapStyle {
    #[default]
    OpenFreeMapVector,
    EsriDarkGray,
    EsriImagery,
    OpenStreetMapDark,
    VectorOnly,
}

impl BasemapStyle {
    /// All supported basemap styles in UI display order.
    pub fn all() -> &'static [BasemapStyle] {
        &[
            BasemapStyle::OpenFreeMapVector,
            BasemapStyle::EsriDarkGray,
            BasemapStyle::EsriImagery,
            BasemapStyle::OpenStreetMapDark,
            BasemapStyle::VectorOnly,
        ]
    }

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::OpenFreeMapVector => "OpenFreeMap Vector (Free · No Key)",
            Self::EsriDarkGray => "Esri Dark Gray + Labels",
            Self::EsriImagery => "Esri Satellite + Labels",
            Self::OpenStreetMapDark => "OpenStreetMap Dark",
            Self::VectorOnly => "Offline Vector Only",
        }
    }

    /// Filesystem-safe cache directory slug.
    pub fn slug(self) -> &'static str {
        match self {
            Self::OpenFreeMapVector => "openfreemap_vector",
            Self::EsriDarkGray => "esri_dark_gray",
            Self::EsriImagery => "esri_imagery",
            Self::OpenStreetMapDark => "osm_dark",
            Self::VectorOnly => "vector_only",
        }
    }

    /// Returns `true` when this style is rendered via vector tiles (`VectorTileManager`).
    pub fn is_vector_tile_mode(self) -> bool {
        matches!(self, Self::OpenFreeMapVector)
    }

    /// Returns `true` when this style is rendered via raster slippy-map tiles (`TileManager`).
    pub fn is_raster_mode(self) -> bool {
        matches!(
            self,
            Self::EsriDarkGray | Self::EsriImagery | Self::OpenStreetMapDark
        )
    }

    /// HTTPS base raster tile URL for `(z, x, y)`, or `None` for non-raster modes.
    pub fn tile_url(self, z: u8, x: u32, y: u32) -> Option<String> {
        match self {
            Self::EsriDarkGray => Some(format!(
                "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
            )),
            Self::EsriImagery => Some(format!(
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            )),
            Self::OpenStreetMapDark => {
                Some(format!("https://tile.openstreetmap.org/{z}/{x}/{y}.png"))
            }
            Self::OpenFreeMapVector | Self::VectorOnly => None,
        }
    }

    /// Optional HTTPS reference label/border overlay URL composited over the base tile.
    pub fn reference_overlay_url(self, z: u8, x: u32, y: u32) -> Option<String> {
        match self {
            Self::EsriDarkGray | Self::EsriImagery => Some(format!(
                "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
            )),
            Self::OpenFreeMapVector | Self::OpenStreetMapDark | Self::VectorOnly => None,
        }
    }
}

/// Unique slippy-map tile identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileKey {
    pub style: BasemapStyle,
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

/// Decoded RGBA8 basemap tile ready for GPU texture upload.
#[derive(Clone, Debug)]
pub struct DecodedTile {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

struct LruCache {
    capacity: usize,
    tick: u64,
    entries: HashMap<TileKey, (Arc<DecodedTile>, u64)>,
}

impl LruCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            tick: 0,
            entries: HashMap::with_capacity(capacity.min(1024)),
        }
    }

    fn get(&mut self, key: &TileKey) -> Option<Arc<DecodedTile>> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let entry = self.entries.get_mut(key)?;
        entry.1 = tick;
        Some(Arc::clone(&entry.0))
    }

    fn insert(&mut self, key: TileKey, value: Arc<DecodedTile>) {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.0 = value;
            existing.1 = tick;
            return;
        }
        if self.entries.len() >= self.capacity
            && let Some((&evict_key, _)) = self.entries.iter().min_by_key(|(_, (_, ts))| *ts)
        {
            self.entries.remove(&evict_key);
        }
        self.entries.insert(key, (value, tick));
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

struct QueueState {
    queue: VecDeque<TileKey>,
    pending: HashSet<TileKey>,
    failed: HashMap<TileKey, Instant>,
    shutdown: bool,
}

struct SharedState {
    cache_dir: PathBuf,
    lru: Mutex<LruCache>,
    queue_state: Mutex<QueueState>,
    queue_cv: Condvar,
    repaint_cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

/// Asynchronous slippy-map tile fetcher & multi-tier (RAM LRU + disk) cache.
/// Never blocks the UI thread.
pub struct TileManager {
    shared: Arc<SharedState>,
}

impl TileManager {
    /// Create a new `TileManager` backed by `cache_dir` and start 6 background HTTP workers.
    pub fn new(cache_dir: PathBuf) -> Self {
        let shared = Arc::new(SharedState {
            cache_dir,
            lru: Mutex::new(LruCache::new(MAX_MEMORY_TILES)),
            queue_state: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(MAX_QUEUE_LEN),
                pending: HashSet::with_capacity(MAX_QUEUE_LEN),
                failed: HashMap::new(),
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            repaint_cb: Mutex::new(None),
        });

        for idx in 0..WORKER_COUNT {
            let shared_worker = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name(format!("rs-map-tile-{idx}"))
                .spawn(move || worker_loop(shared_worker));
        }

        Self { shared }
    }

    /// Look up `key` in the in-memory LRU cache. If absent, queues an async disk/HTTP load
    /// and returns `None` immediately without blocking.
    pub fn get_or_request(&self, key: TileKey) -> Option<Arc<DecodedTile>> {
        if !key.style.is_raster_mode() {
            return None;
        }
        if key.z > 20 {
            return None;
        }
        let max_coord = 1u32.checked_shl(u32::from(key.z))?;
        if key.x >= max_coord || key.y >= max_coord {
            return None;
        }

        // Fast path: in-memory LRU hit
        if let Some(tile) = self.shared.lru.lock().get(&key) {
            return Some(tile);
        }

        // Slow path: queue async fetch if not already pending or in failure cooldown
        let mut qs = self.shared.queue_state.lock();
        if qs.shutdown || qs.pending.contains(&key) {
            return None;
        }
        if let Some(&failed_at) = qs.failed.get(&key) {
            if failed_at.elapsed() < FAILURE_COOLDOWN {
                return None;
            }
            qs.failed.remove(&key);
        }

        if qs.queue.len() >= MAX_QUEUE_LEN
            && let Some(evicted) = qs.queue.pop_back()
        {
            qs.pending.remove(&evicted);
        }
        qs.pending.insert(key);
        // LIFO prioritization keeps the user's current viewport responsive during fast pan/zoom
        qs.queue.push_front(key);
        drop(qs);

        self.shared.queue_cv.notify_one();
        None
    }

    /// Computes `(TileKey, mx0, my0, mx1, my1)` in normalized Web Mercator `[0, 1]` coordinates
    /// for every slippy-map tile covering `bounds` at `zoom` (clamped cleanly to `z in 2..=14`).
    /// Returns an empty vector for non-raster modes (`OpenFreeMapVector`, `VectorOnly`).
    pub fn visible_tiles(
        bounds: &ViewportBounds,
        zoom: f64,
        style: BasemapStyle,
    ) -> Vec<(TileKey, f64, f64, f64, f64)> {
        if !style.is_raster_mode() {
            return Vec::new();
        }
        if !bounds.mx_min.is_finite()
            || !bounds.mx_max.is_finite()
            || !bounds.my_min.is_finite()
            || !bounds.my_max.is_finite()
            || bounds.mx_max <= bounds.mx_min
            || bounds.my_max <= bounds.my_min
        {
            return Vec::new();
        }

        let z = if zoom.is_finite() {
            (zoom.round() as i32).clamp(2, 14) as u8
        } else {
            4
        };
        let n = 1u32 << z;
        let n_i64 = i64::from(n);
        let n_f = f64::from(n);

        let y_start = (bounds.my_min * n_f).floor() as i64;
        let y_end = (bounds.my_max * n_f).ceil() as i64 - 1;
        let ty_min = y_start.max(0);
        let ty_max = y_end.min(n_i64 - 1);
        if ty_min > ty_max {
            return Vec::new();
        }

        let x_start = (bounds.mx_min * n_f).floor() as i64;
        let x_end = (bounds.mx_max * n_f).ceil() as i64 - 1;
        if x_start > x_end {
            return Vec::new();
        }

        let (tx_min, tx_max) = if x_end - x_start + 1 >= n_i64 {
            (0, n_i64 - 1)
        } else {
            (x_start, x_end)
        };

        let cols = (tx_max - tx_min + 1) as usize;
        let rows = (ty_max - ty_min + 1) as usize;
        let mut out = Vec::with_capacity(cols.saturating_mul(rows));

        for ty in ty_min..=ty_max {
            let y = ty as u32;
            let my0 = ty as f64 / n_f;
            let my1 = (ty + 1) as f64 / n_f;
            for tx in tx_min..=tx_max {
                let x = tx.rem_euclid(n_i64) as u32;
                let mx0 = tx as f64 / n_f;
                let mx1 = (tx + 1) as f64 / n_f;
                out.push((TileKey { style, z, x, y }, mx0, my0, mx1, my1));
            }
        }
        out
    }

    /// Number of decoded tiles currently resident in the in-memory LRU cache.
    pub fn cached_count(&self) -> usize {
        self.shared.lru.lock().len()
    }

    /// Number of tile fetches currently queued or in-flight across background workers.
    pub fn pending_count(&self) -> usize {
        self.shared.queue_state.lock().pending.len()
    }

    /// Register a callback invoked immediately on a worker thread whenever a tile finishes loading.
    pub fn set_repaint_callback(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        *self.shared.repaint_cb.lock() = Some(cb);
    }

    /// Clears the in-memory decoded tile LRU cache (leaves disk cache intact).
    pub fn clear_memory_cache(&self) {
        self.shared.lru.lock().clear();
    }
}

impl Drop for TileManager {
    fn drop(&mut self) {
        let mut qs = self.shared.queue_state.lock();
        qs.shutdown = true;
        qs.queue.clear();
        drop(qs);
        self.shared.queue_cv.notify_all();
    }
}

fn tile_disk_path(cache_dir: &Path, key: TileKey) -> PathBuf {
    cache_dir
        .join(key.style.slug())
        .join(key.z.to_string())
        .join(key.x.to_string())
        .join(format!("{}.png", key.y))
}

fn decode_rgba_image(bytes: &[u8]) -> Option<RgbaImage> {
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    if width == 0 || height == 0 {
        return None;
    }
    Some(rgba)
}

fn decode_tile_bytes(bytes: &[u8]) -> Option<DecodedTile> {
    let rgba = decode_rgba_image(bytes)?;
    let (width, height) = rgba.dimensions();
    Some(DecodedTile {
        width,
        height,
        rgba: rgba.into_raw(),
    })
}

fn encode_png(img: &RgbaImage) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .ok()?;
    Some(out)
}

/// Alpha-composites `overlay` over `base` in place using straight-alpha source-over blending.
fn alpha_composite_over(base: &mut RgbaImage, overlay: &RgbaImage) {
    let (bw, bh) = base.dimensions();
    let resized;
    let src = if overlay.dimensions() == (bw, bh) {
        overlay
    } else {
        resized = image::imageops::resize(overlay, bw, bh, image::imageops::FilterType::Triangle);
        &resized
    };

    for (dst_px, src_px) in base
        .as_mut()
        .chunks_exact_mut(4)
        .zip(src.as_raw().chunks_exact(4))
    {
        let sa = u32::from(src_px[3]);
        if sa == 0 {
            continue;
        }
        if sa == 255 {
            dst_px.copy_from_slice(src_px);
            continue;
        }
        let inv_a = 255 - sa;
        let da = u32::from(dst_px[3]);
        if da == 255 {
            dst_px[0] =
                ((u32::from(src_px[0]) * sa + u32::from(dst_px[0]) * inv_a + 127) / 255) as u8;
            dst_px[1] =
                ((u32::from(src_px[1]) * sa + u32::from(dst_px[1]) * inv_a + 127) / 255) as u8;
            dst_px[2] =
                ((u32::from(src_px[2]) * sa + u32::from(dst_px[2]) * inv_a + 127) / 255) as u8;
            dst_px[3] = 255;
        } else {
            let da_scaled = (da * inv_a + 127) / 255;
            let out_a = (sa + da_scaled).min(255);
            if out_a > 0 {
                dst_px[0] =
                    ((u32::from(src_px[0]) * sa + u32::from(dst_px[0]) * da_scaled + out_a / 2)
                        / out_a)
                        .min(255) as u8;
                dst_px[1] =
                    ((u32::from(src_px[1]) * sa + u32::from(dst_px[1]) * da_scaled + out_a / 2)
                        / out_a)
                        .min(255) as u8;
                dst_px[2] =
                    ((u32::from(src_px[2]) * sa + u32::from(dst_px[2]) * da_scaled + out_a / 2)
                        / out_a)
                        .min(255) as u8;
            }
            dst_px[3] = out_a as u8;
        }
    }
}

/// Scales RGB channels in place so bright radar reflectivity stands out over satellite imagery.
fn darken_imagery(img: &mut RgbaImage, factor: f32) {
    for px in img.as_mut().chunks_exact_mut(4) {
        px[0] = (f32::from(px[0]) * factor).round().clamp(0.0, 255.0) as u8;
        px[1] = (f32::from(px[1]) * factor).round().clamp(0.0, 255.0) as u8;
        px[2] = (f32::from(px[2]) * factor).round().clamp(0.0, 255.0) as u8;
    }
}

/// Transforms light-mode OpenStreetMap tiles into dark slate obsidian mode (`invert` + hue
/// preservation + cool blue-slate tint) to match RadarScope's obsidian theme.
fn transform_osm_dark(img: &mut RgbaImage) {
    for px in img.as_mut().chunks_exact_mut(4) {
        let r = f32::from(px[0]) / 255.0;
        let g = f32::from(px[1]) / 255.0;
        let b = f32::from(px[2]) / 255.0;

        // Invert lightness while preserving hue (invert(100%) + hue-rotate(180deg))
        let min_c = r.min(g).min(b);
        let max_c = r.max(g).max(b);
        let sum = min_c + max_c;
        let mut nr = (1.0 - sum + r).clamp(0.0, 1.0);
        let mut ng = (1.0 - sum + g).clamp(0.0, 1.0);
        let mut nb = (1.0 - sum + b).clamp(0.0, 1.0);

        // Gently desaturate so bright radar returns remain vivid
        let luma = 0.2126 * nr + 0.7152 * ng + 0.0722 * nb;
        nr = luma + (nr - luma) * 0.55;
        ng = luma + (ng - luma) * 0.55;
        nb = luma + (nb - luma) * 0.55;

        // Cool blue-slate obsidian tint with a subtle obsidian floor
        px[0] = (nr * 0.72 * 255.0 + 8.0).round().clamp(0.0, 255.0) as u8;
        px[1] = (ng * 0.80 * 255.0 + 11.0).round().clamp(0.0, 255.0) as u8;
        px[2] = (nb * 0.92 * 255.0 + 16.0).round().clamp(0.0, 255.0) as u8;
    }
}

fn fetch_tile_bytes(client: &reqwest::blocking::Client, url: &str) -> Option<Vec<u8>> {
    let resp = client.get(url).send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.bytes().ok().map(|b| b.to_vec())
}

fn write_disk_cache_atomic(path: &Path, bytes: &[u8]) {
    let Some(parent) = path.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("tile"),
        seq
    );
    let tmp_path = parent.join(tmp_name);
    if fs::write(&tmp_path, bytes).is_ok() && fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

fn worker_loop(shared: Arc<SharedState>) {
    let client = reqwest::blocking::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(15))
        .build()
        .ok();

    loop {
        let key = {
            let mut qs = shared.queue_state.lock();
            loop {
                if qs.shutdown {
                    return;
                }
                if let Some(k) = qs.queue.pop_front() {
                    break k;
                }
                shared.queue_cv.wait(&mut qs);
            }
        };

        let decoded = load_or_fetch_tile(&shared.cache_dir, client.as_ref(), key);

        match decoded {
            Some(tile) => {
                shared.lru.lock().insert(key, Arc::new(tile));
                {
                    let mut qs = shared.queue_state.lock();
                    qs.pending.remove(&key);
                    qs.failed.remove(&key);
                }
                let cb = shared.repaint_cb.lock().clone();
                if let Some(cb) = cb {
                    cb();
                }
            }
            None => {
                let mut qs = shared.queue_state.lock();
                qs.pending.remove(&key);
                qs.failed.insert(key, Instant::now());
            }
        }
    }
}

fn load_or_fetch_tile(
    cache_dir: &Path,
    client: Option<&reqwest::blocking::Client>,
    key: TileKey,
) -> Option<DecodedTile> {
    let path = tile_disk_path(cache_dir, key);

    // 1. Check local disk cache first
    if let Ok(bytes) = fs::read(&path) {
        if let Some(tile) = decode_tile_bytes(&bytes) {
            return Some(tile);
        }
        // Remove corrupt cached file so we can re-fetch cleanly
        let _ = fs::remove_file(&path);
    }

    // 2. Fetch over HTTPS and apply style-specific compositing/dark-mode processing
    let url = key.style.tile_url(key.z, key.x, key.y)?;
    let client = client?;
    let base_bytes = fetch_tile_bytes(client, &url)?;
    let mut img = decode_rgba_image(&base_bytes)?;

    match key.style {
        BasemapStyle::EsriDarkGray => {
            if let Some(ref_url) = key.style.reference_overlay_url(key.z, key.x, key.y)
                && let Some(ref_bytes) = fetch_tile_bytes(client, &ref_url)
                && let Some(overlay) = decode_rgba_image(&ref_bytes)
            {
                alpha_composite_over(&mut img, &overlay);
            }
        }
        BasemapStyle::EsriImagery => {
            darken_imagery(&mut img, IMAGERY_DARKEN_FACTOR);
            if let Some(ref_url) = key.style.reference_overlay_url(key.z, key.x, key.y)
                && let Some(ref_bytes) = fetch_tile_bytes(client, &ref_url)
                && let Some(overlay) = decode_rgba_image(&ref_bytes)
            {
                alpha_composite_over(&mut img, &overlay);
            }
        }
        BasemapStyle::OpenStreetMapDark => {
            transform_osm_dark(&mut img);
        }
        BasemapStyle::OpenFreeMapVector | BasemapStyle::VectorOnly => return None,
    }

    if let Some(png_bytes) = encode_png(&img) {
        write_disk_cache_atomic(&path, &png_bytes);
    }

    let (width, height) = img.dimensions();
    Some(DecodedTile {
        width,
        height,
        rgba: img.into_raw(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use rs_core::MercatorCamera;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn basemap_style_metadata_and_zero_api_key_urls() {
        assert_eq!(BasemapStyle::default(), BasemapStyle::OpenFreeMapVector);
        assert_eq!(
            BasemapStyle::all(),
            &[
                BasemapStyle::OpenFreeMapVector,
                BasemapStyle::EsriDarkGray,
                BasemapStyle::EsriImagery,
                BasemapStyle::OpenStreetMapDark,
                BasemapStyle::VectorOnly,
            ]
        );

        assert_eq!(
            BasemapStyle::OpenFreeMapVector.label(),
            "OpenFreeMap Vector (Free · No Key)"
        );
        assert_eq!(
            BasemapStyle::EsriDarkGray.label(),
            "Esri Dark Gray + Labels"
        );
        assert_eq!(BasemapStyle::EsriImagery.label(), "Esri Satellite + Labels");
        assert_eq!(
            BasemapStyle::OpenStreetMapDark.label(),
            "OpenStreetMap Dark"
        );
        assert_eq!(BasemapStyle::VectorOnly.label(), "Offline Vector Only");

        assert_eq!(BasemapStyle::OpenFreeMapVector.slug(), "openfreemap_vector");
        assert_eq!(BasemapStyle::EsriDarkGray.slug(), "esri_dark_gray");
        assert_eq!(BasemapStyle::EsriImagery.slug(), "esri_imagery");
        assert_eq!(BasemapStyle::OpenStreetMapDark.slug(), "osm_dark");
        assert_eq!(BasemapStyle::VectorOnly.slug(), "vector_only");

        assert!(BasemapStyle::OpenFreeMapVector.is_vector_tile_mode());
        assert!(!BasemapStyle::OpenFreeMapVector.is_raster_mode());
        assert!(BasemapStyle::EsriDarkGray.is_raster_mode());
        assert!(BasemapStyle::EsriImagery.is_raster_mode());
        assert!(BasemapStyle::OpenStreetMapDark.is_raster_mode());
        assert!(!BasemapStyle::VectorOnly.is_raster_mode());
        assert!(!BasemapStyle::VectorOnly.is_vector_tile_mode());

        assert_eq!(BasemapStyle::OpenFreeMapVector.tile_url(7, 29, 50), None);
        assert_eq!(BasemapStyle::VectorOnly.tile_url(7, 29, 50), None);
        assert_eq!(
            BasemapStyle::EsriDarkGray.tile_url(7, 29, 50).as_deref(),
            Some(
                "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/7/50/29"
            )
        );
        assert_eq!(
            BasemapStyle::EsriDarkGray
                .reference_overlay_url(7, 29, 50)
                .as_deref(),
            Some(
                "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/7/50/29"
            )
        );
        assert_eq!(
            BasemapStyle::EsriImagery.tile_url(7, 29, 50).as_deref(),
            Some(
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/7/50/29"
            )
        );
        assert_eq!(
            BasemapStyle::EsriImagery
                .reference_overlay_url(7, 29, 50)
                .as_deref(),
            Some(
                "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/7/50/29"
            )
        );
        assert_eq!(
            BasemapStyle::OpenStreetMapDark
                .tile_url(7, 29, 50)
                .as_deref(),
            Some("https://tile.openstreetmap.org/7/29/50.png")
        );
        assert_eq!(
            BasemapStyle::OpenStreetMapDark.reference_overlay_url(7, 29, 50),
            None
        );
    }

    #[test]
    fn visible_tiles_exact_non_overlapping_mercator_coverage() {
        let cam = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 7.2,
        };
        let bounds = cam.viewport_bounds(1280.0, 720.0);
        let tiles = TileManager::visible_tiles(&bounds, cam.zoom, BasemapStyle::EsriDarkGray);
        assert!(!tiles.is_empty());

        let expected_z = 7u8;
        let expected_span = 1.0 / (1u32 << expected_z) as f64;
        let mut keys = HashSet::new();
        let mut union_mx_min = f64::INFINITY;
        let mut union_mx_max = f64::NEG_INFINITY;
        let mut union_my_min = f64::INFINITY;
        let mut union_my_max = f64::NEG_INFINITY;

        for (i, &(k, mx0, my0, mx1, my1)) in tiles.iter().enumerate() {
            assert_eq!(k.z, expected_z);
            assert_eq!(k.style, BasemapStyle::EsriDarkGray);
            assert!(keys.insert(k), "duplicate tile key emitted: {k:?}");
            assert!((mx1 - mx0 - expected_span).abs() < 1e-12);
            assert!((my1 - my0 - expected_span).abs() < 1e-12);
            assert!(mx0 < mx1 && my0 < my1);

            union_mx_min = union_mx_min.min(mx0);
            union_mx_max = union_mx_max.max(mx1);
            union_my_min = union_my_min.min(my0);
            union_my_max = union_my_max.max(my1);

            // Verify zero pairwise overlap with all other tiles
            for &(other_k, omx0, omy0, omx1, omy1) in tiles.iter().skip(i + 1) {
                let overlap_x = mx0.max(omx0) < mx1.min(omx1) - 1e-12;
                let overlap_y = my0.max(omy0) < my1.min(omy1) - 1e-12;
                assert!(
                    !(overlap_x && overlap_y),
                    "tiles {k:?} and {other_k:?} overlap!"
                );
            }
        }

        // Verify union completely covers viewport bounds
        assert!(union_mx_min <= bounds.mx_min + 1e-12);
        assert!(union_mx_max >= bounds.mx_max - 1e-12);
        assert!(union_my_min <= bounds.my_min + 1e-12);
        assert!(union_my_max >= bounds.my_max - 1e-12);

        // Verify total area equals exact union rectangle area (zero gaps, zero overlaps)
        let sum_area: f64 = tiles
            .iter()
            .map(|(_, x0, y0, x1, y1)| (x1 - x0) * (y1 - y0))
            .sum();
        let union_area = (union_mx_max - union_mx_min) * (union_my_max - union_my_min);
        assert!(
            (sum_area - union_area).abs() < 1e-12,
            "tile sum area {sum_area} != union area {union_area}"
        );

        // Verify zoom clamping to 2..=14 and non-raster modes returning empty
        let low = TileManager::visible_tiles(&bounds, 0.2, BasemapStyle::EsriImagery);
        assert!(low.iter().all(|(k, ..)| k.z == 2));
        let high = TileManager::visible_tiles(&bounds, 19.5, BasemapStyle::OpenStreetMapDark);
        assert!(high.iter().all(|(k, ..)| k.z == 14));
        assert!(
            TileManager::visible_tiles(&bounds, 7.0, BasemapStyle::OpenFreeMapVector).is_empty()
        );
        assert!(TileManager::visible_tiles(&bounds, 7.0, BasemapStyle::VectorOnly).is_empty());
    }

    #[test]
    fn compositing_darkening_and_osm_dark_transform() {
        // Alpha compositing: opaque base + semi-transparent label overlay
        let mut base = RgbaImage::from_pixel(4, 4, Rgba([20, 40, 60, 255]));
        let mut overlay = RgbaImage::from_pixel(4, 4, Rgba([0, 0, 0, 0]));
        overlay.put_pixel(1, 1, Rgba([220, 220, 220, 128]));
        overlay.put_pixel(2, 2, Rgba([255, 255, 255, 255]));
        alpha_composite_over(&mut base, &overlay);
        assert_eq!(*base.get_pixel(0, 0), Rgba([20, 40, 60, 255]));
        assert_eq!(*base.get_pixel(2, 2), Rgba([255, 255, 255, 255]));
        let blended = *base.get_pixel(1, 1);
        assert!(blended[0] > 100 && blended[0] < 140);
        assert_eq!(blended[3], 255);

        // Satellite imagery darkening by ~0.68x
        let mut sat = RgbaImage::from_pixel(2, 2, Rgba([100, 200, 250, 255]));
        darken_imagery(&mut sat, IMAGERY_DARKEN_FACTOR);
        assert_eq!(*sat.get_pixel(0, 0), Rgba([68, 136, 170, 255]));

        // OSM dark mode transform: blinding white land -> dark cool obsidian slate,
        // dark text -> crisp light cool label, light blue water -> dark cool slate blue
        let mut osm = RgbaImage::new(3, 1);
        osm.put_pixel(0, 0, Rgba([242, 239, 233, 255])); // OSM land
        osm.put_pixel(1, 0, Rgba([20, 20, 20, 255])); // OSM dark text
        osm.put_pixel(2, 0, Rgba([170, 211, 223, 255])); // OSM water
        transform_osm_dark(&mut osm);

        let land = *osm.get_pixel(0, 0);
        let text = *osm.get_pixel(1, 0);
        let water = *osm.get_pixel(2, 0);
        assert!(
            land[0] < 40 && land[1] < 40 && land[2] < 45,
            "land too bright: {land:?}"
        );
        assert!(
            land[2] >= land[0],
            "land should have cool blue-slate tint: {land:?}"
        );
        assert!(
            text[0] > 160 && text[1] > 180 && text[2] > 200,
            "text too dim: {text:?}"
        );
        assert!(
            water[2] > water[0] && water[2] < 110,
            "water should stay dark cool blue: {water:?}"
        );
    }

    #[test]
    fn disk_cache_async_decode_and_repaint_callback() {
        let temp_dir =
            std::env::temp_dir().join(format!("rs_map_tile_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);

        let key = TileKey {
            style: BasemapStyle::EsriDarkGray,
            z: 7,
            x: 29,
            y: 50,
        };
        let path = tile_disk_path(&temp_dir, key);
        fs::create_dir_all(path.parent().unwrap()).unwrap();

        // Create a valid 4x4 PNG in the disk cache
        let img = RgbaImage::from_pixel(4, 4, Rgba([12, 34, 56, 255]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        fs::write(&path, &png_bytes).unwrap();

        let mgr = TileManager::new(temp_dir.clone());
        let repainted = Arc::new(AtomicBool::new(false));
        let repainted_clone = Arc::clone(&repainted);
        mgr.set_repaint_callback(Arc::new(move || {
            repainted_clone.store(true, Ordering::SeqCst);
        }));

        // Non-raster styles never queue fetches
        assert!(
            mgr.get_or_request(TileKey {
                style: BasemapStyle::OpenFreeMapVector,
                z: 7,
                x: 29,
                y: 50,
            })
            .is_none()
        );
        assert_eq!(mgr.pending_count(), 0);

        // First call returns None and queues async disk read
        assert!(mgr.get_or_request(key).is_none());

        let deadline = Instant::now() + Duration::from_secs(3);
        let tile = loop {
            if let Some(t) = mgr.get_or_request(key) {
                break t;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for disk-cached tile"
            );
            thread::sleep(Duration::from_millis(10));
        };

        assert_eq!(tile.width, 4);
        assert_eq!(tile.height, 4);
        assert_eq!(tile.rgba.len(), 4 * 4 * 4);
        assert_eq!(&tile.rgba[0..4], &[12, 34, 56, 255]);
        assert_eq!(mgr.cached_count(), 1);
        assert_eq!(mgr.pending_count(), 0);
        assert!(repainted.load(Ordering::SeqCst));

        drop(mgr);
        let _ = fs::remove_dir_all(&temp_dir);
    }
}
