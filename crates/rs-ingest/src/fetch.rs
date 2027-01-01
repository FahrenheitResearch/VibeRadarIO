//! High-throughput radar data ingestion: local parallel Rayon decoder, live US real-time
//! NEXRAD Level II chunk streamer with archive fallback, international provider live loader,
//! and 32-stream parallel AWS S3 historical archive downloader.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, NaiveDate, Utc};
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use recast_radar_core::model::{Volume, merge_volumes};
use recast_radar_data::sites::SiteRef;
use recast_radar_data::{
    LEVEL2_ARCHIVE_BUCKET, Level2ArchiveWindowRequest, S3Object, community_feeds, download_object,
    download_realtime_volume, fetch_volume_bytes, international, latest_level2_object,
    latest_realtime_level2_volume, level2_object_time_utc, level2_objects_for_date, polling,
    recent_level2_objects, select_level2_objects_for_window,
};
use recast_radar_io::read_supported_volume_bytes;
use rs_core::frame::CompactFrame;
use thiserror::Error;

use crate::convert::volume_to_compact_frame;
use crate::sites::{SiteInfo, SiteNetwork, find_site};

/// Maximum parallel HTTP/decode worker streams for bulk S3 archive & recent loop downloads.
const MAX_PARALLEL_S3_STREAMS: usize = 32;
/// Maximum parallel S3 date-prefix listing streams for multi-day archive windows.
const MAX_PARALLEL_LIST_STREAMS: usize = 8;
/// Maximum parallel part downloads for split international feeds (DWD, SHMU, CHMI, ORD).
const MAX_PARALLEL_INTL_PARTS: usize = 12;

/// Errors produced by radar ingestion, network fetch, or volume decoding.
#[derive(Debug, Error)]
pub enum IngestError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("data source error: {0}")]
    DataSource(#[from] recast_radar_data::DataSourceError),
    #[error("radar decode error: {0}")]
    Decode(#[from] recast_radar_io::IoError),
    #[error("volume merge error: {0}")]
    Merge(#[from] recast_radar_core::model::MergeError),
    #[error("radar site not found: {0}")]
    SiteNotFound(String),
    #[error("provider error: {0}")]
    Provider(String),
    #[error("no radar frames found: {0}")]
    NoFrames(String),
    #[error("operation cancelled")]
    Cancelled,
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Live progress update emitted as frames arrive from local or parallel S3 ingestion.
#[derive(Clone, Debug)]
pub struct LoadProgress {
    pub completed: usize,
    pub total: usize,
    pub status: String,
}

/// Default local disk cache directory (`%LOCALAPPDATA%\VibeRadarIO\cache` on Windows,
/// falling back to the system temp directory).
pub fn default_cache_dir() -> PathBuf {
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA")
        && !local_app_data.is_empty()
    {
        return PathBuf::from(local_app_data)
            .join("VibeRadarIO")
            .join("cache");
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("VibeRadarIO");
    }
    std::env::temp_dir().join("VibeRadarIO").join("cache")
}

/// Decode a single local radar file (NEXRAD Level II/III, ODIM_H5, CfRadial 1/2, DORADE,
/// JMA GRIB2 tar, Meteo-France BUFR, gzip/zip wrapped) into a [`CompactFrame`].
pub fn load_local_file(path: &Path) -> Result<Arc<CompactFrame>, IngestError> {
    let bytes = fs::read(path)?;
    let source_label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("local_file");
    decode_bytes_to_frame(&bytes, None, source_label)
}

/// Decode every radar file in `dir` in parallel using Rayon, streaming each decoded frame
/// immediately via `on_frame` and returning all decoded frames sorted chronologically.
pub fn load_local_dir_parallel(
    dir: &Path,
    on_frame: impl Fn(Arc<CompactFrame>, LoadProgress) + Send + Sync,
) -> Result<Vec<Arc<CompactFrame>>, IngestError> {
    if !dir.is_dir() {
        return Err(IngestError::InvalidArgument(format!(
            "not a directory: {}",
            dir.display()
        )));
    }

    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && is_candidate_local_radar_file(&path) {
            paths.push(path);
        }
    }
    paths.sort();

    if paths.is_empty() {
        return Err(IngestError::NoFrames(format!(
            "no radar files in {}",
            dir.display()
        )));
    }

    let total = paths.len();
    let completed = AtomicUsize::new(0);
    let first_error: Mutex<Option<IngestError>> = Mutex::new(None);

    let mut frames: Vec<Arc<CompactFrame>> = paths
        .par_iter()
        .filter_map(|path| match load_local_file(path) {
            Ok(frame) => {
                let done = completed.fetch_add(1, Ordering::AcqRel) + 1;
                let file_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("radar");
                on_frame(
                    Arc::clone(&frame),
                    LoadProgress {
                        completed: done,
                        total,
                        status: format!("Decoded {file_name} ({done}/{total})"),
                    },
                );
                Some(frame)
            }
            Err(err) => {
                if let Ok(mut slot) = first_error.lock()
                    && slot.is_none()
                {
                    *slot = Some(err);
                }
                None
            }
        })
        .collect();

    if frames.is_empty() {
        if let Ok(mut slot) = first_error.lock()
            && let Some(err) = slot.take()
        {
            return Err(err);
        }
        return Err(IngestError::NoFrames(format!(
            "failed to decode any radar files in {}",
            dir.display()
        )));
    }

    sort_frames_chronological(&mut frames);
    Ok(frames)
}

/// Fetch the latest live frame for a US NEXRAD/TDWR site.
///
/// Tries real-time AWS Level II chunks (`unidata-nexrad-level2-chunks`) first for lowest latency,
/// automatically falling back to the latest complete volume in the Level II archive bucket
/// (`unidata-nexrad-level2`) if chunks are unavailable (e.g. TDWR or brief volume rollover).
pub fn fetch_live_us_latest(
    site_id: &str,
    cache_dir: Option<&Path>,
) -> Result<Arc<CompactFrame>, IngestError> {
    let site = site_id.trim().to_ascii_uppercase();
    if site.is_empty() {
        return Err(IngestError::SiteNotFound("empty site id".to_owned()));
    }

    let cache_root = resolve_cache_dir(cache_dir);
    let site_cache = cache_root.join("level2").join(&site);
    let fallback_site = find_site(&site);

    // 1. Try real-time AWS Level II chunks FIRST.
    if let Ok(rt_vol) = latest_realtime_level2_volume(&site)
        && let Ok(downloaded) = download_realtime_volume(&rt_vol, &site_cache)
        && let Ok(bytes) = fs::read(&downloaded.path)
        && let Ok(vol) = read_supported_volume_bytes(&bytes)
        && !vol.sweeps.is_empty()
    {
        let state = if rt_vol.complete {
            "complete"
        } else {
            "live"
        };
        let label = format!(
            "LIVE {site} v{:03} ({} chunks, {state})",
            rt_vol.volume_id,
            rt_vol.chunks.len()
        );
        return Ok(Arc::new(volume_to_compact_frame(
            &vol,
            fallback_site,
            &label,
        )));
    }

    // 2. Fallback to latest Level II archive volume (covers TDWR and rollover gaps).
    let object = latest_level2_object(&site, 2)?;
    let downloaded = download_object(LEVEL2_ARCHIVE_BUCKET, object, &site_cache)?;
    let bytes = fs::read(&downloaded.path)?;
    let label = downloaded
        .object
        .key
        .rsplit('/')
        .next()
        .unwrap_or(&downloaded.object.key);
    decode_bytes_to_frame(&bytes, fallback_site, label)
}

/// Fetch the latest live frame for any global site (US WSR-88D, TDWR, community research feed,
/// or international radar provider).
pub fn fetch_live_site(
    site: &SiteInfo,
    cache_dir: Option<&Path>,
) -> Result<Arc<CompactFrame>, IngestError> {
    match &site.site_ref {
        SiteRef::Us { level2_id } => {
            if matches!(site.network, SiteNetwork::Research)
                && let Some(feed) = community_feeds::community_feeds()
                    .iter()
                    .find(|f| f.id.eq_ignore_ascii_case(level2_id))
            {
                let sv = polling::latest_volume_or_single_site(feed.poll_url)
                    .map_err(|err| IngestError::Provider(format!("{}: {err}", feed.id)))?;
                let bytes = fetch_volume_bytes(&sv.url)?;
                return decode_bytes_to_frame(&bytes, Some(site), &sv.entry.name);
            }
            fetch_live_us_latest(level2_id, cache_dir)
        }
        SiteRef::Intl {
            provider_id,
            site_id,
        } => fetch_live_international(site, provider_id, site_id, cache_dir),
        _ => fetch_live_us_latest(&site.code, cache_dir),
    }
}

fn fetch_live_international(
    site: &SiteInfo,
    provider_id: &str,
    site_id: &str,
    cache_dir: Option<&Path>,
) -> Result<Arc<CompactFrame>, IngestError> {
    let provider = international::intl_providers()
        .into_iter()
        .find(|p| p.id() == provider_id)
        .ok_or_else(|| {
            IngestError::Provider(format!("unknown international provider '{provider_id}'"))
        })?;

    let plan = provider
        .latest(site_id)
        .map_err(|err| IngestError::Provider(format!("{provider_id}/{site_id}: {err}")))?;

    if plan.parts.is_empty() {
        return Err(IngestError::NoFrames(format!(
            "{provider_id}/{site_id} returned an empty frame plan"
        )));
    }

    let intl_cache = cache_dir.map(|root| root.join("intl").join(provider_id));
    if let Some(dir) = &intl_cache {
        let _ = fs::create_dir_all(dir);
    }

    // Download & decode parts (in parallel for multi-part split feeds like DWD/SHMU/CHMI/ORD).
    let decoded_parts: Vec<Result<Volume, IngestError>> = if plan.parts.len() == 1 {
        let bytes = fetch_intl_part_bytes(
            &plan.parts[0].url,
            &plan.identity,
            0,
            intl_cache.as_deref(),
        )?;
        vec![read_supported_volume_bytes(&bytes).map_err(IngestError::from)]
    } else {
        let workers = plan.parts.len().min(MAX_PARALLEL_INTL_PARTS);
        run_in_pool(workers, || {
            plan.parts
                .par_iter()
                .enumerate()
                .map(|(idx, part)| {
                    let bytes = fetch_intl_part_bytes(
                        &part.url,
                        &plan.identity,
                        idx,
                        intl_cache.as_deref(),
                    )?;
                    read_supported_volume_bytes(&bytes).map_err(IngestError::from)
                })
                .collect()
        })
    };

    let mut volumes = Vec::with_capacity(decoded_parts.len());
    let mut first_err: Option<IngestError> = None;
    for res in decoded_parts {
        match res {
            Ok(vol) => volumes.push(vol),
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }

    if volumes.is_empty() {
        return Err(first_err.unwrap_or_else(|| {
            IngestError::NoFrames(format!("{provider_id}/{site_id}: no decodable parts"))
        }));
    }

    let volume = if plan.merge && volumes.len() > 1 {
        let (merged, _report) = merge_volumes(volumes)?;
        merged
    } else {
        volumes.into_iter().next().ok_or_else(|| {
            IngestError::NoFrames(format!("{provider_id}/{site_id}: missing volume"))
        })?
    };

    Ok(Arc::new(volume_to_compact_frame(
        &volume,
        Some(site),
        &plan.identity,
    )))
}

fn fetch_intl_part_bytes(
    url: &str,
    identity: &str,
    part_idx: usize,
    cache_dir: Option<&Path>,
) -> Result<Vec<u8>, IngestError> {
    if let Some(dir) = cache_dir {
        let hash = fnv1a64_parts(&[identity.as_bytes(), url.as_bytes()]);
        let cache_path = dir.join(format!("part_{part_idx:02}_{hash:016x}.bin"));
        if let Ok(bytes) = fs::read(&cache_path)
            && !bytes.is_empty()
        {
            return Ok(bytes);
        }
        let bytes = fetch_volume_bytes(url)?;
        let tmp = dir.join(format!("part_{part_idx:02}_{hash:016x}.tmp"));
        if fs::write(&tmp, &bytes).is_ok() {
            let _ = fs::rename(&tmp, &cache_path);
        }
        return Ok(bytes);
    }
    Ok(fetch_volume_bytes(url)?)
}

/// Fetch a rolling recent loop of up to `max_frames` Level II volumes for a US site,
/// downloading and decoding in parallel across up to 32 streams while streaming each decoded
/// frame immediately via `on_frame`.
pub fn fetch_recent_us_loop(
    site_id: &str,
    max_frames: usize,
    cache_dir: Option<&Path>,
    cancel: &AtomicBool,
    on_frame: impl Fn(Arc<CompactFrame>, LoadProgress) + Send + Sync,
) -> Result<Vec<Arc<CompactFrame>>, IngestError> {
    if max_frames == 0 {
        return Ok(Vec::new());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(IngestError::Cancelled);
    }

    let site = site_id.trim().to_ascii_uppercase();
    if site.is_empty() {
        return Err(IngestError::SiteNotFound("empty site id".to_owned()));
    }

    // ~200-300 Level II volumes per 24h during active severe weather; scale lookback days smoothly.
    let days_back = ((max_frames as i64) / 180 + 2).clamp(2, 14);
    let mut objects = recent_level2_objects(&site, days_back, max_frames)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(IngestError::Cancelled);
    }
    // `recent_level2_objects` returns newest first; reverse to oldest-first chronological order.
    objects.reverse();

    download_and_decode_s3_objects_parallel(&site, &objects, cache_dir, cancel, on_frame)
}

/// Fetch a historical archive window `[start_utc, end_utc]` for a US NEXRAD/TDWR site from AWS S3
/// (`unidata-nexrad-level2`), supporting multi-day windows up to 1,000+ frames!
///
/// Lists dates in parallel, downloads with local disk caching across up to 32 concurrent streams,
/// decodes via `recast-radar-io`, and streams each `CompactFrame` via `on_frame` as soon as ready.
pub fn fetch_archive_window_parallel(
    site_id: &str,
    start_utc: DateTime<Utc>,
    end_utc: DateTime<Utc>,
    max_frames: usize,
    cache_dir: Option<&Path>,
    cancel: &AtomicBool,
    on_frame: impl Fn(Arc<CompactFrame>, LoadProgress) + Send + Sync,
) -> Result<Vec<Arc<CompactFrame>>, IngestError> {
    if max_frames == 0 {
        return Ok(Vec::new());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(IngestError::Cancelled);
    }
    if end_utc < start_utc {
        return Err(IngestError::InvalidArgument(format!(
            "archive window end ({end_utc}) precedes start ({start_utc})"
        )));
    }

    let site = site_id.trim().to_ascii_uppercase();
    if site.is_empty() {
        return Err(IngestError::SiteNotFound("empty site id".to_owned()));
    }

    let dates = inclusive_date_range(start_utc.date_naive(), end_utc.date_naive());
    let list_workers = dates.len().clamp(1, MAX_PARALLEL_LIST_STREAMS);
    let first_list_err: Mutex<Option<recast_radar_data::DataSourceError>> = Mutex::new(None);

    let per_day: Vec<Vec<S3Object>> = run_in_pool(list_workers, || {
        dates
            .par_iter()
            .filter_map(|&date| {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                match level2_objects_for_date(&site, date) {
                    Ok(objs) => Some(objs),
                    Err(err) if err.is_not_found() => Some(Vec::new()),
                    Err(err) => {
                        if let Ok(mut slot) = first_list_err.lock()
                            && slot.is_none()
                        {
                            *slot = Some(err);
                        }
                        None
                    }
                }
            })
            .collect()
    });

    if cancel.load(Ordering::Relaxed) {
        return Err(IngestError::Cancelled);
    }

    let mut all_listed: Vec<S3Object> = per_day.into_iter().flatten().collect();
    if all_listed.is_empty() {
        if let Ok(mut slot) = first_list_err.lock()
            && let Some(err) = slot.take()
        {
            return Err(IngestError::DataSource(err));
        }
        return Err(IngestError::NoFrames(format!(
            "{site} {}..{}",
            start_utc.format("%Y-%m-%d %H:%MZ"),
            end_utc.format("%Y-%m-%d %H:%MZ")
        )));
    }

    all_listed.sort_by(|a, b| a.key.cmp(&b.key));
    all_listed.dedup_by(|a, b| a.key == b.key);

    // Prefer exact `[start_utc, end_utc]` matches; fall back to `select_level2_objects_for_window`
    // if the window is tighter than one volume scan (~5 min).
    let mut selected: Vec<S3Object> = all_listed
        .iter()
        .filter(|obj| {
            level2_object_time_utc(obj).is_some_and(|ts| ts >= start_utc && ts <= end_utc)
        })
        .cloned()
        .collect();

    if selected.is_empty() {
        let request = Level2ArchiveWindowRequest {
            start_utc,
            end_utc,
            anchor_utc: end_utc,
            pad_scans: 0,
            extra_start_scans: 0,
            extra_end_scans: 0,
            max_objects: max_frames,
        };
        if let Some(window_sel) = select_level2_objects_for_window(&all_listed, &request) {
            selected = window_sel.objects;
        }
    }

    if selected.is_empty() {
        return Err(IngestError::NoFrames(format!(
            "{site} {}..{}",
            start_utc.format("%Y-%m-%d %H:%MZ"),
            end_utc.format("%Y-%m-%d %H:%MZ")
        )));
    }

    selected.sort_by(|a, b| {
        level2_object_time_utc(a)
            .cmp(&level2_object_time_utc(b))
            .then_with(|| a.key.cmp(&b.key))
    });
    if selected.len() > max_frames {
        let keep_from = selected.len() - max_frames;
        selected.drain(0..keep_from);
    }

    download_and_decode_s3_objects_parallel(&site, &selected, cache_dir, cancel, on_frame)
}

/// Core 32-stream parallel S3 downloader + `recast-radar-io` decoder with local disk caching
/// and immediate per-frame streaming callback.
fn download_and_decode_s3_objects_parallel(
    site: &str,
    objects: &[S3Object],
    cache_dir: Option<&Path>,
    cancel: &AtomicBool,
    on_frame: impl Fn(Arc<CompactFrame>, LoadProgress) + Send + Sync,
) -> Result<Vec<Arc<CompactFrame>>, IngestError> {
    if objects.is_empty() {
        return Err(IngestError::NoFrames(format!("no objects for {site}")));
    }

    let cache_root = resolve_cache_dir(cache_dir);
    let site_cache = cache_root.join("level2").join(site);
    fs::create_dir_all(&site_cache)?;

    let fallback_site = find_site(site);
    let total = objects.len();
    let completed = AtomicUsize::new(0);
    let first_error: Mutex<Option<IngestError>> = Mutex::new(None);
    let workers = total.clamp(1, MAX_PARALLEL_S3_STREAMS);

    let mut frames: Vec<Arc<CompactFrame>> = run_in_pool(workers, || {
        objects
            .par_iter()
            .filter_map(|obj| {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let result = (|| -> Result<(Arc<CompactFrame>, bool), IngestError> {
                    let downloaded =
                        download_object(LEVEL2_ARCHIVE_BUCKET, obj.clone(), &site_cache)?;
                    if cancel.load(Ordering::Relaxed) {
                        return Err(IngestError::Cancelled);
                    }
                    let bytes = fs::read(&downloaded.path)?;
                    let label = obj.key.rsplit('/').next().unwrap_or(&obj.key);
                    let frame = decode_bytes_to_frame(&bytes, fallback_site, label)?;
                    Ok((frame, downloaded.cache_hit))
                })();

                match result {
                    Ok((frame, cache_hit)) => {
                        let done = completed.fetch_add(1, Ordering::AcqRel) + 1;
                        let tag = if cache_hit { "cached" } else { "S3" };
                        on_frame(
                            Arc::clone(&frame),
                            LoadProgress {
                                completed: done,
                                total,
                                status: format!(
                                    "{site} {} ({tag}, {done}/{total})",
                                    frame.timestamp_utc.format("%H:%M:%SZ")
                                ),
                            },
                        );
                        Some(frame)
                    }
                    Err(IngestError::Cancelled) => None,
                    Err(err) => {
                        if let Ok(mut slot) = first_error.lock()
                            && slot.is_none()
                        {
                            *slot = Some(err);
                        }
                        None
                    }
                }
            })
            .collect()
    });

    if frames.is_empty() {
        if cancel.load(Ordering::Relaxed) {
            return Err(IngestError::Cancelled);
        }
        if let Ok(mut slot) = first_error.lock()
            && let Some(err) = slot.take()
        {
            return Err(err);
        }
        return Err(IngestError::NoFrames(format!(
            "failed to download/decode any frames for {site}"
        )));
    }

    sort_frames_chronological(&mut frames);
    Ok(frames)
}

fn decode_bytes_to_frame(
    bytes: &[u8],
    explicit_site: Option<&SiteInfo>,
    source_label: &str,
) -> Result<Arc<CompactFrame>, IngestError> {
    let volume = read_supported_volume_bytes(bytes)?;
    let inferred_site = explicit_site
        .or_else(|| {
            let name = volume.attrs.instrument_name.trim();
            if name.is_empty() {
                None
            } else {
                find_site(name)
            }
        })
        .or_else(|| infer_site_from_label(source_label));
    Ok(Arc::new(volume_to_compact_frame(
        &volume,
        inferred_site,
        source_label,
    )))
}

fn infer_site_from_label(label: &str) -> Option<&'static SiteInfo> {
    let trimmed = label.trim();
    if trimmed.len() >= 4 && trimmed.is_char_boundary(4) {
        let prefix = &trimmed[..4];
        if prefix.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return find_site(prefix);
        }
    }
    None
}

fn is_candidate_local_radar_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if name.is_empty() || name.starts_with('.') {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with("_mdm") {
        return false;
    }
    const IGNORED_EXTS: &[&str] = &[
        ".txt",
        ".md",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".csv",
        ".xml",
        ".html",
        ".cfg",
        ".list",
        ".tmp",
        ".part",
        ".download",
        ".png",
        ".jpg",
        ".jpeg",
        ".pdf",
        ".rs",
        ".py",
    ];
    !IGNORED_EXTS.iter().any(|ext| lower.ends_with(ext))
}

fn resolve_cache_dir(cache_dir: Option<&Path>) -> PathBuf {
    cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_cache_dir)
}

fn sort_frames_chronological(frames: &mut [Arc<CompactFrame>]) {
    frames.sort_by(|a, b| {
        a.timestamp_utc
            .cmp(&b.timestamp_utc)
            .then_with(|| a.source_label.cmp(&b.source_label))
    });
}

fn inclusive_date_range(start: NaiveDate, end: NaiveDate) -> Vec<NaiveDate> {
    let mut dates = Vec::new();
    let mut cur = start;
    while cur <= end {
        dates.push(cur);
        let Some(next) = cur.succ_opt() else {
            break;
        };
        cur = next;
    }
    dates
}

fn run_in_pool<R: Send>(num_threads: usize, op: impl FnOnce() -> R + Send) -> R {
    match ThreadPoolBuilder::new().num_threads(num_threads.max(1)).build() {
        Ok(pool) => pool.install(op),
        Err(_) => op(),
    }
}

fn fnv1a64_parts(parts: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &byte in *part {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
