//! Five-minute domain presets, radar geometry and persistent WRF analysis fields.

use crate::wrfout_thermo::WrfFullState3D;
use chrono::DateTime;
use rs_core::{ArwenTileMode, haversine_bearing_km};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConsumerGpuTier {
    Entry8Gb,
    Target10Gb,
    Enthusiast16Gb,
    Workstation24Gb,
    RegionalTiled600Km,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NowcastDomainRecommendation {
    pub label: &'static str,
    pub dx_m: u32,
    pub nx: u32,
    pub ny: u32,
    pub scan_interval_min: f32,
    pub duration_hours: f32,
    pub tile_mode: ArwenTileMode,
    pub estimated_vram_gb: f32,
    pub expected_step_speed: &'static str,
    pub notes: &'static str,
}

pub type ConsumerGpuPreset = NowcastDomainRecommendation;

/// Planning estimates for a three-hour run. Actual throughput and free memory
/// depend on the physics suite, other GPU workloads and host transfer speed.
pub fn recommend_nowcast_domain(tier: ConsumerGpuTier) -> NowcastDomainRecommendation {
    use ConsumerGpuTier::*;
    let (label, side, memory, speed, notes) = match tier {
        Entry8Gb => (
            "RTX 3060/4060 (8 GB)",
            200,
            4.8,
            "~15-35s per 5m frame (resident)",
            "Small storm-centered domain for fast updates.",
        ),
        Target10Gb => (
            "RTX 3080 (10 GB)",
            260,
            5.8,
            "~15-40s per 5m frame (resident)",
            "Target ~10-35x real time with room for display and radar processing.",
        ),
        Enthusiast16Gb => (
            "RTX 4080/5070 Ti (16 GB)",
            380,
            10.0,
            "~20-45s per 5m frame (resident)",
            "Extra coverage for neighboring storms and inflow.",
        ),
        Workstation24Gb => (
            "RTX 3090/4090/5090 (24-32 GB)",
            500,
            16.0,
            "~25-60s per 5m frame (resident)",
            "Wide resident domain for organized convection.",
        ),
        RegionalTiled600Km => (
            "Regional 600 km (8 GB+)",
            600,
            6.0,
            "~1-2.5m per 5m frame (tiled)",
            "Use the default host store for tile streaming. Allow pinned RAM for the full domain.",
        ),
    };
    NowcastDomainRecommendation {
        label,
        dx_m: 1000,
        nx: side,
        ny: side,
        scan_interval_min: 5.0,
        duration_hours: 3.0,
        tile_mode: if tier == RegionalTiled600Km {
            ArwenTileMode::Auto
        } else {
            ArwenTileMode::Off
        },
        estimated_vram_gb: memory,
        expected_step_speed: speed,
        notes,
    }
}

/// Choose a resident preset by nominal capacity. Regional streaming is opt-in.
/// Unknown capacities and cards below the supported range use the smallest grid.
pub fn auto_tier_for_vram(vram_gb: f32) -> ConsumerGpuTier {
    use ConsumerGpuTier::*;
    if !vram_gb.is_finite() {
        Entry8Gb
    } else if vram_gb >= 24.0 {
        Workstation24Gb
    } else if vram_gb >= 16.0 {
        Enthusiast16Gb
    } else if vram_gb >= 10.0 {
        Target10Gb
    } else {
        Entry8Gb
    }
}

/// Return unique site IDs, nearest first, then maximize the minimum crossing
/// angle at the center. Opposite beams measure the same axis, so bearings
/// wrap at 180 degrees. Pass `None` for 250 km and four sites respectively.
pub fn discover_overlapping_radars<S: AsRef<str>>(
    center_lat: f64,
    center_lon: f64,
    max_range_km: impl Into<Option<f64>>,
    max_sites: impl Into<Option<usize>>,
    sites: &[(S, f64, f64)],
) -> Vec<String> {
    let range = max_range_km.into().unwrap_or(250.0);
    let limit = max_sites.into().unwrap_or(4);
    let valid = |lat: f64, lon: f64| (-90.0..=90.0).contains(&lat) && lon.is_finite();
    if limit == 0 || !valid(center_lat, center_lon) || !range.is_finite() || range < 0.0 {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    for (id, lat, lon) in sites {
        let id = id.as_ref().trim();
        if !id.is_empty() && valid(*lat, *lon) {
            let (distance, bearing) = haversine_bearing_km(center_lat, center_lon, *lat, *lon);
            if distance <= range && bearing.is_finite() {
                candidates.push((id, distance, bearing));
            }
        }
    }
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(b.0)));
    let mut seen = HashSet::new();
    candidates.retain(|c| seen.insert(c.0.to_ascii_uppercase()));
    let count = limit.min(candidates.len());
    // A site at the center has no defined bearing. Anchor the optimization
    // on the closest off-center site in that case.
    let anchor = candidates.partition_point(|c| c.1 < 1e-6);
    if count <= anchor + 1 {
        return candidates[..count].iter().map(|c| c.0.to_owned()).collect();
    }
    let mut selected: Vec<_> = candidates[..=anchor]
        .iter()
        .map(|c| c.0.to_owned())
        .collect();
    let needed = count - selected.len();
    let origin = candidates[anchor].2;
    let mut partners = candidates[anchor + 1..].to_vec();
    for c in &mut partners {
        c.2 = (c.2 - origin).rem_euclid(180.0);
    }
    // For a given minimum gap, taking each earliest feasible axis leaves
    // maximal room for the rest, including the wrap back to the primary.
    partners.sort_by(|a, b| a.2.total_cmp(&b.2));
    let spaced = |gap: f64| {
        let mut last = 0.0;
        partners
            .iter()
            .filter(move |c| {
                if c.2 - last >= gap && 180.0 - c.2 >= gap {
                    last = c.2;
                    true
                } else {
                    false
                }
            })
            .take(needed)
    };
    let (mut lo, mut hi) = (0.0, 180.0 / (needed + 1) as f64);
    while hi - lo > 1e-9 {
        let gap = (lo + hi) / 2.0;
        if spaced(gap).count() == needed {
            lo = gap;
        } else {
            hi = gap;
        }
    }
    // If there are fewer distinct axes than slots, take every useful axis
    // before filling the remaining slots with the nearest redundant beams.
    selected.extend(spaced(lo.max(1e-9)).map(|c| c.0.to_owned()));
    for &(id, _, _) in &candidates[anchor + 1..] {
        if selected.len() == count {
            break;
        }
        if !selected.iter().any(|other| other == id) {
            selected.push(id.to_owned());
        }
    }
    selected
}

// Snapshot v1 is little-endian. The header stores shape, grid spacing, Unix
// seconds + nanoseconds, optional field bits and a byte-counted UTF-8 label.
// Fields follow WrfFullState3D declaration order, with no per-cell metadata.
const MAGIC: &[u8; 8] = b"FLASHDA\0";
const VERSION: u32 = 1;
const ZDR: u32 = 1;
const CC: u32 = 2;
const BLOCK: usize = 16 * 1024;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn write_floats(
    w: &mut impl Write,
    values: &[f32],
    encode: impl Fn(f32) -> [u8; 4],
) -> io::Result<()> {
    let mut buf = [0; BLOCK];
    for chunk in values.chunks(BLOCK / 4) {
        let out = &mut buf[..chunk.len() * 4];
        for (dest, &x) in out.chunks_exact_mut(4).zip(chunk) {
            dest.copy_from_slice(&encode(x));
        }
        w.write_all(out)?;
    }
    Ok(())
}

fn read_floats(r: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|e| invalid(e.to_string()))?;
    let mut buf = [0; BLOCK];
    while values.len() < len {
        let n = (len - values.len()).min(BLOCK / 4);
        r.read_exact(&mut buf[..4 * n])?;
        values.extend(
            buf[..4 * n]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
    }
    Ok(values)
}

fn grid_sizes(nx: usize, ny: usize, nz: usize) -> io::Result<(usize, usize)> {
    let plane = nx
        .checked_mul(ny)
        .ok_or_else(|| invalid("surface size overflow"))?;
    let volume = plane
        .checked_mul(nz)
        .ok_or_else(|| invalid("volume size overflow"))?;
    if volume == 0 {
        return Err(invalid("empty snapshot grid"));
    }
    Ok((plane, volume))
}

fn encode_snapshot(w: &mut impl Write, s: &WrfFullState3D) -> io::Result<()> {
    let (plane, volume) = grid_sizes(s.nx, s.ny, s.nz)?;
    let surfaces = [
        &s.lats, &s.lons, &s.hgt_m, &s.t2_k, &s.q2_kgkg, &s.psfc_pa, &s.u10_mps, &s.v10_mps,
    ];
    let volumes = [
        &s.z_agl_m,
        &s.p_pa,
        &s.t_k,
        &s.qv_kgkg,
        &s.qr_kgkg,
        &s.qg_kgkg,
        &s.qh_kgkg,
        &s.u_mps,
        &s.v_mps,
        &s.w_mps,
        &s.refl_dbz,
    ]
    .into_iter()
    .chain(&s.zdr_db)
    .chain(&s.cc);
    if surfaces.iter().any(|a| a.len() != plane) || volumes.clone().any(|a| a.len() != volume) {
        return Err(invalid("snapshot field length does not match grid"));
    }
    let flags = (u32::from(s.zdr_db.is_some()) * ZDR) | (u32::from(s.cc.is_some()) * CC);
    let size = |n| u32::try_from(n).map_err(|_| invalid("snapshot header value exceeds u32"));
    w.write_all(MAGIC)?;
    for n in [VERSION, size(s.nx)?, size(s.ny)?, size(s.nz)?] {
        w.write_all(&n.to_le_bytes())?;
    }
    w.write_all(&s.dx_m.to_le_bytes())?;
    w.write_all(&s.timestamp_utc.timestamp().to_le_bytes())?;
    w.write_all(&s.timestamp_utc.timestamp_subsec_nanos().to_le_bytes())?;
    w.write_all(&flags.to_le_bytes())?;
    w.write_all(&size(s.source_label.len())?.to_le_bytes())?;
    w.write_all(s.source_label.as_bytes())?;
    for field in surfaces.into_iter().chain(volumes) {
        write_floats(w, field, f32::to_le_bytes)?;
    }
    Ok(())
}

/// Publish only a complete cache, preserving the previous snapshot on failure.
pub fn write_flashda_snapshot(path: &Path, state: &WrfFullState3D) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let file = File::create_new(&tmp).map_err(|e| format!("{}: {e}", path.display()))?;
    let save = || {
        let mut w = BufWriter::new(file);
        encode_snapshot(&mut w, state)?;
        w.flush()?;
        w.get_ref().sync_all()?;
        drop(w);
        fs::rename(&tmp, path)
    };
    save().map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// Load a v1 cache. Verify its exact payload size before allocating any grids.
pub fn read_flashda_snapshot(path: &Path) -> Result<WrfFullState3D, String> {
    let load = || -> io::Result<WrfFullState3D> {
        let mut r = BufReader::new(File::open(path)?);
        if &bytes(&mut r)? != MAGIC || u32::from_le_bytes(bytes(&mut r)?) != VERSION {
            return Err(invalid("unknown FlashDA snapshot format or version"));
        }
        let nx = u32::from_le_bytes(bytes(&mut r)?) as usize;
        let ny = u32::from_le_bytes(bytes(&mut r)?) as usize;
        let nz = u32::from_le_bytes(bytes(&mut r)?) as usize;
        let (plane, volume) = grid_sizes(nx, ny, nz)?;
        let dx_m = f32::from_le_bytes(bytes(&mut r)?);
        let seconds = i64::from_le_bytes(bytes(&mut r)?);
        let nanos = u32::from_le_bytes(bytes(&mut r)?);
        let timestamp_utc = DateTime::from_timestamp(seconds, nanos)
            .ok_or_else(|| invalid("invalid snapshot timestamp"))?;
        let flags = u32::from_le_bytes(bytes(&mut r)?);
        if flags & !(ZDR | CC) != 0 {
            return Err(invalid("unknown snapshot field flags"));
        }
        let label_len = u32::from_le_bytes(bytes(&mut r)?) as usize;
        let header = r.stream_position()? as u128 + label_len as u128;
        let floats = plane as u128 * 8 + volume as u128 * (11 + flags.count_ones() as u128);
        if header + 4 * floats != r.get_ref().metadata()?.len() as u128 {
            return Err(invalid("snapshot size does not match header"));
        }
        let mut label = vec![0; label_len];
        r.read_exact(&mut label)?;
        let source_label = String::from_utf8(label).map_err(|_| invalid("invalid UTF-8 label"))?;
        Ok(WrfFullState3D {
            nx,
            ny,
            nz,
            dx_m,
            timestamp_utc,
            source_label,
            lats: read_floats(&mut r, plane)?,
            lons: read_floats(&mut r, plane)?,
            hgt_m: read_floats(&mut r, plane)?,
            t2_k: read_floats(&mut r, plane)?,
            q2_kgkg: read_floats(&mut r, plane)?,
            psfc_pa: read_floats(&mut r, plane)?,
            u10_mps: read_floats(&mut r, plane)?,
            v10_mps: read_floats(&mut r, plane)?,
            z_agl_m: read_floats(&mut r, volume)?,
            p_pa: read_floats(&mut r, volume)?,
            t_k: read_floats(&mut r, volume)?,
            qv_kgkg: read_floats(&mut r, volume)?,
            qr_kgkg: read_floats(&mut r, volume)?,
            qg_kgkg: read_floats(&mut r, volume)?,
            qh_kgkg: read_floats(&mut r, volume)?,
            u_mps: read_floats(&mut r, volume)?,
            v_mps: read_floats(&mut r, volume)?,
            w_mps: read_floats(&mut r, volume)?,
            refl_dbz: read_floats(&mut r, volume)?,
            zdr_db: (flags & ZDR != 0)
                .then(|| read_floats(&mut r, volume))
                .transpose()?,
            cc: (flags & CC != 0)
                .then(|| read_floats(&mut r, volume))
                .transpose()?,
        })
    };
    load().map_err(|e| format!("{}: {e}", path.display()))
}

// Classic NetCDF metadata is XDR (big-endian, four-byte alignment). A
// variable's vsize includes padding and covers only one unlimited record.
fn word(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_be_bytes(bytes(r)?))
}

fn list(r: &mut impl Read, expected: u32) -> io::Result<u32> {
    let tag = word(r)?;
    let n = word(r)?;
    if (tag != expected && (tag != 0 || n != 0)) || n > 65_536 {
        return Err(invalid("invalid NetCDF header list"));
    }
    Ok(n)
}

fn name(r: &mut impl Read) -> io::Result<String> {
    let n = word(r)? as usize;
    if !(1..=4096).contains(&n) {
        return Err(invalid("invalid NetCDF name length"));
    }
    let mut buf = vec![0; n.next_multiple_of(4)];
    r.read_exact(&mut buf)?;
    buf.truncate(n);
    String::from_utf8(buf).map_err(|_| invalid("invalid NetCDF name"))
}

fn width(ty: u32) -> io::Result<u64> {
    match ty {
        1 | 2 => Ok(1),
        3 => Ok(2),
        4 | 5 => Ok(4),
        6 => Ok(8),
        _ => Err(invalid("unsupported NetCDF type")),
    }
}

fn skip_attributes(r: &mut BufReader<&File>) -> io::Result<()> {
    for _ in 0..list(r, 12)? {
        name(r)?;
        let size = width(word(r)?)? * u64::from(word(r)?);
        r.seek_relative(size.next_multiple_of(4) as i64)?;
    }
    Ok(())
}

struct Field {
    begin: u64,
    record: bool,
    size: u64,
    padded: u64,
    target: bool,
}

struct Patch {
    begin: u64,
    floats_per_block: usize,
    stride: u64,
}

fn patch_layout(file: &File, key: &str, len: usize) -> io::Result<Patch> {
    let mut r = BufReader::new(file);
    let wide = match &bytes(&mut r)? {
        b"CDF\x01" => false,
        b"CDF\x02" => true,
        _ => return Err(invalid("expected NetCDF-3 classic or 64-bit offset")),
    };
    let records = u64::from(word(&mut r)?);
    if records == u64::from(u32::MAX) {
        return Err(invalid("cannot patch an unfinished record stream"));
    }
    let mut dims = Vec::new();
    for _ in 0..list(&mut r, 10)? {
        name(&mut r)?;
        let dim = word(&mut r)?;
        if dim == 0 && dims.contains(&0) {
            return Err(invalid("multiple unlimited dimensions"));
        }
        dims.push(dim);
    }
    skip_attributes(&mut r)?;
    let mut fields = Vec::new();
    let mut record_count = 0;
    let mut found = false;
    for _ in 0..list(&mut r, 11)? {
        let target = name(&mut r)? == key;
        if target && found {
            return Err(invalid("duplicate NetCDF variable"));
        }
        found |= target;
        let rank = word(&mut r)?;
        if rank > 1024 {
            return Err(invalid("excessive NetCDF rank"));
        }
        let mut elements = 1u64;
        let mut record = false;
        for axis in 0..rank {
            let id = word(&mut r)? as usize;
            let &dim = dims
                .get(id)
                .ok_or_else(|| invalid("invalid dimension ID"))?;
            if dim == 0 {
                if axis != 0 {
                    return Err(invalid("unlimited dimension must come first"));
                }
                record = true;
                record_count += 1;
            } else {
                elements = elements
                    .checked_mul(u64::from(dim))
                    .ok_or_else(|| invalid("field size overflow"))?;
            }
        }
        skip_attributes(&mut r)?;
        let ty = word(&mut r)?;
        if target && ty != 5 {
            return Err(invalid("expected NC_FLOAT"));
        }
        let size = elements
            .checked_mul(width(ty)?)
            .ok_or_else(|| invalid("field size overflow"))?;
        let padded = size
            .checked_next_multiple_of(4)
            .ok_or_else(|| invalid("field padding overflow"))?;
        let vsize = word(&mut r)?;
        // Large variables use the all-ones sentinel in the 32-bit size slot.
        if vsize != u32::try_from(padded).unwrap_or(u32::MAX) {
            return Err(invalid("NetCDF vsize does not match dimensions"));
        }
        let begin = if wide {
            u64::from_be_bytes(bytes(&mut r)?)
        } else {
            u64::from(word(&mut r)?)
        };
        fields.push(Field {
            begin,
            record,
            size,
            padded,
            target,
        });
    }
    let target = fields
        .iter()
        .find(|f| f.target)
        .ok_or_else(|| invalid("variable not found"))?;
    let blocks = if target.record { records } else { 1 };
    let floats = target.size / 4;
    let expected = floats
        .checked_mul(blocks)
        .ok_or_else(|| invalid("element count overflow"))?;
    if len as u64 != expected {
        return Err(invalid(format!("expected {expected} values, got {len}")));
    }
    let begin = target.begin;

    // Validate all spans before writing. Fixed fields can have gaps. Record
    // slabs are packed consecutively, with padding omitted for a lone small
    // integral or character record variable.
    fields.sort_unstable_by_key(|f| (f.record, f.begin));
    let mut end = r.stream_position()?;
    let mut record_start = None;
    for f in fields {
        if f.begin < end || f.begin % 4 != 0 {
            return Err(invalid("overlapping or unaligned NetCDF field"));
        }
        if f.record {
            if record_start.is_some() && f.begin != end {
                return Err(invalid("gap inside NetCDF record"));
            }
            record_start.get_or_insert(f.begin);
        }
        let span = if f.record && record_count == 1 {
            f.size
        } else {
            f.padded
        };
        end = f
            .begin
            .checked_add(span)
            .ok_or_else(|| invalid("field offset overflow"))?;
    }
    let mut stride = 0;
    if let Some(start) = record_start {
        stride = end - start;
        end = stride
            .checked_mul(records)
            .and_then(|n| start.checked_add(n))
            .ok_or_else(|| invalid("record offset overflow"))?;
    }
    if end > file.metadata()?.len() {
        return Err(invalid("truncated NetCDF data"));
    }
    Ok(Patch {
        begin,
        floats_per_block: usize::try_from(floats).map_err(|_| invalid("field too large"))?,
        stride,
    })
}

/// Replace one complete NC_FLOAT variable in a closed CDF-1 or CDF-2 file.
/// Supply row-major values for **all** records, time first. Validation errors
/// leave the file untouched. I/O failures during an in-place write can leave
/// a partial update, so callers must exclude concurrent readers and writers.
pub fn patch_classic_netcdf_var_f32(
    path: &Path,
    var_name: &str,
    values: &[f32],
) -> Result<(), String> {
    let patch = || -> io::Result<()> {
        let mut file = File::options().read(true).write(true).open(path)?;
        let layout = patch_layout(&file, var_name, values.len())?;
        for (i, block) in values.chunks(layout.floats_per_block).enumerate() {
            file.seek(SeekFrom::Start(layout.begin + i as u64 * layout.stride))?;
            write_floats(&mut file, block, f32::to_be_bytes)?;
        }
        file.flush()
    };
    patch().map_err(|e| format!("{} ({var_name}): {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wrfout_reader::read_netcdf3_wrfout;

    #[test]
    fn presets_fit_their_budgets_at_five_minutes() {
        use ConsumerGpuTier::*;
        for (tier, budget, side) in [
            (Entry8Gb, 8.0, 200),
            (Target10Gb, 10.0, 260),
            (Enthusiast16Gb, 16.0, 380),
            (Workstation24Gb, 24.0, 500),
            (RegionalTiled600Km, 8.0, 600),
        ] {
            let p = recommend_nowcast_domain(tier);
            assert_eq!((p.nx, p.ny, p.dx_m), (side, side, 1000));
            assert_eq!(p.scan_interval_min, 5.0);
            assert!(p.estimated_vram_gb > 0.0 && p.estimated_vram_gb <= budget);
            let mut config = rs_core::ArwenRunConfig {
                domain_nx: p.nx,
                domain_ny: p.ny,
                dx_m: p.dx_m,
                ..Default::default()
            };
            config.tiles.mode = p.tile_mode;
            let plan = crate::plan_arwen_tiles(&config, budget);
            if tier == RegionalTiled600Km {
                assert_eq!(p.tile_mode, ArwenTileMode::Auto);
                assert!(
                    plan.will_stream && plan.tile_vram_gb <= budget && plan.host_store_gb > 0.0
                );
            } else {
                assert_eq!(p.tile_mode, ArwenTileMode::Off);
                assert_eq!(auto_tier_for_vram(budget), tier);
                assert!(!plan.will_stream && plan.resident_vram_gb <= budget);
            }
        }
        assert_eq!(recommend_nowcast_domain(Entry8Gb).estimated_vram_gb, 4.8);
        assert_eq!(recommend_nowcast_domain(Target10Gb).estimated_vram_gb, 5.8);
        assert_eq!(auto_tier_for_vram(f32::NAN), Entry8Gb);
        assert_eq!(auto_tier_for_vram(9.9), Entry8Gb);
        assert_eq!(auto_tier_for_vram(12.0), Target10Gb);
        assert_eq!(auto_tier_for_vram(20.0), Enthusiast16Gb);
        assert_eq!(auto_tier_for_vram(32.0), Workstation24Gb);
    }

    #[test]
    fn orthogonal_beam_beats_nearer_parallel_and_opposite_sites() {
        let sites = [
            ("S", -0.3, 0.0),
            ("N2", 0.2, 0.0),
            ("E", 0.0, 1.0),
            ("N", 0.1, 0.0),
            ("W", 0.0, -3.0),
            ("n", 0.0, 0.5),
            ("bad", f64::NAN, 0.0),
        ];
        assert_eq!(
            discover_overlapping_radars(0.0, 0.0, 250.0, 2, &sites),
            ["N", "E"]
        );
        assert_eq!(
            discover_overlapping_radars(0.0, 0.0, None, None, &sites),
            ["N", "E", "N2", "S"]
        );
        assert_eq!(
            discover_overlapping_radars(0.0, 0.0, 20.0, 4, &sites),
            ["N"]
        );
        assert!(discover_overlapping_radars(0.0, 0.0, None, 0, &sites).is_empty());
        assert!(discover_overlapping_radars(0.0, 0.0, -1.0, 4, &sites).is_empty());
    }

    #[test]
    fn centered_primary_uses_off_center_axes_before_redundant_sites() {
        let sites = [
            ("CENTER", 0.0, 0.0),
            ("N", 0.1, 0.0),
            ("N2", 0.2, 0.0),
            ("S", -0.3, 0.0),
            ("E", 0.0, 1.0),
        ];
        assert_eq!(
            discover_overlapping_radars(0.0, 0.0, None, None, &sites),
            ["CENTER", "N", "E", "N2"]
        );
    }

    #[test]
    fn three_axes_maximize_the_smallest_crossing_angle_across_dateline() {
        let sites = [0.0, 90.0, 60.0, 120.0].map(|bearing| {
            let distance = if bearing == 0.0 { 10.0 } else { 100.0 };
            let (lat, lon) = rs_core::destination_lat_lon(45.0, 179.99, distance, bearing);
            (bearing.to_string(), lat, lon)
        });
        assert_eq!(
            discover_overlapping_radars(45.0, 179.99, None, 3, &sites),
            ["0", "60", "120"]
        );
    }

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("arwen-patcher-{}-{name}", std::process::id()))
    }

    fn state() -> WrfFullState3D {
        let mut seq = (1..).map(|n| n as f32 * 0.125);
        let mut field = |n| seq.by_ref().take(n).collect();
        WrfFullState3D {
            nx: 3,
            ny: 2,
            nz: 2,
            dx_m: 1000.25,
            timestamp_utc: DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap(),
            source_label: "FlashDA Δt".into(),
            lats: field(6),
            lons: field(6),
            hgt_m: field(6),
            t2_k: field(6),
            q2_kgkg: field(6),
            psfc_pa: field(6),
            u10_mps: field(6),
            v10_mps: field(6),
            z_agl_m: field(12),
            p_pa: field(12),
            t_k: field(12),
            qv_kgkg: field(12),
            qr_kgkg: field(12),
            qg_kgkg: field(12),
            qh_kgkg: field(12),
            u_mps: field(12),
            v_mps: field(12),
            w_mps: field(12),
            refl_dbz: field(12),
            zdr_db: Some(field(12)),
            cc: Some(field(12)),
        }
    }

    #[test]
    fn snapshot_round_trips_every_field_and_optional_combination() {
        let path = temp("roundtrip.flashda");
        for flags in 0..4 {
            let mut s = state();
            if flags & ZDR == 0 {
                s.zdr_db = None;
            }
            if flags & CC == 0 {
                s.cc = None;
            }
            write_flashda_snapshot(&path, &s).unwrap();
            assert_eq!(read_flashda_snapshot(&path).unwrap(), s);
        }
        let mut s = state();
        s.qr_kgkg[0] = f32::from_bits(0x7fc0_0042);
        s.qr_kgkg[1] = -0.0;
        write_flashda_snapshot(&path, &s).unwrap();
        let restored = read_flashda_snapshot(&path).unwrap();
        assert_eq!(restored.qr_kgkg[0].to_bits(), 0x7fc0_0042);
        assert_eq!(restored.qr_kgkg[1].to_bits(), (-0.0f32).to_bits());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn float_blocks_preserve_bits_across_buffer_boundaries() {
        let values: Vec<_> = (0..2 * BLOCK / 4 + 3).map(|i| i as f32 - 0.25).collect();
        let mut buf = Vec::new();
        write_floats(&mut buf, &values, f32::to_le_bytes).unwrap();
        assert_eq!(
            read_floats(&mut buf.as_slice(), values.len()).unwrap(),
            values
        );
        buf.clear();
        write_floats(&mut buf, &values, f32::to_be_bytes).unwrap();
        assert_eq!(buf.len(), values.len() * 4);
        for (&value, &raw) in values.iter().zip(buf.as_chunks::<4>().0) {
            assert_eq!(f32::from_be_bytes(raw), value);
        }
    }

    #[test]
    fn invalid_state_preserves_cache_and_corrupt_snapshots_are_rejected() {
        let path = temp("invalid.flashda");
        let mut s = state();
        write_flashda_snapshot(&path, &s).unwrap();
        let good = fs::read(&path).unwrap();
        s.refl_dbz.pop();
        assert!(write_flashda_snapshot(&path, &s).is_err());
        assert_eq!(fs::read(&path).unwrap(), good);
        for pos in [0, 8, 12, 40] {
            let mut bad = good.clone();
            bad[pos] ^= 0xff;
            fs::write(&path, bad).unwrap();
            assert!(read_flashda_snapshot(&path).is_err());
        }
        fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert!(read_flashda_snapshot(&path).is_err());
        fs::remove_file(path).unwrap();
    }

    fn words(buf: &mut Vec<u8>, data: &[u32]) {
        for n in data {
            buf.extend(n.to_be_bytes());
        }
    }

    fn string(buf: &mut Vec<u8>, s: &str) {
        words(buf, &[s.len() as u32]);
        buf.extend(s.as_bytes());
        buf.resize(buf.len().next_multiple_of(4), 0);
    }

    // A fixed terrain field, then two interleaved history records. Each
    // record has 19 timestamp bytes + pad, reflectivity, U, V and W.
    fn history(wide: bool) -> (Vec<u8>, usize, usize) {
        let mut b = if wide {
            b"CDF\x02".to_vec()
        } else {
            b"CDF\x01".to_vec()
        };
        words(&mut b, &[2, 10, 5]);
        for (key, len) in [
            ("Time", 0),
            ("z", 1),
            ("y", 2),
            ("x", 2),
            ("DateStrLen", 19),
        ] {
            string(&mut b, key);
            words(&mut b, &[len]);
        }
        words(&mut b, &[12, 1]);
        string(&mut b, "DX");
        words(&mut b, &[5, 1, 1000f32.to_bits(), 11, 6]);
        let mut offsets = Vec::new();
        let mut start = 0;
        for (key, dims, ty, size) in [
            ("HGT", &[2, 3][..], 5, 16),
            ("Times", &[0, 4], 2, 20),
            ("REFL_10CM", &[0, 1, 2, 3], 5, 16),
            ("U", &[0, 1, 2, 3], 5, 16),
            ("V", &[0, 1, 2, 3], 5, 16),
            ("W", &[0, 1, 2, 3], 5, 16),
        ] {
            string(&mut b, key);
            words(&mut b, &[dims.len() as u32]);
            words(&mut b, dims);
            if key == "REFL_10CM" {
                words(&mut b, &[12, 1]);
                string(&mut b, "units");
                words(&mut b, &[2]);
                string(&mut b, "dBZ");
            } else {
                words(&mut b, &[0, 0]);
            }
            words(&mut b, &[ty, size]);
            if wide {
                words(&mut b, &[0]);
            }
            offsets.push((b.len(), start));
            words(&mut b, &[0]);
            start += size;
        }
        let data = b.len();
        for &(pos, relative) in &offsets {
            b[pos..pos + 4].copy_from_slice(&(data as u32 + relative).to_be_bytes());
        }
        words(&mut b, &[100f32.to_bits(); 4]);
        for time in [b"2026-05-10_12:00:00\0", b"2026-05-10_12:05:00\0"] {
            b.extend(time);
            words(&mut b, &[3f32.to_bits(); 16]);
        }
        (b, data, offsets[2].0)
    }

    #[test]
    fn patch_fixed_and_record_fields_and_decode_with_wrf_reader() {
        let path = temp("wrfout_d01.nc");
        for wide in [false, true] {
            let (mut expected, data, _) = history(wide);
            fs::write(&path, &expected).unwrap();
            let terrain = [200.0, -1.5, 3.25, 30.0];
            let refl = [-0.0, -4.0, 8.5, 1.0, 11.0, 25.5, 55.0, 67.25];
            patch_classic_netcdf_var_f32(&path, "HGT", &terrain).unwrap();
            patch_classic_netcdf_var_f32(&path, "REFL_10CM", &refl).unwrap();
            for (start, values) in [
                (data, &terrain[..]),
                (data + 36, &refl[..4]),
                (data + 120, &refl[4..]),
            ] {
                for (out, value) in expected[start..].chunks_exact_mut(4).zip(values) {
                    out.copy_from_slice(&value.to_be_bytes());
                }
            }
            assert_eq!(fs::read(&path).unwrap(), expected);
            let grid = read_netcdf3_wrfout(&path).unwrap();
            assert_eq!(grid.refl_dbz, refl[4..]);
            assert_eq!(grid.u_mps, [3.0; 4]);
            assert_eq!(grid.dx_m, 1000.0);
            assert_eq!(grid.timestamp_utc.to_rfc3339(), "2026-05-10T12:05:00+00:00");
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn cdf2_does_not_truncate_high_offset_bits() {
        let path = temp("wide.nc");
        let (mut bad, _, offset) = history(true);
        // A 32-bit truncation here would silently patch the valid low offset.
        bad[offset - 4..offset].copy_from_slice(&1u32.to_be_bytes());
        fs::write(&path, &bad).unwrap();
        assert!(patch_classic_netcdf_var_f32(&path, "REFL_10CM", &[9.0; 8]).is_err());
        assert_eq!(fs::read(&path).unwrap(), bad);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn invalid_patch_never_modifies_data() {
        let path = temp("invalid.nc");
        let (good, data, offset) = history(false);
        fs::write(&path, &good).unwrap();
        for (key, n) in [("Times", 38), ("missing", 4), ("HGT", 5), ("REFL_10CM", 4)] {
            assert!(patch_classic_netcdf_var_f32(&path, key, &vec![9.0; n]).is_err());
            assert_eq!(fs::read(&path).unwrap(), good);
        }
        for (pos, value) in [
            (0, 0),
            (offset, 4),
            (offset, data as u32),
            (offset - 4, 12),
            (4, u32::MAX),
        ] {
            let mut bad = good.clone();
            bad[pos..pos + 4].copy_from_slice(&value.to_be_bytes());
            fs::write(&path, &bad).unwrap();
            assert!(patch_classic_netcdf_var_f32(&path, "REFL_10CM", &[9.0; 8]).is_err());
            assert_eq!(fs::read(&path).unwrap(), bad);
        }
        let short = &good[..good.len() - 1];
        fs::write(&path, short).unwrap();
        assert!(patch_classic_netcdf_var_f32(&path, "REFL_10CM", &[9.0; 8]).is_err());
        assert_eq!(fs::read(&path).unwrap(), short);
        fs::remove_file(path).unwrap();
    }
}
