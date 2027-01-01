//! WRF history on the mass grid, in contiguous [z][y][x] order.
//!
//! ARWGRID v1 is little-endian. A hook can use Python struct format
//! "<8s4IddfqI" (b"ARWGRID\x01", nx, ny, nz, flags, lat, lon, dx,
//! Unix seconds, nanoseconds), followed by contiguous <f4 arrays:
//! levels[nz], reflectivity, U, V, W, optional ZDR (bit 0), CC (bit 1).
//! Publish by renaming a .part file once the last array is written.
use chrono::{DateTime, NaiveDateTime, Utc};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct ModelGrid3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub center_lat: f64,
    pub center_lon: f64,
    pub dx_m: f32,
    pub timestamp_utc: DateTime<Utc>,
    pub refl_dbz: Vec<f32>,
    pub u_mps: Vec<f32>,
    pub v_mps: Vec<f32>,
    pub w_mps: Vec<f32>,
    pub z_levels_m: Vec<f32>,
    pub zdr_db: Option<Vec<f32>>,
    pub cc: Option<Vec<f32>>,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn cells(shape: &[usize]) -> io::Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&v| v != 0)
            .ok_or_else(|| invalid("empty or overflowing grid"))
    })
}

fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

const MAGIC: &[u8; 8] = b"ARWGRID\x01";

/// Publish only complete snapshots, including when replacing a previous frame.
pub fn write_arwgrid_file(path: &Path, grid: &ModelGrid3D) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.part", std::process::id()));
    let file = File::create_new(&tmp).map_err(|e| format!("{}: {e}", path.display()))?;
    write_grid(file, grid)
        .and_then(|()| fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })
}

fn write_grid(file: File, g: &ModelGrid3D) -> io::Result<()> {
    let shape = [g.nx, g.ny, g.nz];
    let n = cells(&shape)?;
    let volumes = [
        Some(&g.refl_dbz),
        Some(&g.u_mps),
        Some(&g.v_mps),
        Some(&g.w_mps),
        g.zdr_db.as_ref(),
        g.cc.as_ref(),
    ];
    if shape.iter().any(|&d| d > u32::MAX as usize)
        || g.z_levels_m.len() != g.nz
        || volumes.iter().flatten().any(|v| v.len() != n)
    {
        return Err(invalid("ARWGRID dimensions and field lengths disagree"));
    }
    let mut w = BufWriter::with_capacity(65536, file);
    w.write_all(MAGIC)?;
    let flags = u32::from(g.zdr_db.is_some()) | (u32::from(g.cc.is_some()) << 1);
    for v in [g.nx as u32, g.ny as u32, g.nz as u32, flags] {
        w.write_all(&v.to_le_bytes())?;
    }
    w.write_all(&g.center_lat.to_le_bytes())?;
    w.write_all(&g.center_lon.to_le_bytes())?;
    w.write_all(&g.dx_m.to_le_bytes())?;
    w.write_all(&g.timestamp_utc.timestamp().to_le_bytes())?;
    w.write_all(&g.timestamp_utc.timestamp_subsec_nanos().to_le_bytes())?;
    let mut buf = [0; 32768];
    for v in std::iter::once(&g.z_levels_m).chain(volumes.into_iter().flatten()) {
        for chunk in v.chunks(buf.len() / 4) {
            for (b, f) in buf.chunks_exact_mut(4).zip(chunk) {
                b.copy_from_slice(&f.to_le_bytes());
            }
            w.write_all(&buf[..chunk.len() * 4])?;
        }
    }
    w.flush()
}

pub fn read_arwgrid_file(path: &Path) -> Result<ModelGrid3D, String> {
    read_grid(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_grid(path: &Path) -> io::Result<ModelGrid3D> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut r = BufReader::new(file);
    if &bytes(&mut r)? != MAGIC {
        return Err(invalid("unrecognized ARWGRID signature or version"));
    }
    let nx = u32::from_le_bytes(bytes(&mut r)?) as usize;
    let ny = u32::from_le_bytes(bytes(&mut r)?) as usize;
    let nz = u32::from_le_bytes(bytes(&mut r)?) as usize;
    let flags = u32::from_le_bytes(bytes(&mut r)?);
    let n = cells(&[nx, ny, nz])?;
    let count = 4 + flags.count_ones() as usize;
    let size = n
        .checked_mul(count)
        .and_then(|v| v.checked_add(nz))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(56));
    if flags > 3 || size.map(|v| v as u64) != Some(len) {
        return Err(invalid("invalid ARWGRID flags or payload size"));
    }
    let center_lat = f64::from_le_bytes(bytes(&mut r)?);
    let center_lon = f64::from_le_bytes(bytes(&mut r)?);
    let dx_m = f32::from_le_bytes(bytes(&mut r)?);
    let sec = i64::from_le_bytes(bytes(&mut r)?);
    let nanos = u32::from_le_bytes(bytes(&mut r)?);
    let timestamp_utc =
        DateTime::from_timestamp(sec, nanos).ok_or_else(|| invalid("bad UTC timestamp"))?;
    let mut field = |len| read_values(&mut r, len, f32::from_le_bytes);
    Ok(ModelGrid3D {
        nx,
        ny,
        nz,
        center_lat,
        center_lon,
        dx_m,
        timestamp_utc,
        z_levels_m: field(nz)?,
        refl_dbz: field(n)?,
        u_mps: field(n)?,
        v_mps: field(n)?,
        w_mps: field(n)?,
        zdr_db: (flags & 1 != 0).then(|| field(n)).transpose()?,
        cc: (flags & 2 != 0).then(|| field(n)).transpose()?,
    })
}

fn read_values<const N: usize>(
    reader: &mut impl Read,
    count: usize,
    decode: impl Fn([u8; N]) -> f32,
) -> io::Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| invalid("field too large"))?;
    let mut buf = [0; 32768];
    while values.len() < count {
        let size = (count - values.len()).min(buf.len() / N) * N;
        reader.read_exact(&mut buf[..size])?;
        let (words, _) = buf[..size].as_chunks::<N>();
        values.extend(words.iter().copied().map(&decode));
    }
    Ok(values)
}

// NetCDF classic header. Keep only dimensions, locations and scalar metadata.
// The payload can be many GiB, so seek directly to the fields of interest.
struct Variable {
    shape: Vec<usize>,
    timed: bool,
    record: bool,
    ty: u32,
    begin: u64,
}

struct History {
    r: BufReader<File>,
    len: u64,
    stride: u64,
    vars: HashMap<String, Variable>,
    attrs: HashMap<String, f64>,
    start: Option<String>,
}

fn word(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_be_bytes(bytes(r)?))
}

fn list(r: &mut impl Read, expected: u32) -> io::Result<u32> {
    let tag = word(r)?;
    let count = word(r)?;
    if (tag != expected && (tag != 0 || count != 0)) || count > 65536 {
        return Err(invalid("invalid CDF header list"));
    }
    Ok(count)
}

fn name(r: &mut impl Read) -> io::Result<String> {
    let n = word(r)? as usize;
    if n == 0 || n > 4096 {
        return Err(invalid("invalid CDF name length"));
    }
    let mut data = vec![0; n.next_multiple_of(4)];
    r.read_exact(&mut data)?;
    data.truncate(n);
    String::from_utf8(data).map_err(|_| invalid("invalid CDF name"))
}

fn width(ty: u32) -> io::Result<u64> {
    match ty {
        1 | 2 => Ok(1),
        3 => Ok(2),
        4 | 5 => Ok(4),
        6 => Ok(8),
        _ => Err(invalid("unsupported CDF type")),
    }
}

impl History {
    fn attributes(&mut self, global: bool) -> io::Result<()> {
        let r = &mut self.r;
        for _ in 0..list(r, 12)? {
            let key = name(r)?;
            let ty = word(r)?;
            let n = word(r)?;
            let size = (u64::from(n) * width(ty)?).next_multiple_of(4);
            if global && n == 1 && matches!(ty, 4..=6) {
                let value = match ty {
                    4 => f64::from(i32::from_be_bytes(bytes(r)?)),
                    5 => f64::from(f32::from_be_bytes(bytes(r)?)),
                    _ => f64::from_be_bytes(bytes(r)?),
                };
                self.attrs.insert(key, value);
            } else if global && key == "START_DATE" && ty == 2 && n <= 128 {
                let mut buf = vec![0; size as usize];
                r.read_exact(&mut buf)?;
                self.start = Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned());
            } else {
                r.seek_relative(size as i64)?;
            }
        }
        Ok(())
    }

    fn open(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        let mut h = Self {
            r: BufReader::new(file),
            len,
            stride: 0,
            vars: HashMap::new(),
            attrs: HashMap::new(),
            start: None,
        };
        let wide = match &bytes(&mut h.r)? {
            b"CDF\x01" => false,
            b"CDF\x02" => true,
            _ => {
                return Err(invalid(
                    "expected NetCDF-3 classic or 64-bit offset (CDF-1/2)",
                ));
            }
        };
        let records = word(&mut h.r)?;
        let mut dims = Vec::new();
        for _ in 0..list(&mut h.r, 10)? {
            dims.push((name(&mut h.r)?, word(&mut h.r)? as usize));
        }
        h.attributes(true)?;
        for _ in 0..list(&mut h.r, 11)? {
            let key = name(&mut h.r)?;
            let rank = word(&mut h.r)?;
            if rank > 32 {
                return Err(invalid("excessive CDF rank"));
            }
            let mut shape = Vec::new();
            let mut record = false;
            let mut timed = false;
            for i in 0..rank {
                let id = word(&mut h.r)? as usize;
                let (dim, n) = dims
                    .get(id)
                    .ok_or_else(|| invalid("bad CDF dimension ID"))?;
                if *n == 0 {
                    if i != 0 || records == 0 || records == u32::MAX {
                        return Err(invalid("invalid or unfinished record dimension"));
                    }
                    record = true;
                }
                if i == 0 {
                    timed = record || dim.eq_ignore_ascii_case("time");
                }
                shape.push(if record && i == 0 {
                    records as usize
                } else {
                    *n
                });
            }
            h.attributes(false)?;
            let ty = word(&mut h.r)?;
            let size = word(&mut h.r)?;
            let begin = if wide {
                u64::from_be_bytes(bytes(&mut h.r)?)
            } else {
                u64::from(word(&mut h.r)?)
            };
            let payload = (cells(&shape[usize::from(timed)..])? as u64)
                .checked_mul(width(ty)?)
                .ok_or_else(|| invalid("CDF field size overflow"))?;
            if record {
                let padded = if size == u32::MAX {
                    payload
                        .checked_next_multiple_of(4)
                        .ok_or_else(|| invalid("CDF record too large"))?
                } else {
                    u64::from(size)
                };
                if padded < payload {
                    return Err(invalid("short CDF record"));
                }
                h.stride = h
                    .stride
                    .checked_add(padded)
                    .ok_or_else(|| invalid("CDF stride overflow"))?;
            }
            h.vars.insert(
                key,
                Variable {
                    shape,
                    timed,
                    record,
                    ty,
                    begin,
                },
            );
        }
        Ok(h)
    }

    /// Seek to the most recent frame. Fixed Time arrays are contiguous,
    /// unlimited Time arrays are interleaved with all other record fields.
    fn locate(&mut self, key: &str) -> io::Result<(Vec<usize>, u32)> {
        let v = self
            .vars
            .get(key)
            .ok_or_else(|| invalid(format!("missing {key}")))?;
        let shape = &v.shape[usize::from(v.timed)..];
        let size = cells(shape)? as u64 * width(v.ty)?;
        let stride = if v.record { self.stride } else { size };
        let frame = if v.timed { v.shape[0] - 1 } else { 0 };
        let pos = stride
            .checked_mul(frame as u64)
            .and_then(|o| o.checked_add(v.begin))
            .filter(|&p| p <= self.len && size <= self.len - p)
            .ok_or_else(|| invalid(format!("incomplete CDF variable {key}")))?;
        self.r.seek(SeekFrom::Start(pos))?;
        Ok((shape.to_vec(), v.ty))
    }

    fn field(&mut self, key: &str) -> io::Result<(Vec<usize>, Vec<f32>)> {
        let (shape, ty) = self.locate(key)?;
        let n = cells(&shape)?;
        let data = match ty {
            5 => read_values(&mut self.r, n, f32::from_be_bytes)?,
            6 => read_values(&mut self.r, n, |b| f64::from_be_bytes(b) as f32)?,
            4 => read_values(&mut self.r, n, |b| i32::from_be_bytes(b) as f32)?,
            3 => read_values(&mut self.r, n, |b| i16::from_be_bytes(b) as f32)?,
            _ => return Err(invalid(format!("unsupported {key} field type"))),
        };
        Ok((shape, data))
    }

    fn wind(&mut self, key: &str, shape: [usize; 3], axis: usize) -> io::Result<Vec<f32>> {
        let (dims, mut data) = self.field(key)?;
        if dims == shape {
            return Ok(data);
        }
        let mut staggered = shape;
        staggered[axis] += 1;
        if dims != staggered {
            return Err(invalid(format!("wrong {key} dimensions")));
        }
        // Each row/block loses its trailing face. Compact forward in place.
        let step = cells(&shape[axis + 1..])?;
        let block = step * shape[axis];
        let n = cells(&shape)?;
        for i in 0..n {
            let face = i + i / block * step;
            data[i] = (data[face] + data[face + step]) * 0.5;
        }
        data.truncate(n);
        Ok(data)
    }

    fn coordinate(&mut self, key: &str, attr: &str, ny: usize, nx: usize) -> io::Result<f64> {
        if let Some(&v) = self.attrs.get(attr) {
            return Ok(v);
        }
        if !self.vars.contains_key(key) {
            return Ok(f64::NAN);
        }
        let (dims, data) = self.field(key)?;
        if dims != [ny, nx] {
            return Err(invalid(format!("wrong {key} dimensions")));
        }
        Ok(f64::from(data[ny / 2 * nx + nx / 2]))
    }

    fn timestamp(&mut self) -> io::Result<DateTime<Utc>> {
        let raw = if self.vars.contains_key("Times") {
            let (dims, ty) = self.locate("Times")?;
            if ty != 2 || dims.len() != 1 || dims[0] > 128 {
                return Err(invalid("bad WRF Times"));
            }
            let mut data = vec![0; dims[0]];
            self.r.read_exact(&mut data)?;
            String::from_utf8_lossy(&data).into_owned()
        } else if let Some(s) = &self.start {
            s.clone()
        } else {
            return self.r.get_ref().metadata()?.modified().map(Into::into);
        };
        NaiveDateTime::parse_from_str(raw.trim_end_matches(['\0', ' ']), "%Y-%m-%d_%H:%M:%S")
            .map(|t| t.and_utc())
            .map_err(|_| invalid("bad WRF timestamp"))
    }

    /// Area-average the geopotential interfaces before differencing. The
    /// surface interface supplies terrain, so the resulting heights are AGL.
    fn levels(&mut self, [nz, ny, nx]: [usize; 3]) -> io::Result<Vec<f32>> {
        if !self.vars.contains_key("PH") && !self.vars.contains_key("PHB") {
            return Ok(vec![f32::NAN; nz]);
        }
        let mut z = vec![0.0f64; nz + 1];
        for key in ["PH", "PHB"] {
            let (dims, ty) = self.locate(key)?;
            let plane = match dims.as_slice() {
                [k] if *k == nz + 1 => 1,
                [k, y, x] if (*k, *y, *x) == (nz + 1, ny, nx) => nx * ny,
                _ => return Err(invalid(format!("wrong {key} dimensions"))),
            };
            for level in &mut z {
                let data = match ty {
                    5 => read_values(&mut self.r, plane, f32::from_be_bytes)?,
                    6 => read_values(&mut self.r, plane, |b| f64::from_be_bytes(b) as f32)?,
                    _ => return Err(invalid("non-floating geopotential")),
                };
                *level += data.into_iter().map(f64::from).sum::<f64>() / plane as f64;
            }
        }
        Ok(z.windows(2)
            .map(|p| ((0.5 * (p[0] + p[1]) - z[0]) / 9.81) as f32)
            .collect())
    }

    fn grid(mut self) -> io::Result<ModelGrid3D> {
        let (dims, refl_dbz) = self.field("REFL_10CM")?;
        let shape: [usize; 3] = dims
            .try_into()
            .map_err(|_| invalid("expected REFL_10CM[z,y,x]"))?;
        let [nz, ny, nx] = shape;
        Ok(ModelGrid3D {
            nx,
            ny,
            nz,
            refl_dbz,
            center_lat: self.coordinate("XLAT", "CEN_LAT", ny, nx)?,
            center_lon: self.coordinate("XLONG", "CEN_LON", ny, nx)?,
            dx_m: self.attrs.get("DX").copied().unwrap_or(f64::NAN) as f32,
            timestamp_utc: self.timestamp()?,
            z_levels_m: self.levels(shape)?,
            u_mps: self.wind("U", shape, 2)?,
            v_mps: self.wind("V", shape, 1)?,
            w_mps: self.wind("W", shape, 0)?,
            zdr_db: None,
            cc: None,
        })
    }
}

/// Read the last WRF history frame in classic NetCDF or NetCDF-4.
/// Classic radar-only histories can omit thermodynamic fields.
pub fn read_netcdf3_wrfout(path: &Path) -> Result<ModelGrid3D, String> {
    crate::wrfout_thermo::with_history(
        path,
        |file| History::open(file)?.grid(),
        |file| Ok(crate::wrfout_thermo::decode_hdf(file, path, None)?.to_radar_model_grid()),
    )
}

/// WRF publishes extensionless files as well as explicitly named NetCDFs.
/// A sidecar can share the entire basename, including a NetCDF suffix.
pub fn is_wrfout_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.starts_with("wrfout_d0")
        && lower
            .split_once('.')
            .is_none_or(|(_, ext)| matches!(ext, "nc" | "nc4" | "h5" | "hdf5"))
}

/// Poll a publication directory and gpuwm's stamped runs and storm nests. gpuwm publishes by atomic rename.
/// For writers that stream directly to a final name, remove a path from
/// 'seen' after a short read to retry it on the next poll.
pub fn scan_new_model_outputs(dir: &Path, seen: &mut HashSet<PathBuf>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return paths;
    };
    for item in entries.flatten() {
        let name = item.file_name().to_string_lossy().to_ascii_lowercase();
        let path = item.path();
        let supported = if name.starts_with("wrfout_d0") {
            is_wrfout_path(&path)
        } else {
            name.ends_with(".nc") || name.ends_with(".bin") || name.ends_with(".arwgrid")
        };
        if name.starts_with('.') || !supported {
            continue;
        }
        if !seen.contains(&path) && item.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
            seen.insert(path.clone());
            paths.push(path);
        }
    }
    paths.sort();
    for subdir in ["run", "hunt", "forecast"] {
        paths.extend(crate::hrrr_runner::scan_forecast_outputs(
            &dir.join(subdir),
            seen,
        ));
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arwgrid_round_trip_and_poll() {
        let dir = std::env::temp_dir().join(format!("rs-arwgrid-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.arwgrid");
        let mut g = ModelGrid3D {
            nx: 2,
            ny: 1,
            nz: 2,
            center_lat: 35.1,
            center_lon: -97.2,
            dx_m: 500.,
            timestamp_utc: Utc::now(),
            refl_dbz: vec![1., 2., 3., 4.],
            u_mps: vec![-1.; 4],
            v_mps: vec![2.; 4],
            w_mps: vec![3.; 4],
            z_levels_m: vec![15., 100.],
            zdr_db: None,
            cc: Some(vec![0.98; 4]),
        };
        for flags in 0..4 {
            g.zdr_db = (flags & 1 != 0).then(|| vec![0.2; 4]);
            g.cc = (flags & 2 != 0).then(|| vec![0.9; 4]);
            write_arwgrid_file(&path, &g).unwrap();
            assert_eq!(read_arwgrid_file(&path).unwrap(), g);
        }
        g.w_mps.pop();
        assert!(write_arwgrid_file(&path, &g).is_err());
        for file in [
            "wrfout_d01_00",
            "a.nc",
            "b.bin",
            "wrfout_d01_01.tmp",
            "wrfout_d01_01.part",
            "wrfout_d01_01.json",
            "wrfout_d01_01.nc.JSON",
            "events.jsonl",
        ] {
            fs::write(dir.join(file), b"data").unwrap();
        }
        let mut seen = HashSet::new();
        assert_eq!(scan_new_model_outputs(&dir, &mut seen).len(), 4);
        assert!(scan_new_model_outputs(&dir, &mut seen).is_empty());
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(56)
            .unwrap();
        assert!(read_arwgrid_file(&path).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    fn words(b: &mut Vec<u8>, v: &[u32]) {
        for n in v {
            b.extend(n.to_be_bytes());
        }
    }
    fn string(b: &mut Vec<u8>, s: &str) {
        words(b, &[s.len() as u32]);
        b.extend(s.as_bytes());
        b.resize(b.len().next_multiple_of(4), 0);
    }

    // Two records, padded Times, distinct face values on all three axes.
    fn synthetic(wide: bool) -> Vec<u8> {
        let mut b = if wide {
            b"CDF\x02".to_vec()
        } else {
            b"CDF\x01".to_vec()
        };
        words(&mut b, &[2, 10, 6]);
        for (key, n) in [
            ("Time", 0),
            ("z", 1),
            ("y", 2),
            ("x", 2),
            ("face", 3),
            ("DateStrLen", 19),
        ] {
            string(&mut b, key);
            words(&mut b, &[n]);
        }
        words(&mut b, &[12, 1]);
        string(&mut b, "DX");
        words(&mut b, &[5, 1, 500f32.to_bits(), 11, 9]);
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        let fields: [(&str, &[u32], Vec<f32>); 9] = [
            ("Times", &[0, 5], vec![]),
            ("REFL_10CM", &[0, 1, 2, 3], vec![41., 42., 43., 44.]),
            ("U", &[0, 1, 2, 4], vec![0., 2., 4., 6., 8., 10.]),
            ("V", &[0, 1, 4, 3], vec![0., 2., 4., 6., 8., 10.]),
            ("W", &[0, 2, 2, 3], vec![0., 2., 4., 6., 8., 10., 12., 14.]),
            ("PH", &[0, 2, 2, 3], vec![981.; 8]),
            (
                "PHB",
                &[0, 2, 2, 3],
                vec![981., 981., 981., 981., 2943., 2943., 2943., 2943.],
            ),
            ("XLAT", &[0, 2, 3], vec![34., 34., 35., 35.]),
            ("XLONG", &[0, 2, 3], vec![-98., -97., -98., -97.]),
        ];
        for (key, dims, values) in fields {
            string(&mut b, key);
            words(&mut b, &[dims.len() as u32]);
            words(&mut b, dims);
            let start = data.len();
            let ty = if key == "Times" {
                data.extend(b"2026-01-02_03:04:05\0");
                2
            } else {
                for v in values {
                    data.extend(v.to_be_bytes());
                }
                5
            };
            words(&mut b, &[0, 0, ty, (data.len() - start) as u32]);
            if wide {
                words(&mut b, &[0]);
            }
            offsets.push((b.len(), start));
            words(&mut b, &[0]);
        }
        for (pos, start) in offsets {
            let ptr = (b.len() + start) as u32;
            b[pos..pos + 4].copy_from_slice(&ptr.to_be_bytes());
        }
        b.resize(b.len() + data.len(), 0);
        b.extend(data);
        b
    }

    #[test]
    fn classic_and_64_bit_wrfout() {
        let path = std::env::temp_dir().join(format!("wrfout_d01_{}.nc", std::process::id()));
        for wide in [false, true] {
            let file = synthetic(wide);
            fs::write(&path, &file).unwrap();
            let grid = read_netcdf3_wrfout(&path).unwrap();
            assert_eq!((grid.nx, grid.ny, grid.nz), (2, 2, 1));
            assert_eq!(grid.refl_dbz, [41., 42., 43., 44.]);
            assert_eq!(grid.u_mps, [1., 3., 7., 9.]);
            assert_eq!(grid.v_mps, [2., 4., 6., 8.]);
            assert_eq!(grid.w_mps, [4., 6., 8., 10.]);
            assert_eq!(grid.z_levels_m, [100.]);
            assert_eq!(
                (grid.dx_m, grid.center_lat, grid.center_lon),
                (500., 35., -97.)
            );
            assert_eq!(grid.timestamp_utc.to_rfc3339(), "2026-01-02T03:04:05+00:00");
            fs::write(&path, &file[..file.len() - 1]).unwrap();
            assert!(read_netcdf3_wrfout(&path).is_err());
        }
        fs::remove_file(path).unwrap();
    }
}
