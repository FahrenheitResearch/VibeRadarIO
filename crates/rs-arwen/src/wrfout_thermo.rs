//! One WRF history frame for both mesoanalysis and the radar forward operator.
//! Classic records are sought directly. NetCDF-4 fields are inflated in parallel.

use crate::wrfout_reader::ModelGrid3D;
use chrono::{DateTime, NaiveDateTime, Utc};
use rayon::prelude::*;
use recast_radar_hdf5::{H5File, Values};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Mass points in row-major [y][x] (surface) and [z][y][x] (volume) order.
/// Winds are in the native model grid coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct WrfFullState3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx_m: f32,
    pub timestamp_utc: DateTime<Utc>,
    pub source_label: String,

    pub lats: Vec<f32>,
    pub lons: Vec<f32>,
    pub hgt_m: Vec<f32>,
    pub t2_k: Vec<f32>,
    pub q2_kgkg: Vec<f32>,
    pub psfc_pa: Vec<f32>,
    pub u10_mps: Vec<f32>,
    pub v10_mps: Vec<f32>,

    pub z_agl_m: Vec<f32>,
    pub p_pa: Vec<f32>,
    pub t_k: Vec<f32>,
    pub qv_kgkg: Vec<f32>,
    /// Rain mixing ratio (QRAIN), zero-filled when absent.
    pub qr_kgkg: Vec<f32>,
    /// Graupel mixing ratio (QGRAUP), zero-filled when absent.
    pub qg_kgkg: Vec<f32>,
    /// Hail mixing ratio (QHAIL), zero-filled when absent.
    pub qh_kgkg: Vec<f32>,
    pub u_mps: Vec<f32>,
    pub v_mps: Vec<f32>,
    pub w_mps: Vec<f32>,
    /// Native REFL_10CM or a Smith bulk estimate. Missing species count as
    /// zero, with a -40 dBZ floor below the radar operator's echo threshold.
    pub refl_dbz: Vec<f32>,
    /// Bulk polarimetric estimates when hydrometeor mixing ratios are available.
    pub zdr_db: Option<Vec<f32>>,
    pub cc: Option<Vec<f32>>,
}

impl WrfFullState3D {
    /// Borrow this decoded 3D WRF state directly as a zero-copy [`crate::meso_compute::ThermoColumnGrid`]
    /// for Rayon real-time mesoanalysis and point sounding extraction.
    pub fn as_thermo_view(&self) -> crate::meso_compute::ThermoColumnGrid<'_> {
        crate::meso_compute::ThermoColumnGrid {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            dx_m: self.dx_m,
            timestamp_utc: self.timestamp_utc,
            source_label: &self.source_label,
            lats: &self.lats,
            lons: &self.lons,
            hgt_m: &self.hgt_m,
            t2_k: &self.t2_k,
            q2_kgkg: &self.q2_kgkg,
            psfc_pa: &self.psfc_pa,
            u10_mps: &self.u10_mps,
            v10_mps: &self.v10_mps,
            z_agl_m: &self.z_agl_m,
            p_pa: &self.p_pa,
            t_k: &self.t_k,
            qv_kgkg: &self.qv_kgkg,
            u_mps: &self.u_mps,
            v_mps: &self.v_mps,
            w_mps: &self.w_mps,
            refl_dbz: &self.refl_dbz,
        }
    }

    /// The forward operator uses one MSL altitude per level and places the
    /// origin halfway between the outermost samples (including even grids).
    pub fn to_radar_model_grid(&self) -> ModelGrid3D {
        let mut lat = 0.0;
        let mut lon = 0.0;
        let reference = f64::from(self.lons[self.ny / 2 * self.nx + self.nx / 2]);
        for j in [(self.ny - 1) / 2, self.ny / 2] {
            for i in [(self.nx - 1) / 2, self.nx / 2] {
                let idx = j * self.nx + i;
                lat += f64::from(self.lats[idx]);
                // Unwrap the central samples across the antimeridian.
                lon += (f64::from(self.lons[idx]) - reference + 180.0).rem_euclid(360.0) - 180.0;
            }
        }
        let plane = self.nx * self.ny;
        let z_levels_m = self
            .z_agl_m
            .par_chunks_exact(plane)
            .map(|level| {
                let sum: f64 = level
                    .iter()
                    .zip(&self.hgt_m)
                    .map(|(&z, &terrain)| f64::from(z) + f64::from(terrain))
                    .sum();
                (sum / plane as f64) as f32
            })
            .collect();
        ModelGrid3D {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            center_lat: lat / 4.0,
            center_lon: (reference + lon / 4.0 + 180.0).rem_euclid(360.0) - 180.0,
            dx_m: self.dx_m,
            timestamp_utc: self.timestamp_utc,
            z_levels_m,
            refl_dbz: self.refl_dbz.clone(),
            u_mps: self.u_mps.clone(),
            v_mps: self.v_mps.clone(),
            w_mps: self.w_mps.clone(),
            zdr_db: self.zdr_db.clone(),
            cc: self.cc.clone(),
        }
    }
}

/// Dispatch once, retaining seek-based access for classic histories.
pub(crate) fn with_history<T>(
    path: &Path,
    classic: impl FnOnce(File) -> io::Result<T>,
    hdf: impl FnOnce(&H5File<'_>) -> io::Result<T>,
) -> Result<T, String> {
    let read = || {
        let mut file = File::open(path)?;
        let magic = bytes::<8>(&mut file)?;
        file.rewind()?;
        if &magic == b"\x89HDF\r\n\x1a\n" {
            let mut buf = Vec::with_capacity(file.metadata()?.len() as usize);
            file.read_to_end(&mut buf)?;
            let h = H5File::open(&buf).map_err(|e| invalid(e.to_string()))?;
            hdf(&h)
        } else {
            classic(file)
        }
    };
    read().map_err(|e| format!("{}: {e}", path.display()))
}

/// Count the declared WRF Time samples without inflating field data.
pub fn wrfout_num_times(path: &Path) -> Result<usize, String> {
    with_history(path, |f| Ok(History::open(f)?.times), hdf_times)
}

/// Select a zero-based Time sample, defaulting to the last record. Missing
/// surface diagnostics independently fall back to the lowest mass level.
/// Damaged coordinates and thermodynamic samples use neighboring values on
/// the same level. A wholly invalid required plane is a decode error.
pub fn read_wrfout_full_state(
    path: &Path,
    time_index: Option<usize>,
) -> Result<WrfFullState3D, String> {
    with_history(
        path,
        |file| {
            let mut h = History::open(file)?;
            h.frame = select_frame(h.times, time_index)?;
            let timestamp = h.timestamp()?;
            let dx = h.dx;
            h.decode(path, timestamp, dx)
        },
        |file| decode_hdf(file, path, time_index),
    )
}

fn select_frame(times: usize, index: Option<usize>) -> io::Result<usize> {
    let i = index.unwrap_or_else(|| times.saturating_sub(1));
    if i >= times {
        return Err(invalid(format!("time index {i} outside 0..{times}")));
    }
    Ok(i)
}

fn timestamp(buf: &[u8]) -> io::Result<DateTime<Utc>> {
    let value = std::str::from_utf8(buf).map_err(|_| invalid("invalid Times text"))?;
    NaiveDateTime::parse_from_str(value.trim_end_matches(['\0', ' ']), "%Y-%m-%d_%H:%M:%S")
        .map(|t| t.and_utc())
        .map_err(|_| invalid(format!("invalid WRF timestamp {value:?}")))
}

fn hdf_times(file: &H5File<'_>) -> io::Result<usize> {
    let info = file
        .dataset_info("/Times")
        .map_err(|e| invalid(format!("Times: {e}")))?;
    time_count(&info.dims)
}

fn time_count(dims: &[usize]) -> io::Result<usize> {
    match dims {
        &[n, 1..=128] | &[n] => Ok(n),
        _ => Err(invalid("expected Times[Time, DateStrLen]")),
    }
}

pub(crate) fn decode_hdf(
    file: &H5File<'_>,
    path: &Path,
    index: Option<usize>,
) -> io::Result<WrfFullState3D> {
    let data = file
        .dataset("/Times")
        .map_err(|e| invalid(format!("Times: {e}")))?;
    let times = time_count(&data.dims)?;
    let frame = select_frame(times, index)?;
    let date = match data.values {
        Values::FixedStrings { bytes, .. } | Values::U8(bytes) => {
            let width = bytes.len() / times;
            if !(1..=128).contains(&width) || bytes.len() % times != 0 {
                return Err(invalid("invalid WRF Times"));
            }
            timestamp(&bytes[frame * width..(frame + 1) * width])?
        }
        Values::VarStrings(values) if values.len() == times => timestamp(values[frame].as_bytes())?,
        _ => return Err(invalid("invalid WRF Times")),
    };
    let dx = file
        .attr("/", "DX")
        .and_then(|a| a.as_f64())
        .map(|v| v as f32);
    // Read only the requested meteorological fields, never the hundreds of
    // unrelated diagnostics. Move single-frame f32 buffers directly into the state.
    let mut fields: HdfFields = crate::meso_history_vars()
        .par_iter()
        .filter_map(|&key| match file.dataset(&format!("/{key}")) {
            Ok(data) => Some(Ok((key, data))),
            Err(recast_radar_hdf5::Error::NotFound(_)) => None,
            Err(e) => Some(Err(invalid(format!("{key}: {e}")))),
        })
        .map(|entry| {
            let (key, data) = entry?;
            let rank = match key {
                "XLAT" | "XLONG" | "HGT" | "T2" | "Q2" | "PSFC" | "U10" | "V10" => 2,
                _ => 3,
            };
            let mut shape = data.dims;
            let i = match shape.len() {
                len if len == rank => 0,
                len if len == rank + 1 && shape[0] == times => {
                    shape.remove(0);
                    frame
                }
                _ => return Err(invalid(format!("unexpected {key} shape {shape:?}"))),
            };
            let n = shape.iter().product::<usize>();
            let range = i * n..(i + 1) * n;
            let values = match data.values {
                Values::F32(v) if v.len() == n => v,
                // Release other time samples instead of retaining a multi-frame allocation.
                Values::F32(v) => v
                    .get(range)
                    .ok_or_else(|| invalid(format!("incomplete {key}")))?
                    .to_vec(),
                v if v.is_numeric() => range
                    .map(|j| {
                        v.get_f64(j)
                            .map(|x| x as f32)
                            .ok_or_else(|| invalid(format!("incomplete {key}")))
                    })
                    .collect::<io::Result<_>>()?,
                _ => return Err(invalid(format!("expected a numeric {key} field"))),
            };
            Ok((key, (shape, values)))
        })
        .collect::<io::Result<_>>()?;
    fields.decode(path, date, dx)
}

type HdfFields = HashMap<&'static str, (Vec<usize>, Vec<f32>)>;

impl Fields for HdfFields {
    fn shape(&self, key: &str) -> Option<&[usize]> {
        self.get(key).map(|(shape, _)| shape.as_slice())
    }

    fn read(&mut self, key: &str, _: usize) -> io::Result<Vec<f32>> {
        self.remove(key)
            .map(|(_, v)| v)
            .ok_or_else(|| invalid(format!("missing {key}")))
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn word(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_be_bytes(bytes(r)?))
}

fn list(r: &mut impl Read, expected: u32) -> io::Result<u32> {
    let tag = word(r)?;
    let count = word(r)?;
    if (tag != expected && (tag, count) != (0, 0)) || count > 65536 {
        return Err(invalid("invalid NetCDF header list"));
    }
    Ok(count)
}

fn name(r: &mut impl Read) -> io::Result<String> {
    let len = word(r)? as usize;
    if !(1..=4096).contains(&len) {
        return Err(invalid("invalid NetCDF name length"));
    }
    let mut buf = vec![0; len.next_multiple_of(4)];
    r.read_exact(&mut buf)?;
    buf.truncate(len);
    String::from_utf8(buf).map_err(|_| invalid("invalid NetCDF name"))
}

fn width(ty: u32) -> io::Result<u64> {
    match ty {
        1 | 2 => Ok(1),
        3 => Ok(2),
        4 | 5 => Ok(4),
        6 => Ok(8),
        _ => Err(invalid("unknown NetCDF-3 type")),
    }
}

fn attributes(r: &mut BufReader<File>, global: bool) -> io::Result<Option<f32>> {
    let mut dx = None;
    for _ in 0..list(r, 12)? {
        let key = name(r)?;
        let ty = word(r)?;
        let count = word(r)?;
        let size = (u64::from(count) * width(ty)?).next_multiple_of(4);
        if global && key == "DX" && count == 1 {
            dx = Some(match ty {
                4 => i32::from_be_bytes(bytes(r)?) as f32,
                5 => f32::from_be_bytes(bytes(r)?),
                6 => f64::from_be_bytes(bytes(r)?) as f32,
                _ => return Err(invalid("invalid DX attribute type")),
            });
        } else {
            r.seek_relative(size as i64)?;
        }
    }
    Ok(dx)
}

struct Variable {
    shape: Vec<usize>, // Excludes Time.
    ty: u32,
    begin: u64,
    frame_bytes: u64,
    timed: bool,
    record: bool,
}

struct History {
    r: BufReader<File>,
    len: u64,
    times: usize,
    frame: usize,
    dx: Option<f32>,
    vars: HashMap<String, Variable>,
    stride: u64,
}

impl History {
    fn open(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        let mut r = BufReader::new(file);
        let wide = match &bytes(&mut r)? {
            b"CDF\x01" => false,
            b"CDF\x02" => true,
            _ => return Err(invalid("expected NetCDF-3 CDF-1 or CDF-2")),
        };
        let records = word(&mut r)?;
        let mut dims = Vec::new();
        let mut times = None;
        for _ in 0..list(&mut r, 10)? {
            let key = name(&mut r)?;
            let size = word(&mut r)? as usize;
            let timed = size == 0 || key.eq_ignore_ascii_case("Time");
            if timed {
                if size == 0 && records == u32::MAX {
                    return Err(invalid("unfinished NetCDF record count"));
                }
                let count = if size == 0 { records as usize } else { size };
                if times.replace(count).is_some() {
                    return Err(invalid("ambiguous Time dimensions"));
                }
            }
            dims.push((size, timed));
        }
        let times = times.ok_or_else(|| invalid("missing Time dimension"))?;
        let dx = attributes(&mut r, true)?;
        let mut vars = HashMap::new();
        let mut stride = 0u64;
        let mut record_vars = 0;
        let mut last_record_bytes = 0;
        for _ in 0..list(&mut r, 11)? {
            let key = name(&mut r)?;
            let rank = word(&mut r)?;
            if rank > 32 {
                return Err(invalid("excessive NetCDF variable rank"));
            }
            let mut shape = Vec::with_capacity(rank as usize);
            let mut timed = false;
            let mut record = false;
            for axis in 0..rank {
                let &(size, time) = dims
                    .get(word(&mut r)? as usize)
                    .ok_or_else(|| invalid("bad NetCDF dimension ID"))?;
                if axis == 0 && time {
                    timed = true;
                    record = size == 0;
                } else if size == 0 {
                    return Err(invalid("UNLIMITED dimension must be first"));
                } else {
                    shape.push(size);
                }
            }
            attributes(&mut r, false)?;
            let ty = word(&mut r)?;
            let vsize = word(&mut r)?;
            let begin = if wide {
                u64::from_be_bytes(bytes(&mut r)?)
            } else {
                u64::from(word(&mut r)?)
            };
            let frame_bytes = shape
                .iter()
                .try_fold(width(ty)?, |n, &d| n.checked_mul(d as u64))
                .ok_or_else(|| invalid("NetCDF variable size overflow"))?;
            if record {
                // Include *all* record fields, including unused and padded char
                // arrays. A vsize of 0xffffffff denotes a large variable.
                let padded = frame_bytes
                    .checked_next_multiple_of(4)
                    .ok_or_else(|| invalid("record size overflow"))?;
                if vsize != u32::MAX && u64::from(vsize) < frame_bytes {
                    return Err(invalid(format!("short record for {key}")));
                }
                stride = stride
                    .checked_add(padded)
                    .ok_or_else(|| invalid("record stride overflow"))?;
                record_vars += 1;
                last_record_bytes = frame_bytes;
            }
            let var = Variable {
                shape,
                ty,
                begin,
                frame_bytes,
                timed,
                record,
            };
            if vars.insert(key, var).is_some() {
                return Err(invalid("duplicate NetCDF variable"));
            }
        }
        // Classic format omits inter-record padding for a lone record variable.
        if record_vars == 1 {
            stride = last_record_bytes;
        }
        Ok(Self {
            r,
            len,
            times,
            frame: 0,
            dx,
            vars,
            stride,
        })
    }

    fn variable(&self, key: &str) -> io::Result<&Variable> {
        self.vars
            .get(key)
            .ok_or_else(|| invalid(format!("missing {key}")))
    }

    fn locate(&mut self, key: &str) -> io::Result<u32> {
        let v = self.variable(key)?;
        let ty = v.ty;
        let step = if v.record {
            self.stride
        } else if v.timed {
            v.frame_bytes
        } else {
            0
        };
        let pos = step
            .checked_mul(self.frame as u64)
            .and_then(|n| v.begin.checked_add(n))
            .filter(|&p| p <= self.len && v.frame_bytes <= self.len - p)
            .ok_or_else(|| invalid(format!("incomplete {key} at time {}", self.frame)))?;
        self.r.seek(SeekFrom::Start(pos))?;
        Ok(ty)
    }

    fn timestamp(&mut self) -> io::Result<DateTime<Utc>> {
        let times = self.variable("Times")?;
        let &[len] = times.shape.as_slice() else {
            return Err(invalid("expected Times[Time, DateStrLen]"));
        };
        if !times.timed || times.ty != 2 || len > 128 {
            return Err(invalid("invalid WRF Times"));
        }
        self.locate("Times")?;
        let mut buf = [0; 128];
        self.r.read_exact(&mut buf[..len])?;
        timestamp(&buf[..len])
    }
}

impl Fields for History {
    fn shape(&self, key: &str) -> Option<&[usize]> {
        self.vars.get(key).map(|var| var.shape.as_slice())
    }

    fn read(&mut self, key: &str, n: usize) -> io::Result<Vec<f32>> {
        let ty = self.locate(key)?;
        match ty {
            1 => values(&mut self.r, n, |b| i8::from_be_bytes(b) as f32),
            3 => values(&mut self.r, n, |b| i16::from_be_bytes(b) as f32),
            4 => values(&mut self.r, n, |b| i32::from_be_bytes(b) as f32),
            5 => values(&mut self.r, n, f32::from_be_bytes),
            6 => values(&mut self.r, n, |b| f64::from_be_bytes(b) as f32),
            _ => Err(invalid(format!("expected a numeric {key} field"))),
        }
    }
}

/// Everything downstream of record selection is identical for both containers.
trait Fields {
    fn shape(&self, key: &str) -> Option<&[usize]>;
    fn read(&mut self, key: &str, n: usize) -> io::Result<Vec<f32>>;

    fn field(&mut self, key: &str, shape: &[usize]) -> io::Result<Vec<f32>> {
        self.optional(key, shape)?
            .ok_or_else(|| invalid(format!("missing {key}")))
    }

    fn optional(&mut self, key: &str, shape: &[usize]) -> io::Result<Option<Vec<f32>>> {
        match self.shape(key) {
            None => Ok(None),
            Some(actual) if actual == shape => self.read(key, shape.iter().product()).map(Some),
            Some(actual) => Err(invalid(format!(
                "expected {key}{shape:?}, found {actual:?}"
            ))),
        }
    }

    fn wind(
        &mut self,
        key: &str,
        shape: [usize; 3],
        axis: usize,
        scratch: &mut Vec<f32>,
    ) -> io::Result<Vec<f32>> {
        if self.shape(key) == Some(&shape) {
            let mut data = self.read(key, shape.iter().product())?;
            sanitize(&mut data, 0.0);
            return Ok(data);
        }
        let mut faces = shape;
        faces[axis] += 1;
        let data = self.field(key, &faces)?;
        let step = shape[axis + 1..].iter().product::<usize>();
        let block = step * shape[axis];
        // Reuse PB, then each previous face buffer. A row never crosses a
        // staggered block boundary, including for W (one full plane apart).
        let nx = shape[2];
        scratch.truncate(shape.iter().product());
        scratch
            .par_chunks_exact_mut(nx)
            .with_min_len(16)
            .enumerate()
            .for_each(|(row, out)| {
                let i = row * nx;
                let face = i + (i / block) * step;
                let a = &data[face..face + nx];
                let b = &data[face + step..face + step + nx];
                for ((v, &a), &b) in out.iter_mut().zip(a).zip(b) {
                    let mean = (a + b) * 0.5;
                    *v = if mean.is_finite() {
                        mean
                    } else if a.is_finite() {
                        a
                    } else {
                        finite_or(b, 0.0)
                    };
                }
            });
        Ok(std::mem::replace(scratch, data))
    }

    fn decode(
        &mut self,
        path: &Path,
        timestamp_utc: DateTime<Utc>,
        dx: Option<f32>,
    ) -> io::Result<WrfFullState3D> {
        let dx_m = dx
            .filter(|dx| dx.is_finite() && *dx > 0.0)
            .ok_or_else(|| invalid("missing or invalid DX"))?;
        let Some(&[nz, ny, nx]) = self.shape("T") else {
            return Err(invalid("expected T[z, y, x]"));
        };
        if nz == 0 || ny == 0 || nx == 0 {
            return Err(invalid("empty WRF grid"));
        }
        let shape = [nz, ny, nx];
        let surface = [ny, nx];
        let plane = nx * ny;
        let mut lats = self.field("XLAT", &surface)?;
        let mut lons = self.field("XLONG", &surface)?;
        let mut hgt_m = self.field("HGT", &surface)?;
        repair_level(&mut lats, nx, "XLAT", f32::is_finite)?;
        repair_level(&mut lons, nx, "XLONG", f32::is_finite)?;
        repair_level(&mut hgt_m, nx, "HGT", f32::is_finite)?;

        // Sum geopotentials at the interfaces before centering. AGL terrain
        // varies horizontally, so preserve the full volume for soundings.
        let interfaces = [nz + 1, ny, nx];
        let mut phi = self.field("PH", &interfaces)?;
        let mut z_agl_m = self.field("PHB", &interfaces)?;
        add(&mut phi, &z_agl_m);
        z_agl_m.truncate(nz * plane);
        z_agl_m
            .par_chunks_exact_mut(plane)
            .enumerate()
            .try_for_each(|(k, level)| {
                let lower = &phi[k * plane..(k + 1) * plane];
                let upper = &phi[(k + 1) * plane..(k + 2) * plane];
                for i in 0..plane {
                    level[i] = (lower[i] + upper[i]) * 0.5 / 9.81 - hgt_m[i];
                }
                repair_level(level, nx, "AGL height", f32::is_finite)
            })?;
        drop(phi);

        let mut p_pa = self.field("P", &shape)?;
        let mut scratch = self.field("PB", &shape)?;
        add(&mut p_pa, &scratch);
        let mut t_k = self.field("T", &shape)?;
        let mut qv_kgkg = self.field("QVAPOR", &shape)?;
        let positive = |x: f32| x.is_finite() && x > 0.0;
        (
            t_k.par_chunks_exact_mut(plane),
            p_pa.par_chunks_exact_mut(plane),
            qv_kgkg.par_chunks_exact_mut(plane),
        )
            .into_par_iter()
            .try_for_each(|(theta, p, qv)| {
                repair_level(p, nx, "pressure", positive)?;
                for ((t, &p), q) in theta.iter_mut().zip(p.iter()).zip(qv) {
                    *t = (*t + 300.0) * (p / 100_000.0).powf(0.2854);
                    *q = finite_or(*q, 0.0).max(0.0);
                }
                repair_level(theta, nx, "temperature", positive)
            })?;
        let u_mps = self.wind("U", shape, 2, &mut scratch)?;
        let v_mps = self.wind("V", shape, 1, &mut scratch)?;
        let w_mps = self.wind("W", shape, 0, &mut scratch)?;
        drop(scratch);
        let mut refl_dbz = self.optional("REFL_10CM", &shape)?;
        let derive_z = refl_dbz.is_none();
        let rain = self.optional("QRAIN", &shape)?;
        let graupel = self.optional("QGRAUP", &shape)?;
        let hail = self.optional("QHAIL", &shape)?;
        let has_hydrometeors = rain.is_some() || graupel.is_some() || hail.is_some();
        if !has_hydrometeors && let Some(refl) = &mut refl_dbz {
            sanitize(refl, -40.0);
        }
        let zeros = || vec![0.0; nz * plane];
        let mut near_surface = |key: &str, volume: &[f32]| -> io::Result<Vec<f32>> {
            let Some(mut values) = self.optional(key, &surface)? else {
                return Ok(volume[..plane].to_vec());
            };
            let require_positive = matches!(key, "T2" | "PSFC");
            for (v, &fallback) in values.iter_mut().zip(volume) {
                if !v.is_finite() || (require_positive && *v <= 0.0) {
                    *v = fallback;
                }
            }
            Ok(values)
        };
        let mut state = WrfFullState3D {
            nx,
            ny,
            nz,
            dx_m,
            timestamp_utc,
            source_label: path
                .file_name()
                .unwrap_or(path.as_os_str())
                .to_string_lossy()
                .into_owned(),
            lats,
            lons,
            hgt_m,
            t2_k: near_surface("T2", &t_k)?,
            q2_kgkg: near_surface("Q2", &qv_kgkg)?,
            psfc_pa: near_surface("PSFC", &p_pa)?,
            u10_mps: near_surface("U10", &u_mps)?,
            v10_mps: near_surface("V10", &v_mps)?,
            z_agl_m,
            p_pa,
            t_k,
            qv_kgkg,
            qr_kgkg: rain.unwrap_or_else(zeros),
            qg_kgkg: graupel.unwrap_or_else(zeros),
            qh_kgkg: hail.unwrap_or_else(zeros),
            u_mps,
            v_mps,
            w_mps,
            refl_dbz: refl_dbz.unwrap_or_else(|| vec![-40.0; nz * plane]),
            zdr_db: None,
            cc: None,
        };
        if has_hydrometeors {
            state.derive_radar(derive_z);
        }
        Ok(state)
    }
}

impl WrfFullState3D {
    fn derive_radar(&mut self, derive_z: bool) {
        // Fixed intercepts (m^-4), particle densities (kg/m^3) and dry-ice
        // dielectric correction. Compute the three prefactors once per frame.
        const RAIN_N0: f32 = 8.0e6;
        let rain_factor = smith_factor(RAIN_N0, 1000.0, 1.0);
        let graupel_factor = smith_factor(4.0e6, 400.0, 0.224 * 0.4_f32.powi(2));
        let hail_factor = smith_factor(4.0e4, 900.0, 0.224 * 0.9_f32.powi(2));
        let n = self.refl_dbz.len();
        let mut zdr = vec![0.0; n];
        let mut cc = vec![1.0; n];
        (
            &mut self.refl_dbz,
            &mut zdr,
            &mut cc,
            &mut self.qr_kgkg,
            &mut self.qg_kgkg,
            &mut self.qh_kgkg,
        )
            .into_par_iter()
            .with_min_len(4096)
            .enumerate()
            .for_each(|(i, (dbz, zdr, cc, qr, qg, qh))| {
                if !dbz.is_finite() {
                    *dbz = -40.0;
                }
                // Preserve finite native mixing ratios, including small negatives.
                let [qr, qg, qh] = [qr, qg, qh].map(|q| {
                    if !q.is_finite() {
                        *q = 0.0;
                    }
                    q.max(0.0)
                });
                if qr + qg + qh == 0.0 {
                    return;
                }
                // WRF mixing ratios are per unit dry-air mass.
                let rho_d = self.p_pa[i] / (287.05 * self.t_k[i] * (1.0 + self.qv_kgkg[i] / 0.622));
                let power = |q: f32, factor: f32| {
                    if q == 0.0 {
                        0.0
                    } else {
                        factor * (rho_d * q).powf(1.75)
                    }
                };
                let zr = power(qr, rain_factor);
                let zg = power(qg, graupel_factor);
                let zh = power(qh, hail_factor);
                let horizontal = zr + zg + zh;
                if !horizontal.is_finite() {
                    return;
                }
                if derive_z {
                    *dbz = 10.0 * horizontal.max(1e-4).log10();
                }
                if horizontal <= 1e-4 {
                    return;
                }

                // Approximate rain's V/H amplitude ratio with the drop
                // axis ratio at the mean mass diameter Dm = 4/lambda
                // (mm). Graupel and tumbling hail are nearly isotropic.
                // Mix powers and H/V covariances before normalizing, so the
                // species' contributions depend on their relative backscatter.
                let dm =
                    4000.0 * (rho_d * qr / (std::f32::consts::PI * 1000.0 * RAIN_N0)).powf(0.25);
                let r = (1.03 - 0.062 * dm).clamp(0.6, 1.0);
                let g = 0.98;
                let vertical = zr * r * r + zg * g * g + zh;
                let covariance = 0.995 * zr * r + 0.98 * zg * g + 0.93 * zh;
                *zdr = 10.0 * (horizontal / vertical).log10();
                *cc = (covariance / (horizontal * vertical).sqrt()).clamp(0.0, 1.0);
            });
        self.zdr_db = Some(zdr);
        self.cc = Some(cc);
    }
}

/// Smith et al. (1975), exponential size spectrum. Its sixth moment
/// 720 N0 / lambda^7 gives Z = factor * (rho_d q)^1.75 in mm^6/m^3.
fn smith_factor(n0: f32, density: f32, dielectric: f32) -> f32 {
    720.0e18 * dielectric / ((std::f32::consts::PI * density).powf(1.75) * n0.powf(0.75))
}

fn add(data: &mut [f32], base: &[f32]) {
    data.par_iter_mut()
        .zip(base)
        .with_min_len(8192)
        .for_each(|(v, &b)| *v += b);
}

#[inline]
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

fn sanitize(values: &mut [f32], fallback: f32) {
    values
        .par_iter_mut()
        .with_min_len(8192)
        .for_each(|v| *v = finite_or(*v, fallback));
}

// Extend valid samples across damaged boundaries within the same level.
// Reject a completely missing plane instead of inventing coordinates or a sounding.
fn repair_level(
    values: &mut [f32],
    nx: usize,
    key: &str,
    valid: impl Fn(f32) -> bool,
) -> io::Result<()> {
    if values.iter().all(|&v| valid(v)) {
        return Ok(());
    }
    let first = values
        .iter()
        .position(|&v| valid(v))
        .ok_or_else(|| invalid(format!("no valid {key} samples in level")))?
        / nx;
    for start in (first * nx..values.len()).step_by(nx) {
        let row = &mut values[start..start + nx];
        if let Some(mut last) = row.iter().copied().find(|&v| valid(v)) {
            for v in row {
                if valid(*v) {
                    last = *v;
                } else {
                    *v = last;
                }
            }
        } else {
            values.copy_within(start - nx..start, start);
        }
    }
    for j in 0..first {
        values.copy_within(first * nx..(first + 1) * nx, j * nx);
    }
    Ok(())
}

// Convert directly into the destination volume with bounded scratch space.
fn values<const N: usize>(
    r: &mut impl Read,
    n: usize,
    decode: impl Fn([u8; N]) -> f32,
) -> io::Result<Vec<f32>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| invalid("field too large"))?;
    let mut buf = [0; 32768];
    while data.len() < n {
        let size = (n - data.len()).min(buf.len() / N) * N;
        r.read_exact(&mut buf[..size])?;
        let (words, _) = buf[..size].as_chunks::<N>();
        data.extend(words.iter().copied().map(&decode));
    }
    Ok(data)
}

#[cfg(test)]
#[path = "../tests/support/wrfout.rs"]
mod wrfout_fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(label: &str, data: &[u8]) -> Self {
            let path =
                std::env::temp_dir().join(format!("wrfout_d02_{label}_{}.nc", std::process::id()));
            fs::write(&path, data).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    use super::wrfout_fixture::{DATES, fixture};

    // Write identical classic and HDF5 fields, including static HGT, real
    // NC_CHAR timestamps, multiple times, face dimensions and optional data.
    fn as_hdf(path: &Path) -> Vec<u8> {
        use recast_radar_hdf5::{
            CharSet, StringPadding,
            write::{Data, Layout, NewDataset, Value, Writer},
        };
        let mut h = History::open(File::open(path).unwrap()).unwrap();
        let mut writer = Writer::new();
        let root = writer.root();
        writer
            .add_attribute(root, "DX", Value::scalar(Data::F32(vec![750.])))
            .unwrap();
        let chars = Data::FixedStrings {
            bytes: DATES.concat().into_bytes(),
            size: 1,
            padding: StringPadding::NullPad,
            charset: CharSet::Ascii,
        };
        writer
            .add_dataset(
                root,
                "Times",
                NewDataset::new(Value::array(chars, vec![3, 19]), Layout::Contiguous),
            )
            .unwrap();
        for &key in crate::meso_history_vars() {
            let Some(var) = h.vars.get(key) else { continue };
            let shape = var.shape.clone();
            let times = if var.timed { h.times } else { 1 };
            let mut dims: Vec<_> = shape.iter().map(|&n| n as u64).collect();
            let layout = if var.timed {
                dims.insert(0, times as u64);
                let mut chunk = dims.clone();
                chunk[0] = 1;
                Layout::Chunked {
                    chunk,
                    shuffle: true,
                    deflate: Some(4),
                }
            } else {
                Layout::Contiguous
            };
            let mut v = Vec::new();
            for i in 0..times {
                h.frame = i;
                v.extend(h.field(key, &shape).unwrap());
            }
            writer
                .add_dataset(
                    root,
                    key,
                    NewDataset::new(Value::array(Data::F32(v), dims), layout),
                )
                .unwrap();
        }
        writer.finish().unwrap()
    }

    #[test]
    fn damaged_boundary_cells_are_local_to_one_frame() {
        let mut bytes = fixture(
            true,
            true,
            &[
                "T2",
                "Q2",
                "PSFC",
                "U10",
                "V10",
                "REFL_10CM",
                "QRAIN",
                "QGRAUP",
                "QHAIL",
            ],
        );
        let TempFile(ref path) = TempFile::new("boundary", &bytes);
        let clean = read_wrfout_full_state(path, Some(0)).unwrap();
        let h = History::open(File::open(path).unwrap()).unwrap();
        for (i, &key) in crate::meso_history_vars().iter().enumerate() {
            let var = h.variable(key).unwrap();
            let start = var.begin as usize;
            let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3];
            if var.ty == 6 {
                bytes[start..start + 8].copy_from_slice(&f64::from(bad).to_be_bytes());
            } else {
                bytes[start..start + 4].copy_from_slice(&bad.to_be_bytes());
            }
        }
        drop(h);
        fs::write(path, bytes).unwrap();
        let s = read_wrfout_full_state(path, Some(0)).unwrap();
        assert_eq!(s.lats[0], clean.lats[1]);
        assert_eq!(s.lons[0], clean.lons[1]);
        assert_eq!(s.hgt_m[0], clean.hgt_m[1]);
        assert_eq!(s.z_agl_m[0], clean.z_agl_m[1]);
        assert_eq!(s.p_pa[0], clean.p_pa[1]);
        assert_eq!(s.t_k[0], clean.t_k[1]);
        assert_eq!(s.t2_k[0], s.t_k[0]);
        assert_eq!(s.psfc_pa[0], s.p_pa[0]);
        assert_eq!(s.u10_mps[0], s.u_mps[0]);
        assert_eq!(s.v10_mps[0], s.v_mps[0]);
        assert_eq!((s.u_mps[0], s.v_mps[0], s.w_mps[0]), (2., -24., 2.));
        for field in [&s.qv_kgkg, &s.q2_kgkg, &s.qr_kgkg, &s.qg_kgkg, &s.qh_kgkg] {
            assert_eq!(field[0], 0.);
        }
        assert_eq!(s.refl_dbz[0], -40.);
        assert_eq!(&s.refl_dbz[1..], &clean.refl_dbz[1..]);
        assert!(
            s.to_radar_model_grid()
                .z_levels_m
                .iter()
                .all(|z| z.is_finite())
        );
        fs::write(path, as_hdf(path)).unwrap();
        assert_eq!(read_wrfout_full_state(path, Some(0)).unwrap(), s);
    }

    #[test]
    fn repair_preserves_rows_and_rejects_an_empty_level() {
        let mut values = [f32::NAN; 9];
        assert!(repair_level(&mut values, 3, "height", f32::is_finite).is_err());
        values[3] = 20.;
        values[4] = 30.;
        repair_level(&mut values, 3, "height", f32::is_finite).unwrap();
        assert_eq!(values, [20., 30., 30.].repeat(3).as_slice());
    }

    #[test]
    fn netcdf4_matches_classic_for_every_frame_and_fallback() {
        for extras in [
            &["QRAIN", "QGRAUP", "QHAIL"][..],
            &["T2", "Q2", "PSFC", "U10", "V10", "REFL_10CM", "QRAIN"],
            &[],
        ] {
            let TempFile(ref path) = TempFile::new("hdf", &fixture(true, true, extras));
            let expected: Vec<_> = (0..3)
                .map(|i| read_wrfout_full_state(path, Some(i)).unwrap())
                .collect();
            fs::write(path, as_hdf(path)).unwrap();
            assert_eq!(wrfout_num_times(path).unwrap(), 3);
            for (i, state) in expected.iter().enumerate() {
                for (key, field, level) in [
                    ("QRAIN", &state.qr_kgkg, [0., 0.001, 0., 0., 0.001, -0.001]),
                    ("QGRAUP", &state.qg_kgkg, [0., 0., 0.001, 0., 0., 0.]),
                    ("QHAIL", &state.qh_kgkg, [0., 0., 0., 0.001, 0.001, 0.]),
                ] {
                    let values = if extras.contains(&key) {
                        level
                    } else {
                        [0.; 6]
                    };
                    assert_eq!(field, &values.repeat(state.nz), "{key} at time {i}");
                }
                assert_eq!(&read_wrfout_full_state(path, Some(i)).unwrap(), state);
            }
            assert_eq!(read_wrfout_full_state(path, None).unwrap(), expected[2]);
            assert_eq!(
                crate::read_netcdf3_wrfout(path).unwrap(),
                expected[2].to_radar_model_grid()
            );
            assert!(read_wrfout_full_state(path, Some(3)).is_err());
        }
    }

    #[test]
    fn all_frames_classic_and_64_bit_offset() {
        for wide in [false, true] {
            for unlimited in [true, false] {
                let bytes = fixture(
                    wide,
                    unlimited,
                    &["T2", "Q2", "PSFC", "U10", "V10", "REFL_10CM"],
                );
                let TempFile(ref path) = TempFile::new("frames", &bytes);
                assert_eq!(wrfout_num_times(path).unwrap(), 3);
                for (frame, date) in DATES.iter().enumerate() {
                    let s = read_wrfout_full_state(path, Some(frame)).unwrap();
                    let t = frame as f32;
                    assert_eq!((s.nx, s.ny, s.nz, s.dx_m), (3, 2, 2, 750.0));
                    assert_eq!(
                        s.timestamp_utc.to_rfc3339(),
                        format!("{}+00:00", date.replace('_', "T"))
                    );
                    assert_eq!(s.source_label, path.file_name().unwrap().to_str().unwrap());
                    assert_eq!(s.hgt_m, [300., 350., 400., 450., 500., 550.]);
                    assert_eq!(s.lats, [34., 34., 34., 35., 35., 35.].map(|v| v + t));
                    assert_eq!(s.lons, [-99., -98., -97., -99., -98., -97.].map(|v| v - t));
                    for col in 0..6 {
                        let x = col as f32 + t;
                        assert_eq!(s.t2_k[col], 290.0 + x);
                        assert_eq!(s.q2_kgkg[col], (7.0 + x) * 0.001);
                        assert_eq!(s.psfc_pa[col], 98_000.0 + x);
                        assert_eq!(s.u10_mps[col], 7.0 + x);
                        assert_eq!(s.v10_mps[col], -8.0 + x);
                    }
                    for i in 0..12 {
                        let x = i as f32;
                        let base = if i < 6 { 100_000.0 } else { 80_000.0 };
                        let p = base + 100.0 * x + 1000.0 * t;
                        assert_eq!(s.p_pa[i], p);
                        assert_eq!(s.t_k[i], (300.0 + x + t) * (p / 100_000.0).powf(0.2854));
                        assert_eq!(s.qv_kgkg[i], (x + t - 1.0).max(0.0) * 0.001);
                        let z = [100., 500.][i / 6] + 50.0 * (i % 6) as f32 + 100.0 * t;
                        assert!((s.z_agl_m[i] - z).abs() < 0.001);
                        assert_eq!(s.refl_dbz[i], 40.0 + x + t);
                    }
                    assert_eq!(
                        s.u_mps,
                        [1., 3., 5., 9., 11., 13., 17., 19., 21., 25., 27., 29.]
                            .map(|v| v + 100.0 * t)
                    );
                    assert_eq!(
                        s.v_mps,
                        [
                            -27., -25., -23., -21., -19., -17., -9., -7., -5., -3., -1., 1.
                        ]
                        .map(|v| v + 100.0 * t)
                    );
                    assert_eq!(
                        s.w_mps,
                        [-4., -2., 0., 2., 4., 6., 8., 10., 12., 14., 16., 18.]
                            .map(|v| v + 100.0 * t)
                    );
                    assert!(s.cc.is_none() && s.zdr_db.is_none());
                    if frame == 2 {
                        assert_eq!(s, read_wrfout_full_state(path, None).unwrap());
                    }
                }
                assert!(read_wrfout_full_state(path, Some(3)).is_err());
            }
        }
    }

    #[test]
    fn stripped_surface_and_hydrometeor_moments() {
        let bytes = fixture(true, true, &["QRAIN", "QGRAUP", "QHAIL"]);
        let TempFile(ref path) = TempFile::new("stripped", &bytes);
        let s = read_wrfout_full_state(path, Some(0)).unwrap();
        assert_eq!(s.t2_k, s.t_k[..6]);
        assert_eq!(s.q2_kgkg, s.qv_kgkg[..6]);
        assert_eq!(s.psfc_pa, s.p_pa[..6]);
        assert_eq!(s.u10_mps, s.u_mps[..6]);
        assert_eq!(s.v10_mps, s.v_mps[..6]);

        // Independent sixth-moment calculation using the distribution slope.
        let z = |i: usize, n0: f64, density: f64, correction: f64| {
            let rho = f64::from(s.p_pa[i])
                / (287.05 * f64::from(s.t_k[i]) * (1.0 + f64::from(s.qv_kgkg[i]) / 0.622));
            let lambda = (std::f64::consts::PI * density * n0 / (rho * 0.001))
                .sqrt()
                .sqrt();
            720.0e18 * correction * n0 / lambda.powi(7)
        };
        let rain = |i| z(i, 8e6, 1000.0, 1.0);
        let hail = |i| z(i, 4e4, 900.0, 0.224 * 0.81);
        for (i, linear) in [
            (1, rain(1)),
            (2, z(2, 4e6, 400.0, 0.224 * 0.16)),
            (3, hail(3)),
            (4, rain(4) + hail(4)),
        ] {
            assert!((f64::from(s.refl_dbz[i]) - 10.0 * linear.log10()).abs() < 1e-4);
        }
        assert_eq!(s.refl_dbz[0], -40.0);
        assert_eq!(s.refl_dbz[5], -40.0);
        let zdr = s.zdr_db.as_ref().unwrap();
        let cc = s.cc.as_ref().unwrap();
        assert_eq!((zdr.len(), cc.len()), (12, 12));
        assert_eq!((zdr[0], cc[0]), (0.0, 1.0));
        assert!(zdr[1] > zdr[2] && zdr[2] > zdr[3]);
        assert!(zdr[1] > zdr[4] && zdr[4] > zdr[3]);
        assert!(cc[1] > cc[2] && cc[2] > cc[3]);
        assert!(cc.iter().all(|v| (0.0..=1.0).contains(v)));

        let grid = s.to_radar_model_grid();
        assert_eq!((grid.center_lat, grid.center_lon), (34.5, -98.0));
        assert_eq!((grid.nx, grid.ny, grid.nz, grid.dx_m), (3, 2, 2, 750.0));
        assert_eq!(grid.timestamp_utc, s.timestamp_utc);
        assert_eq!(grid.z_levels_m.len(), 2);
        assert!((grid.z_levels_m[0] - 650.0).abs() < 0.001);
        assert!((grid.z_levels_m[1] - 1050.0).abs() < 0.001);
        assert_eq!(grid.refl_dbz, s.refl_dbz);
        assert_eq!(grid.zdr_db, s.zdr_db);
        assert_eq!(grid.cc, s.cc);
        assert_eq!(grid.u_mps, s.u_mps);
        assert_eq!(grid.v_mps, s.v_mps);
        assert_eq!(grid.w_mps, s.w_mps);
    }

    #[test]
    fn supplied_reflectivity_and_partial_surface_take_precedence() {
        let bytes = fixture(false, true, &["QRAIN", "REFL_10CM", "T2"]);
        let TempFile(ref path) = TempFile::new("partial", &bytes);
        let s = read_wrfout_full_state(path, None).unwrap();
        assert_eq!(s.t2_k[0], 292.0);
        assert_eq!(s.q2_kgkg, s.qv_kgkg[..6]);
        assert_eq!(s.refl_dbz[1], 43.0);
        assert!(s.zdr_db.unwrap()[1] > 0.0);
        assert!(s.cc.unwrap()[1] < 1.0);
    }

    #[test]
    fn selected_frame_feeds_all_radar_tilts() {
        let bytes = fixture(false, true, &["REFL_10CM", "QRAIN", "QGRAUP", "QHAIL"]);
        let TempFile(ref path) = TempFile::new("vcp12", &bytes);
        let state = read_wrfout_full_state(path, Some(1)).unwrap();
        let grid = state.to_radar_model_grid();
        // Place the radar between the two mass levels at the grid center.
        let frame = crate::simulate_model_grid(
            &grid,
            "TEST",
            grid.center_lat,
            grid.center_lon,
            800.0,
            &state.source_label,
        );
        assert_eq!(frame.timestamp_utc, state.timestamp_utc);
        assert_eq!(
            frame.available_tilts(rs_core::Product::Reflectivity),
            crate::DEFAULT_NEXRAD_TILTS
        );
        assert_eq!(frame.sweeps.len(), 14 * 5);
        for sweep in &frame.sweeps {
            assert!(
                sweep.gates[0] >= 2,
                "missing {:?} at {} degrees",
                sweep.product,
                sweep.elevation_deg
            );
        }
    }

    #[test]
    fn damaged_or_empty_history_is_rejected() {
        let mut bytes = fixture(true, true, &["T2"]);
        let TempFile(ref path) = TempFile::new("invalid", &bytes[..bytes.len() - 1]);
        // An earlier frame is still readable. An incomplete optional variable
        // must not silently trigger the missing-variable fallback.
        assert!(read_wrfout_full_state(path, Some(1)).is_ok());
        assert!(
            read_wrfout_full_state(path, None)
                .unwrap_err()
                .contains("T2")
        );
        bytes[4..8].fill(0);
        fs::write(path, &bytes).unwrap();
        assert_eq!(wrfout_num_times(path).unwrap(), 0);
        assert!(read_wrfout_full_state(path, None).is_err());
        bytes[4..8].copy_from_slice(&3u32.to_be_bytes());
        let pos = bytes
            .windows(19)
            .position(|w| w == DATES[1].as_bytes())
            .unwrap();
        bytes[pos] = b'X';
        fs::write(path, &bytes).unwrap();
        assert!(
            read_wrfout_full_state(path, Some(1))
                .unwrap_err()
                .contains("timestamp")
        );
        fs::write(path, b"CDF\x05").unwrap();
        assert!(wrfout_num_times(path).is_err());
    }
}
