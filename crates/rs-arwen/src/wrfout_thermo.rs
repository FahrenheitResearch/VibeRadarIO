//! One WRF history frame for both mesoanalysis and the radar forward operator.
//! Only the requested frame of each variable is read, even for interleaved records.

use crate::wrfout_reader::ModelGrid3D;
use chrono::{DateTime, NaiveDateTime, Utc};
use rayon::prelude::*;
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

/// Count the declared WRF Time samples without reading field data.
pub fn wrfout_num_times(path: &Path) -> Result<usize, String> {
    History::open(path)
        .map(|h| h.times)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Select a zero-based Time sample, defaulting to the last record. Missing
/// surface diagnostics independently fall back to the lowest mass level.
pub fn read_wrfout_full_state(
    path: &Path,
    time_index: Option<usize>,
) -> Result<WrfFullState3D, String> {
    History::open(path)
        .and_then(|h| h.decode(path, time_index))
        .map_err(|e| format!("{}: {e}", path.display()))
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
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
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
            let mut shape = Vec::new();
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
        let value = std::str::from_utf8(&buf[..len]).map_err(|_| invalid("invalid Times text"))?;
        NaiveDateTime::parse_from_str(value.trim_end_matches(['\0', ' ']), "%Y-%m-%d_%H:%M:%S")
            .map(|t| t.and_utc())
            .map_err(|_| invalid(format!("invalid WRF timestamp {value:?}")))
    }

    fn field(&mut self, key: &str, shape: &[usize]) -> io::Result<Vec<f32>> {
        let var = self.variable(key)?;
        if var.shape != shape {
            return Err(invalid(format!(
                "expected {key}{shape:?}, found {:?}",
                var.shape
            )));
        }
        let ty = self.locate(key)?;
        let n = shape.iter().product();
        match ty {
            1 => values(&mut self.r, n, |b| i8::from_be_bytes(b) as f32),
            3 => values(&mut self.r, n, |b| i16::from_be_bytes(b) as f32),
            4 => values(&mut self.r, n, |b| i32::from_be_bytes(b) as f32),
            5 => values(&mut self.r, n, f32::from_be_bytes),
            6 => values(&mut self.r, n, |b| f64::from_be_bytes(b) as f32),
            _ => Err(invalid(format!("expected a numeric {key} field"))),
        }
    }

    fn optional(&mut self, key: &str, shape: &[usize]) -> io::Result<Option<Vec<f32>>> {
        self.vars
            .contains_key(key)
            .then(|| self.field(key, shape))
            .transpose()
    }

    fn wind(&mut self, key: &str, shape: [usize; 3], axis: usize) -> io::Result<Vec<f32>> {
        if self.variable(key)?.shape == shape {
            return self.field(key, &shape);
        }
        let mut faces = shape;
        faces[axis] += 1;
        let data = self.field(key, &faces)?;
        let step = shape[axis + 1..].iter().product::<usize>();
        let block = step * shape[axis];
        // Each complete block in the output skips one trailing face.
        Ok((0..shape.iter().product::<usize>())
            .into_par_iter()
            .map(|i| {
                let face = i + (i / block) * step;
                (data[face] + data[face + step]) * 0.5
            })
            .collect())
    }

    fn decode(mut self, path: &Path, time_index: Option<usize>) -> io::Result<WrfFullState3D> {
        self.frame = time_index.unwrap_or_else(|| self.times.saturating_sub(1));
        if self.frame >= self.times {
            return Err(invalid(format!(
                "time index {} outside 0..{}",
                self.frame, self.times
            )));
        }
        let timestamp_utc = self.timestamp()?;
        let dx_m = self
            .dx
            .filter(|dx| dx.is_finite() && *dx > 0.0)
            .ok_or_else(|| invalid("missing or invalid DX"))?;
        let &[nz, ny, nx] = self.variable("T")?.shape.as_slice() else {
            return Err(invalid("expected T[z, y, x]"));
        };
        let shape = [nz, ny, nx];
        let surface = [ny, nx];
        let plane = nx * ny;
        let lats = self.field("XLAT", &surface)?;
        let lons = self.field("XLONG", &surface)?;
        let hgt_m = self.field("HGT", &surface)?;

        // Sum geopotentials at the interfaces before centering. AGL terrain
        // varies horizontally, so preserve the full volume for soundings.
        let interfaces = [nz + 1, ny, nx];
        let mut phi = self.field("PH", &interfaces)?;
        add(&mut phi, self.field("PHB", &interfaces)?);
        let z_agl_m = (0..nz * plane)
            .into_par_iter()
            .map(|i| (phi[i] + phi[i + plane]) * 0.5 / 9.81 - hgt_m[i % plane])
            .collect();
        drop(phi);

        let mut p_pa = self.field("P", &shape)?;
        add(&mut p_pa, self.field("PB", &shape)?);
        let mut t_k = self.field("T", &shape)?;
        let mut qv_kgkg = self.field("QVAPOR", &shape)?;
        (t_k.par_iter_mut(), &p_pa, qv_kgkg.par_iter_mut())
            .into_par_iter()
            .for_each(|(theta, &p, qv)| {
                *theta = (*theta + 300.0) * (p / 100_000.0).powf(0.2854);
                *qv = qv.max(0.0);
            });
        let u_mps = self.wind("U", shape, 2)?;
        let v_mps = self.wind("V", shape, 1)?;
        let w_mps = self.wind("W", shape, 0)?;
        let mut near_surface = |key: &str, volume: &[f32]| -> io::Result<Vec<f32>> {
            Ok(self
                .optional(key, &surface)?
                .unwrap_or_else(|| volume[..plane].to_vec()))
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
            u_mps,
            v_mps,
            w_mps,
            refl_dbz: self.optional("REFL_10CM", &shape)?.unwrap_or_default(),
            zdr_db: None,
            cc: None,
        };
        self.radar(&mut state, shape)?;
        Ok(state)
    }

    fn radar(&mut self, state: &mut WrfFullState3D, shape: [usize; 3]) -> io::Result<()> {
        let rain = self.optional("QRAIN", &shape)?;
        let graupel = self.optional("QGRAUP", &shape)?;
        let hail = self.optional("QHAIL", &shape)?;
        let n = state.p_pa.len();
        let derive_z = state.refl_dbz.is_empty();
        if derive_z {
            state.refl_dbz.resize(n, -40.0);
        }
        if rain.is_none() && graupel.is_none() && hail.is_none() {
            return Ok(());
        }

        // Fixed intercepts (m^-4), particle densities (kg/m^3) and dry-ice
        // dielectric correction. Compute the three prefactors once per frame.
        const RAIN_N0: f32 = 8.0e6;
        let rain_factor = smith_factor(RAIN_N0, 1000.0, 1.0);
        let graupel_factor = smith_factor(4.0e6, 400.0, 0.224 * 0.4_f32.powi(2));
        let hail_factor = smith_factor(4.0e4, 900.0, 0.224 * 0.9_f32.powi(2));
        // Each point depends only on its own mixing ratios. Reuse the two
        // input volumes for the polarimetric outputs on large domains.
        let mut zdr = rain.unwrap_or_else(|| vec![0.0; n]);
        let mut cc = graupel.unwrap_or_else(|| vec![0.0; n]);
        (&mut state.refl_dbz, &mut zdr, &mut cc)
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (dbz, zdr, cc))| {
                let qr = zdr.max(0.0);
                let qg = cc.max(0.0);
                let qh = hail.as_ref().map_or(0.0, |q| q[i].max(0.0));
                *zdr = 0.0;
                *cc = 1.0;
                if qr + qg + qh == 0.0 {
                    return;
                }
                // WRF mixing ratios are per unit dry-air mass.
                let rho_d =
                    state.p_pa[i] / (287.05 * state.t_k[i] * (1.0 + state.qv_kgkg[i] / 0.622));
                let zr = rain_factor * (rho_d * qr).powf(1.75);
                let zg = graupel_factor * (rho_d * qg).powf(1.75);
                let zh = hail_factor * (rho_d * qh).powf(1.75);
                let horizontal = zr + zg + zh;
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
        state.zdr_db = Some(zdr);
        state.cc = Some(cc);
        Ok(())
    }
}

/// Smith et al. (1975), exponential size spectrum. Its sixth moment
/// 720 N0 / lambda^7 gives Z = factor * (rho_d q)^1.75 in mm^6/m^3.
fn smith_factor(n0: f32, density: f32, dielectric: f32) -> f32 {
    720.0e18 * dielectric / ((std::f32::consts::PI * density).powf(1.75) * n0.powf(0.75))
}

fn add(data: &mut [f32], base: Vec<f32>) {
    data.par_iter_mut().zip(base).for_each(|(v, b)| *v += b);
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

    fn words(buf: &mut Vec<u8>, data: &[u32]) {
        for v in data {
            buf.extend(v.to_be_bytes());
        }
    }

    fn string(buf: &mut Vec<u8>, s: &str) {
        words(buf, &[s.len() as u32]);
        buf.extend(s.as_bytes());
        buf.resize(buf.len().next_multiple_of(4), 0);
    }

    const DATES: [&str; 3] = [
        "2026-05-01_23:59:58",
        "2026-05-02_00:00:01",
        "2026-05-02_03:04:05",
    ];
    const MASS: &[u32] = &[0, 1, 2, 3];
    const SURFACE: &[u32] = &[0, 2, 3];

    fn sample(key: &str, idx: usize, time: usize) -> f32 {
        let i = idx as f32;
        let t = time as f32;
        match key {
            "HGT" => 300.0 + 50.0 * i,
            "XLAT" => 34.0 + (idx / 3) as f32 + t,
            "XLONG" => -99.0 + (idx % 3) as f32 - t,
            "P" => 1000.0 * t + 100.0 * i,
            "PB" => {
                if idx < 6 {
                    100_000.0
                } else {
                    80_000.0
                }
            }
            "T" => t + i,
            "QVAPOR" => (i - 1.0 + t) * 0.001,
            "PH" => 981.0 * (1.0 + (idx / 6) as f32 + t),
            "PHB" => 981.0 * (2.0 + (idx % 6) as f32 + [0.0, 1.0, 6.0][idx / 6]),
            "U" => 2.0 * i + 100.0 * t,
            "V" => 2.0 * i + 100.0 * t - 30.0,
            "W" => 2.0 * i + 100.0 * t - 10.0,
            "REFL_10CM" => 40.0 + i + t,
            "T2" => 290.0 + i + t,
            "Q2" => (7.0 + i + t) * 0.001,
            "PSFC" => 98_000.0 + i + t,
            "U10" => 7.0 + i + t,
            "V10" => -8.0 + i + t,
            "QRAIN" => [0.0, 0.001, 0.0, 0.0, 0.001, -0.001][idx % 6],
            "QGRAUP" => {
                if idx % 6 == 2 {
                    0.001
                } else {
                    0.0
                }
            }
            "QHAIL" => {
                if matches!(idx % 6, 3 | 4) {
                    0.001
                } else {
                    0.0
                }
            }
            _ => panic!("unexpected fixture variable {key}"),
        }
    }

    // Three frames, a static terrain field, odd-sized character and byte
    // variables, and distinct face dimensions. Fixed Time uses variable-major
    // storage, UNLIMITED Time interleaves variables in each record.
    fn fixture(wide: bool, unlimited: bool, extras: &[&str]) -> Vec<u8> {
        let mut b = if wide {
            b"CDF\x02".to_vec()
        } else {
            b"CDF\x01".to_vec()
        };
        let dims = [
            ("Time", if unlimited { 0 } else { 3 }),
            ("bottom_top", 2),
            ("south_north", 2),
            ("west_east", 3),
            ("DateStrLen", 19),
            ("bottom_top_stag", 3),
            ("south_north_stag", 3),
            ("west_east_stag", 4),
        ];
        words(
            &mut b,
            &[if unlimited { 3 } else { 0 }, 10, dims.len() as u32],
        );
        for (key, size) in dims {
            string(&mut b, key);
            words(&mut b, &[size]);
        }
        words(&mut b, &[12, 2]);
        string(&mut b, "TITLE");
        words(&mut b, &[2, 3]);
        b.extend(b"WRF\0");
        string(&mut b, "DX");
        if wide {
            words(&mut b, &[6, 1]);
            b.extend(750.0_f64.to_be_bytes());
        } else {
            words(&mut b, &[5, 1, 750.0_f32.to_bits()]);
        }
        let mut fields: Vec<(&str, &[u32])> = vec![
            ("HGT", &[2, 3]),
            ("Times", &[0, 4]),
            ("unused", &[0, 2]),
            ("XLAT", SURFACE),
            ("XLONG", SURFACE),
            ("P", MASS),
            ("PB", MASS),
            ("T", MASS),
            ("QVAPOR", MASS),
            ("PH", &[0, 5, 2, 3]),
            ("PHB", &[0, 5, 2, 3]),
            ("U", &[0, 1, 2, 7]),
            ("V", &[0, 1, 6, 3]),
            ("W", &[0, 5, 2, 3]),
        ];
        for &key in extras {
            let ids = match key {
                "T2" | "Q2" | "PSFC" | "U10" | "V10" => SURFACE,
                _ => MASS,
            };
            fields.push((key, ids));
        }
        words(&mut b, &[11, fields.len() as u32]);
        let mut fixed = Vec::new();
        let mut records = [Vec::new(), Vec::new(), Vec::new()];
        let mut offsets = Vec::new();
        for (key, ids) in fields {
            string(&mut b, key);
            words(&mut b, &[ids.len() as u32]);
            words(&mut b, ids);
            words(&mut b, &[12, 1]);
            string(&mut b, "units");
            words(&mut b, &[2, 1]);
            b.extend(b"1\0\0\0");
            let timed = ids[0] == 0;
            let record = unlimited && timed;
            let n = ids
                .iter()
                .filter(|&&d| d != 0)
                .map(|&d| dims[d as usize].1)
                .product::<u32>();
            let (ty, width) = match key {
                "Times" => (2, 1),
                "unused" => (1, 1),
                "XLONG" => (6, 8),
                _ => (5, 4),
            };
            let frames = if timed { 3 } else { 1 };
            let count = if record { n } else { frames * n };
            words(&mut b, &[ty, (width * count).next_multiple_of(4)]);
            let offset = if record {
                fixed.len() + records[0].len()
            } else {
                fixed.len()
            };
            offsets.push((b.len(), offset));
            b.resize(b.len() + if wide { 8 } else { 4 }, 0);
            for time in 0..frames as usize {
                let out = if record {
                    &mut records[time]
                } else {
                    &mut fixed
                };
                match ty {
                    1 => out.extend([1, 2]),
                    2 => out.extend(DATES[time].as_bytes()),
                    _ => {
                        for i in 0..n {
                            let v = sample(key, i as usize, time);
                            if ty == 6 {
                                out.extend(f64::from(v).to_be_bytes());
                            } else {
                                out.extend(v.to_be_bytes());
                            }
                        }
                    }
                }
                if record || time + 1 == frames as usize {
                    out.resize(out.len().next_multiple_of(4), 0);
                }
            }
        }
        for (pos, offset) in offsets {
            let begin = b.len() + offset;
            if wide {
                b[pos..pos + 8].copy_from_slice(&(begin as u64).to_be_bytes());
            } else {
                b[pos..pos + 4].copy_from_slice(&(begin as u32).to_be_bytes());
            }
        }
        b.extend(fixed);
        for record in records {
            b.extend(record);
        }
        b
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
