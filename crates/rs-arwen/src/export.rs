//! Standalone writers for classic NetCDF CfRadial 1 and compact VRIO snapshots.

use std::cell::Cell;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use chrono::DateTime;
use rayon::prelude::*;
use rs_core::{CompactFrame, CompactSweep, Product};

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn u32_len(len: usize) -> io::Result<u32> {
    len.try_into()
        .map_err(|_| invalid("length exceeds 32 bits"))
}

// Publish only complete volumes, including when a watcher polls the directory.
fn save(
    frame: &CompactFrame,
    dir: &Path,
    ext: &str,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> Result<PathBuf, String> {
    let site: String = frame
        .site_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(32)
        .collect();
    let stamp = frame.timestamp_utc.format("%Y%m%dT%H%M%S%.9fZ");
    let path = dir.join(format!("{site}_{stamp}_{}.{ext}", frame.id));
    let tmp = path.with_extension(format!("{ext}.part"));
    let persist = || -> io::Result<()> {
        for s in &frame.sweeps {
            if s.num_radials as usize != s.azimuths_deg.len()
                || (s.num_radials as usize).checked_mul(s.num_gates as usize) != Some(s.gates.len())
            {
                return Err(invalid("inconsistent sweep dimensions"));
            }
        }
        fs::create_dir_all(dir)?;
        let file = File::create_new(&tmp)?;
        let mut out = BufWriter::with_capacity(256 * 1024, file);
        let result = write(&mut out).and_then(|_| out.flush());
        drop(out);
        if let Err(e) = result.and_then(|_| fs::rename(&tmp, &path)) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    };
    persist().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

// VRIO v1 uses little-endian scalars, u32-length UTF-8 and raw quantized
// gates. Product names are stable across changes to the enum's ordering.
const MAGIC: &[u8; 8] = b"VRIO\x01\0\0\0";

fn put_string(w: &mut impl Write, s: &str) -> io::Result<()> {
    w.write_all(&u32_len(s.len())?.to_le_bytes())?;
    w.write_all(s.as_bytes())
}

// Skip clear air a block at a time, then locate the exact occupied edges.
fn occupied(row: &[u8]) -> Option<std::ops::Range<usize>> {
    let (blocks, _) = row.as_chunks::<32>();
    let prefix = 32 * blocks.iter().take_while(|b| **b == [0; 32]).count();
    let start = prefix + row[prefix..].iter().position(|&c| c != 0)?;
    let (_, blocks) = row[start..].as_rchunks::<32>();
    let suffix = 32 * blocks.iter().rev().take_while(|b| **b == [0; 32]).count();
    let end = row[..row.len() - suffix].iter().rposition(|&c| c != 0)? + 1;
    Some(start..end)
}

pub fn write_vrio_file(frame: &CompactFrame, out_dir: &Path) -> Result<PathBuf, String> {
    save(frame, out_dir, "vrio", |out| {
        out.write_all(MAGIC)?;
        out.write_all(&frame.id.to_le_bytes())?;
        put_string(out, &frame.site_id)?;
        out.write_all(&frame.site_lat.to_le_bytes())?;
        out.write_all(&frame.site_lon.to_le_bytes())?;
        out.write_all(&frame.site_elev_m.to_le_bytes())?;
        out.write_all(&frame.timestamp_utc.timestamp().to_le_bytes())?;
        out.write_all(&frame.timestamp_utc.timestamp_subsec_nanos().to_le_bytes())?;
        put_string(out, &frame.source_label)?;
        out.write_all(&frame.vcp.map_or(u32::MAX, u32::from).to_le_bytes())?;
        out.write_all(&u32_len(frame.sweeps.len())?.to_le_bytes())?;
        let mut payload = Vec::new();
        for s in &frame.sweeps {
            out.write_all(&s.num_radials.to_le_bytes())?;
            out.write_all(&s.num_gates.to_le_bytes())?;
            payload.clear();
            put_string(&mut payload, s.product.short_code())?;
            for v in [
                s.elevation_deg,
                s.nyquist_mps,
                s.first_gate_m,
                s.gate_spacing_m,
                s.scale,
                s.offset,
            ]
            .iter()
            .chain(&s.azimuths_deg)
            {
                payload.extend(v.to_le_bytes());
            }
            // Most rays are empty or have only a short run of weather.
            // Trim only no-data, keeping folded and interior gates verbatim.
            for row in s.gates.chunks(s.num_gates.max(1) as usize) {
                if let Some(span) = occupied(row) {
                    payload.extend((span.len() as u32).to_le_bytes());
                    payload.extend((span.start as u32).to_le_bytes());
                    payload.extend_from_slice(&row[span]);
                } else {
                    payload.extend(0u32.to_le_bytes());
                }
            }
            out.write_all(&u32_len(payload.len())?.to_le_bytes())?;
            out.write_all(&payload)?;
        }
        Ok(())
    })
}

struct Snapshot<'a>(&'a [u8]);

impl<'a> Snapshot<'a> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.0.read_exact(&mut b)?;
        Ok(b)
    }

    fn number(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn float(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.bytes()?))
    }

    fn blob(&mut self, len: usize) -> io::Result<&'a [u8]> {
        self.0
            .split_off(..len)
            .ok_or_else(|| invalid("invalid VRIO length"))
    }

    fn string(&mut self) -> io::Result<String> {
        let n = self.number()? as usize;
        String::from_utf8(self.blob(n)?.to_vec()).map_err(|_| invalid("invalid VRIO text"))
    }

    fn frame(&mut self) -> io::Result<CompactFrame> {
        if &self.bytes::<8>()? != MAGIC {
            return Err(invalid("unrecognized VRIO version"));
        }
        let id = u64::from_le_bytes(self.bytes()?);
        let site_id = self.string()?;
        let site_lat = f64::from_le_bytes(self.bytes()?);
        let site_lon = f64::from_le_bytes(self.bytes()?);
        let site_elev_m = self.float()?;
        let timestamp_utc =
            DateTime::from_timestamp(i64::from_le_bytes(self.bytes()?), self.number()?)
                .ok_or_else(|| invalid("invalid VRIO timestamp"))?;
        let source_label = self.string()?;
        let vcp = match self.number()? {
            u32::MAX => None,
            v => Some(v.try_into().map_err(|_| invalid("invalid VCP"))?),
        };
        let mut encoded = Vec::new();
        // Limit expansion of untrusted sparse files before allocating gate arrays.
        let mut budget = 1024 * 1024 * 1024usize;
        for _ in 0..self.number()? {
            let num_radials = self.number()?;
            let num_gates = self.number()?;
            let len = self.number()? as usize;
            let count = (num_radials as usize)
                .checked_mul(num_gates as usize)
                .ok_or_else(|| invalid("VRIO gate count overflow"))?;
            budget = budget
                .checked_sub(count)
                .ok_or_else(|| invalid("oversized VRIO volume"))?;
            if num_radials as usize > len / 4 {
                return Err(invalid("invalid VRIO sweep size"));
            }
            encoded.push((num_radials, num_gates, count, self.blob(len)?));
        }
        if !self.0.is_empty() {
            return Err(invalid("trailing VRIO data"));
        }
        let sweeps = encoded
            .into_par_iter()
            .map(|(radials, gates, count, bytes)| Snapshot(bytes).sweep(radials, gates, count))
            .collect::<io::Result<_>>()?;
        Ok(CompactFrame {
            id,
            site_id,
            site_lat,
            site_lon,
            site_elev_m,
            timestamp_utc,
            source_label,
            vcp,
            sweeps,
        })
    }

    fn sweep(mut self, num_radials: u32, num_gates: u32, count: usize) -> io::Result<CompactSweep> {
        let code = self.string()?;
        let product = Product::ALL
            .iter()
            .copied()
            .find(|p| p.short_code() == code)
            .ok_or_else(|| invalid("unknown VRIO product"))?;
        let elevation_deg = self.float()?;
        let nyquist_mps = self.float()?;
        let first_gate_m = self.float()?;
        let gate_spacing_m = self.float()?;
        let scale = self.float()?;
        let offset = self.float()?;
        let azimuths_deg = (0..num_radials)
            .map(|_| self.float())
            .collect::<io::Result<_>>()?;
        let mut gates = vec![0; count];
        for row in gates.chunks_mut(num_gates.max(1) as usize) {
            let length = self.number()?;
            if length != 0 {
                let start = self.number()?;
                let end = start
                    .checked_add(length)
                    .filter(|&end| end <= num_gates)
                    .ok_or_else(|| invalid("invalid VRIO gate span"))?;
                self.0.read_exact(&mut row[start as usize..end as usize])?;
            }
        }
        if !self.0.is_empty() {
            return Err(invalid("trailing VRIO sweep data"));
        }
        Ok(CompactSweep {
            product,
            elevation_deg,
            nyquist_mps,
            num_radials,
            num_gates,
            first_gate_m,
            gate_spacing_m,
            scale,
            offset,
            azimuths_deg,
            gates,
        })
    }
}

/// Restore the original frame, including its ID, exact float bits and sentinel gates.
pub fn read_vrio_file(path: &Path) -> Result<CompactFrame, String> {
    // Reuse the compressed input during playback. The decoded frame owns
    // its gate buffers independently. Do not retain unusually large files.
    thread_local! {
        static INPUT: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    }
    INPUT
        .with(|slot| {
            let mut bytes = slot.take();
            bytes.clear();
            let mut file = File::open(path)?;
            let size = usize::try_from(file.metadata()?.len())
                .map_err(|_| invalid("oversized VRIO file"))?;
            bytes.try_reserve_exact(size).map_err(io::Error::other)?;
            file.read_to_end(&mut bytes)?;
            let result = Snapshot(&bytes).frame();
            if bytes.capacity() <= 16 * 1024 * 1024 {
                slot.set(bytes);
            }
            result
        })
        .map_err(|e| format!("{}: {e}", path.display()))
}

// CDF-1 uses big-endian scalars and four-byte alignment. Fixed dimensions
// let readers access complete fields without interleaved record variables.
const CHAR: u32 = 2;
const INT: u32 = 4;
const FLOAT: u32 = 5;
const DOUBLE: u32 = 6;
const TIME: u32 = 0;
const RANGE: u32 = 1;
const SWEEP: u32 = 2;
const STRING: u32 = 3;
const FILL: f32 = -9999.;

fn word(buf: &mut Vec<u8>, value: u32) {
    buf.extend(value.to_be_bytes());
}

fn counted(buf: &mut Vec<u8>, data: &[u8]) -> io::Result<()> {
    word(buf, u32_len(data.len())?);
    buf.extend_from_slice(data);
    buf.resize(buf.len().next_multiple_of(4), 0);
    Ok(())
}

enum Attr<'a> {
    Text(&'a str, &'a str),
    Float(&'a str, f32),
}

fn attributes(buf: &mut Vec<u8>, attrs: &[Attr<'_>]) -> io::Result<()> {
    word(buf, if attrs.is_empty() { 0 } else { 12 }); // NC_ATTRIBUTE
    word(buf, u32_len(attrs.len())?);
    for attr in attrs {
        match *attr {
            Attr::Text(key, text) => {
                counted(buf, key.as_bytes())?;
                word(buf, CHAR);
                counted(buf, text.as_bytes())?;
            }
            Attr::Float(key, value) => {
                counted(buf, key.as_bytes())?;
                word(buf, FLOAT);
                word(buf, 1);
                buf.extend(value.to_be_bytes());
            }
        }
    }
    Ok(())
}

struct Variable<'a> {
    name: &'static str,
    dims: &'static [u32],
    kind: u32,
    attrs: Vec<Attr<'a>>,
    data: Vec<u8>,
    // Large moment arrays are streamed after the coordinate variables.
    field: Option<Product>,
}

impl<'a> Variable<'a> {
    fn new(name: &'static str, dims: &'static [u32], kind: u32, data: Vec<u8>) -> Self {
        Self {
            name,
            dims,
            kind,
            attrs: vec![],
            data,
            field: None,
        }
    }

    fn units(mut self, units: &'a str) -> Self {
        self.attrs.push(Attr::Text("units", units));
        self
    }
}

fn header(dims: &[(&str, u32)], global: &[Attr<'_>], vars: &[Variable<'_>]) -> io::Result<Vec<u8>> {
    let mut buf = b"CDF\x01\0\0\0\0".to_vec();
    word(&mut buf, 10); // NC_DIMENSION
    word(&mut buf, u32_len(dims.len())?);
    for &(name, size) in dims {
        counted(&mut buf, name.as_bytes())?;
        word(&mut buf, size);
    }
    attributes(&mut buf, global)?;
    word(&mut buf, 11); // NC_VARIABLE
    word(&mut buf, u32_len(vars.len())?);
    let mut offsets = Vec::new();
    let mut total = 0u64;
    for var in vars {
        counted(&mut buf, var.name.as_bytes())?;
        word(&mut buf, u32_len(var.dims.len())?);
        let mut size: u64 = match var.kind {
            CHAR => 1,
            DOUBLE => 8,
            _ => 4,
        };
        for &dim in var.dims {
            word(&mut buf, dim);
            size = size
                .checked_mul(dims[dim as usize].1 as u64)
                .ok_or_else(|| invalid("CDF-1 size overflow"))?;
        }
        if size > i32::MAX as u64 || (var.field.is_none() && var.data.len() as u64 != size) {
            return Err(invalid("invalid CDF-1 variable size"));
        }
        attributes(&mut buf, &var.attrs)?;
        word(&mut buf, var.kind);
        word(&mut buf, size.next_multiple_of(4) as u32);
        offsets.push((buf.len(), total));
        word(&mut buf, 0);
        total += size.next_multiple_of(4);
    }
    let start = buf.len() as u64;
    if start + total > i32::MAX as u64 {
        return Err(invalid("volume exceeds CDF-1 offset limit"));
    }
    for (pos, offset) in offsets {
        buf[pos..pos + 4].copy_from_slice(&((start + offset) as u32).to_be_bytes());
    }
    Ok(buf)
}

struct Cut<'a> {
    reference: &'a CompactSweep,
    moments: Vec<&'a CompactSweep>,
}

impl Cut<'_> {
    fn moment(&self, product: Product) -> Option<&CompactSweep> {
        self.moments.iter().copied().find(|s| s.product == product)
    }
}

// Keep split cuts and differing azimuth grids separate. A shorter or coarser
// range axis is sampled by gate containment on the common finest range grid.
fn cuts(frame: &CompactFrame) -> io::Result<Vec<Cut<'_>>> {
    let mut cuts: Vec<Cut<'_>> = Vec::new();
    for s in &frame.sweeps {
        if s.num_radials == 0 || s.num_gates == 0 {
            continue;
        }
        if !s.gate_spacing_m.is_finite()
            || s.gate_spacing_m <= 0.
            || !s.first_gate_m.is_finite()
            || !s.elevation_deg.is_finite()
            || !s.max_range_m().is_finite()
        {
            return Err(invalid("invalid CfRadial sweep geometry"));
        }
        if let Some(cut) = cuts.iter_mut().find(|c| {
            c.reference.elevation_deg == s.elevation_deg
                && c.reference.azimuths_deg == s.azimuths_deg
                && c.moment(s.product).is_none()
        }) {
            cut.moments.push(s);
        } else {
            cuts.push(Cut {
                reference: s,
                moments: vec![s],
            });
        }
    }
    if cuts.is_empty() {
        return Err(invalid("no radar rays to export"));
    }
    Ok(cuts)
}

fn write_field(
    out: &mut impl Write,
    cuts: &[Cut<'_>],
    product: Product,
    ranges: &[f32],
) -> io::Result<()> {
    let mut row = vec![0; ranges.len() * 4];
    for cut in cuts {
        let Some(s) = cut.moment(product) else {
            for b in row.chunks_exact_mut(4) {
                b.copy_from_slice(&FILL.to_be_bytes());
            }
            for _ in 0..cut.reference.num_radials {
                out.write_all(&row)?;
            }
            continue;
        };
        let mut lut = [FILL.to_be_bytes(); 256];
        for (code, bytes) in lut.iter_mut().enumerate().skip(2) {
            *bytes = (code as f32 * s.scale + s.offset).to_be_bytes();
        }
        let indices: Vec<_> = ranges
            .iter()
            .map(|&r| {
                let g = (r - s.first_gate_m) / s.gate_spacing_m;
                if g >= 0. { g as usize } else { usize::MAX }
            })
            .collect();
        for ray in s.gates.chunks_exact(s.num_gates as usize) {
            for (dest, &i) in row.chunks_exact_mut(4).zip(&indices) {
                let code = ray.get(i).copied().unwrap_or(0);
                dest.copy_from_slice(&lut[code as usize]);
            }
            out.write_all(&row)?;
        }
    }
    Ok(())
}

fn chars(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize(32, 0);
    bytes
}

/// Write a CfRadial 1 volume in physical units. CompactFrame supplies a single
/// analysis time, so every ray is simultaneous. Folded and missing gates use
/// _FillValue. VRIO retains the original codes and native range geometries.
pub fn write_cfradial_nc(frame: &CompactFrame, out_dir: &Path) -> Result<PathBuf, String> {
    save(frame, out_dir, "nc", |out| {
        use Attr::{Float, Text};
        use Product::*;
        let cuts = cuts(frame)?;
        let mut first = f32::INFINITY;
        let mut spacing = f32::INFINITY;
        let mut last = f32::NEG_INFINITY;
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        let mut az = Vec::new();
        let mut el = Vec::new();
        let mut nyquist = Vec::new();
        let mut rays = 0u32;
        for cut in &cuts {
            for s in &cut.moments {
                first = first.min(s.first_gate_m);
                spacing = spacing.min(s.gate_spacing_m);
                last = last.max(s.max_range_m());
            }
            starts.extend(rays.to_be_bytes());
            rays = rays
                .checked_add(cut.reference.num_radials)
                .ok_or_else(|| invalid("too many rays"))?;
            ends.extend((rays - 1).to_be_bytes());
            let nyq = cut.moment(Velocity).map_or(FILL, |s| s.nyquist_mps);
            for a in &cut.reference.azimuths_deg {
                az.extend(a.to_be_bytes());
                el.extend(cut.reference.elevation_deg.to_be_bytes());
                nyquist.extend(nyq.to_be_bytes());
            }
        }
        let ng = ((last - first) / spacing).ceil() as u32;
        if ng == 0 || ng as u64 * rays as u64 > i32::MAX as u64 / 4 {
            return Err(invalid("range grid exceeds CDF-1 limits"));
        }
        let ranges: Vec<_> = (0..ng)
            .map(|g| first + (g as f32 + 0.5) * spacing)
            .collect();
        let ns = u32_len(cuts.len())?;
        let dims = [
            ("time", rays),
            ("range", ng),
            ("sweep", ns),
            ("string_length", 32),
        ];
        let iso = frame.timestamp_utc.format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let units = format!("seconds since {iso}");
        let subsec = frame.timestamp_utc.timestamp_subsec_nanos() as f64 * 1e-9;
        let coverage = frame
            .timestamp_utc
            .format("%Y-%m-%dT%H:%M:%S%.9fZ")
            .to_string();
        let global = [
            Text("Conventions", "Cf/Radial"),
            Text("version", "1.4"),
            Text("title", "Polar radar volume"),
            Text("instrument_name", &frame.site_id),
            Text("source", &frame.source_label),
            Text("history", "Written by rs-arwen"),
            Text("n_gates_vary", "false"),
            Text("time_coverage_start", &coverage),
            Text("time_coverage_end", &coverage),
        ];
        let mut range = Variable::new(
            "range",
            &[RANGE],
            FLOAT,
            ranges.iter().flat_map(|v| v.to_be_bytes()).collect(),
        )
        .units("meters");
        range.attrs.extend([
            Text("spacing_is_constant", "true"),
            Float("meters_to_center_of_first_gate", ranges[0]),
            Float("meters_between_gates", spacing),
        ]);
        let mut nyq = Variable::new("nyquist_velocity", &[TIME], FLOAT, nyquist).units("m s-1");
        nyq.attrs.push(Float("_FillValue", FILL));
        let mut vars = vec![
            Variable::new(
                "time",
                &[TIME],
                DOUBLE,
                subsec.to_be_bytes().repeat(rays as usize),
            )
            .units(&units),
            range,
            Variable::new("azimuth", &[TIME], FLOAT, az).units("degrees"),
            Variable::new("elevation", &[TIME], FLOAT, el).units("degrees"),
            nyq,
            Variable::new(
                "sweep_number",
                &[SWEEP],
                INT,
                (0..ns).flat_map(u32::to_be_bytes).collect(),
            ),
            Variable::new(
                "sweep_mode",
                &[SWEEP, STRING],
                CHAR,
                chars("azimuth_surveillance").repeat(ns as usize),
            ),
            Variable::new(
                "fixed_angle",
                &[SWEEP],
                FLOAT,
                cuts.iter()
                    .flat_map(|c| c.reference.elevation_deg.to_be_bytes())
                    .collect(),
            )
            .units("degrees"),
            Variable::new("sweep_start_ray_index", &[SWEEP], INT, starts),
            Variable::new("sweep_end_ray_index", &[SWEEP], INT, ends),
            Variable::new(
                "latitude",
                &[],
                DOUBLE,
                frame.site_lat.to_be_bytes().to_vec(),
            )
            .units("degrees_north"),
            Variable::new(
                "longitude",
                &[],
                DOUBLE,
                frame.site_lon.to_be_bytes().to_vec(),
            )
            .units("degrees_east"),
            Variable::new(
                "altitude",
                &[],
                FLOAT,
                frame.site_elev_m.to_be_bytes().to_vec(),
            )
            .units("meters"),
            Variable::new("volume_number", &[], INT, vec![0; 4]),
            Variable::new("time_coverage_start", &[STRING], CHAR, chars(&coverage)),
            Variable::new("time_coverage_end", &[STRING], CHAR, chars(&coverage)),
        ];
        for &product in Product::ALL {
            let name = match product {
                Reflectivity => "DBZH",
                Velocity => "VRADH",
                CorrelationCoefficient => "RHOHV",
                DifferentialReflectivity => "ZDR",
                SpectrumWidth => "WRADH",
                DifferentialPhase => "PHIDP",
                other => other.short_code(),
            };
            if !matches!(
                product,
                Reflectivity | Velocity | CorrelationCoefficient | DifferentialReflectivity
            ) && !cuts.iter().any(|c| c.moment(product).is_some())
            {
                continue;
            }
            let units = match product.unit() {
                "" => "1",
                "m/s" => "m s-1",
                u => u,
            };
            let mut field = Variable::new(name, &[TIME, RANGE], FLOAT, vec![]).units(units);
            field.field = Some(product);
            field.attrs.extend([
                Float("_FillValue", FILL),
                Text("long_name", product.display_name()),
                Text("coordinates", "elevation azimuth range"),
            ]);
            vars.push(field);
        }
        out.write_all(&header(&dims, &global, &vars)?)?;
        for v in vars {
            if let Some(product) = v.field {
                write_field(out, &cuts, product, &ranges)?;
            } else {
                out.write_all(&v.data)?;
                out.write_all(&[0; 3][..v.data.len().next_multiple_of(4) - v.data.len()])?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::frame::next_frame_id;

    fn fixture() -> (CompactFrame, PathBuf) {
        let mut frame = CompactFrame {
            id: next_frame_id(),
            site_id: "KTLX".into(),
            site_lat: 35.3331,
            site_lon: -97.2778,
            site_elev_m: 371.25,
            timestamp_utc: DateTime::from_timestamp(1700000000, 987654321).unwrap(),
            source_label: "Test volume – dual pol".into(),
            vcp: Some(12),
            sweeps: Vec::new(),
        };
        for &product in Product::ALL {
            frame.sweeps.push(CompactSweep {
                product,
                elevation_deg: 0.5,
                nyquist_mps: 32.,
                num_radials: 2,
                num_gates: 5,
                first_gate_m: 0.,
                gate_spacing_m: 250.,
                scale: 0.125,
                offset: -3.,
                azimuths_deg: vec![0., 179.5],
                gates: vec![0, 1, 0, 255, 0, 0, 0, 0, 0, 0],
            });
        }
        let root = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = root.join(format!("rs-arwen-test-{}-{}", std::process::id(), frame.id));
        (frame, dir)
    }

    #[test]
    fn lossless_vrio_with_sparse_folded_and_empty_rows() {
        let (frame, dir) = fixture();
        let path = write_vrio_file(&frame, &dir).unwrap();
        let restored = read_vrio_file(&path).unwrap();
        assert_eq!(restored.id, frame.id);
        assert_eq!(restored.timestamp_utc, frame.timestamp_utc);
        assert_eq!(restored.site_id, frame.site_id);
        assert_eq!(restored.site_lat, frame.site_lat);
        assert_eq!(restored.site_lon, frame.site_lon);
        assert_eq!(restored.site_elev_m, frame.site_elev_m);
        assert_eq!(restored.source_label, frame.source_label);
        assert_eq!(restored.vcp, frame.vcp);
        assert_eq!(restored.sweeps.len(), frame.sweeps.len());
        for (a, b) in restored.sweeps.iter().zip(&frame.sweeps) {
            assert_eq!(a.product, b.product);
            assert_eq!(a.elevation_deg, b.elevation_deg);
            assert_eq!(a.nyquist_mps, b.nyquist_mps);
            assert_eq!((a.num_radials, a.num_gates), (b.num_radials, b.num_gates));
            assert_eq!(
                (a.first_gate_m, a.gate_spacing_m),
                (b.first_gate_m, b.gate_spacing_m)
            );
            assert_eq!((a.scale, a.offset), (b.scale, b.offset));
            assert_eq!(a.azimuths_deg, b.azimuths_deg);
            assert_eq!(a.gates, b.gates);
        }
        let mut bytes = fs::read(&path).unwrap();
        bytes.pop();
        assert!(Snapshot(&bytes).frame().is_err());
        bytes[0] = 0;
        assert!(Snapshot(&bytes).frame().is_err());
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn classic_header_and_mixed_range_geometry() {
        let (mut frame, dir) = fixture();
        frame.sweeps.truncate(2);
        frame.sweeps[1].gate_spacing_m = 500.;
        let path = write_cfradial_nc(&frame, &dir).unwrap();
        let data = fs::read(&path).unwrap();
        assert_eq!(&data[..4], b"CDF\x01");
        for key in [
            "time",
            "range",
            "sweep_start_ray_index",
            "sweep_end_ray_index",
            "fixed_angle",
            "sweep_mode",
            "DBZH",
            "VRADH",
            "RHOHV",
            "ZDR",
        ] {
            assert!(data.windows(key.len()).any(|b| b == key.as_bytes()));
        }
        // Last four variables are two rays by ten gates, in physical units.
        let fields: Vec<_> = data[data.len() - 4 * 2 * 10 * 4..]
            .chunks_exact(4)
            .map(|b| f32::from_be_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(fields[3], 255. * 0.125 - 3.);
        assert_eq!(fields[26..28], [fields[3]; 2]);
        assert!(fields.iter().filter(|&&x| x != FILL).count() == 3);
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
