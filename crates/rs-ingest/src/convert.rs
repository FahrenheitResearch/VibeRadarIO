//! Fast parallel conversion from FM301 `recast_radar_core::model::Volume` into
//! VRAM-ready `rs_core::CompactFrame` / `CompactSweep` structures.

use rayon::prelude::*;
use recast_radar_core::model::{Field, FieldData, FieldName, Gate, Quantity, Sweep, Volume};
use rs_core::frame::{CompactFrame, CompactSweep, next_frame_id};
use rs_core::product::Product;

use crate::sites::{SiteInfo, find_site};

/// Convert an FM301 [`Volume`] into a compact, VRAM-ready [`CompactFrame`], parallelized across
/// sweeps with Rayon.
///
/// Maps canonical FM301 and legacy aliases (`DBZH`/`REF`/`Reflectivity`, `VRADH`/`VRADDH`/`VEL`,
/// `RHOHV`/`CC`, `ZDR`, `PHIDP`/`PHI`, `WRADH`/`SW`) into `CompactSweep`s while preserving
/// Nyquist velocity, elevation angle, gate geometry, azimuths, range-folded flags, and station
/// coordinates.
pub fn volume_to_compact_frame(
    vol: &Volume,
    fallback_site: Option<&SiteInfo>,
    source_label: &str,
) -> CompactFrame {
    let raw_id = vol.attrs.instrument_name.trim();
    let site_id = if !raw_id.is_empty() {
        raw_id.to_owned()
    } else if let Some(site) = fallback_site {
        site.code.clone()
    } else {
        "UNKN".to_owned()
    };

    let catalog_fallback = fallback_site.or_else(|| find_site(&site_id));

    let (site_lat, site_lon) = match (vol.location.latitude_deg, vol.location.longitude_deg) {
        (Some(lat), Some(lon))
            if lat.is_finite()
                && lon.is_finite()
                && (-90.0..=90.0).contains(&lat)
                && (-180.0..=180.0).contains(&lon)
                && !(lat == 0.0 && lon == 0.0 && catalog_fallback.is_some()) =>
        {
            (lat, lon)
        }
        _ => catalog_fallback
            .map(|s| (s.lat, s.lon))
            .unwrap_or((0.0, 0.0)),
    };

    let site_elev_m = vol
        .location
        .altitude_m
        .filter(|v| v.is_finite())
        .map(|v| v as f32)
        .unwrap_or_else(|| catalog_fallback.map(|s| s.elev_m).unwrap_or(0.0));

    let timestamp_utc = vol
        .time_coverage
        .map(|tc| tc.start)
        .or_else(|| vol.ray_time_extent().map(|tc| tc.start))
        .unwrap_or(vol.time_reference);

    let vcp = vol
        .scan
        .vcp_pattern
        .or_else(|| vol.scan.id.and_then(|id| u16::try_from(id).ok()));

    let sweeps: Vec<CompactSweep> = vol
        .sweeps
        .par_iter()
        .flat_map_iter(|sweep| convert_sweep(vol, sweep))
        .collect();

    CompactFrame {
        id: next_frame_id(),
        site_id,
        site_lat,
        site_lon,
        site_elev_m,
        timestamp_utc,
        source_label: source_label.to_owned(),
        vcp,
        sweeps,
    }
}

/// Map an FM301 field to `(Product, preference_rank)` where lower rank is preferred when
/// multiple aliases of the same product exist in a single sweep (e.g., `DBZH` over `DBTH`,
/// `VRADDH` over `VRADH`).
fn classify_field(field: &Field) -> Option<(Product, u8)> {
    // Prefer explicit FM301 names first for crisp priority ordering.
    match &field.name {
        FieldName::Dbzh => return Some((Product::Reflectivity, 0)),
        FieldName::Dbz => return Some((Product::Reflectivity, 1)),
        FieldName::Dbzv => return Some((Product::Reflectivity, 2)),
        FieldName::Dbth => return Some((Product::Reflectivity, 4)),
        FieldName::Dbtv => return Some((Product::Reflectivity, 5)),

        FieldName::Vraddh => return Some((Product::Velocity, 0)),
        FieldName::Vradh => return Some((Product::Velocity, 1)),
        FieldName::Vrad => return Some((Product::Velocity, 2)),
        FieldName::Vradv => return Some((Product::Velocity, 3)),

        FieldName::Rhohv => return Some((Product::CorrelationCoefficient, 0)),
        FieldName::Urhohv => return Some((Product::CorrelationCoefficient, 2)),

        FieldName::Zdr => return Some((Product::DifferentialReflectivity, 0)),
        FieldName::Uzdr => return Some((Product::DifferentialReflectivity, 2)),

        FieldName::Phidp => return Some((Product::DifferentialPhase, 0)),
        FieldName::Uphidp => return Some((Product::DifferentialPhase, 2)),

        FieldName::Wradh => return Some((Product::SpectrumWidth, 0)),
        FieldName::Wrad => return Some((Product::SpectrumWidth, 1)),
        FieldName::Wradv => return Some((Product::SpectrumWidth, 2)),

        FieldName::Other(raw) => {
            let upper = raw.trim().to_ascii_uppercase();
            match upper.as_str() {
                "REF" | "REFLECTIVITY" | "DBZ" | "DBZH" | "DBZHC" | "DBZHC_F" => {
                    return Some((Product::Reflectivity, 1));
                }
                "TH" | "DBTH" | "TOTAL_POWER" => return Some((Product::Reflectivity, 4)),
                "VEL" | "VELOCITY" | "VRAD" | "VRADH" | "VRADDH" => {
                    return Some((Product::Velocity, 1));
                }
                "CC" | "RHOHV" | "RHO" | "CROSS_CORRELATION_RATIO" => {
                    return Some((Product::CorrelationCoefficient, 1));
                }
                "ZDR" | "DIFFERENTIAL_REFLECTIVITY" => {
                    return Some((Product::DifferentialReflectivity, 1));
                }
                "PHI" | "PHIDP" | "DIFFERENTIAL_PHASE" => {
                    return Some((Product::DifferentialPhase, 1));
                }
                "SW" | "WIDTH" | "SPECTRUM_WIDTH" | "WRAD" | "WRADH" => {
                    return Some((Product::SpectrumWidth, 1));
                }
                _ => {}
            }
        }
        _ => {}
    }

    // Fall back to semantic Quantity classification for any remaining vendor-specific names.
    match field.quantity {
        Quantity::Reflectivity => Some((Product::Reflectivity, 3)),
        Quantity::TotalPower => Some((Product::Reflectivity, 6)),
        Quantity::DealiasedRadialVelocity => Some((Product::Velocity, 0)),
        Quantity::RadialVelocity => Some((Product::Velocity, 4)),
        Quantity::CorrelationCoefficient => Some((Product::CorrelationCoefficient, 3)),
        Quantity::DifferentialReflectivity => Some((Product::DifferentialReflectivity, 3)),
        Quantity::DifferentialPhase => Some((Product::DifferentialPhase, 3)),
        Quantity::SpectrumWidth => Some((Product::SpectrumWidth, 3)),
        _ => None,
    }
}

fn convert_sweep(vol: &Volume, sweep: &Sweep) -> Vec<CompactSweep> {
    if sweep.rays.azimuth_deg.is_empty() || sweep.fields.is_empty() {
        return Vec::new();
    }

    let elev_raw = sweep.tilt_elevation_deg(vol.provenance.source_format);
    let elevation_deg = if elev_raw.is_finite() {
        elev_raw
    } else if sweep.fixed_angle_deg.is_finite() {
        sweep.fixed_angle_deg
    } else {
        0.0
    };

    let sweep_nyquist = extract_sweep_nyquist(sweep);

    // Select at most one best field per Product in this sweep.
    const PRODUCTS: [Product; 6] = [
        Product::Reflectivity,
        Product::Velocity,
        Product::CorrelationCoefficient,
        Product::DifferentialReflectivity,
        Product::DifferentialPhase,
        Product::SpectrumWidth,
    ];
    let mut best: [Option<(u8, &Field)>; 6] = [None; 6];

    for field in &sweep.fields {
        let Some((product, rank)) = classify_field(field) else {
            continue;
        };
        let Some(slot) = PRODUCTS.iter().position(|&p| p == product) else {
            continue;
        };
        if best[slot].is_none_or(|(prev_rank, _)| rank < prev_rank) {
            best[slot] = Some((rank, field));
        }
    }

    let mut out = Vec::with_capacity(6);
    for (slot, entry) in best.into_iter().enumerate() {
        let Some((_, field)) = entry else {
            continue;
        };
        let product = PRODUCTS[slot];
        if let Some(compact) = convert_field(sweep, field, product, elevation_deg, sweep_nyquist) {
            out.push(compact);
        }
    }
    out
}

fn extract_sweep_nyquist(sweep: &Sweep) -> f32 {
    if let Some(nyq_vec) = &sweep.ray_vars.nyquist_velocity_mps {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for &v in nyq_vec {
            if v.is_finite() && v > 0.0 {
                sum += f64::from(v);
                count += 1;
            }
        }
        if count > 0 {
            return (sum / count as f64) as f32;
        }
    }
    0.0
}

fn convert_field(
    sweep: &Sweep,
    field: &Field,
    product: Product,
    elevation_deg: f32,
    sweep_nyquist: f32,
) -> Option<CompactSweep> {
    let nr = sweep.rays.azimuth_deg.len().min(field.nrays as usize);
    let ng = field.ngates as usize;
    if nr == 0 || ng == 0 {
        return None;
    }
    let total = nr.checked_mul(ng)?;

    let (first_gate_m, gate_spacing_m) = match field.native_geometry(&sweep.range) {
        Some((first_center_m, spacing_m))
            if first_center_m.is_finite() && spacing_m.is_finite() && spacing_m > 0.0 =>
        {
            // Gate 0 spans `[first_center - spacing/2, first_center + spacing/2)`.
            let first_edge = (first_center_m - 0.5 * spacing_m).max(0.0);
            (first_edge as f32, spacing_m as f32)
        }
        Some((first_center_m, _)) if first_center_m.is_finite() => {
            (first_center_m.max(0.0) as f32, 250.0)
        }
        _ => (0.0, 250.0),
    };

    let nyquist_mps = if sweep_nyquist > 0.0 {
        sweep_nyquist
    } else if let Some(hi) = field
        .attrs
        .fold_limit_upper
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        hi
    } else if let Some(lo) = field
        .attrs
        .fold_limit_lower
        .filter(|v| v.is_finite() && *v != 0.0)
    {
        lo.abs()
    } else {
        0.0
    };

    let (values, range_folded) = decode_field_values_and_rf(field, nr, ng, total);
    let azimuths = &sweep.rays.azimuth_deg[..nr];

    Some(CompactSweep::from_f32_grid(
        product,
        elevation_deg,
        nyquist_mps,
        first_gate_m,
        gate_spacing_m,
        azimuths,
        &values,
        range_folded.as_deref(),
    ))
}

/// Decode every `FieldData` storage variant (`U8`, `U16`, `I8`, `I16`, `I32`, `F32`, `F64`) into
/// physical `f32` values (`NaN` for nodata/missing/undetect/absent) plus an optional range-folded
/// mask without ever panicking on short or mismatched buffers.
fn decode_field_values_and_rf(
    field: &Field,
    nr: usize,
    ng: usize,
    total: usize,
) -> (Vec<f32>, Option<Vec<bool>>) {
    let mut values = Vec::with_capacity(total);
    let mut rf_mask: Option<Vec<bool>> = None;

    match &field.data {
        FieldData::U8 {
            values: raw,
            coding,
        } => {
            let mut val_lut = [f32::NAN; 256];
            let mut rf_lut = [false; 256];
            let mut has_rf_code = false;
            for code in 0..=255usize {
                match coding.resolve(code as u8) {
                    Gate::Value(v) => val_lut[code] = v,
                    Gate::RangeFolded => {
                        rf_lut[code] = true;
                        has_rf_code = true;
                    }
                    _ => {}
                }
            }
            let slice = &raw[..raw.len().min(total)];
            if has_rf_code {
                let mut rf = Vec::with_capacity(total);
                let mut any_rf = false;
                for &b in slice {
                    let idx = usize::from(b);
                    values.push(val_lut[idx]);
                    let is_rf = rf_lut[idx];
                    any_rf |= is_rf;
                    rf.push(is_rf);
                }
                if any_rf {
                    rf.resize(total, false);
                    rf_mask = Some(rf);
                }
            } else {
                values.extend(slice.iter().map(|&b| val_lut[usize::from(b)]));
            }
        }
        FieldData::I8 {
            values: raw,
            coding,
        } => {
            let mut val_lut = [f32::NAN; 256];
            let mut rf_lut = [false; 256];
            let mut has_rf_code = false;
            for code in 0..=255usize {
                match coding.resolve(code as u8 as i8) {
                    Gate::Value(v) => val_lut[code] = v,
                    Gate::RangeFolded => {
                        rf_lut[code] = true;
                        has_rf_code = true;
                    }
                    _ => {}
                }
            }
            let slice = &raw[..raw.len().min(total)];
            if has_rf_code {
                let mut rf = Vec::with_capacity(total);
                let mut any_rf = false;
                for &b in slice {
                    let idx = usize::from(b as u8);
                    values.push(val_lut[idx]);
                    let is_rf = rf_lut[idx];
                    any_rf |= is_rf;
                    rf.push(is_rf);
                }
                if any_rf {
                    rf.resize(total, false);
                    rf_mask = Some(rf);
                }
            } else {
                values.extend(slice.iter().map(|&b| val_lut[usize::from(b as u8)]));
            }
        }
        FieldData::U16 {
            values: raw,
            coding,
        } => {
            let slice = &raw[..raw.len().min(total)];
            if coding.range_folded.is_some() {
                let mut rf = Vec::with_capacity(total);
                let mut any_rf = false;
                for &code in slice {
                    match coding.resolve(code) {
                        Gate::Value(v) => {
                            values.push(v);
                            rf.push(false);
                        }
                        Gate::RangeFolded => {
                            values.push(f32::NAN);
                            rf.push(true);
                            any_rf = true;
                        }
                        _ => {
                            values.push(f32::NAN);
                            rf.push(false);
                        }
                    }
                }
                if any_rf {
                    rf.resize(total, false);
                    rf_mask = Some(rf);
                }
            } else {
                values.extend(
                    slice
                        .iter()
                        .map(|&c| coding.resolve(c).value().unwrap_or(f32::NAN)),
                );
            }
        }
        FieldData::I16 {
            values: raw,
            coding,
        } => {
            let slice = &raw[..raw.len().min(total)];
            if coding.range_folded.is_some() {
                let mut rf = Vec::with_capacity(total);
                let mut any_rf = false;
                for &code in slice {
                    match coding.resolve(code) {
                        Gate::Value(v) => {
                            values.push(v);
                            rf.push(false);
                        }
                        Gate::RangeFolded => {
                            values.push(f32::NAN);
                            rf.push(true);
                            any_rf = true;
                        }
                        _ => {
                            values.push(f32::NAN);
                            rf.push(false);
                        }
                    }
                }
                if any_rf {
                    rf.resize(total, false);
                    rf_mask = Some(rf);
                }
            } else {
                values.extend(
                    slice
                        .iter()
                        .map(|&c| coding.resolve(c).value().unwrap_or(f32::NAN)),
                );
            }
        }
        FieldData::I32 {
            values: raw,
            coding,
        } => {
            let slice = &raw[..raw.len().min(total)];
            if coding.range_folded.is_some() {
                let mut rf = Vec::with_capacity(total);
                let mut any_rf = false;
                for &code in slice {
                    match coding.resolve(code) {
                        Gate::Value(v) => {
                            values.push(v);
                            rf.push(false);
                        }
                        Gate::RangeFolded => {
                            values.push(f32::NAN);
                            rf.push(true);
                            any_rf = true;
                        }
                        _ => {
                            values.push(f32::NAN);
                            rf.push(false);
                        }
                    }
                }
                if any_rf {
                    rf.resize(total, false);
                    rf_mask = Some(rf);
                }
            } else {
                values.extend(
                    slice
                        .iter()
                        .map(|&c| coding.resolve(c).value().unwrap_or(f32::NAN)),
                );
            }
        }
        FieldData::F32 {
            values: raw,
            coding,
        } => {
            let slice = &raw[..raw.len().min(total)];
            if coding.transform.is_none()
                && coding.fill_value.is_none()
                && coding.undetect.is_none()
            {
                values.extend_from_slice(slice);
            } else {
                values.extend(
                    slice
                        .iter()
                        .map(|&v| coding.resolve(v).value().unwrap_or(f32::NAN)),
                );
            }
        }
        FieldData::F64 {
            values: raw,
            coding,
        } => {
            let slice = &raw[..raw.len().min(total)];
            values.extend(
                slice
                    .iter()
                    .map(|&v| coding.resolve(v).value().unwrap_or(f32::NAN)),
            );
        }
    }

    // Pad truncated storage safely.
    values.resize(total, f32::NAN);

    // Mask out absent rows cleanly.
    for &row_u32 in &field.absent_rows {
        let row = row_u32 as usize;
        if row >= nr {
            continue;
        }
        let start = row * ng;
        let end = start + ng;
        if let Some(dst) = values.get_mut(start..end) {
            dst.fill(f32::NAN);
        }
        if let Some(rf) = rf_mask.as_mut()
            && let Some(dst) = rf.get_mut(start..end)
        {
            dst.fill(false);
        }
    }

    (values, rf_mask)
}
