//! Point telemetry for the map. Sampling is independent of egui and never builds a raster.

use egui::emath::GuiRounding;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2, pos2, vec2};
use rs_arwen::DualPolNowcastReport;
use rs_core::{
    CompactFrame, CompactSweep, GateSample, MesoField, MesoGrid2D, Product, StormMotion,
    colortable, haversine_bearing_km,
};
use rs_cpu::MesoGridLookup;

#[derive(Clone, Debug)]
pub struct CursorProbeSample<'a> {
    /// The viewport can attach its active report after sampling, without cloning the volume.
    pub dualpol: Option<&'a DualPolNowcastReport>,
    pub lat: f64,
    pub lon: f64,
    /// Range and bearing are unavailable (NaN) without a radar site.
    pub range_km: f32,
    pub azimuth_deg: f32,
    pub radar_product: Product,
    pub radar_value: Option<f32>,
    pub radar_unit: &'static str,
    pub radar_swatch: [u8; 4],
    pub meso_primary_label: Option<&'static str>,
    pub meso_primary_value: Option<f32>,
    pub meso_primary_unit: &'static str,
    pub sota_ecape: Option<f32>,
    pub sota_srh500: Option<f32>,
    pub sota_stp_eff: Option<f32>,
    pub sota_vppgf: Option<f32>,
    pub sota_td2_f: Option<f32>,
    pub sota_t2_f: Option<f32>,
}

// Product has no Default in rs-core.
impl Default for CursorProbeSample<'_> {
    fn default() -> Self {
        Self {
            dualpol: None,
            lat: 0.0,
            lon: 0.0,
            range_km: f32::NAN,
            azimuth_deg: f32::NAN,
            radar_product: Product::Reflectivity,
            radar_value: None,
            radar_unit: Product::Reflectivity.unit(),
            radar_swatch: [0; 4],
            meso_primary_label: None,
            meso_primary_value: None,
            meso_primary_unit: "",
            sota_ecape: None,
            sota_srh500: None,
            sota_stp_eff: None,
            sota_vppgf: None,
            sota_td2_f: None,
            sota_t2_f: None,
        }
    }
}

/// Sample unsmoothed gates. Storm-relative velocity uses the application's
/// default motion because the frame carries no user motion override.
pub fn sample_cursor_probe<'a>(
    lat: f64,
    lon: f64,
    frame: Option<&CompactFrame>,
    product: Product,
    tilt_deg: f32,
    meso: Option<&MesoGrid2D>,
    active_meso_field: Option<MesoField>,
) -> CursorProbeSample<'a> {
    let mut sample = CursorProbeSample {
        lat,
        lon,
        radar_product: product,
        radar_unit: product.unit(),
        ..Default::default()
    };
    if !lat.is_finite() || !lon.is_finite() {
        return sample;
    }
    if let Some(frame) = frame
        && frame.site_lat.is_finite()
        && frame.site_lon.is_finite()
    {
        let (km, az) = haversine_bearing_km(frame.site_lat, frame.site_lon, lat, lon);
        sample.range_km = km as f32;
        sample.azimuth_deg = (az as f32) % 360.0;
        let ground_m = km * 1000.0;
        let gate = if product.is_multi_tilt_derived() {
            column_value(frame, product, ground_m, sample.azimuth_deg)
        } else if let Some(sweep) = frame.sweep_for(product, tilt_deg) {
            // Polar gates are measured along the beam, unlike the displayed ground range.
            let cos = f64::from(sweep.elevation_deg).to_radians().cos();
            let slant = (ground_m / cos.max(1e-4)) as f32;
            polar_gate(sweep, product, slant, sample.azimuth_deg)
        } else {
            GateSample::NoData
        };
        match gate {
            GateSample::Value(v) if v.is_finite() => {
                sample.radar_value = Some(v);
                sample.radar_swatch =
                    colortable::sample_stops_with_palette(product, v, frame.is_arwen_model());
            }
            GateSample::RangeFolded => sample.radar_swatch = colortable::range_folded_color(),
            _ => {}
        }
    }
    if let Some(grid) = meso
        && let Some(lookup) = MesoGridLookup::new(grid)
        && let Some((i, j)) = lookup.fractional_ij(lat, lon)
    {
        // Invert the curved grid just once. Clamp the upper neighbor at the
        // last vertex, and let exact grid points ignore missing adjacent data.
        let x = i as usize;
        let y = j as usize;
        let right = (x + 1).min(grid.nx - 1);
        let top = (y + 1).min(grid.ny - 1);
        let u = i - x as f64;
        let v = j - y as f64;
        let read = |data: &[f32]| {
            let row = |y: usize| -> Option<f64> {
                let k = y * grid.nx;
                let a = f64::from(*data.get(k + x)?);
                if u == 0.0 {
                    return Some(a);
                }
                Some(a * (1.0 - u) + f64::from(*data.get(k + right)?) * u)
            };
            let a = row(y)?;
            let value = if v == 0.0 {
                a
            } else {
                a * (1.0 - v) + row(top)? * v
            } as f32;
            value.is_finite().then_some(value)
        };
        sample.sota_ecape = read(&grid.ecape);
        sample.sota_srh500 = read(&grid.srh05);
        sample.sota_stp_eff = read(&grid.stp_eff);
        sample.sota_vppgf = read(&grid.vppgf);
        sample.sota_td2_f = read(&grid.td2_f);
        sample.sota_t2_f = read(&grid.t2_f);
        if let Some(field) = active_meso_field {
            sample.meso_primary_label = Some(field.code());
            sample.meso_primary_unit = field.unit();
            sample.meso_primary_value = match field {
                MesoField::Ecape => sample.sota_ecape,
                MesoField::Srh05 => sample.sota_srh500,
                MesoField::StpEff => sample.sota_stp_eff,
                MesoField::Vppgf => sample.sota_vppgf,
                MesoField::Dewpoint2m => sample.sota_td2_f,
                MesoField::Temp2m => sample.sota_t2_f,
                _ => read(grid.field_slice(field)),
            };
        }
    }
    sample
}

// Most sweeps are evenly spaced. Only trust the estimate if the actual
// bearings bracket the query. Delegate wraparound and irregular sectors.
fn radial_index(s: &CompactSweep, az: f32) -> Option<usize> {
    if !az.is_finite() {
        return None;
    }
    let n = s.azimuths_deg.len();
    let i = (az * (n as f32 / 360.0)) as usize;
    if i < n.saturating_sub(1) {
        let lo = s.azimuths_deg[i];
        let hi = s.azimuths_deg[i + 1];
        if lo < az && az <= hi && hi - lo <= 6.0 {
            return Some(if az - lo <= hi - az { i } else { i + 1 });
        }
    }
    s.nearest_radial(az)
}

fn polar_gate(s: &CompactSweep, product: Product, slant: f32, az: f32) -> GateSample {
    let g = (slant - s.first_gate_m) / s.gate_spacing_m;
    if s.gate_spacing_m <= 0.0
        || !(0.0..s.num_gates as f32).contains(&g)
        || s.azimuths_deg.len() != s.num_radials as usize
    {
        return GateSample::NoData;
    }
    let Some(r) = radial_index(s, az) else {
        return GateSample::NoData;
    };
    let at = |r: usize| {
        let k = r
            .checked_mul(s.num_gates as usize)?
            .checked_add(g as usize)?;
        s.gates.get(k).map(|&code| s.decode_code(code))
    };
    if product == Product::AzimuthalShear {
        // Same centered velocity difference and gap rejection as rs-cpu.
        let n = s.azimuths_deg.len();
        if n >= 3 {
            let prev = (r + n - 1) % n;
            let next = (r + 1) % n;
            let span = (s.azimuths_deg[next] - s.azimuths_deg[prev]).rem_euclid(360.0);
            if span > 1e-4
                && span <= 6.0
                && let (Some(GateSample::Value(a)), Some(GateSample::Value(b))) =
                    (at(prev), at(next))
            {
                let center = (s.first_gate_m + (g.floor() + 0.5) * s.gate_spacing_m).max(1000.0);
                return GateSample::Value((b - a) / (span.to_radians() * center) * 1000.0);
            }
        }
        return GateSample::NoData;
    }
    match at(r).unwrap_or(GateSample::NoData) {
        GateSample::Value(v) if product == Product::StormRelativeVelocity => {
            GateSample::Value(v - StormMotion::default().radial_component_mps(az))
        }
        other => other,
    }
}

/// Walk ordered volumes in place. For shuffled volumes select the next
/// elevation on demand, using the source index to break ties without a Vec.
fn column_tilts(frame: &CompactFrame, product: Product) -> impl Iterator<Item = &CompactSweep> {
    let mut tilts = frame
        .sweeps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.product == Product::Reflectivity && s.elevation_deg.is_finite());
    let ordered = product == Product::CompositeReflectivity
        || tilts
            .clone()
            .is_sorted_by(|(_, a), (_, b)| a.elevation_deg <= b.elevation_deg);
    let descending = product == Product::EchoTops;
    let compare = move |(i, a): &(usize, &CompactSweep), (j, b): &(usize, &CompactSweep)| {
        let order = a.elevation_deg.total_cmp(&b.elevation_deg).then(i.cmp(j));
        if descending { order.reverse() } else { order }
    };
    let mut last = None;
    std::iter::from_fn(move || {
        if ordered {
            return if descending {
                tilts.next_back()
            } else {
                tilts.next()
            }
            .map(|(_, s)| s);
        }
        let next = tilts
            .clone()
            .filter(|item| last.as_ref().is_none_or(|prev| compare(item, prev).is_gt()))
            .min_by(compare)?;
        last = Some(next);
        Some(next.1)
    })
}

/// Single-column counterpart of rs-cpu's private volume reduction. A single
/// reflectivity tilt cannot be interpreted as hail size, liquid or height.
fn column_value(frame: &CompactFrame, product: Product, ground_m: f64, az: f32) -> GateSample {
    const R: f64 = 6_371_008.8 * (4.0 / 3.0);
    let (sin, cos) = (ground_m / R).sin_cos();
    let mut result = f32::NAN;
    let mut previous: Option<(f32, f32)> = None;
    for s in column_tilts(frame, product) {
        let (se, ce) = f64::from(s.elevation_deg).to_radians().sin_cos();
        let slant = R * sin / (ce * cos - se * sin);
        let GateSample::Value(dbz) = polar_gate(s, Product::Reflectivity, slant as f32, az) else {
            previous = None;
            continue;
        };
        let h = ((slant * se + R * (1.0 - cos)) / cos) as f32 + frame.site_elev_m;
        match product {
            Product::CompositeReflectivity => result = result.max(dbz),
            Product::EchoTops => {
                // First crossing from above is the highest echo. Never
                // interpolate across a missing gate.
                if dbz >= 18.0 {
                    result = previous.map_or(h, |(z, v)| h + (z - h) * (dbz - 18.0) / (dbz - v));
                    break;
                }
                previous = Some((h, dbz));
            }
            Product::Vil | Product::Mesh => {
                let value = if product == Product::Vil {
                    10.0f32.powf(0.1 * dbz)
                } else {
                    let temp = ((h - 3000.0) / 3000.0).clamp(0.0, 1.0);
                    let hail = ((dbz - 40.0) / 10.0).clamp(0.0, 1.0);
                    5e-6 * 10.0f32.powf(0.084 * dbz) * hail * temp
                };
                if let Some((z, v)) = previous {
                    let mean = 0.5 * (v + value);
                    let layer = if product == Product::Vil {
                        3.44e-6 * mean.min(398_107.16).powf(4.0 / 7.0)
                    } else {
                        0.1 * mean
                    };
                    result = result.max(0.0) + layer * (h - z);
                }
                previous = Some((h, value));
            }
            _ => return GateSample::NoData,
        }
    }
    GateSample::Value(match product {
        Product::EchoTops => result / 304.8,
        Product::Mesh => 0.1 * result.sqrt(),
        _ => result,
    })
}

const PRIMARY: Color32 = Color32::from_rgb(239, 246, 255);
const MUTED: Color32 = Color32::from_rgb(161, 181, 204);
const CYAN: Color32 = Color32::from_rgb(126, 221, 242);
const AMBER: Color32 = Color32::from_rgb(255, 187, 80);
const CRIMSON: Color32 = Color32::from_rgb(255, 101, 123);

/// Only format the winning signature at paint time. A nearby debris signature
/// takes priority over a column, even if the column is closer.
pub fn format_dualpol_proximity(
    lat: f64,
    lon: f64,
    report: &DualPolNowcastReport,
) -> Option<(String, Color32)> {
    if !lat.is_finite() || !lon.is_finite() {
        return None;
    }
    let nearby = |y: f64, x: f64| {
        if !y.is_finite() || !x.is_finite() {
            return None;
        }
        let km = haversine_bearing_km(lat, lon, y, x).0;
        // Allow for roundoff at the inclusive great-circle boundary.
        (km <= 14.0 + 1e-9).then_some(km)
    };
    if let Some((km, tds)) = report
        .tds_3d
        .iter()
        .filter(|t| t.debris_top_km_agl.is_finite() && t.min_cc.is_finite())
        .filter_map(|t| Some((nearby(t.lat, t.lon)?, t)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
    {
        return Some((
            format!(
                "TDS {:.1} km AGL · CC {:.2} · {km:.1} km",
                tds.debris_top_km_agl, tds.min_cc
            ),
            CRIMSON,
        ));
    }
    let (_, column, top) = report
        .zdr_columns
        .iter()
        .filter_map(|c| {
            let top = report.freezing_level_km_agl + c.max_height_above_0c_km;
            let km = nearby(c.lat, c.lon)?;
            (top.is_finite() && c.peak_zdr_db.is_finite()).then_some((km, c, top))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    Some((
        format!("ZDR COL {:+.1} dB · TOP {top:.1} km", column.peak_zdr_db),
        AMBER,
    ))
}

/// Damp only the visual anchor. The sampled gate always follows the real cursor.
fn smooth_cursor(ctx: &egui::Context, view: Rect, cursor: Pos2) -> Pos2 {
    let id = egui::Id::new(("cursor_probe_motion", ctx.viewport_id()));
    let now = ctx.input(|i| i.time);
    let frame = ctx.cumulative_frame_nr();
    let pos = ctx.data_mut(|data| {
        let (pane, last_frame, time, pos) = data.get_temp_mut_or(id, (view, frame, now, cursor));
        let dt = (now - *time) as f32;
        if *pane != view
            || frame > last_frame.saturating_add(1)
            || !(0.0..0.2).contains(&dt)
            || pos.distance_sq(cursor) >= 96.0 * 96.0
        {
            *pos = cursor;
        } else {
            *pos = pos.lerp(cursor, 1.0 - (-dt / 0.040).exp());
            if pos.distance_sq(cursor) < 0.01 {
                *pos = cursor;
            }
        }
        *pane = view;
        *last_frame = frame;
        *time = now;
        *pos
    });
    if pos != cursor {
        ctx.request_repaint();
    }
    pos
}

fn card_rect(view: Rect, cursor: Pos2, size: Vec2) -> Rect {
    let axis = |lo: f32, hi: f32, p: f32, len: f32| {
        let after = p + 18.0;
        let before = p - 18.0 - len;
        let start = if after + len <= hi || (before < lo && hi - p >= p - lo) {
            after
        } else {
            before
        };
        start.clamp(lo, (hi - len).max(lo))
    };
    let size = size.min(view.size());
    Rect::from_min_size(
        pos2(
            axis(view.left(), view.right(), cursor.x, size.x),
            axis(view.top(), view.bottom(), cursor.y, size.y),
        ),
        size,
    )
}

fn radar_text(s: &CursorProbeSample) -> String {
    let Some(value) = s.radar_value.filter(|v| v.is_finite()) else {
        return if s.radar_swatch == colortable::range_folded_color() {
            "RF".into()
        } else {
            "No data".into()
        };
    };
    match s.radar_product {
        Product::CorrelationCoefficient => format!("{value:.2} CC"),
        Product::Velocity | Product::StormRelativeVelocity | Product::AzimuthalShear => {
            format!("{value:+.1} {}", s.radar_unit)
        }
        Product::Mesh | Product::DifferentialReflectivity => format!("{value:.2} {}", s.radar_unit),
        _ => format!("{value:.1} {}", s.radar_unit),
    }
}

fn coordinate_text(lat: f64, lon: f64) -> String {
    if !lat.is_finite() || !lon.is_finite() {
        return "Coordinates unavailable".into();
    }
    let ns = if lat < 0.0 { 'S' } else { 'N' };
    let ew = if lon < 0.0 { 'W' } else { 'E' };
    format!("{:.3}°{ns}  {:.3}°{ew}", lat.abs(), lon.abs())
}

fn chip_color(value: f32, amber: f32, crimson: f32) -> Color32 {
    if value >= crimson {
        CRIMSON
    } else if value >= amber {
        AMBER
    } else {
        PRIMARY
    }
}

/// Paint directly on the map layer without registering a hit target.
/// Dimensions depend on available rows, never digits.
pub fn draw_cursor_probe(
    painter: &Painter,
    viewport_rect: Rect,
    cursor_pos: Pos2,
    sample: &CursorProbeSample,
) {
    // Reject panes smaller than the minimum half-scale card before scanning
    // the report or allocating proximity text.
    if !crate::viewport::valid_pane(viewport_rect)
        || viewport_rect.width() < 148.0
        || viewport_rect.height() < 30.0
        || !cursor_pos.is_finite()
        || !painter.clip_rect().intersect(viewport_rect).is_positive()
    {
        return;
    }
    let p = painter.with_clip_rect(viewport_rect);
    let ppp = p.pixels_per_point();
    let px = ppp.recip();
    let proximity = sample
        .dualpol
        .and_then(|report| format_dualpol_proximity(sample.lat, sample.lon, report));
    let severe = matches!(
        sample.radar_product,
        Product::Reflectivity | Product::CompositeReflectivity
    ) && sample
        .radar_value
        .is_some_and(|v| v.is_finite() && v >= 60.0);
    let rim = if severe || matches!(proximity, Some((_, CRIMSON))) {
        CRIMSON
    } else {
        CYAN
    };
    let chips = [
        ("ECAPE", sample.sota_ecape, 1500.0, 3000.0),
        ("SRH500", sample.sota_srh500, 100.0, 250.0),
        ("STP-E", sample.sota_stp_eff, 1.0, 4.0),
        ("VPPGF", sample.sota_vppgf, 5.0, 8.0),
        ("Td2", sample.sota_td2_f, 70.0, 80.0),
        ("T2", sample.sota_t2_f, 90.0, 100.0),
    ]
    .into_iter()
    .filter_map(|(name, v, amber, crimson)| {
        let v = v.filter(|v| v.is_finite())?;
        Some((name, v, chip_color(v, amber, crimson)))
    });
    let count = chips.clone().count();
    let active = sample
        .meso_primary_label
        .zip(sample.meso_primary_value.filter(|v| v.is_finite()));
    let wide = (count > 0 || active.is_some()) && viewport_rect.width() >= 368.0;
    let width = if wide { 368.0 } else { 296.0 };
    let columns = if wide { 3 } else { 2 };
    let stacked = !wide && active.is_some();
    let line_top = if stacked { 82.0 } else { 56.0 };
    let chip_top = line_top + if proximity.is_some() { 26.0 } else { 0.0 };
    let height = chip_top + 4.0 + 26.0 * count.div_ceil(columns) as f32;
    let scale = (viewport_rect.width() / width)
        .min(viewport_rect.height() / height)
        .min(1.0);
    if scale < 0.5 {
        return; // No legible card fits in a collapsed pane.
    }
    let card = card_rect(
        viewport_rect,
        smooth_cursor(p.ctx(), viewport_rect, cursor_pos).round_to_pixels(ppp),
        vec2(width, height) * scale,
    );
    let at = |x, y| card.min + scale * vec2(x, y);
    for (offset, blur, alpha) in [(7, 22, 76), (2, 6, 96)] {
        let shadow = egui::epaint::Shadow {
            offset: [0, offset],
            blur,
            spread: 1,
            color: Color32::from_black_alpha(alpha),
        };
        p.add(shadow.as_shape(card, 10));
    }
    p.rect(
        card,
        10,
        Color32::from_rgba_unmultiplied(9, 13, 22, 235),
        Stroke::new(px, Color32::from_rgba_unmultiplied(192, 221, 255, 66)),
        StrokeKind::Inside,
    );
    let rim_x = card.x_range().shrink(10.0);
    let rim_y = card.top().round_to_pixels(ppp) + px * 0.5;
    p.hline(rim_x, rim_y, (5.0 * px, rim.gamma_multiply(0.13)));
    p.hline(rim_x, rim_y, (px, rim));
    let pill = Rect::from_min_max(at(12.0, 13.0), at(34.0, 25.0));
    let [r, g, b, a] = sample.radar_swatch;
    let swatch = Color32::from_rgba_unmultiplied(r, g, b, a);
    if a > 0 {
        for (spread, intensity) in [(5.0, 0.08), (2.5, 0.18)] {
            p.rect_filled(
                pill.expand(spread * scale),
                12,
                swatch.gamma_multiply(intensity),
            );
        }
    }
    p.rect(
        pill,
        6,
        swatch,
        Stroke::new(px, Color32::from_white_alpha(92)),
        StrokeKind::Outside,
    );

    // Fit unusually long units within their own column.
    let text = |anchor: Align2, pos: Pos2, max_width: f32, size: f32, color, label: String| {
        let font_size = size * scale;
        let mut galley = p.layout_no_wrap(label, FontId::monospace(font_size), color);
        let ratio = max_width * scale / galley.size().x;
        if ratio < 1.0 {
            galley = p.layout_no_wrap(
                galley.text().into(),
                FontId::monospace(font_size * ratio),
                color,
            );
        }
        let origin = anchor
            .anchor_size(pos, galley.size())
            .min
            .round_to_pixels(ppp);
        p.galley(origin, galley, color);
    };
    text(
        Align2::LEFT_CENTER,
        at(43.0, 19.0),
        width - 190.0,
        17.0,
        PRIMARY,
        radar_text(sample),
    );
    let bearing = if sample.range_km.is_finite() && sample.azimuth_deg.is_finite() {
        format!(
            "{:.1} km · {:.0}°",
            sample.range_km,
            sample.azimuth_deg.round().rem_euclid(360.0)
        )
    } else {
        "No site".into()
    };
    text(
        Align2::RIGHT_CENTER,
        at(width - 12.0, 19.0),
        130.0,
        12.0,
        MUTED,
        bearing,
    );
    text(
        Align2::LEFT_CENTER,
        at(12.0, 42.0),
        160.0,
        12.0,
        PRIMARY,
        coordinate_text(sample.lat, sample.lon),
    );
    let badge = |rect: Rect, color: Color32, label, highlight: bool| {
        p.rect(
            rect,
            11,
            color.gamma_multiply(if highlight { 0.16 } else { 0.08 }),
            Stroke::new(
                px,
                color.gamma_multiply(if highlight { 0.55 } else { 0.25 }),
            ),
            StrokeKind::Inside,
        );
        text(
            Align2::CENTER_CENTER,
            rect.center(),
            rect.width() / scale - 12.0,
            11.5,
            color,
            label,
        );
    };
    if active.is_none() || stacked {
        text(
            Align2::RIGHT_CENTER,
            at(width - 12.0, 42.0),
            width - 190.0,
            11.5,
            CYAN,
            sample.radar_product.short_code().into(),
        );
    }
    if let Some((label, value)) = active {
        let unit = sample.meso_primary_unit;
        let space = if unit.is_empty() { "" } else { " " };
        let (x, y) = if stacked { (10.0, 56.0) } else { (178.0, 31.0) };
        badge(
            Rect::from_min_max(at(x, y), at(width - 10.0, y + 22.0)),
            CYAN,
            format!("{label} {value:.1}{space}{unit}"),
            true,
        );
    }
    if let Some((label, color)) = proximity {
        let line = Rect::from_min_max(at(10.0, line_top), at(width - 10.0, line_top + 22.0));
        p.rect_filled(line.expand(2.0 * scale), 12, color.gamma_multiply(0.07));
        badge(line, color, label, true);
    }
    for (index, (name, v, color)) in chips.enumerate() {
        let row = index / columns;
        let step = (width - 16.0) / (count - row * columns).min(columns) as f32;
        let x = 8.0 + step * (index % columns) as f32;
        let y = chip_top + 26.0 * row as f32;
        let chip = Rect::from_min_max(at(x + 2.0, y), at(x + step - 2.0, y + 22.0));
        let label = match name {
            "STP-E" => format!("{name} {v:.1}"),
            "VPPGF" => format!("{name} {v:+.1}"),
            "Td2" | "T2" => format!("{name} {v:.0}°F"),
            _ => format!("{name} {v:.0}"),
        };
        badge(chip, color, label, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_arwen::{Tds3DSignature, ZdrColumnSignature};
    use rs_core::destination_lat_lon;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::hint::black_box;
    use std::time::Instant;

    // Count only on the benchmarking thread, even under the parallel test harness.
    thread_local! {
        static ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };
    }

    struct TestAllocator;

    #[global_allocator]
    static ALLOCATOR: TestAllocator = TestAllocator;

    // SAFETY: System handles the original layouts and pointers unchanged. The
    // counter uses constant-initialized, non-dropping TLS and never allocates.
    unsafe impl GlobalAlloc for TestAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCS.with(|n| n.set(n.get().map(|v| v.wrapping_add(1))));
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    fn frame(sweeps: Vec<CompactSweep>) -> CompactFrame {
        CompactFrame {
            id: 1,
            site_id: "KTLX".into(),
            site_lat: 35.333,
            site_lon: -97.278,
            site_elev_m: 370.0,
            timestamp_utc: Default::default(),
            source_label: "NEXRAD".into(),
            vcp: None,
            sweeps,
        }
    }

    fn sweep(product: Product, elevation_deg: f32, code: u8) -> CompactSweep {
        CompactSweep {
            product,
            elevation_deg,
            nyquist_mps: 30.0,
            num_radials: 3,
            num_gates: 4,
            first_gate_m: 1000.0,
            gate_spacing_m: 250.0,
            scale: 0.5,
            offset: -32.0,
            azimuths_deg: vec![0.2, 90.0, 359.0],
            gates: vec![code; 12],
        }
    }

    fn point(f: &CompactFrame, product: Product, km: f64, az: f64) -> CursorProbeSample<'static> {
        let (lat, lon) = destination_lat_lon(f.site_lat, f.site_lon, km, az);
        sample_cursor_probe(lat, lon, Some(f), product, 0.5, None, None)
    }

    #[test]
    fn estimated_radial_matches_circular_search_including_gaps_and_ties() {
        let mut s = sweep(Product::Reflectivity, 0.5, 2);
        for az in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(radial_index(&s, az), None);
        }
        for offset in [0.0, 0.2] {
            s.azimuths_deg = (0..720).map(|i| i as f32 * 0.5 + offset).collect();
            for i in 0..1440 {
                let az = i as f32 * 0.25;
                assert_eq!(radial_index(&s, az), s.nearest_radial(az));
            }
            s.azimuths_deg.drain(190..240);
            for az in [94.5, 95.25, 100.0, 110.0, 120.0, 359.9] {
                assert_eq!(radial_index(&s, az), s.nearest_radial(az));
            }
        }
    }

    #[test]
    fn shuffled_columns_preserve_ties_and_echo_top_gaps() {
        let refl = |tilt, code| sweep(Product::Reflectivity, tilt, code);
        let mut f = frame(vec![
            refl(0.5, 140),
            refl(0.5, 150),
            refl(3.0, 0),
            refl(6.0, 80),
        ]);
        let read = |f: &CompactFrame, product| point(f, product, 1.625, 0.0).radar_value;
        let top = read(&f, Product::EchoTops).unwrap();
        let vil = read(&f, Product::Vil);
        f.sweeps.rotate_right(1);
        assert_eq!(read(&f, Product::EchoTops), Some(top));
        assert_eq!(read(&f, Product::Vil), vil);
        f.sweeps.pop();
        assert!(read(&f, Product::EchoTops).unwrap() > top);
    }

    #[test]
    fn selects_tilt_and_gate_across_north_and_matches_palette() {
        let product = Product::Reflectivity;
        let mut s = sweep(product, 0.51, 2);
        s.gates[2] = 193;
        s.gates[4 + 2] = 132;
        s.gates[8 + 2] = 142;
        let mut f = frame(vec![
            sweep(product, 1.5, 255),
            sweep(Product::Velocity, 0.5, 0),
            s,
        ]);
        let p = point(&f, product, 1.625, 359.95);
        assert!((p.range_km - 1.625).abs() < 1e-5);
        assert!((p.azimuth_deg - 359.95).abs() < 1e-4);
        assert_eq!(p.radar_value, Some(64.5));
        assert_eq!(p.radar_unit, "dBZ");
        assert_eq!(
            p.radar_swatch,
            colortable::lut_for_product(product, 0.5, -32.0)[193]
        );
        assert_eq!(point(&f, product, 1.625, 90.0).radar_value, Some(34.0));
        assert_eq!(point(&f, product, 1.625, 359.1).radar_value, Some(39.0));
        f.source_label = "ArWen".into();
        let model = point(&f, product, 1.625, 359.95);
        assert_eq!(
            model.radar_swatch,
            colortable::sample_stops_with_palette(product, 64.5, true)
        );
        assert_ne!(model.radar_swatch, p.radar_swatch);
    }

    #[test]
    fn elevated_beam_uses_slant_range_and_keeps_cc_precision() {
        let product = Product::CorrelationCoefficient;
        let mut s = sweep(product, 18.0, 0);
        s.scale = 0.01;
        s.offset = 0.0;
        s.gates[2] = 61;
        // The ground point is in [1250, 1500), but the beam intersects gate 2.
        let f = frame(vec![s]);
        let p = point(&f, product, 1.45, 90.0);
        assert_eq!(p.radar_value, None);
        let p = point(&f, product, 1.45, 0.0);
        assert!((p.range_km - 1.45).abs() < 1e-5);
        assert_eq!(radar_text(&p), "0.61 CC");
    }

    #[test]
    fn rejects_outside_coverage_and_distinguishes_folded_gates() {
        let v = Product::Velocity;
        let mut s = sweep(v, 0.5, 0);
        s.gates[1] = 1;
        s.gates[2] = 150;
        let mut f = frame(vec![s]);
        for (km, az) in [(0.99, 0.0), (2.01, 0.0), (1.625, 45.0), (1.125, 0.0)] {
            let p = point(&f, v, km, az);
            assert_eq!(p.radar_value, None);
            assert_eq!(p.radar_swatch, [0; 4]);
        }
        let folded = point(&f, v, 1.375, 0.0);
        assert_eq!(folded.radar_value, None);
        assert_eq!(folded.radar_swatch, colortable::range_folded_color());
        assert_eq!(radar_text(&folded), "RF");
        assert_eq!(radar_text(&point(&f, v, 1.625, 0.0)), "+43.0 m/s");
        assert_eq!(
            point(&f, Product::Reflectivity, 1.625, 0.0).radar_value,
            None
        );
        f.sweeps[0].gates.clear();
        assert_eq!(point(&f, v, 1.625, 0.0).radar_value, None);
    }

    #[test]
    fn derived_products_do_not_report_raw_source_gates() {
        let mut vel = sweep(Product::Velocity, 0.5, 100);
        vel.azimuths_deg = vec![0.0, 1.0, 359.0];
        vel.gates[6] = 102;
        let f = frame(vec![
            vel,
            sweep(Product::Reflectivity, 5.0, 190),
            sweep(Product::Reflectivity, 0.5, 100),
        ]);
        let read = |product| point(&f, product, 1.625, 0.0).radar_value.unwrap();
        assert_eq!(read(Product::CompositeReflectivity), 63.0);
        assert_eq!(
            read(Product::StormRelativeVelocity),
            18.0 - StormMotion::default().radial_component_mps(0.0)
        );
        let shear = 1000.0 / (2.0_f32.to_radians() * 1625.0);
        assert!((read(Product::AzimuthalShear) - shear).abs() < 1e-4);
        assert!((1.6..1.8).contains(&read(Product::EchoTops)));
        assert!((0.0..2.0).contains(&read(Product::Vil)));
        assert_eq!(read(Product::Mesh), 0.0);
    }

    fn grid() -> MesoGrid2D {
        let field = |base: f32| vec![base, base + 4.0, base + 8.0, base + 20.0];
        MesoGrid2D {
            id: 1,
            nx: 2,
            ny: 2,
            dx_m: 1000.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![35.0, 35.0, 36.0, 36.5],
            lons: vec![-98.0, -97.0, -98.0, -97.0],
            lat_min: 35.0,
            lat_max: 36.5,
            lon_min: -98.0,
            lon_max: -97.0,
            u10_mps: vec![],
            v10_mps: vec![],
            u500_mps: vec![],
            v500_mps: vec![],
            refl_comp_dbz: vec![],
            sbcape: vec![],
            mlcape: field(1000.0),
            cape03: vec![],
            sbcin: vec![],
            srh01: vec![],
            srh03: vec![],
            shear06_kt: vec![],
            stp: vec![],
            ehi: vec![],
            uh25: vec![],
            t2_f: field(74.0),
            td2_f: field(60.0),
            rh2m: vec![],
            mslp_hpa: vec![],
            wind10_kt: vec![],
            vort500: vec![],
            ecape: field(3000.0),
            srh05: field(170.0),
            esrh: vec![],
            stp_eff: field(-3.0),
            scp: vec![],
            dcape: vec![],
            mfc: vec![],
            frontogenesis: vec![],
            streamwise_frac: vec![],
            vppgf: field(-1.0),
        }
    }

    fn meso_point(grid: &MesoGrid2D, lat: f64, lon: f64) -> CursorProbeSample<'static> {
        sample_cursor_probe(
            lat,
            lon,
            None,
            Product::Reflectivity,
            0.5,
            Some(grid),
            Some(MesoField::MlCape),
        )
    }

    #[test]
    fn hot_sampling_is_allocation_free_and_under_500_ns_in_release() {
        let product = Product::Reflectivity;
        let f = frame(vec![sweep(product, 0.5, 193)]);
        let g = grid();
        let (lat, lon) = destination_lat_lon(f.site_lat, f.site_lon, 1.625, 90.0);
        let sample = || {
            sample_cursor_probe(
                black_box(lat),
                black_box(lon),
                Some(black_box(&f)),
                product,
                0.5,
                Some(black_box(&g)),
                Some(MesoField::MlCape),
            )
        };
        let warm = sample();
        assert_eq!(warm.radar_value, Some(64.5));
        assert!(warm.meso_primary_value.is_some());
        const N: u32 = 4096;
        let mut times = [0; 7];
        for time in &mut times {
            let start = Instant::now();
            ALLOCS.set(Some(0));
            for _ in 0..N {
                black_box(sample());
            }
            let allocations = ALLOCS.replace(None);
            *time = start.elapsed().as_nanos() / u128::from(N);
            assert_eq!(allocations, Some(0));
        }
        // Use the median to tolerate scheduling jitter. Debug builds still
        // verify every allocation, but do not model optimized frame timing.
        times.sort_unstable();
        let ns = times[times.len() / 2];
        eprintln!("Radar and meso sample: {ns} ns, zero allocations");
        if !cfg!(debug_assertions) {
            assert!(ns < 500, "median {ns} ns/sample");
        }
    }

    #[test]
    fn bilinear_fields_share_the_same_curved_cell() {
        // u = 1/4, v = 3/4 on a trapezoid, with a nonzero cross term.
        let p = meso_point(&grid(), 35.84375, -97.75);
        assert_eq!(p.meso_primary_label, Some("MLCAPE"));
        assert_eq!(p.meso_primary_unit, "J/kg");
        assert_eq!(p.meso_primary_value, Some(1008.5));
        assert_eq!(p.sota_ecape, Some(3008.5));
        assert_eq!(p.sota_srh500, Some(178.5));
        assert_eq!(p.sota_stp_eff, Some(5.5));
        assert_eq!(p.sota_vppgf, Some(7.5));
        assert_eq!(p.sota_td2_f, Some(68.5));
        assert_eq!(p.sota_t2_f, Some(82.5));
        assert!(p.range_km.is_nan());
    }

    #[test]
    fn grid_edges_missing_fields_and_invalid_neighbors() {
        let mut g = grid();
        g.ecape[0] = f32::NAN;
        g.srh05.clear();
        let corner = meso_point(&g, 36.5, -97.0);
        assert_eq!(corner.sota_ecape, Some(3020.0));
        assert_eq!(corner.sota_srh500, None);
        let interior = meso_point(&g, 35.84375, -97.75);
        assert_eq!(interior.sota_ecape, None);
        assert_eq!(interior.sota_t2_f, Some(82.5));
        assert_eq!(meso_point(&g, 36.4, -97.75).sota_t2_f, None);
        g.lons.clear();
        assert_eq!(meso_point(&g, 35.84375, -97.75).meso_primary_value, None);
    }

    #[test]
    fn proximity_selects_nearest_per_kind_and_prioritizes_debris_across_dateline() {
        let (lat, lon) = (35.0, 179.99);
        let tds = |km, min_cc| {
            let (lat, lon) = destination_lat_lon(lat, lon, km, 90.0);
            Tds3DSignature {
                lat,
                lon,
                debris_top_km_agl: 4.8,
                min_cc,
                peak_ref_dbz: 56.0,
                max_delta_vr_mps: 34.0,
                tilts_detected: 3,
            }
        };
        let column = |km, peak_zdr_db| {
            let (lat, lon) = destination_lat_lon(lat, lon, km, 270.0);
            ZdrColumnSignature {
                lat,
                lon,
                max_height_above_0c_km: 1.3,
                peak_zdr_db,
                area_km2: 6.0,
                tilts_detected: 3,
            }
        };
        let mut report = DualPolNowcastReport {
            freezing_level_km_agl: 3.8,
            tds_3d: vec![tds(14.0, 0.66), tds(5.2, 0.58), tds(1.0, f32::NAN)],
            zdr_columns: vec![column(8.0, 2.1), column(0.1, 3.4)],
            ..Default::default()
        };
        let callout = |r: &DualPolNowcastReport| format_dualpol_proximity(lat, lon, r);
        assert_eq!(
            callout(&report),
            Some(("TDS 4.8 km AGL · CC 0.58 · 5.2 km".into(), CRIMSON))
        );
        report.tds_3d.truncate(1);
        assert_eq!(
            callout(&report),
            Some(("TDS 4.8 km AGL · CC 0.66 · 14.0 km".into(), CRIMSON))
        );
        report.tds_3d[0] = tds(14.001, 0.58);
        assert_eq!(
            callout(&report),
            Some(("ZDR COL +3.4 dB · TOP 5.1 km".into(), AMBER))
        );
        assert!(format_dualpol_proximity(f64::NAN, lon, &report).is_none());
        report.zdr_columns = vec![column(14.001, 3.4)];
        assert!(callout(&report).is_none());
        assert!(callout(&DualPolNowcastReport::default()).is_none());
    }

    #[test]
    fn motion_damps_for_40_ms_snaps_on_jumps_and_clamps_after_resize() {
        let ctx = egui::Context::default();
        let view = Rect::from_min_size(pos2(63.0, 112.0), vec2(900.0, 520.0));
        let position = |time, pane, cursor| {
            let mut pos = Pos2::ZERO;
            let _ = ctx.run_ui(
                egui::RawInput {
                    time: Some(time),
                    ..Default::default()
                },
                |_| {
                    pos = smooth_cursor(&ctx, pane, cursor);
                },
            );
            pos
        };
        let start = view.left_top();
        assert_eq!(position(1.0, view, start), start);
        let target = start + vec2(40.0, 0.0);
        let expected = start.lerp(target, 1.0 - (-1.0_f32).exp());
        assert!(position(1.04, view, target).distance(expected) < 0.001);
        assert_eq!(
            position(1.05, view, view.right_bottom()),
            view.right_bottom()
        );
        let small = Rect::from_min_size(view.min, vec2(320.0, 150.0));
        let cursor = position(1.06, small, small.center());
        assert_eq!(cursor, small.center());
        let size = vec2(296.0, 138.0);
        let card = card_rect(small, cursor, size);
        assert_eq!(card.max, small.max);
        assert!(small.contains_rect(card));
    }

    #[test]
    fn flips_independently_in_all_four_corners() {
        let view = Rect::from_min_size(pos2(63.0, 112.0), vec2(900.0, 520.0));
        for size in [vec2(296.0, 58.0), vec2(368.0, 88.0)] {
            for (pos, dx, dy) in [
                (view.left_top(), 18.0, 18.0),
                (view.right_top(), -18.0 - size.x, 18.0),
                (view.left_bottom(), 18.0, -18.0 - size.y),
                (view.right_bottom(), -18.0 - size.x, -18.0 - size.y),
            ] {
                let card = card_rect(view, pos, size);
                assert_eq!(card.min, pos + vec2(dx, dy));
                assert!(view.contains_rect(card));
            }
            let small = Rect::from_min_size(view.min, size * 0.75);
            assert_eq!(card_rect(small, small.center(), size), small);
        }
    }

    fn paint(sample: &CursorProbeSample, view: Rect, rim: Color32) -> Vec<String> {
        let ctx = egui::Context::default();
        let output = ctx.run_ui(egui::RawInput::default(), |ui| {
            draw_cursor_probe(ui.painter(), view, view.right_bottom(), sample);
        });
        if view.is_positive() {
            assert!(output.shapes.iter().any(|s| matches!(
                &s.shape,
                egui::Shape::LineSegment { stroke, .. }
                    if stroke.color == rim && stroke.width == output.pixels_per_point.recip()
            )));
        }
        let mut labels = Vec::new();
        for shape in &output.shapes {
            if let egui::Shape::Text(t) = &shape.shape {
                assert!(view.contains_rect(shape.clip_rect));
                assert!(view.contains_rect(t.galley.rect.translate(t.pos.to_vec2())));
                labels.push(t.galley.text().to_owned());
            }
        }
        for primitive in ctx.tessellate(output.shapes, output.pixels_per_point) {
            if let egui::epaint::Primitive::Mesh(mesh) = primitive.primitive {
                assert!(mesh.is_valid());
                assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()));
            }
        }
        labels
    }

    #[test]
    fn callout_fits_wrapped_card_and_rim_tracks_tds_or_severe_reflectivity() {
        let view = Rect::from_min_size(pos2(13.0, 30.0), vec2(220.0, 260.0));
        let mut report = DualPolNowcastReport::default();
        let mut sample = sample_cursor_probe(
            35.84375,
            -97.75,
            None,
            Product::Velocity,
            0.5,
            Some(&grid()),
            Some(MesoField::MlCape),
        );
        report.tds_3d.push(Tds3DSignature {
            lat: sample.lat,
            lon: sample.lon,
            debris_top_km_agl: 4.8,
            min_cc: 0.58,
            peak_ref_dbz: 56.0,
            max_delta_vr_mps: 34.0,
            tilts_detected: 3,
        });
        sample.radar_value = Some(60.0);
        paint(&sample, view, CYAN);
        sample.dualpol = Some(&report);
        let labels = paint(&sample, view, CRIMSON);
        assert!(
            labels
                .iter()
                .any(|s| s == "TDS 4.8 km AGL · CC 0.58 · 0.0 km")
        );
        assert!(labels.iter().any(|s| s == "T2 82°F"));
        sample.dualpol = None;
        sample.radar_product = Product::Reflectivity;
        sample.radar_unit = sample.radar_product.unit();
        paint(&sample, view, CRIMSON);
        sample.radar_value = Some(59.9);
        paint(&sample, view, CYAN);
    }

    #[test]
    fn invalid_and_tiny_panes_skip_probe_painting() {
        let ctx = egui::Context::default();
        let sample = CursorProbeSample::default();
        let out = ctx.run_ui(Default::default(), |ui| {
            for view in [
                Rect::EVERYTHING,
                Rect::NOTHING,
                Rect::from_min_max(pos2(f32::NAN, 0.0), pos2(800.0, 600.0)),
                Rect::from_min_max(pos2(-f32::MAX, 0.0), pos2(f32::MAX, 500.0)),
                Rect::from_min_size(Pos2::ZERO, vec2(147.0, 200.0)),
                Rect::from_min_size(Pos2::ZERO, vec2(500.0, 29.0)),
            ] {
                draw_cursor_probe(ui.painter(), view, Pos2::ZERO, &sample);
            }
        });
        assert!(out.shapes.is_empty());
    }

    #[test]
    fn renders_empty_absent_and_collapsed_without_a_window() {
        let view = Rect::from_min_size(pos2(10.0, 40.0), vec2(560.0, 430.0));
        let empty = frame(vec![]);
        for f in [None, Some(&empty)] {
            let p = sample_cursor_probe(35.334, -97.278, f, Product::Reflectivity, 0.5, None, None);
            let labels = paint(&p, view, CYAN);
            assert!(labels.iter().any(|s| s == "No data"));
            assert!(labels.iter().any(|s| s == "35.334°N  97.278°W"));
            assert!(
                labels
                    .iter()
                    .all(|s| !s.contains("NaN") && !s.contains("ECAPE"))
            );
            assert!(paint(&p, Rect::ZERO, CYAN).is_empty());
        }
    }

    #[test]
    fn sparse_surface_readings_only_show_finite_pills() {
        let p = CursorProbeSample {
            sota_td2_f: Some(72.0),
            sota_ecape: Some(f32::NAN),
            meso_primary_label: Some("ECAPE"),
            meso_primary_value: Some(f32::INFINITY),
            ..Default::default()
        };
        let labels = paint(
            &p,
            Rect::from_min_size(Pos2::ZERO, vec2(320.0, 230.0)),
            CYAN,
        );
        assert!(labels.iter().any(|s| s == "Td2 72°F"));
        assert!(
            !labels
                .iter()
                .any(|s| s.starts_with("ECAPE") || s.starts_with("T2 "))
        );
    }

    #[test]
    fn renders_wide_and_wrapped_readouts() {
        let mut p = meso_point(&grid(), 35.84375, -97.75);
        p.radar_value = Some(64.5);
        p.radar_swatch = colortable::sample_stops(p.radar_product, 64.5);
        p.range_km = 24.8;
        p.azimuth_deg = 214.0;
        for width in [550.0, 310.0, 220.0] {
            let labels = paint(
                &p,
                Rect::from_min_size(pos2(13.0, 30.0), vec2(width, 260.0)),
                CRIMSON,
            );
            for expected in [
                "64.5 dBZ",
                "24.8 km · 214°",
                "ECAPE 3008",
                "SRH500 178",
                "STP-E 5.5",
                "VPPGF +7.5",
                "Td2 68°F",
                "T2 82°F",
                "MLCAPE 1008.5 J/kg",
            ] {
                assert!(labels.iter().any(|s| s == expected), "{labels:?}");
            }
        }
        assert_eq!(chip_color(1.0, 1.0, 4.0), AMBER);
        assert_eq!(chip_color(6.4, 1.0, 4.0), CRIMSON);
        assert_eq!(coordinate_text(-12.5, 132.7), "12.500°S  132.700°E");
    }
}
