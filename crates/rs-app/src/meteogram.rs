//! Five-minute point forecasts. The index in the chart is always the source frame index.

use crate::ui_kit;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use rs_core::MesoGrid2D;

#[derive(Clone, Debug, PartialEq)]
pub struct MeteogramPoint {
    pub valid_label: String,
    pub lead_minutes: f32,
    pub t2_f: f32,
    pub td2_f: f32,
    pub wind10_kt: f32,
    pub dbz: f32,
    pub ecape: f32,
    pub stp_eff: f32,
    pub srh05: f32,
    pub vppgf: f32,
}

#[derive(Clone, Debug, Default)]
pub struct PointMeteogram {
    pub lat: f64,
    pub lon: f64,
    pub location_label: String,
    pub points: Vec<MeteogramPoint>,
}

struct Cell {
    indices: [usize; 4],
    weights: [f64; 4],
}

impl Cell {
    // Invert the local bilinear coordinate map. WRF rows can be tilted and curved,
    // so scaling by the geographic bounding box alone can miss a town by miles.
    fn locate(g: &MesoGrid2D, lat: f64, lon: f64) -> Option<Self> {
        let n = g.nx.checked_mul(g.ny)?;
        if g.nx < 2 || g.ny < 2 || g.lats.len() != n || g.lons.len() != n {
            return None;
        }
        let xmax = (g.nx - 1) as f64;
        let ymax = (g.ny - 1) as f64;
        let (mut x, mut y) = (xmax * 0.5, ymax * 0.5);
        for _ in 0..8 {
            let i = (x as usize).min(g.nx - 2);
            let j = (y as usize).min(g.ny - 2);
            let k = j * g.nx + i;
            let indices = [k, k + 1, k + g.nx, k + g.nx + 1];
            let (u, v) = (x - i as f64, y - j as f64);
            let patch = |[a, b, c, d]: [f64; 4]| {
                let cross = d - c - b + a;
                let du = b - a + cross * v;
                let dv = c - a + cross * u;
                (a + du * u + (c - a) * v, du, dv)
            };
            if indices.iter().any(|&p| {
                !(-90.0..=90.0).contains(&g.lats[p]) || !(-180.0..=360.0).contains(&g.lons[p])
            }) {
                return None;
            }
            let deltas = indices.map(|p| {
                let delta = f64::from(g.lons[p]) - lon;
                delta - 360.0 * (delta / 360.0).round()
            });
            // Do not interpolate through the discontinuity opposite the query.
            if deltas.iter().any(|d| (d - deltas[0]).abs() > 180.0) {
                return None;
            }
            let (east, ex, ey) = patch(deltas);
            let (north, nx, ny) = patch(indices.map(|p| f64::from(g.lats[p]) - lat));
            let det = ex * ny - ey * nx;
            if !det.is_finite() || det == 0.0 {
                return None;
            }
            let dx = (ey * north - ny * east) / det;
            let dy = (nx * east - ex * north) / det;
            if dx.abs() < 1e-8 && dy.abs() < 1e-8 {
                let u = (u + dx).clamp(0.0, 1.0);
                let v = (v + dy).clamp(0.0, 1.0);
                return Some(Self {
                    indices,
                    weights: [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v],
                });
            }
            // At the perimeter an exterior point retains a nonzero residual.
            x = (x + dx).clamp(0.0, xmax);
            y = (y + dy).clamp(0.0, ymax);
        }
        None
    }

    fn sample(&self, values: &[f32]) -> f32 {
        let mut sum = 0.0;
        for (&idx, &weight) in self.indices.iter().zip(&self.weights) {
            if weight > 0.0 {
                let Some(value) = values.get(idx).filter(|v| v.is_finite()) else {
                    return f32::NAN;
                };
                sum += weight * f64::from(*value);
            }
        }
        sum as f32
    }
}

/// Sample chronological frames in bounded work per frame, independent of grid size.
/// Missing fields or frames are gaps. Return None when no grid covers the point.
pub fn build_meteogram_from_grids(
    lat: f64,
    lon: f64,
    grids: &[(String, f32, &MesoGrid2D)],
) -> Option<PointMeteogram> {
    if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return None;
    }
    let mut covered = false;
    let mut points = Vec::with_capacity(grids.len());
    for (label, lead, grid) in grids {
        let cell = Cell::locate(grid, lat, lon);
        covered |= cell.is_some();
        let get = |values: &[f32]| cell.as_ref().map_or(f32::NAN, |c| c.sample(values));
        points.push(MeteogramPoint {
            valid_label: label.clone(),
            lead_minutes: *lead,
            t2_f: get(&grid.t2_f),
            td2_f: get(&grid.td2_f),
            wind10_kt: get(&grid.wind10_kt),
            dbz: get(&grid.refl_comp_dbz),
            ecape: get(&grid.ecape),
            stp_eff: get(&grid.stp_eff),
            srh05: get(&grid.srh05),
            vppgf: get(&grid.vppgf),
        });
    }
    covered.then(|| PointMeteogram {
        lat,
        lon,
        location_label: "Map point".into(),
        points,
    })
}

const INK: Color32 = Color32::from_rgb(229, 240, 250);
const MUTED: Color32 = Color32::from_rgb(148, 171, 193);
const CYAN: Color32 = Color32::from_rgb(85, 226, 250);
const CORAL: Color32 = Color32::from_rgb(255, 143, 105);
const MINT: Color32 = Color32::from_rgb(60, 232, 166);
const AMBER: Color32 = Color32::from_rgb(255, 190, 79);
const CRIMSON: Color32 = Color32::from_rgb(255, 68, 103);
const VIOLET: Color32 = Color32::from_rgb(190, 144, 255);
const WELL: Color32 = Color32::from_rgb(9, 16, 26);
const GRID: Color32 = Color32::from_rgb(31, 46, 62);

fn reflectivity(dbz: f32) -> Color32 {
    if dbz >= 60.0 {
        Color32::from_rgb(247, 99, 229)
    } else if dbz >= 50.0 {
        Color32::from_rgb(255, 74, 74)
    } else if dbz >= 35.0 {
        Color32::from_rgb(255, 222, 79)
    } else if dbz > 0.0 {
        MINT
    } else {
        MUTED
    }
}

#[derive(Clone, Copy)]
struct Scale {
    low: f32,
    high: f32,
}

impl Scale {
    fn fit(values: impl Iterator<Item = f32>, quantum: f32, min_span: f32) -> Self {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for value in values.filter(|v| v.is_finite()) {
            lo = lo.min(value);
            hi = hi.max(value);
        }
        if !lo.is_finite() {
            return Self {
                low: 0.0,
                high: min_span,
            };
        }
        // Opposite finite f32 extremes can overflow when subtracted.
        let (lo, hi, quantum) = (f64::from(lo), f64::from(hi), f64::from(quantum));
        let pad = ((f64::from(min_span) - (hi - lo)) * 0.5).max(0.0);
        Self {
            low: (((lo - pad) / quantum).floor() * quantum) as f32,
            high: (((hi + pad) / quantum).ceil() * quantum) as f32,
        }
    }

    fn y(self, rect: Rect, value: f32) -> f32 {
        if !value.is_finite() {
            return f32::NAN;
        }
        if self.high == self.low {
            return rect.center().y;
        }
        let low = f64::from(self.low);
        let f = ((f64::from(value) - low) / (f64::from(self.high) - low)).clamp(0.0, 1.0) as f32;
        rect.bottom() - rect.height() * f
    }
}

struct Timeline {
    rect: Rect,
    count: usize,
}

impl Timeline {
    fn width(&self) -> f32 {
        self.rect.width() / self.count as f32
    }

    fn x(&self, idx: usize) -> f32 {
        self.rect.left() + (idx as f32 + 0.5) * self.width()
    }

    fn index(&self, x: f32) -> usize {
        (((x - self.rect.left()) / self.width()) as usize).min(self.count - 1)
    }
}

// Limit the Hermite tangents at extrema to avoid creating spurious peaks.
// Keep the same subdivisions in both curves so the fill follows them exactly.
fn curve(axis: &Timeline, values: impl ExactSizeIterator<Item = f32>) -> Vec<Pos2> {
    let mut values = values.peekable();
    let Some(mut a) = values.next() else {
        return Vec::new();
    };
    let steps = ((axis.width() / 3.0).ceil() as usize).clamp(2, 24);
    let mut path = Vec::with_capacity(values.len() * steps + 1);
    let tangent = |a: f32, b: f32| {
        if a * b > 0.0 {
            2.0 * a * b / (a + b)
        } else {
            0.0
        }
    };
    let mut m = 0.0;
    path.push(pos2(axis.x(0), a));
    let mut i = 0;
    while let Some(b) = values.next() {
        let n = values.peek().map_or(0.0, |&c| tangent(b - a, c - b));
        for j in 1..steps {
            let t = j as f32 / steps as f32;
            let y = a + (b - a) * t * t * (3.0 - 2.0 * t) + t * (1.0 - t) * ((1.0 - t) * m - t * n);
            path.push(pos2(axis.x(i) + t * axis.width(), y));
        }
        i += 1;
        path.push(pos2(axis.x(i), b));
        (a, m) = (b, n);
    }
    path
}

fn fill_band(p: &Painter, top: &[egui::Pos2], bottom: impl Fn(usize) -> f32, color: Color32) {
    let mut mesh = egui::Mesh::default();
    let upper = color.gamma_multiply(0.27);
    let lower = color.gamma_multiply(0.04);
    let mut connected = false;
    for (i, &pos) in top.iter().enumerate() {
        let y = bottom(i);
        if !pos.is_finite() || !y.is_finite() {
            connected = false;
            continue;
        }
        let k = mesh.vertices.len() as u32;
        if k == 0 {
            mesh.vertices.reserve(2 * (top.len() - i));
            mesh.indices.reserve(6 * (top.len() - i - 1));
        }
        mesh.colored_vertex(pos, upper);
        mesh.colored_vertex(pos2(pos.x, y), lower);
        if connected {
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k - 1, k, k + 1);
        }
        connected = true;
    }
    if !mesh.indices.is_empty() {
        p.add(Shape::mesh(mesh));
    }
}

fn marker(p: &Painter, pt: Pos2, color: Color32, focused: bool) {
    if !pt.is_finite() {
        return;
    }
    let r = if focused { 3.5 } else { 2.5 };
    p.circle_filled(pt, r + 4.0, color.gamma_multiply(0.11));
    p.circle_filled(pt, r + 2.0, color.gamma_multiply(0.22));
    p.circle(pt, r, color, Stroke::new(1.0, WELL));
    p.circle_filled(pt, r * 0.46, Color32::WHITE);
}

fn trace(p: &Painter, path: Vec<Pos2>, color: Color32, focus: Option<usize>) {
    let focused = focus.and_then(|i| path.get(i)).copied();
    let paint = |run: Vec<Pos2>| {
        let Some((&first, tail)) = run.split_first() else {
            return;
        };
        if let Some(&last) = tail.last() {
            if color == CRIMSON {
                p.line(run.clone(), (5.5, color.gamma_multiply(0.19)));
            }
            p.line(run, (1.8, color));
            if Some(last) != focused {
                marker(p, last, color, false);
            }
        }
        if Some(first) != focused {
            marker(p, first, color, false);
        }
    };
    if path.iter().all(|pt| pt.is_finite()) {
        paint(path);
    } else {
        for run in path
            .split(|pt| !pt.is_finite())
            .filter(|run| !run.is_empty())
        {
            paint(run.to_vec());
        }
    }
    if let Some(pt) = focused {
        marker(p, pt, color, true);
    }
}

fn bar(p: &Painter, x: f32, width: f32, bottom: f32, y: f32, color: Color32) {
    if y.is_finite() && y < bottom {
        p.rect_filled(
            Rect::from_min_max(pos2(x - width * 0.5, y), pos2(x + width * 0.5, bottom)),
            1,
            color,
        );
    }
}

fn time_label(point: &MeteogramPoint) -> String {
    if !point.valid_label.trim().is_empty() {
        point.valid_label.clone()
    } else if point.lead_minutes.is_finite() {
        format!("{:+03.0}m", point.lead_minutes)
    } else {
        "—".into()
    }
}

fn number(value: f32, precision: usize, unit: &str) -> impl std::fmt::Display {
    std::fmt::from_fn(move |f| {
        if !value.is_finite() {
            f.write_str("—")
        } else if value.abs() >= 1e6 {
            write!(f, "{value:.1e}{unit}")
        } else {
            write!(f, "{value:.precision$}{unit}")
        }
    })
}

fn readout(p: &Painter, rect: Rect, point: &MeteogramPoint, preview: bool) {
    ui_kit::paint_glass_panel(p, rect, 12.0, true);
    let center = rect.center().y;
    let separator = (p.pixels_per_point().recip(), CYAN.gamma_multiply(0.32));
    let (time_box, fields_box) = if preview {
        p.rect_stroke(rect, 12, separator, egui::StrokeKind::Inside);
        let y = rect.top() + 28.0;
        p.hline(rect.x_range().shrink(10.0), y, separator);
        (
            rect.with_max_y(y),
            rect.with_min_y(y + 4.0).shrink2(vec2(5.0, 0.0)),
        )
    } else {
        let x = rect.left() + 82.0;
        p.vline(x, rect.y_range().shrink(7.0), separator);
        (rect.with_max_x(x), rect.with_min_x(x))
    };
    let time = p.with_clip_rect(time_box.shrink(2.0));
    time.text(
        if preview {
            time_box.left_center() + vec2(12.0, 0.0)
        } else {
            time_box.center() - vec2(0.0, 8.0)
        },
        if preview {
            Align2::LEFT_CENTER
        } else {
            Align2::CENTER_CENTER
        },
        time_label(point),
        FontId::monospace(14.0),
        CYAN,
    );
    let lead = if point.valid_label.contains(':') && point.lead_minutes.is_finite() {
        format!("T{:+.0} min", point.lead_minutes)
    } else if preview {
        "PREVIEW".into()
    } else {
        "FORECAST".into()
    };
    time.text(
        if preview {
            time_box.right_center() - vec2(12.0, 0.0)
        } else {
            time_box.center() + vec2(0.0, 9.0)
        },
        if preview {
            Align2::RIGHT_CENTER
        } else {
            Align2::CENTER_CENTER
        },
        lead,
        FontId::monospace(10.5),
        MUTED,
    );
    let fields = [
        ("T2", point.t2_f, 1, "°F", CORAL),
        ("Td2", point.td2_f, 1, "°F", MINT),
        ("Wind", point.wind10_kt, 1, " kt", CYAN),
        ("Core", point.dbz, 1, " dBZ", reflectivity(point.dbz)),
        (
            "ECAPE",
            point.ecape,
            0,
            if preview { " J/kg" } else { "" },
            AMBER,
        ),
        ("STP-Eff", point.stp_eff, 2, "", CRIMSON),
        (
            "VPPGF",
            point.vppgf,
            2,
            if preview { " cm/s²" } else { "" },
            VIOLET,
        ),
        ("SRH05", point.srh05, 0, " m²/s²", INK),
    ];
    for (i, (label, value, digits, unit, color)) in fields.into_iter().enumerate() {
        let (x, y, width) = if preview {
            let col = fields_box.width() * 0.5;
            (
                fields_box.left() + (i / 4) as f32 * col,
                fields_box.top() + (i % 4) as f32 * 19.0 + 9.5,
                col,
            )
        } else {
            // Reserve extra room for the longer reflectivity and helicity units.
            let col = (fields_box.width() - 16.0) / 4.0;
            (
                fields_box.left() + (i % 4) as f32 * col,
                center + if i < 4 { -9.0 } else { 9.0 },
                if i % 4 == 3 { col + 16.0 } else { col },
            )
        };
        let cell = p.with_clip_rect(Rect::from_min_size(pos2(x, y - 9.0), vec2(width, 18.0)));
        let name = cell.text(
            pos2(x + 7.0, y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(10.5),
            color,
        );
        let text = number(value, digits, unit);
        cell.with_clip_rect(cell.clip_rect().with_min_x(name.right() + 3.0))
            .text(
                pos2(x + width - 6.0, y),
                Align2::RIGHT_CENTER,
                text,
                FontId::monospace(11.0),
                INK,
            );
    }
}

fn track(
    p: &Painter,
    rect: Rect,
    name: &str,
    unit: &str,
    legend: &[(&str, Color32)],
    scale: Scale,
) {
    let frame = Rect::from_min_max(rect.min - vec2(46.0, 25.0), rect.max + vec2(12.0, 8.0));
    ui_kit::paint_glass_panel(p, frame, 10.0, false);
    let y = rect.top() - 13.0;
    let tag = Rect::from_center_size(pos2(rect.left() - 22.0, y), vec2(36.0, 15.0));
    p.rect_filled(tag, 5, CYAN.gamma_multiply(0.10));
    p.text(
        tag.center(),
        Align2::CENTER_CENTER,
        unit,
        FontId::monospace(10.5),
        CYAN,
    );
    p.text(
        pos2(rect.left() + 3.0, y),
        Align2::LEFT_CENTER,
        name,
        FontId::proportional(11.0),
        INK,
    );
    let mut x = rect.right();
    for &(text, color) in legend.iter().rev() {
        let label = p.text(
            pos2(x, y),
            Align2::RIGHT_CENTER,
            text,
            FontId::proportional(11.0),
            color,
        );
        x = label.left() - 15.0;
    }
    p.rect_filled(rect.expand2(vec2(0.0, 3.0)), 4, WELL);
    for v in [scale.low, scale.high] {
        let y = scale.y(rect, v);
        if y.is_finite() {
            p.hline(rect.x_range(), y, (1.0, GRID));
            p.text(
                pos2(rect.left() - 6.0, y),
                Align2::RIGHT_CENTER,
                number(v, 0, ""),
                FontId::monospace(10.0),
                MUTED,
            );
        }
    }
    if rect.height() > 45.0 {
        p.hline(rect.x_range(), rect.center().y, (1.0, GRID));
    }
}

fn empty_meteogram(p: &Painter, bounds: Rect) {
    let center = bounds.center();
    let card = Rect::from_center_size(center, vec2((bounds.width() - 24.).min(482.), 174.));
    ui_kit::paint_glass_panel(p, card, 18., true);
    let origin = center - vec2(0., 46.);
    p.circle_filled(origin, 22., CYAN.gamma_multiply(0.07));
    let trace = [
        origin + vec2(-14., 7.),
        origin + vec2(-6., -2.),
        origin + vec2(1., 3.),
        origin + vec2(10., -9.),
    ];
    p.add(Shape::line(trace.to_vec(), (1.7, CYAN)));
    p.circle(trace[3], 3., WELL, (1.5, CYAN));
    p.text(
        center,
        Align2::CENTER_CENTER,
        "No forecast frames at this location",
        FontId::proportional(19.),
        INK,
    );
    let mut job = egui::text::LayoutJob::simple(
        "Right-click any map location during an ArWen 5-min simulation or Live Barnes SFC analysis to plot a meteogram".into(),
        FontId::proportional(14.),
        MUTED,
        card.width() - 60.,
    );
    job.halign = egui::Align::Center;
    p.galley(center + vec2(0., 21.), p.layout_job(job), MUTED);
}

fn chart(ui: &mut egui::Ui, points: &[MeteogramPoint], active: Option<usize>) -> Option<usize> {
    let (bounds, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
    let p = ui.painter_at(bounds);
    if points.is_empty() {
        empty_meteogram(&p, bounds);
        return None;
    }

    let axis = Timeline {
        rect: Rect::from_min_max(bounds.min + vec2(50.0, 78.0), bounds.max - vec2(22.0, 26.0)),
        count: points.len(),
    };
    let gap = 38.0;
    let height = (axis.rect.height() - gap * 2.0) * 0.36;
    if height <= 0.0 || !axis.rect.is_positive() {
        return None;
    }
    let size = vec2(axis.rect.width(), height);
    let air = Rect::from_min_size(axis.rect.min, size);
    let severe = air.translate(vec2(0.0, height + gap));
    let core = Rect::from_min_max(severe.left_bottom() + vec2(0.0, gap), axis.rect.max);
    // The tick labels scrub the same frames as the columns directly above them.
    let hit_area = Rect::from_min_max(axis.rect.min, pos2(axis.rect.right(), bounds.bottom()));
    let response = ui
        .interact(hit_area, ui.id().with("time_axis"), Sense::click())
        .on_hover_cursor(egui::CursorIcon::Crosshair);
    let pointer = response.hover_pos();
    let hover = pointer.map(|pt| axis.index(pt.x));
    let active = active.filter(|&i| i < points.len());
    let pill = Rect::from_min_size(bounds.min, vec2(bounds.width(), 46.0)).shrink2(vec2(4.0, 0.0));
    readout(&p, pill, &points[active.unwrap_or(0)], false);

    let thermal = Scale::fit(points.iter().flat_map(|pt| [pt.t2_f, pt.td2_f]), 2.0, 10.0);
    let magnitude = |field: fn(&MeteogramPoint) -> f32, quantum| {
        Scale::fit(
            points
                .iter()
                .map(field)
                .filter(|&v| v > 0.0)
                .chain([0.0, quantum]),
            quantum,
            0.0,
        )
    };
    let wind = magnitude(|pt| pt.wind10_kt, 10.0);
    let energy = magnitude(|pt| pt.ecape, 500.0);
    let stp = magnitude(|pt| pt.stp_eff, 1.0);
    let pressure = Scale::fit(points.iter().map(|pt| pt.vppgf).chain([0.0, 1.0]), 1.0, 0.0);
    let dbz = Scale {
        low: 0.0,
        high: 75.0,
    };

    track(
        &p,
        air,
        "BOUNDARY LAYER",
        "°F",
        &[
            ("T2", CORAL),
            ("Td2", MINT),
            (
                &format!("10 m wind  0–{}", number(wind.high, 0, " kt")),
                CYAN,
            ),
        ],
        thermal,
    );
    track(
        &p,
        severe,
        "SEVERE & SUCTION",
        "J/kg",
        &[
            ("ECAPE", AMBER),
            (&format!("STP-Eff  0–{}", number(stp.high, 0, "")), CRIMSON),
            (
                &format!(
                    "VPPGF  {}–{}",
                    number(pressure.low, 0, ""),
                    number(pressure.high, 0, " cm/s²")
                ),
                VIOLET,
            ),
        ],
        energy,
    );
    track(
        &p,
        core,
        "STORM CORE",
        "dBZ",
        &[
            ("0+", MINT),
            ("35+", reflectivity(35.0)),
            ("50+", reflectivity(50.0)),
            ("60+", reflectivity(60.0)),
        ],
        dbz,
    );

    let stride = (56.0 / axis.width()).ceil().max(1.0) as usize;
    let last = points.len() - 1;
    for (i, point) in points.iter().enumerate() {
        let x = axis.x(i);
        if i == 0 || i == last || (i % stride == 0 && last - i >= stride) {
            for rect in [air, severe, core] {
                p.vline(x, rect.y_range(), (1.0, GRID));
            }
            p.text(
                pos2(x, core.bottom() + 17.0),
                Align2::CENTER_CENTER,
                time_label(point),
                FontId::monospace(10.5),
                MUTED,
            );
        }
        if active == Some(i) {
            for rect in [air, severe, core] {
                let band = Rect::from_center_size(
                    pos2(x, rect.center().y),
                    vec2(axis.width().min(25.0), rect.height()),
                );
                p.rect_filled(band, 0, CYAN.gamma_multiply(0.10));
                p.vline(x, rect.y_range(), (1.0, CYAN.gamma_multiply(0.56)));
            }
            let tip = pos2(x, core.bottom() + 5.0);
            p.add(Shape::convex_polygon(
                vec![tip, tip + vec2(-4.0, -5.0), tip + vec2(4.0, -5.0)],
                CYAN,
                Stroke::NONE,
            ));
        }
        let w = axis.width().min(32.0);
        bar(
            &p,
            x,
            w * 0.56,
            air.bottom(),
            wind.y(air, point.wind10_kt),
            CYAN.gamma_multiply(0.23),
        );
        bar(
            &p,
            x,
            (axis.width() - 2.0).clamp(1.0, 46.0),
            core.bottom(),
            dbz.y(core, point.dbz),
            reflectivity(point.dbz),
        );
    }

    let series = |rect, scale: Scale, field: fn(&MeteogramPoint) -> f32| {
        points.iter().map(move |pt| scale.y(rect, field(pt)))
    };
    let temp = curve(&axis, series(air, thermal, |pt| pt.t2_f));
    let dew = curve(&axis, series(air, thermal, |pt| pt.td2_f));
    let cape = curve(&axis, series(severe, energy, |pt| pt.ecape));
    fill_band(&p, &temp, |i| dew[i].y, CORAL);
    fill_band(&p, &cape, |_| severe.bottom(), AMBER);

    if let Some(i) = hover {
        let x = axis.x(i);
        for rect in [air, severe, core] {
            p.vline(x, rect.y_range(), (5.0, CYAN.gamma_multiply(0.2)));
            p.vline(x, rect.y_range(), (1.0, INK));
        }
    }
    let focus = hover.map(|i| i * ((temp.len() - 1) / last.max(1)));
    trace(&p, temp, CORAL, focus);
    trace(&p, dew, MINT, focus);
    trace(&p, cape, AMBER, focus);
    for (ys, color) in [
        (series(severe, pressure, |pt| pt.vppgf), VIOLET),
        (series(severe, stp, |pt| pt.stp_eff), CRIMSON),
    ] {
        let path = ys
            .enumerate()
            .map(|(i, y)| pos2(axis.x(i), y))
            .collect::<Vec<_>>();
        trace(&p, path, color, hover);
    }

    for i in (0..=last).step_by(last.max(1)) {
        if hover == Some(i) {
            continue;
        }
        let pt = &points[i];
        if pt.dbz > 0.0 {
            marker(
                &p,
                pos2(axis.x(i), dbz.y(core, pt.dbz)),
                reflectivity(pt.dbz),
                false,
            );
        }
        if pt.wind10_kt > 0.0 {
            marker(&p, pos2(axis.x(i), wind.y(air, pt.wind10_kt)), CYAN, false);
        }
    }
    if let (Some(i), Some(pos)) = (hover, pointer) {
        let point = &points[i];
        let x = axis.x(i);
        marker(&p, pos2(x, wind.y(air, point.wind10_kt)), CYAN, true);
        marker(
            &p,
            pos2(x, dbz.y(core, point.dbz)),
            reflectivity(point.dbz),
            true,
        );

        // Paint on the chart layer so the preview never captures a scrub click.
        let size = vec2(292.0, 116.0);
        let left = if x < bounds.center().x {
            x + 14.0
        } else {
            x - 14.0 - size.x
        };
        let top = if pos.y < bounds.center().y {
            pos.y + 14.0
        } else {
            pos.y - 14.0 - size.y
        };
        let origins = Rect::from_min_max(bounds.min, bounds.max - size).shrink(4.0);
        if !origins.is_negative() {
            let tooltip = Rect::from_min_size(origins.clamp(pos2(left, top)), size);
            readout(&p, tooltip, point, true);
        }
    }

    if response.clicked() {
        response.interact_pointer_pos().map(|pt| axis.index(pt.x))
    } else {
        None
    }
}

fn peak_badges(p: &Painter, strip: Rect, points: &[MeteogramPoint]) {
    let peak = |field: fn(&MeteogramPoint) -> f32| {
        points
            .iter()
            .map(field)
            .filter(|v| v.is_finite())
            .reduce(f32::max)
            .unwrap_or(f32::NAN)
    };
    let dbz = peak(|pt| pt.dbz);
    let peaks = [
        ("Peak dBZ", dbz, 1, "", reflectivity(dbz)),
        ("Peak ECAPE", peak(|pt| pt.ecape), 0, " J/kg", AMBER),
        ("Peak Wind kt", peak(|pt| pt.wind10_kt), 1, "", CYAN),
    ];
    let width = strip.width() / peaks.len() as f32;
    for (i, (label, value, digits, unit, accent)) in peaks.into_iter().enumerate() {
        let badge = Rect::from_min_size(
            strip.min + vec2(i as f32 * width, 0.),
            vec2(width, strip.height()),
        )
        .shrink2(vec2(3., 0.));
        let color = if value.is_finite() { accent } else { MUTED };
        p.rect(
            badge,
            7.,
            color.gamma_multiply(0.08),
            (p.pixels_per_point().recip(), color.gamma_multiply(0.35)),
            egui::StrokeKind::Inside,
        );
        let inner = badge.shrink2(vec2(9., 0.));
        let name = p.text(
            inner.left_center(),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.5),
            INK,
        );
        let reading = number(value, digits, unit);
        p.with_clip_rect(badge.with_min_x(name.right() + 4.)).text(
            inner.right_center(),
            Align2::RIGHT_CENTER,
            reading,
            FontId::monospace(12.),
            color,
        );
    }
}

fn location_header(ui: &mut egui::Ui, m: &PointMeteogram) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 54.0), Sense::hover());
    let rect = rect.shrink2(vec2(4.0, 0.0));
    let p = ui.painter_at(rect);
    ui_kit::paint_glass_panel(&p, rect, 13.0, false);
    let (location, strip) = rect.split_top_bottom_at_y(rect.top() + 26.);
    peak_badges(
        &p,
        strip.shrink2(vec2(4., 3.)).translate(vec2(0., -2.)),
        &m.points,
    );
    let mut name = location.shrink2(vec2(12.0, 0.0));
    if (-90.0..=90.0).contains(&m.lat) && (-180.0..=180.0).contains(&m.lon) {
        let ns = if m.lat < 0.0 { 'S' } else { 'N' };
        let ew = if m.lon < 0.0 { 'W' } else { 'E' };
        let coords = p.text(
            name.right_center(),
            Align2::RIGHT_CENTER,
            format!("{:.2}°{ns}  {:.2}°{ew}", m.lat.abs(), m.lon.abs()),
            FontId::monospace(12.0),
            CYAN,
        );
        name.set_right(coords.left() - 12.0);
    }
    p.with_clip_rect(name).text(
        name.left_center(),
        Align2::LEFT_CENTER,
        &m.location_label,
        FontId::proportional(12.5),
        INK,
    );
}

/// Draw the floating chart and return a source frame index only on a primary click.
pub fn draw_meteogram_window(
    ctx: &egui::Context,
    open: &mut bool,
    meteogram: &PointMeteogram,
    active_step_idx: Option<usize>,
) -> Option<usize> {
    if !*open {
        return None;
    }
    let frame = egui::Frame::window(&ctx.global_style())
        .inner_margin(10)
        .corner_radius(12)
        .fill(Color32::from_rgba_unmultiplied(10, 16, 25, 241))
        .stroke((1.0, Color32::from_rgba_unmultiplied(158, 202, 230, 105)))
        .shadow(egui::epaint::Shadow {
            offset: [0, 8],
            blur: 25,
            spread: 2,
            color: Color32::from_black_alpha(105),
        });
    let title = "5-minute point meteogram";
    egui::Window::new(egui::RichText::new(title).size(14.0).color(INK))
        .id(egui::Id::new("point_meteogram"))
        .open(open)
        .frame(frame)
        .collapsible(false)
        .resizable(true)
        .min_size(vec2(518.0, 320.0))
        .default_size(vec2(618.0, 374.0))
        .show(ctx, |ui| {
            if !meteogram.points.is_empty() {
                location_header(ui, meteogram);
            }
            chart(ui, &meteogram.points, active_step_idx)
        })?
        .inner?
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, PointerButton, Pos2, RawInput};

    fn grid() -> MesoGrid2D {
        let field = |base: f32| vec![base, base + 4.0, base + 8.0, base + 16.0];
        MesoGrid2D {
            id: 1,
            nx: 2,
            ny: 2,
            dx_m: 1000.0,
            timestamp_utc: Default::default(),
            source_label: String::new(),
            lats: vec![35.0, 35.25, 36.0, 36.5],
            lons: vec![-98.0, -97.0, -97.75, -96.5],
            lat_min: 35.0,
            lat_max: 36.5,
            lon_min: -98.0,
            lon_max: -96.5,
            t2_f: field(70.0),
            td2_f: field(55.0),
            wind10_kt: field(10.0),
            refl_comp_dbz: field(30.0),
            ecape: field(1200.0),
            stp_eff: field(1.0),
            srh05: field(150.0),
            vppgf: field(-7.0),
            u10_mps: vec![],
            v10_mps: vec![],
            u500_mps: vec![],
            v500_mps: vec![],
            sbcape: vec![],
            mlcape: vec![],
            cape03: vec![],
            sbcin: vec![],
            srh01: vec![],
            srh03: vec![],
            shear06_kt: vec![],
            stp: vec![],
            ehi: vec![],
            uh25: vec![],
            rh2m: vec![],
            mslp_hpa: vec![],
            vort500: vec![],
            esrh: vec![],
            scp: vec![],
            dcape: vec![],
            mfc: vec![],
            frontogenesis: vec![],
            streamwise_frac: vec![],
        }
    }

    #[test]
    fn inverts_warped_cell_and_samples_all_fields_per_frame() {
        // Local coordinates (1/4, 1/2) produce weights (3/8, 1/8, 3/8, 1/8).
        let g = grid();
        let mut moved = g.clone();
        moved.lats[0] = 35.59375;
        moved.lons[0] = -97.59375;
        let frames = [("21:15Z".into(), 5.0, &g), ("+10m".into(), 10.0, &moved)];
        let m = build_meteogram_from_grids(35.59375, -97.59375, &frames).unwrap();
        assert_eq!((m.lat, m.lon), (35.59375, -97.59375));
        assert!(!m.location_label.is_empty());
        assert_eq!(m.points.len(), 2);
        assert_eq!(
            m.points[0],
            MeteogramPoint {
                valid_label: "21:15Z".into(),
                lead_minutes: 5.0,
                t2_f: 75.5,
                td2_f: 60.5,
                wind10_kt: 15.5,
                dbz: 35.5,
                ecape: 1205.5,
                stp_eff: 6.5,
                srh05: 155.5,
                vppgf: -1.5,
            }
        );
        assert_eq!(m.points[1].t2_f, 70.0);
        assert_eq!(m.points[1].valid_label, "+10m");
        assert_eq!(m.points[1].lead_minutes, 10.0);
    }

    #[test]
    fn rejects_exterior_and_invalid_geometry_preserving_frame_numbers() {
        let g = grid();
        let mut bad = g.clone();
        bad.lons.pop();
        let frames = [
            ("a".into(), 0.0, &g),
            ("b".into(), 5.0, &bad),
            ("c".into(), 10.0, &g),
        ];
        assert!(build_meteogram_from_grids(35.0, -98.0, &[]).is_none());
        for (lat, lon) in [
            (35.0, -96.5),
            (0.0, 0.0),
            (35.5, 82.5),
            (f64::NAN, 0.0),
            (35.0, f64::INFINITY),
        ] {
            assert!(build_meteogram_from_grids(lat, lon, &frames).is_none());
        }
        let m = build_meteogram_from_grids(36.5, -96.5, &frames).unwrap();
        assert_eq!(m.points[0].t2_f, 86.0);
        assert!(m.points[1].t2_f.is_nan());
        assert_eq!(m.points[2].valid_label, "c");
        bad.nx = usize::MAX;
        assert!(Cell::locate(&bad, 35.0, -98.0).is_none());
        bad = g;
        bad.lats.fill(35.0);
        assert!(Cell::locate(&bad, 35.0, -98.0).is_none());
    }

    #[test]
    fn missing_data_is_local_to_its_field_and_zero_weights_are_ignored() {
        let mut g = grid();
        g.t2_f[3] = f32::NAN;
        g.stp_eff.clear();
        let frames = [("".into(), 5.0, &g)];
        let corner = build_meteogram_from_grids(35.0, -98.0, &frames).unwrap();
        assert_eq!(corner.points[0].t2_f, 70.0);
        assert_eq!(time_label(&corner.points[0]), "+05m");
        let m = build_meteogram_from_grids(35.59375, -97.59375, &frames).unwrap();
        assert!(m.points[0].t2_f.is_nan());
        assert!(m.points[0].stp_eff.is_nan());
        assert_eq!(m.points[0].td2_f, 60.5);
    }

    #[test]
    fn locates_noncentral_cells_across_the_date_line() {
        let mut g = grid();
        g.nx = 5;
        g.ny = 3;
        g.lats = (0..15).map(|i| 35.0 + (i / 5) as f32).collect();
        g.lons = [179.0, 179.5, -180.0, -179.5, -179.0].repeat(3);
        g.t2_f = (0..15).map(|i| i as f32).collect();
        let frames = [("00:05Z".into(), 5.0, &g)];
        for (lat, lon, expected) in [
            (35.25, 179.75, 2.75),
            (36.5, -179.25, 11.0),
            (37.0, -179.0, 14.0),
        ] {
            let m = build_meteogram_from_grids(lat, lon, &frames).unwrap();
            assert_eq!(m.points[0].t2_f, expected);
        }
        assert!(build_meteogram_from_grids(35.25, 0.0, &frames).is_none());
    }

    fn forecast(count: usize) -> PointMeteogram {
        let points = (0..count)
            .map(|i| {
                let t = i as f32;
                MeteogramPoint {
                    valid_label: format!("+{:02}m", 5 * i),
                    lead_minutes: 5.0 * t,
                    t2_f: 70.0 + t,
                    td2_f: 60.0 + t.sin(),
                    wind10_kt: 10.0 + t,
                    dbz: [15.0, 35.0, 50.0, 60.0][i % 4],
                    ecape: 1000.0 + 100.0 * t,
                    stp_eff: t / 4.0,
                    srh05: 80.0 + t,
                    vppgf: 6.0 * t.sin(),
                }
            })
            .collect();
        PointMeteogram {
            location_label: "Norman, OK".into(),
            points,
            ..Default::default()
        }
    }

    fn frame(ctx: &Context, m: &PointMeteogram, events: Vec<Event>) -> (FullOutput, Option<usize>) {
        let mut result = None;
        let mut open = true;
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1120.0, 760.0))),
            predicted_dt: 0.25,
            events,
            ..Default::default()
        };
        let out = ctx.run_ui(raw, |ui| {
            result = draw_meteogram_window(ui.ctx(), &mut open, m, Some(1));
        });
        (out, result)
    }

    fn render(ctx: &Context, m: &PointMeteogram) -> FullOutput {
        for _ in 0..2 {
            assert_eq!(frame(ctx, m, vec![]).1, None);
        }
        let (out, clicked) = frame(ctx, m, vec![]);
        assert_eq!(clicked, None);
        let primitives = ctx.tessellate(out.shapes.clone(), out.pixels_per_point);
        assert!(!primitives.is_empty());
        for prim in primitives {
            if let egui::epaint::Primitive::Mesh(mesh) = prim.primitive {
                assert!(mesh.is_valid());
                assert!(mesh.vertices.iter().all(|v| v.pos.is_finite()));
            }
        }
        out
    }

    fn tracks(out: &FullOutput) -> Vec<Rect> {
        out.shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Rect(r) if r.fill == WELL => Some(r.rect),
                _ => None,
            })
            .collect()
    }

    fn has_text(out: &FullOutput, text: &str) -> bool {
        out.shapes
            .iter()
            .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == text))
    }

    #[test]
    fn header_pairs_location_with_hemispheres_and_omits_invalid_coordinates() {
        let mut m = forecast(1);
        for (lat, lon, expected) in [
            (35.333, -97.278, "35.33°N  97.28°W"),
            (-12.5, 132.7, "12.50°S  132.70°E"),
        ] {
            m.lat = lat;
            m.lon = lon;
            let out = render(&Context::default(), &m);
            assert!(has_text(&out, &m.location_label));
            assert!(has_text(&out, expected));
        }
        m.lat = f64::NAN;
        let out = render(&Context::default(), &m);
        assert!(has_text(&out, &m.location_label));
        assert!(
            !out.shapes
                .iter()
                .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text().contains("NaN")))
        );
    }

    #[test]
    fn peak_strip_uses_independent_finite_maxima_across_the_forecast() {
        let mut m = forecast(4);
        m.points[0].ecape = 3825.;
        m.points[1].wind10_kt = 47.6;
        m.points[2].dbz = f32::INFINITY;
        m.points[3].ecape = f32::NAN;
        let out = render(&Context::default(), &m);
        for text in [
            "Peak dBZ",
            "60.0",
            "Peak ECAPE",
            "3825 J/kg",
            "Peak Wind kt",
            "47.6",
        ] {
            assert!(has_text(&out, text), "missing {text}");
        }
        for pt in &mut m.points {
            pt.dbz = -9.5;
            pt.ecape = f32::NAN;
        }
        let out = render(&Context::default(), &m);
        assert!(has_text(&out, "-9.5"));
        assert!(has_text(&out, "—"));
    }

    #[test]
    fn renders_three_tracks_for_short_and_full_forecasts() {
        for count in [1, 2, 12, 36] {
            let ctx = Context::default();
            let out = render(&ctx, &forecast(count));
            let rows = tracks(&out);
            assert_eq!(rows.len(), 3);
            assert!(
                rows.windows(2)
                    .all(|r| r[0].bottom() < r[1].top() && r[0].x_range() == r[1].x_range())
            );
            for label in [
                "BOUNDARY LAYER",
                "SEVERE & SUCTION",
                "STORM CORE",
                "°F",
                "J/kg",
                "dBZ",
                "SRH05",
                "STP-Eff",
                "VPPGF",
            ] {
                assert!(has_text(&out, label), "missing {label}");
            }
            assert!(has_text(&out, if count == 1 { "70.0°F" } else { "71.0°F" }));
            let bars: Vec<_> = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Rect(r)
                        if rows[2].contains(r.rect.center())
                            && r.rect.bottom() < rows[2].bottom()
                            && r.rect.top() > rows[2].top() + 3.0 =>
                    {
                        Some(r.fill)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(bars.len(), count);
            for (i, color) in bars.into_iter().enumerate() {
                assert_eq!(color, reflectivity([15.0, 35.0, 50.0, 60.0][i % 4]));
            }
        }
    }

    #[test]
    fn hover_card_shows_all_eight_fields_without_replacing_the_selected_step() {
        let ctx = Context::default();
        let m = forecast(12);
        let row = tracks(&render(&ctx, &m))[1];
        let pos = pos2(row.left() + row.width() / 24.0, row.center().y);
        let (out, action) = frame(&ctx, &m, vec![Event::PointerMoved(pos)]);
        assert_eq!(action, None);
        assert!(has_text(&out, "71.0°F"));
        for value in [
            "70.0°F",
            "60.0°F",
            "10.0 kt",
            "15.0 dBZ",
            "1000 J/kg",
            "0.00",
            "0.00 cm/s²",
            "80 m²/s²",
        ] {
            assert!(has_text(&out, value), "missing {value}");
        }
    }

    #[test]
    fn hover_previews_without_scrubbing_then_primary_release_returns_source_index() {
        for count in [1, 2, 12, 36] {
            let ctx = Context::default();
            let m = forecast(count);
            let rows = tracks(&render(&ctx, &m));
            for (row, i) in rows.iter().zip([0, count / 2, count - 1]) {
                let pos = pos2(
                    row.left() + row.width() * (i as f32 + 0.5) / count as f32,
                    row.center().y,
                );
                let (out, action) = frame(&ctx, &m, vec![Event::PointerMoved(pos)]);
                assert_eq!(action, None);
                assert!(has_text(&out, &format!("{}.0°F", 70 + i)));
                assert!(has_text(&out, &format!("{} m²/s²", 80 + i)));
                let hairs = out
                    .shapes
                    .iter()
                    .filter(|s| {
                        matches!(&s.shape, Shape::LineSegment { points, stroke }
                        if stroke.color == INK && points.iter().all(|pt| (pt.x-pos.x).abs() < 0.01))
                    })
                    .count();
                assert_eq!(hairs, 3);
                for pressed in [true, false] {
                    let event = Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Default::default(),
                    };
                    assert_eq!(frame(&ctx, &m, vec![event]).1, (!pressed).then_some(i));
                }
                assert_eq!(frame(&ctx, &m, vec![]).1, None);
            }
        }
    }

    #[test]
    fn extreme_scales_and_empty_curves_stay_bounded() {
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(420., 100.));
        let axis = Timeline { rect, count: 0 };
        assert!(curve(&axis, std::iter::empty()).is_empty());
        let extremes = [f32::MIN, f32::MAX];
        let scale = Scale::fit(extremes.into_iter(), 500., 10.);
        assert_eq!(scale.y(rect, f32::MIN), rect.bottom());
        assert_eq!(scale.y(rect, 0.), rect.center().y);
        assert_eq!(scale.y(rect, f32::MAX), rect.top());
        let constant = Scale::fit([f32::MAX].into_iter(), 2., 10.);
        assert_eq!(constant.y(rect, f32::MAX), rect.center().y);
        assert!(constant.y(rect, f32::NAN).is_nan());
        let mut m = forecast(2);
        for (pt, extreme) in m.points.iter_mut().zip(extremes) {
            pt.t2_f = extreme;
            pt.td2_f = extreme;
            pt.ecape = extreme;
            pt.vppgf = extreme;
            pt.wind10_kt = extreme;
        }
        render(&Context::default(), &m);
    }

    #[test]
    fn malformed_cell_coordinates_cannot_alias_a_real_site() {
        let mut g = grid();
        g.lons[0] = f32::MAX;
        assert!(Cell::locate(&g, 35., 0.).is_none());
        g.lons[0] = -98.;
        g.lats[1] = f32::INFINITY;
        assert!(Cell::locate(&g, 35., -98.).is_none());
    }

    #[test]
    fn nonfinite_samples_do_not_reach_tessellation_or_text() {
        let mut m = forecast(12);
        for point in &mut m.points {
            point.td2_f = f32::NAN;
            point.ecape = f32::INFINITY;
            point.stp_eff = f32::NEG_INFINITY;
        }
        let gap = &mut m.points[1];
        gap.t2_f = f32::NAN;
        gap.wind10_kt = f32::NAN;
        gap.dbz = f32::NAN;
        gap.srh05 = f32::NAN;
        gap.vppgf = f32::NAN;
        gap.lead_minutes = f32::NAN;
        gap.valid_label.clear();
        let out = render(&Context::default(), &m);
        assert!(has_text(&out, "—"));
        for s in &out.shapes {
            if let Shape::Text(t) = &s.shape {
                assert!(!t.galley.text().contains("NaN"));
                assert!(!t.galley.text().contains("inf"));
            }
        }
    }

    #[test]
    fn time_ticks_scrub_only_on_primary_click() {
        let ctx = Context::default();
        let m = forecast(36);
        let out = render(&ctx, &m);
        for (text, idx) in [("+00m", 0), ("+175m", 35)] {
            let pos = out
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == text => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                })
                .unwrap();
            for button in [PointerButton::Secondary, PointerButton::Primary] {
                for pressed in [true, false] {
                    let event = Event::PointerButton {
                        pos,
                        button,
                        pressed,
                        modifiers: Default::default(),
                    };
                    let events = vec![Event::PointerMoved(pos), event];
                    let expected = (!pressed && button == PointerButton::Primary).then_some(idx);
                    assert_eq!(frame(&ctx, &m, events).1, expected);
                }
            }
        }
    }

    #[test]
    fn compact_chart_keeps_labels_separate() {
        let ctx = Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut m = forecast(36);
        m.points[0].srh05 = -1200.0;
        m.points[0].dbz = -10.0;
        m.points[1].ecape = 10300.;
        let out = ctx.run_ui(RawInput::default(), |ui| {
            ui.set_max_size(vec2(518.0, 320.0));
            location_header(ui, &m);
            chart(ui, &m.points, Some(0));
        });
        let labels: Vec<_> = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(t) => {
                    let rect = t.visual_bounding_rect();
                    assert!(
                        s.clip_rect.expand(1.).contains_rect(rect),
                        "{} {rect:?} clipped by {:?}",
                        t.galley.text(),
                        s.clip_rect
                    );
                    Some((t.galley.text(), rect))
                }
                _ => None,
            })
            .collect();
        assert!(labels.len() > 30);
        for (i, (name, a)) in labels.iter().enumerate() {
            for (other, b) in &labels[i + 1..] {
                assert!(!a.intersects(*b), "{name} {a:?} overlaps {other} {b:?}");
            }
        }
    }

    #[test]
    fn empty_and_closed_windows_are_inert() {
        let ctx = Context::default();
        let out = render(&ctx, &PointMeteogram::default());
        assert!(has_text(&out, "No forecast frames at this location"));
        assert!(has_text(
            &out,
            "Right-click any map location during an ArWen 5-min simulation or Live Barnes SFC analysis to plot a meteogram"
        ));
        assert!(!has_text(&out, "Peak dBZ"));
        assert!(tracks(&out).is_empty());
        let mut open = false;
        assert_eq!(
            draw_meteogram_window(&ctx, &mut open, &forecast(1), Some(0)),
            None
        );
    }
}
