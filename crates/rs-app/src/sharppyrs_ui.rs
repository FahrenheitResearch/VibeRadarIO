//! Native sounding workstation. All coordinates are in egui points except
//! where pressure (hPa), temperature (C) or height (m AGL) is indicated.
use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_TOR, BG_ACTIVE, BG_FAINT, BG_PANEL,
    BG_SURFACE, BORDER_BEVEL_LIGHT, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, draw_bevel_rect,
    mono_readout,
};
use egui::{
    Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
    Vec2, pos2, vec2,
};
use rs_core::{SharpLevel, SharpParcelKind, SharpParcelTrace, SharpSoundingAnalysis};

const CRT: Color32 = Color32::from_rgb(5, 8, 13);
const TEMP: Color32 = Color32::from_rgb(255, 51, 68);
const DEW: Color32 = Color32::from_rgb(34, 238, 85);
const VIRTUAL: Color32 = Color32::from_rgb(255, 102, 119);
const WET: Color32 = Color32::from_rgb(51, 204, 255);
const PARCEL: Color32 = Color32::from_rgb(255, 232, 85);
const GOLD: Color32 = Color32::from_rgb(255, 221, 51);
const VIOLET: Color32 = Color32::from_rgb(204, 102, 255);
const PARCELS: [(SharpParcelKind, &str); 4] = [
    (SharpParcelKind::Surface, "SFC"),
    (SharpParcelKind::MixedLayer100hPa, "ML100"),
    (SharpParcelKind::MostUnstable, "MU"),
    (SharpParcelKind::EffectiveInflow, "EFF"),
];

#[derive(Clone, Debug, Default)]
pub struct SharpUiState {
    pub selected_parcel: SharpParcelKind,
    pub hover_level_idx: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharpUiAction {
    None,
    FetchNearestRaob,
    Close,
}

fn text(
    p: &Painter,
    at: Pos2,
    anchor: Align2,
    s: impl ToString,
    size: f32,
    color: Color32,
) -> Rect {
    p.text(at, anchor, s, FontId::monospace(size), color)
}

fn dashed(p: &Painter, pts: &[Pos2], stroke: Stroke, dash: f32) {
    if pts.len() >= 2 {
        p.extend(Shape::dashed_line(pts, stroke, dash, dash * 0.65));
    }
}

#[derive(Clone, Copy)]
struct Skew(Rect);

impl Skew {
    fn y(self, pressure: f32) -> f32 {
        self.0.top() + self.0.height() * (pressure / 100.0).ln() / 10.5_f32.ln()
    }

    fn point(self, pressure: f32, temp: f32) -> Pos2 {
        let y = self.y(pressure);
        let x = (temp + 40.0) / 90.0 + 0.92 * (self.0.bottom() - y) / self.0.height();
        pos2(self.0.left() + self.0.width() * x, y)
    }

    fn mesh(self, p: &Painter) {
        let r = self.0;
        let grid = p.with_clip_rect(r);
        grid.add(Shape::convex_polygon(
            vec![
                self.point(1050., -30.),
                self.point(100., -30.),
                self.point(100., -10.),
                self.point(1050., -10.),
            ],
            Color32::from_rgba_unmultiplied(94, 92, 235, 27),
            Stroke::NONE,
        ));
        // Sample in log pressure so curves stay smooth near the tropopause.
        let pressures: [f32; 81] =
            std::array::from_fn(|i| 1050.0 * 10.5_f32.powf(-(i as f32) / 80.0));
        for theta in (230..=460).step_by(10) {
            let line = pressures
                .iter()
                .map(|&h| self.point(h, theta as f32 * (h / 1000.).powf(0.2857) - 273.15))
                .collect();
            grid.add(Shape::line(line, (0.8, Color32::from_rgb(65, 44, 33))));
        }
        for base in (-10..=40).step_by(5) {
            let mut t = base as f32 + 273.15;
            let mut line = vec![self.point(pressures[0], base as f32)];
            for pair in pressures.windows(2) {
                let dl = (pair[1] / pair[0]).ln();
                let mid = t + 0.5 * dl * moist_slope(pair[0], t);
                t += dl * moist_slope((pair[0] * pair[1]).sqrt(), mid);
                line.push(self.point(pair[1], t - 273.15));
            }
            dashed(
                &grid,
                &line,
                Stroke::new(0.85, Color32::from_rgb(27, 79, 80)),
                4.,
            );
        }
        for w in [2., 4., 8., 12., 16., 20.] {
            let ratio_point = |h: f32| {
                let log_e = (h * w / (622. + w) / 6.112).ln();
                self.point(h, 243.5 * log_e / (17.67 - log_e))
            };
            let mut line: Vec<_> = pressures
                .iter()
                .copied()
                .take_while(|&h| h > 600.)
                .map(ratio_point)
                .collect();
            line.push(ratio_point(600.));
            let green = Color32::from_rgb(49, 103, 69);
            dashed(&grid, &line, Stroke::new(1., green), 2.5);
            text(
                &grid,
                ratio_point(600.),
                Align2::CENTER_BOTTOM,
                w,
                9.,
                Color32::from_rgb(105, 162, 121),
            );
        }
        for h in [100, 200, 300, 400, 500, 600, 700, 800, 850, 900, 1000] {
            let y = self.y(h as f32);
            let major = matches!(h, 200 | 300 | 500 | 700 | 850 | 1000);
            let color = if major {
                BORDER_BEVEL_LIGHT
            } else {
                BORDER_SUBTLE
            };
            p.hline(r.left() - 4.0..=r.right(), y, (1., color));
            text(
                p,
                pos2(r.left() - 6., y),
                Align2::RIGHT_CENTER,
                h,
                11.,
                if major { TEXT_PRIMARY } else { TEXT_MUTED },
            );
        }
        for t in (-120..=50).step_by(10) {
            let bottom = self.point(1050., t as f32);
            let color = if t == 0 {
                ACCENT_CYAN
            } else {
                Color32::from_rgb(49, 55, 70)
            };
            grid.line_segment([bottom, self.point(100., t as f32)], (1., color));
            if t >= -40 {
                text(
                    p,
                    bottom + vec2(0., 4.),
                    Align2::CENTER_TOP,
                    t,
                    11.,
                    if t == 0 { ACCENT_CYAN } else { TEXT_MUTED },
                );
            }
        }
        p.rect_stroke(
            r,
            CornerRadius::ZERO,
            (1., BORDER_BEVEL_LIGHT),
            StrokeKind::Inside,
        );
    }
}

// Pseudoadiabatic dT/d(ln p) in kelvin, with saturated mixing ratio in kg/kg.
fn moist_slope(h: f32, k: f32) -> f32 {
    let e = 6.112 * (17.67 * (k - 273.15) / (k - 29.65)).exp();
    let q = 0.622 * e / (h - e);
    let l = 2.5e6;
    (287.05 * k + l * q) / (1004. + l * l * q / (461.5 * k * k))
}

// Wind points downwind in screen coordinates. Staff extends toward its source.
fn barb(p: &Painter, origin: Pos2, wind: Vec2, southern: bool) {
    let units = (wind.length() / 5.).round() as u32;
    let stroke = Stroke::new(1.15, TEXT_PRIMARY);
    if units == 0 {
        p.circle_stroke(origin, 3., stroke);
        return;
    }
    let shaft = -wind.normalized();
    let flag = vec2(-shaft.y, shaft.x) * if southern { -8. } else { 8. } + shaft * 3.;
    let mut tip = origin + shaft * 18.;
    p.line_segment([origin, tip], stroke);
    let pennants = units / 10;
    let full = (units % 10) / 2;
    let spacing = (15.0 / (pennants as f32 * 1.8 + full as f32 + 1.)).min(3.);
    for _ in 0..pennants {
        let next = tip - shaft * (spacing * 1.5);
        p.add(Shape::convex_polygon(
            vec![tip, next + flag, next],
            TEXT_PRIMARY,
            Stroke::NONE,
        ));
        tip = next - shaft * (0.3 * spacing);
    }
    for _ in 0..full {
        p.line_segment([tip, tip + flag], stroke);
        tip -= shaft * spacing;
    }
    if units % 2 == 1 {
        if units == 1 {
            tip -= shaft * spacing;
        }
        p.line_segment([tip, tip + flag * 0.5], stroke);
    }
}

pub fn draw_sharppyrs_window(
    ctx: &egui::Context,
    open: &mut bool,
    analysis: &SharpSoundingAnalysis,
    ui_state: &mut SharpUiState,
) -> SharpUiAction {
    ui_state.hover_level_idx = None;
    if !*open {
        return SharpUiAction::None;
    }
    let id = egui::Id::new("sharppyrs_workstation");
    let dock_id = id.with("dock");
    let docked = ctx.data(|data| data.get_temp::<bool>(dock_id).unwrap_or_default());
    let mut window = egui::Window::new("SHARPPYRS")
        .id(id)
        .title_bar(false)
        .collapsible(false)
        .resizable(true)
        .default_size(vec2(920., 660.))
        .min_size(vec2(760., 556.))
        .frame(
            egui::Frame::window(&ctx.global_style())
                .corner_radius(CornerRadius::ZERO)
                .fill(BG_PANEL)
                .stroke((1., BORDER_BEVEL_LIGHT)),
        );
    if docked {
        window = window.anchor(Align2::RIGHT_TOP, Vec2::ZERO);
    }
    let mut action = SharpUiAction::None;
    window.show(ctx, |ui| {
        let size = ui.available_size().max(vec2(760., 556.));
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let (header, mut body) = rect.split_top_bottom_at_y(rect.top() + 30.);
        let (event, toggle) = controls(ui, header, analysis, ui_state, docked);
        if toggle {
            ctx.data_mut(|data| data.insert_temp(dock_id, !docked));
            ctx.request_repaint();
        }
        action = event;
        body.min.y += 4.;
        let (mut left, right) = body.split_left_right_at_x(body.left() + body.width() * 0.54);
        left.max.x -= 4.;
        let (mut top, bottom) =
            right.split_top_bottom_at_y(right.bottom() - (body.height() * 0.48).max(260.));
        top.max.y -= 4.;
        let parcel = analysis.parcel(ui_state.selected_parcel);
        let skew = Skew(Rect::from_min_max(
            left.min + vec2(37., 46.),
            left.max - vec2(79., 26.),
        ));
        let hover = ui
            .interact(skew.0, id.with("probe"), Sense::hover())
            .on_hover_cursor(egui::CursorIcon::Crosshair)
            .hover_pos();
        ui_state.hover_level_idx = hover.and_then(|pt| {
            analysis
                .levels
                .iter()
                .enumerate()
                .filter(|(_, l)| visible_pressure(l.p_hpa))
                .min_by(|(_, a), (_, b)| {
                    (skew.y(a.p_hpa) - pt.y)
                        .abs()
                        .total_cmp(&(skew.y(b.p_hpa) - pt.y).abs())
                })
                .map(|(i, _)| i)
        });
        let probe = ui_state.hover_level_idx.map(|i| &analysis.levels[i]);
        draw_skew(&ui.painter_at(left), left, skew, analysis, parcel, probe);
        hodograph(&ui.painter_at(top), top, analysis, probe);
        matrix(
            &ui.painter_at(bottom),
            bottom,
            analysis,
            ui_state.selected_parcel,
        );
    });
    if action == SharpUiAction::Close {
        *open = false;
    }
    action
}

fn controls(
    ui: &mut egui::Ui,
    r: Rect,
    a: &SharpSoundingAnalysis,
    state: &mut SharpUiState,
    docked: bool,
) -> (SharpUiAction, bool) {
    draw_bevel_rect(ui.painter(), r, BG_SURFACE, false);
    let mut right = r.right() - 4.;
    let mut chip = |label: &str, width, color, active| {
        let button = egui::Button::new(mono_readout(label, color).size(11.5))
            .corner_radius(CornerRadius::ZERO)
            .fill(if active { BG_ACTIVE } else { BG_PANEL })
            .stroke((1., if active { color } else { BORDER_BEVEL_LIGHT }));
        let rect = Rect::from_min_size(pos2(right - width, r.top() + 4.), vec2(width, 22.));
        right -= width + 3.;
        let response = ui.place(rect, button);
        if response.hovered() {
            ui.painter()
                .rect_stroke(rect, CornerRadius::ZERO, (1., color), StrokeKind::Inside);
        }
        response.clicked()
    };
    let close = chip("CLOSE", 47., ACCENT_WARN_TOR, false);
    let toggle = chip(
        if docked { "FLOAT" } else { "DOCK" },
        43.,
        TEXT_PRIMARY,
        docked,
    );
    let fetch = chip("LIVE RAOB", 76., ACCENT_CYAN, false);
    for (kind, label) in PARCELS.into_iter().rev() {
        let active = state.selected_parcel == kind;
        if chip(
            label,
            if label == "ML100" { 47. } else { 36. },
            if active { PARCEL } else { TEXT_PRIMARY },
            active,
        ) {
            state.selected_parcel = kind;
        }
    }
    let meta = Rect::from_min_max(r.min + vec2(7., 1.), pos2(right - 4., r.bottom() - 1.));
    let coords = format!(
        "{:.2}{} {:.2}{} | {}",
        a.lat.abs(),
        if a.lat < 0. { "S" } else { "N" },
        a.lon.abs(),
        if a.lon < 0. { "W" } else { "E" },
        a.valid_utc
    );
    let source = format!("SHARPPYRS // {} {}", a.station_label, a.source_label);
    let p = ui.painter_at(meta);
    let size = (meta.width() / 38.).clamp(10.5, 13.);
    let info = text(
        &p,
        meta.right_center(),
        Align2::RIGHT_CENTER,
        format!("| {coords}"),
        size,
        ACCENT_AMBER,
    );
    let source_rect = Rect::from_min_max(
        meta.min,
        pos2((info.left() - 6.).max(meta.left()), meta.bottom()),
    );
    let name = text(
        &p.with_clip_rect(source_rect),
        meta.left_center(),
        Align2::LEFT_CENTER,
        &source,
        size,
        ACCENT_PHOSPHOR,
    );
    if name.width() > source_rect.width() {
        ui.interact(meta, ui.id().with("metadata"), Sense::hover())
            .on_hover_text(format!("{source} | {coords}"));
    }
    let event = if close {
        SharpUiAction::Close
    } else if fetch {
        SharpUiAction::FetchNearestRaob
    } else {
        SharpUiAction::None
    };
    (event, toggle)
}

fn panel(p: &Painter, r: Rect, title: &str, legend: &[(&str, Color32)]) {
    draw_bevel_rect(p, r, CRT, true);
    let head = Rect::from_min_size(r.min + vec2(1., 1.), vec2(r.width() - 2., 21.));
    p.rect_filled(head, CornerRadius::ZERO, BG_SURFACE);
    text(
        p,
        head.left_center() + vec2(6., 0.),
        Align2::LEFT_CENTER,
        title,
        11.5,
        TEXT_PRIMARY,
    );
    let mut at = head.right_center() - vec2(6., 0.);
    for &(label, color) in legend.iter().rev() {
        let rect = text(p, at, Align2::RIGHT_CENTER, label, 10.5, color);
        p.hline(rect.left() - 11. ..=rect.left() - 3., at.y, (2., color));
        at.x = rect.left() - 19.;
    }
}

fn visible_pressure(h: f32) -> bool {
    (100.0..=1050.0).contains(&h)
}

fn number(v: f32, digits: usize) -> String {
    if v.is_finite() && v.abs() < 1e6 {
        format!("{v:.digits$}")
    } else {
        "--".into()
    }
}

fn wind(u: f32, v: f32) -> Option<Vec2> {
    (u.abs() <= 1000. && v.abs() <= 1000.).then_some(vec2(u, -v))
}

fn level_wind(l: &SharpLevel) -> Option<Vec2> {
    wind(l.u_kt, l.v_kt)
}

// Profiles run from the surface upward. Never extrapolate missing boundaries.
fn at_height(levels: &[SharpLevel], z: f32) -> Option<SharpLevel> {
    if !z.is_finite() {
        return None;
    }
    let i = levels.partition_point(|l| l.z_agl_m < z);
    let b = levels.get(i)?;
    if b.z_agl_m == z {
        return Some(*b);
    }
    let a = levels.get(i.checked_sub(1)?)?;
    let f = (z - a.z_agl_m) / (b.z_agl_m - a.z_agl_m);
    Some(SharpLevel {
        z_agl_m: z,
        p_hpa: a.p_hpa * (b.p_hpa / a.p_hpa).powf(f),
        u_kt: egui::lerp(a.u_kt..=b.u_kt, f),
        v_kt: egui::lerp(a.v_kt..=b.v_kt, f),
        ..Default::default()
    })
}

fn env_temp(levels: &[SharpLevel], h: f32, virtual_t: bool) -> Option<f32> {
    let temp = |l: &SharpLevel| if virtual_t { l.tv_c } else { l.t_c };
    let i = levels.partition_point(|l| l.p_hpa > h);
    let b = levels.get(i)?;
    if b.p_hpa == h {
        return Some(temp(b));
    }
    let a = levels.get(i.checked_sub(1)?)?;
    let f = (h / a.p_hpa).ln() / (b.p_hpa / a.p_hpa).ln();
    Some(egui::lerp(temp(a)..=temp(b), f))
}

fn profile_line(
    p: &Painter,
    samples: impl Iterator<Item = Option<Pos2>>,
    stroke: Stroke,
    dash: bool,
) {
    let mut points = Vec::new();
    for sample in samples.chain([None]) {
        if let Some(pt) = sample {
            points.push(pt);
        } else if !points.is_empty() {
            if dash {
                dashed(p, &points, stroke, 5.);
            } else if points.len() > 1 {
                p.add(Shape::line(std::mem::take(&mut points), stroke));
            } else {
                p.circle_filled(points[0], stroke.width, stroke.color);
            }
            points.clear();
        }
    }
}

fn sample(s: Skew, pressure: f32, t: f32) -> Option<Pos2> {
    (visible_pressure(pressure) && t.abs() <= 200.).then(|| s.point(pressure, t))
}

// Split at each zero crossing so a fill never folds back across the parcel.
fn shade(p: &Painter, a: [Pos2; 2], b: [Pos2; 2], allow_cin: bool) {
    let d0 = a[1].x - a[0].x;
    let d1 = b[1].x - b[0].x;
    let paint = |points: Vec<Pos2>, d: f32| {
        let color = if d > 0. {
            Color32::from_rgba_unmultiplied(255, 105, 37, 35)
        } else if allow_cin && d < 0. {
            Color32::from_rgba_unmultiplied(42, 130, 255, 35)
        } else {
            return;
        };
        p.add(Shape::convex_polygon(points, color, Stroke::NONE));
    };
    if d0 * d1 < 0. {
        let cross = a[0].lerp(b[0], d0 / (d0 - d1));
        paint(vec![a[0], a[1], cross], d0);
        paint(vec![cross, b[1], b[0]], d1);
    } else {
        paint(vec![a[0], a[1], b[1], b[0]], d0 + d1);
    }
}

fn traces(p: &Painter, s: Skew, levels: &[SharpLevel], parcel: &SharpParcelTrace) {
    let grid = p.with_clip_rect(s.0);
    // Use virtual temperatures on both sides of the buoyancy integral.
    let virtual_t =
        !parcel.trace_tv_c.is_empty() && parcel.trace_tv_c.len() == parcel.trace_p_hpa.len();
    let temps = if virtual_t {
        &parcel.trace_tv_c
    } else {
        &parcel.trace_t_c
    };
    let ascent = parcel
        .trace_p_hpa
        .iter()
        .copied()
        .zip(temps.iter().copied());
    let mut prev = None;
    for (h, t) in ascent.clone() {
        let pair =
            env_temp(levels, h, virtual_t).and_then(|e| Some([sample(s, h, e)?, sample(s, h, t)?]));
        if let (Some(a), Some(b)) = (prev, pair)
            && (!visible_pressure(parcel.el_hpa) || h >= parcel.el_hpa)
        {
            shade(
                &grid,
                a,
                b,
                !visible_pressure(parcel.lfc_hpa) || h >= parcel.lfc_hpa,
            );
        }
        prev = pair;
    }
    for (field, color, width, dash) in [
        (
            (|l: &SharpLevel| l.tv_c) as fn(&SharpLevel) -> f32,
            VIRTUAL,
            1.2,
            true,
        ),
        (|l| l.tw_c, WET, 1.4, false),
        (|l| l.td_c, DEW, 2.2, false),
        (|l| l.t_c, TEMP, 2.2, false),
    ] {
        profile_line(
            &grid,
            levels.iter().map(|l| sample(s, l.p_hpa, field(l))),
            Stroke::new(width, color),
            dash,
        );
    }
    profile_line(
        &grid,
        ascent.map(|(h, t)| sample(s, h, t)),
        Stroke::new(1.6, PARCEL),
        true,
    );
}

fn boundaries(p: &Painter, s: Skew, a: &SharpSoundingAnalysis, parcel: &SharpParcelTrace) {
    let x = s.0.right();
    let h = &a.hodo;
    if visible_pressure(h.eil_top_hpa)
        && visible_pressure(h.eil_base_hpa)
        && h.eil_top_hpa < h.eil_base_hpa
    {
        let top = s.y(h.eil_top_hpa);
        let base = s.y(h.eil_base_hpa);
        p.add(Shape::line(
            vec![
                pos2(x - 49., top),
                pos2(x - 43., top),
                pos2(x - 43., base),
                pos2(x - 49., base),
            ],
            (1.5, ACCENT_CYAN),
        ));
        text(
            p,
            pos2(x - 47., (top + base) / 2.),
            Align2::RIGHT_CENTER,
            "EIL",
            11.,
            ACCENT_CYAN,
        );
    }
    let mut last = s.0.bottom() + 14.;
    for (label, h, c) in [
        ("LCL", parcel.lcl_hpa, DEW),
        ("LFC", parcel.lfc_hpa, PARCEL),
        ("EL", parcel.el_hpa, VIOLET),
    ] {
        if !visible_pressure(h) {
            continue;
        }
        let y = s.y(h);
        let center = y.min(last - 14.).max(s.0.top() + 6.);
        last = center;
        let rect = Rect::from_center_size(pos2(x - 23., center), vec2(23., 13.));
        p.line_segment([pos2(x, y), rect.right_center()], (1., c));
        p.rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
        text(p, rect.center(), Align2::CENTER_CENTER, label, 10.5, c);
    }
}

fn staff(p: &Painter, s: Skew, a: &SharpSoundingAnalysis) {
    let x = s.0.right() + 26.;
    p.vline(x, s.0.y_range(), (1., BORDER_SUBTLE));
    let mut last = f32::INFINITY;
    for l in &a.levels {
        if !visible_pressure(l.p_hpa) {
            continue;
        }
        let y = s.y(l.p_hpa);
        if (last - y).abs() >= 22.
            && let Some(v) = level_wind(l)
        {
            barb(p, pos2(x, y), v, a.lat < 0.);
            last = y;
        }
    }
    for km in [0, 1, 3, 6, 9, 12] {
        let level = if km == 0 {
            a.levels.first().copied()
        } else {
            at_height(&a.levels, km as f32 * 1000.)
        };
        if let Some(l) = level
            && visible_pressure(l.p_hpa)
        {
            let y = s.y(l.p_hpa);
            p.hline(x + 20. ..=x + 26., y, (1., TEXT_MUTED));
            let label = if km == 0 {
                "SFC".into()
            } else {
                km.to_string()
            };
            text(
                p,
                pos2(x + 48., y),
                Align2::RIGHT_CENTER,
                label,
                10.5,
                TEXT_PRIMARY,
            );
        }
    }
    text(
        p,
        pos2(x + 48., s.0.bottom() + 12.),
        Align2::RIGHT_CENTER,
        "km",
        10.5,
        TEXT_MUTED,
    );
}

fn draw_skew(
    p: &Painter,
    r: Rect,
    s: Skew,
    a: &SharpSoundingAnalysis,
    parcel: &SharpParcelTrace,
    probe: Option<&SharpLevel>,
) {
    panel(
        p,
        r,
        "SKEW-T LOG-P  hPa / °C",
        &[
            ("T", TEMP),
            ("Td", DEW),
            ("Tv", VIRTUAL),
            ("Tw", WET),
            ("PCL", PARCEL),
            ("kt", TEXT_PRIMARY),
        ],
    );
    s.mesh(p);
    traces(p, s, &a.levels, parcel);
    boundaries(p, s, a, parcel);
    staff(p, s, a);
    if a.levels.is_empty() {
        text(
            p,
            s.0.center(),
            Align2::CENTER_CENTER,
            "NO SOUNDING DATA",
            14.,
            ACCENT_AMBER,
        );
    }
    if let Some(l) = probe {
        let y = s.y(l.p_hpa);
        p.hline(s.0.x_range(), y, (1., TEXT_PRIMARY));
        if let Some(at) = sample(s, l.p_hpa, l.t_c) {
            let at = s.0.clamp(at);
            dashed(
                p,
                &[pos2(at.x, s.0.top()), pos2(at.x, s.0.bottom())],
                Stroke::new(1., TEXT_MUTED),
                4.,
            );
            p.circle(at, 4., TEMP, (1.5, TEXT_PRIMARY));
        }
        let box_r = Rect::from_min_size(
            s.0.min + vec2(3., 4.),
            vec2((s.0.width() - 6.).min(315.), 36.),
        );
        draw_bevel_rect(p, box_r, BG_PANEL, false);
        text(
            p,
            box_r.min + vec2(6., 3.),
            Align2::LEFT_TOP,
            format!(
                "P {} hPa  Z {} m  WIND {}°/{} kt",
                number(l.p_hpa, 1),
                number(l.z_agl_m, 0),
                number(l.wind_dir_deg, 0),
                number(l.wind_spd_kt, 1)
            ),
            11.,
            ACCENT_PHOSPHOR,
        );
        text(
            p,
            box_r.min + vec2(6., 18.),
            Align2::LEFT_TOP,
            format!(
                "T {}  Td {}  Tw {} °C  RH {}%",
                number(l.t_c, 1),
                number(l.td_c, 1),
                number(l.tw_c, 1),
                number(l.rh_pct, 1)
            ),
            11.,
            ACCENT_CYAN,
        );
    }
}

const BANDS: [(f32, Color32); 5] = [
    (1000., TEMP),
    (3000., DEW),
    (6000., GOLD),
    (9000., ACCENT_CYAN),
    (12000., VIOLET),
];

#[derive(Clone, Copy)]
struct Hodo {
    origin: Pos2,
    scale: f32,
}

impl Hodo {
    fn fit(r: Rect, winds: impl Iterator<Item = Vec2>) -> Self {
        // Include calm and storm motions, with a small bias toward calm.
        // The same scale on both axes preserves shear angles after resizing.
        let mut bounds = Rect::from_min_max(Pos2::ZERO, Pos2::ZERO);
        for v in winds {
            bounds.extend_with(v.to_pos2());
        }
        let center = bounds.center().to_vec2();
        let half = bounds.size() * 0.5 + center.abs() * 0.15;
        let scale = ((r.width() * 0.5 - 19.) / half.x.max(75.))
            .min((r.height() * 0.5 - 18.) / half.y.max(54.));
        Self {
            origin: r.center() - center * (0.85 * scale),
            scale,
        }
    }
    fn at(self, v: Vec2) -> Pos2 {
        self.origin + v * self.scale
    }

    fn axes(self, p: &Painter, r: Rect) {
        let o = self.origin;
        for kt in [20, 40, 60, 80] {
            let radius = kt as f32 * self.scale;
            p.circle_stroke(o, radius, (1., BORDER_SUBTLE));
            let side = if o.x < r.center().x { 1. } else { -1. };
            text(
                p,
                o + vec2(side * radius, -3.),
                Align2::CENTER_BOTTOM,
                kt,
                10.,
                TEXT_MUTED,
            );
        }
        p.hline(r.x_range(), o.y, (1., BORDER_BEVEL_LIGHT));
        p.vline(o.x, r.y_range(), (1., BORDER_BEVEL_LIGHT));
        for (label, at) in [
            ("N", pos2(o.x, r.top() + 8.)),
            ("S", pos2(o.x, r.bottom() - 8.)),
            ("W", pos2(r.left() + 7., o.y)),
            ("E", pos2(r.right() - 7., o.y)),
        ] {
            text(p, at, Align2::CENTER_CENTER, label, 11., TEXT_MUTED);
        }
    }
}

fn critical_arc(p: &Painter, sfc: Pos2, at500: Pos2, rm: Pos2) {
    let inflow = rm - sfc;
    let shear = at500 - sfc;
    if inflow.length() < 1. || shear.length() < 1. {
        return;
    }
    let angle = inflow.angle();
    let delta = shear.angle() - angle;
    let turn = delta.sin().atan2(delta.cos());
    let arc: Vec<_> = (0..=24)
        .map(|i| sfc + Vec2::angled(angle + turn * i as f32 / 24.) * 19.)
        .collect();
    for vector in [inflow, shear] {
        dashed(
            p,
            &[sfc, sfc + vector.normalized() * 23.],
            Stroke::new(1., TEXT_MUTED),
            3.,
        );
    }
    dashed(p, &arc, Stroke::new(1.2, ACCENT_AMBER), 3.);
}

fn hodo_label(p: &Painter, at: Pos2, label: &str, color: Color32, occupied: &mut Vec<Rect>) {
    let size = vec2(7. * label.len() as f32 + 2., 13.);
    let best = [
        (1., -1.),
        (-1., -1.),
        (1., 1.),
        (-1., 1.),
        (0., -1.),
        (0., 1.),
        (1., 0.),
        (-1., 0.),
    ]
    .into_iter()
    .map(|(x, y)| Rect::from_center_size(at + vec2(x, y) * (size * 0.5 + Vec2::splat(5.)), size))
    .filter(|r| p.clip_rect().contains_rect(*r))
    .min_by_key(|r| occupied.iter().filter(|prior| prior.intersects(*r)).count());
    if let Some(rect) = best {
        occupied.push(rect);
        p.rect_filled(rect, CornerRadius::ZERO, Color32::from_black_alpha(145));
        text(p, rect.center(), Align2::CENTER_CENTER, label, 10.5, color);
    }
}

fn hodograph(p: &Painter, r: Rect, a: &SharpSoundingAnalysis, probe: Option<&SharpLevel>) {
    panel(
        p,
        r,
        "HODOGRAPH  kt",
        &[
            ("0-1", TEMP),
            ("1-3", DEW),
            ("3-6", GOLD),
            ("6-9", ACCENT_CYAN),
            ("9-12", VIOLET),
        ],
    );
    let plot = Rect::from_min_max(r.min + vec2(2., 23.), r.max - vec2(2., 2.));
    let p = &p.with_clip_rect(plot);
    let h = &a.hodo;
    let rm = wind(h.bunkers_rm_u_kt, h.bunkers_rm_v_kt);
    let motions = [
        ("RM", rm, TEMP),
        (
            "LM",
            wind(h.bunkers_lm_u_kt, h.bunkers_lm_v_kt),
            Color32::from_rgb(85, 153, 255),
        ),
        (
            "MW",
            wind(h.mean_wind_0_6_u_kt, h.mean_wind_0_6_v_kt),
            TEXT_MUTED,
        ),
        ("CU", wind(h.corfidi_up_u_kt, h.corfidi_up_v_kt), WET),
        (
            "CD",
            wind(h.corfidi_dn_u_kt, h.corfidi_dn_v_kt),
            ACCENT_AMBER,
        ),
    ];
    let levels = &a.levels;
    let map = Hodo::fit(
        plot,
        levels
            .iter()
            .filter_map(level_wind)
            .chain(motions.iter().filter_map(|m| m.1)),
    );
    map.axes(p, plot);
    if levels.is_empty() {
        return;
    }
    let point_at = |z| {
        at_height(levels, z)
            .and_then(|l| level_wind(&l))
            .map(|v| map.at(v))
    };
    if let Some(rm) = rm.map(|v| map.at(v)) {
        if h.eil_top_m > h.eil_base_m
            && let (Some(base), Some(top)) = (point_at(h.eil_base_m), point_at(h.eil_top_m))
        {
            p.add(Shape::convex_polygon(
                vec![rm, base, top],
                Color32::from_rgba_unmultiplied(0, 229, 255, 22),
                Stroke::new(1., ACCENT_CYAN),
            ));
        }
        if let (Some(sfc), Some(half)) = (point_at(0.), point_at(500.)) {
            critical_arc(p, sfc, half, rm);
        }
    }
    for pair in levels.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let (Some(va), Some(vb)) = (level_wind(a), level_wind(b)) else {
            continue;
        };
        let dz = b.z_agl_m - a.z_agl_m;
        if !dz.is_finite() || dz <= 0. {
            continue;
        }
        let mut start = map.at(va);
        for (ceiling, color) in BANDS.into_iter().chain([(f32::INFINITY, TEXT_MUTED)]) {
            if ceiling <= a.z_agl_m {
                continue;
            }
            let t = ((ceiling - a.z_agl_m) / dz).min(1.);
            let end = map.at(va + (vb - va) * t);
            p.line_segment([start, end], (2.4, color));
            if ceiling >= b.z_agl_m {
                break;
            }
            start = end;
        }
    }
    let mut occupied: Vec<_> = motions
        .iter()
        .filter_map(|m| m.1)
        .map(|v| Rect::from_center_size(map.at(v), Vec2::splat(9.)))
        .collect();
    let heights = [0, 1, 2, 3, 6].map(|km| (km, point_at(km as f32 * 1000.)));
    occupied.extend(
        heights
            .iter()
            .filter_map(|(_, point)| *point)
            .map(|pt| Rect::from_center_size(pt, Vec2::splat(6.))),
    );
    for (name, v, color) in motions {
        let Some(v) = v else {
            continue;
        };
        let at = map.at(v);
        match name {
            "MW" => {
                p.rect_stroke(
                    Rect::from_center_size(at, Vec2::splat(8.)),
                    CornerRadius::ZERO,
                    (1.6, color),
                    StrokeKind::Middle,
                );
            }
            "CU" | "CD" => {
                let dy = if name == "CU" { -5. } else { 5. };
                p.add(Shape::closed_line(
                    vec![
                        at + vec2(0., dy),
                        at + vec2(-4., -dy * 0.6),
                        at + vec2(4., -dy * 0.6),
                    ],
                    (1.4, color),
                ));
            }
            _ => {
                p.circle_stroke(at, 5., (1.8, color));
            }
        }
        hodo_label(p, at, name, color, &mut occupied);
    }
    for (km, point) in heights {
        if let Some(at) = point {
            p.circle(at, 2.5, CRT, (1., TEXT_PRIMARY));
            hodo_label(p, at, &km.to_string(), TEXT_PRIMARY, &mut occupied);
        }
    }
    if let Some(v) = probe.and_then(level_wind) {
        let pt = map.at(v);
        p.circle_stroke(pt, 6., (1.8, TEXT_PRIMARY));
        p.circle_filled(pt, 2.5, ACCENT_CYAN);
    }
}

// Display thresholds affect ink only. Hazard classification comes from core.
fn ink(value: f32, amber: f32, alert: f32) -> Color32 {
    if !value.is_finite() {
        TEXT_MUTED
    } else if value >= alert {
        ACCENT_WARN_TOR
    } else if value >= amber {
        ACCENT_AMBER
    } else {
        ACCENT_PHOSPHOR
    }
}

fn matrix(p: &Painter, r: Rect, a: &SharpSoundingAnalysis, selected: SharpParcelKind) {
    draw_bevel_rect(p, r, CRT, true);
    let inner = r.shrink(2.);
    let (table, banner) = inner.split_top_bottom_at_y(inner.bottom() - 51.);
    let row = (table.height() - 7.) / 13.;
    let font = (row * 0.77).clamp(11., 13.);
    let col =
        |i: usize| table.left() + table.width() * [0.066, 0.205, 0.35, 0.49, 0.616, 0.75, 0.912][i];
    let row_rect = |i: usize| {
        Rect::from_min_size(
            table.min + vec2(0., row * i as f32),
            vec2(table.width(), row),
        )
    };
    p.rect_filled(row_rect(0), CornerRadius::ZERO, BG_SURFACE);
    for (i, name) in ["PCL", "CAPE", "CINH", "LCL", "LI", "LFC", "EL"]
        .iter()
        .enumerate()
    {
        text(
            p,
            pos2(col(i), row_rect(0).center().y),
            Align2::CENTER_CENTER,
            name,
            font,
            ACCENT_CYAN,
        );
    }
    let empty = a.levels.is_empty();
    for (i, (kind, _)) in PARCELS.into_iter().enumerate() {
        let parcel = a.parcel(kind);
        let active = kind == selected;
        let rect = row_rect(i + 1);
        if active || i % 2 == 1 {
            p.rect_filled(
                rect,
                CornerRadius::ZERO,
                if active { BG_ACTIVE } else { BG_FAINT },
            );
        }
        if active {
            p.vline(rect.left() + 1., rect.y_range(), (2., PARCEL));
        }
        let available = !empty
            && (parcel.start_p_hpa > 0. || !parcel.trace_p_hpa.is_empty() || parcel.cape_jkg > 0.);
        let cell = |i, v, digits, color| {
            let reading = if available {
                number(v, digits)
            } else {
                "--".to_string()
            };
            text(
                p,
                pos2(col(i), rect.center().y),
                Align2::CENTER_CENTER,
                reading,
                font,
                if available { color } else { TEXT_MUTED },
            );
        };
        text(
            p,
            pos2(col(0), rect.center().y),
            Align2::CENTER_CENTER,
            kind.short_code(),
            font,
            if active { PARCEL } else { TEXT_PRIMARY },
        );
        cell(1, parcel.cape_jkg, 0, ink(parcel.cape_jkg, 1500., 3500.));
        cell(2, parcel.cin_jkg, 0, ink(parcel.cin_jkg.abs(), 75., 200.));
        cell(3, parcel.lcl_m_agl, 0, TEXT_PRIMARY);
        cell(4, parcel.li_500_c, 1, ink(-parcel.li_500_c, 4., 8.));
        cell(5, parcel.lfc_m_agl, 0, TEXT_PRIMARY);
        cell(6, parcel.el_m_agl, 0, TEXT_PRIMARY);
    }

    let top = row_rect(4).bottom() + 4.;
    p.hline(table.x_range(), top - 2., (1., BORDER_BEVEL_LIGHT));
    p.vline(
        table.center().x,
        top..=table.bottom() - 3.,
        (1., BORDER_SUBTLE),
    );
    let parcel = a.parcel(selected);
    let h = &a.hodo;
    let left = [
        ("ECAPE", parcel.ecape_jkg, 0, " J/kg", 1000., 2500.),
        ("3CAPE", parcel.cape_0_3km_jkg, 0, " J/kg", 75., 150.),
        ("DCAPE", a.dcape_jkg, 0, " J/kg", 900., 1400.),
        ("PWAT", a.pwat_in, 2, " in", 1.5, 2.),
        ("LR 0-3", a.lr_0_3_ckm, 1, " °C/km", 7., 8.5),
        ("LR 7-5", a.lr_700_500_ckm, 1, " °C/km", 7., 8.),
        ("SHIP", a.ship, 2, "", 1., 2.),
        ("DCP", a.dcp, 2, "", 1., 3.),
    ];
    let right = [
        ("SRH 500m", h.srh_0_500m, 0, " m²/s²", 75., 150.),
        ("SRH 0-1", h.srh_0_1km, 0, " m²/s²", 150., 300.),
        ("SRH 0-3", h.srh_0_3km, 0, " m²/s²", 250., 450.),
        ("EFF SRH", h.srh_eff, 0, " m²/s²", 150., 300.),
        ("EBWD", h.ebwd_kt, 0, " kt", 35., 55.),
        ("STRMW%", h.streamwise_0_500m_pct, 0, "%", 75., 90.),
        ("CRIT°", h.critical_angle_deg, 0, "°", 0., 0.),
        ("STP-E / SCP", a.stp_eff, 1, "", 1., 4.),
    ];
    for (column, metrics) in [left, right].into_iter().enumerate() {
        let x = table.left() + column as f32 * table.width() * 0.5;
        for (i, (label, v, digits, unit, amber, alert)) in metrics.into_iter().enumerate() {
            let y = top + (i as f32 + 0.5) * row;
            let mut color = ink(v, amber, alert);
            let reading = if empty {
                color = TEXT_MUTED;
                "--".into()
            } else if label == "STP-E / SCP" {
                color = ink(v.max(a.scp / 3.), amber, alert);
                format!("{} / {}", number(v, 1), number(a.scp, 1))
            } else {
                if label == "CRIT°" {
                    color = ink(-(90. - v).abs(), -25., -10.);
                }
                format!("{}{unit}", number(v, digits))
            };
            text(
                p,
                pos2(x + 6., y),
                Align2::LEFT_CENTER,
                label,
                font,
                TEXT_MUTED,
            );
            text(
                p,
                pos2(x + table.width() * 0.5 - 6., y),
                Align2::RIGHT_CENTER,
                reading,
                font,
                color,
            );
        }
    }
    let [red, green, blue] = a.hazard.banner_rgb();
    let hazard = Color32::from_rgb(red, green, blue);
    draw_bevel_rect(p, banner, hazard, false);
    let title = format!("POSSIBLE HAZARD TYPE: {}", a.hazard.banner_label());
    let at = banner.center_top() + vec2(0., 12.);
    let size = (banner.width() / (title.len() as f32 * 0.65)).min(16.);
    // Offset the second strike by a physical pixel for a heavy fixed-width face.
    for dx in [0., p.pixels_per_point().recip()] {
        text(
            p,
            at + vec2(dx, 0.),
            Align2::CENTER_CENTER,
            &title,
            size,
            Color32::BLACK,
        );
    }
    let reason = Rect::from_min_max(banner.min + vec2(2., 23.), banner.max - vec2(2., 2.));
    p.rect_filled(reason, CornerRadius::ZERO, BG_PANEL);
    let mut job = egui::text::LayoutJob::simple(
        a.hazard_reason.clone(),
        FontId::monospace(10.5),
        TEXT_PRIMARY,
        reason.width() - 8.,
    );
    job.wrap.max_rows = 2;
    job.halign = egui::Align::Center;
    let galley = p.layout_job(job);
    p.with_clip_rect(reason).galley(
        reason.center() - vec2(0., galley.size().y * 0.5),
        galley,
        TEXT_PRIMARY,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, RawInput};
    use rs_core::{SharpHazardType, SharpHodographMetrics};

    fn supercell() -> SharpSoundingAnalysis {
        let levels: Vec<_> = [1000., 945., 890., 790., 700., 500., 320., 220., 100.]
            .into_iter()
            .zip([0., 500., 1000., 2000., 3000., 6000., 9000., 12000., 16000.])
            .enumerate()
            .map(|(i, (p, z))| {
                let t = 28. - z * 0.006;
                SharpLevel {
                    p_hpa: p,
                    z_agl_m: z,
                    t_c: t,
                    td_c: t - 6.,
                    tv_c: t + 1.,
                    tw_c: t - 3.,
                    rh_pct: 72.,
                    u_kt: i as f32 * 11. - 8.,
                    v_kt: [13., 24., 32., 36., 32., 23., 14., 8., 2.][i],
                    wind_dir_deg: 200.,
                    wind_spd_kt: 35.,
                    ..Default::default()
                }
            })
            .collect();
        let parcel = |kind, cape| SharpParcelTrace {
            kind,
            start_p_hpa: 1000.,
            cape_jkg: cape,
            cin_jkg: -35.,
            cape_0_3km_jkg: 182.,
            lcl_hpa: 925.,
            lcl_m_agl: 660.,
            lfc_hpa: 890.,
            lfc_m_agl: 1000.,
            el_hpa: 220.,
            el_m_agl: 12000.,
            ecape_jkg: cape * 0.75,
            li_500_c: -9.,
            trace_p_hpa: vec![1000., 945., 890., 800., 700., 500., 320., 220.],
            trace_t_c: vec![28., 23., 22., 20., 17., 0., -23., -44.],
            trace_tv_c: vec![29., 24., 23., 21., 18., 1., -22., -43.],
            ..Default::default()
        };
        SharpSoundingAnalysis {
            station_label: "KTLX".into(),
            source_label: "WRF-1KM".into(),
            valid_utc: "2027-01-01 21:00Z".into(),
            lat: 35.33,
            lon: -97.28,
            levels,
            sb_parcel: parcel(SharpParcelKind::Surface, 4600.),
            ml_parcel: parcel(SharpParcelKind::MixedLayer100hPa, 4200.),
            mu_parcel: parcel(SharpParcelKind::MostUnstable, 4800.),
            eff_parcel: parcel(SharpParcelKind::EffectiveInflow, 4400.),
            hodo: SharpHodographMetrics {
                bunkers_rm_u_kt: 24.,
                bunkers_rm_v_kt: 12.,
                bunkers_lm_u_kt: 18.,
                bunkers_lm_v_kt: 48.,
                mean_wind_0_6_u_kt: 21.,
                mean_wind_0_6_v_kt: 30.,
                corfidi_up_u_kt: -11.,
                corfidi_up_v_kt: 4.,
                corfidi_dn_u_kt: 37.,
                corfidi_dn_v_kt: 32.,
                eil_base_m: 0.,
                eil_top_m: 1750.,
                eil_base_hpa: 1000.,
                eil_top_hpa: 815.,
                critical_angle_deg: 90.,
                srh_eff: 485.,
                ebwd_kt: 62.,
                ..Default::default()
            },
            stp_eff: 7.4,
            scp: 20.,
            hazard: SharpHazardType::PdsTor,
            hazard_reason: "Strong low-level rotation".into(),
            ..Default::default()
        }
    }

    struct Screen {
        ctx: egui::Context,
        state: SharpUiState,
        open: bool,
        time: f64,
        action: SharpUiAction,
    }

    impl Screen {
        fn new() -> Self {
            let ctx = egui::Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            Self {
                ctx,
                state: SharpUiState::default(),
                open: true,
                time: 0.,
                action: SharpUiAction::None,
            }
        }

        fn frame(&mut self, a: &SharpSoundingAnalysis, events: Vec<Event>) -> FullOutput {
            self.time += 0.25;
            let raw = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 900.))),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            self.ctx.run_ui(raw, |ui| {
                self.action = draw_sharppyrs_window(ui.ctx(), &mut self.open, a, &mut self.state);
            })
        }

        fn render(&mut self, a: &SharpSoundingAnalysis) -> FullOutput {
            // First frame sizes the window, then let egui finish fading in.
            for _ in 0..2 {
                self.frame(a, vec![]);
            }
            let output = self.frame(a, vec![]);
            for label in [
                "SKEW-T LOG-P  hPa / °C",
                "HODOGRAPH  kt",
                "PCL",
                "CAPE",
                "CINH",
                "LCL",
                "LI",
                "LFC",
                "EL",
                "ML",
                "ECAPE",
                "3CAPE",
                "DCAPE",
                "PWAT",
                "LR 0-3",
                "LR 7-5",
                "SHIP",
                "DCP",
                "SRH 500m",
                "SRH 0-1",
                "SRH 0-3",
                "EFF SRH",
                "EBWD",
                "STRMW%",
                "CRIT°",
                "STP-E / SCP",
            ] {
                locate(&output, label);
            }
            locate(
                &output,
                &format!("POSSIBLE HAZARD TYPE: {}", a.hazard.banner_label()),
            );
            let rgb = a.hazard.banner_rgb();
            assert!(
                output
                    .shapes
                    .iter()
                    .any(|s| matches!(&s.shape,Shape::Rect(sh)
                if sh.fill == Color32::from_rgb(rgb[0],rgb[1],rgb[2]) && sh.rect.width()>320.))
            );
            let primitives = self
                .ctx
                .tessellate(output.shapes.clone(), output.pixels_per_point);
            assert!(!primitives.is_empty());
            for item in primitives {
                if let egui::epaint::Primitive::Mesh(mesh) = item.primitive {
                    assert!(mesh.is_valid() && mesh.vertices.iter().all(|v| v.pos.is_finite()));
                }
            }
            output
        }

        fn click(&mut self, a: &SharpSoundingAnalysis, label: &str) {
            let pos = locate(&self.frame(a, vec![]), label);
            for pressed in [true, false] {
                self.frame(
                    a,
                    vec![
                        Event::PointerMoved(pos),
                        Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: Default::default(),
                        },
                    ],
                );
            }
        }
    }

    fn locate(output: &FullOutput, label: &str) -> Pos2 {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Text(t) if t.galley.text() == label => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing {label}"))
    }

    #[test]
    fn supercell_renders_curves_buoyancy_and_all_hodograph_layers() {
        let a = supercell();
        let out = Screen::new().render(&a);
        for label in [
            "SHARPPYRS // KTLX WRF-1KM",
            "| 35.33N 97.28W | 2027-01-01 21:00Z",
            "RM",
            "LM",
            "MW",
            "CU",
            "CD",
            "EIL",
            "4600",
            "4200",
            "4800",
            "4400",
            "Strong low-level rotation",
        ] {
            locate(&out, label);
        }
        for (_, color) in BANDS {
            assert!(
                out.shapes
                    .iter()
                    .any(|s| matches!(&s.shape,Shape::LineSegment{stroke,..}
                if *stroke == Stroke::new(2.4,color)))
            );
        }
        for color in [
            Color32::from_rgba_unmultiplied(255, 105, 37, 35),
            Color32::from_rgba_unmultiplied(42, 130, 255, 35),
            Color32::from_rgba_unmultiplied(0, 229, 255, 22),
        ] {
            assert!(
                out.shapes
                    .iter()
                    .any(|s| matches!(&s.shape,Shape::Path(path) if path.fill == color)),
                "{color:?}"
            );
        }
    }

    #[test]
    fn empty_single_and_extreme_profiles_tessellate() {
        let mut screen = Screen::new();
        let mut a = SharpSoundingAnalysis::default();
        locate(&screen.render(&a), "NO SOUNDING DATA");
        a.levels.push(SharpLevel {
            p_hpa: 1000.,
            ..Default::default()
        });
        screen.render(&a);
        let mut a = supercell();
        a.levels[0].u_kt = -375.;
        a.levels[2].v_kt = 450.;
        a.levels[3].p_hpa = 0.;
        a.levels[4].t_c = f32::MAX;
        a.levels[5].td_c = f32::NAN;
        a.levels[6].u_kt = f32::INFINITY;
        a.levels[7].z_agl_m = f32::NAN;
        a.hodo.eil_top_m = f32::NAN;
        a.sb_parcel.trace_tv_c.truncate(1);
        a.sb_parcel.trace_t_c.truncate(4);
        a.sb_parcel.trace_p_hpa[2] = f32::NAN;
        a.sb_parcel.lcl_hpa = 891.;
        a.hazard_reason = "Long reason ".repeat(40);
        a.hazard = SharpHazardType::Svr;
        screen.render(&a);
    }

    #[test]
    fn parcel_buttons_live_request_and_close() {
        let mut screen = Screen::new();
        let a = supercell();
        screen.render(&a);
        for (kind, label) in PARCELS.into_iter().cycle().skip(1).take(4) {
            screen.click(&a, label);
            assert_eq!(screen.state.selected_parcel, kind);
            assert_eq!(screen.action, SharpUiAction::None);
            let out = screen.frame(&a, vec![]);
            locate(&out, &format!("{:.0} J/kg", a.parcel(kind).ecape_jkg));
        }
        screen.click(&a, "LIVE RAOB");
        assert_eq!(screen.action, SharpUiAction::FetchNearestRaob);
        assert!(screen.open);
        screen.frame(&a, vec![]);
        assert_eq!(screen.action, SharpUiAction::None);
        screen.click(&a, "CLOSE");
        assert!(!screen.open);
        assert_eq!(screen.action, SharpUiAction::Close);
        assert!(screen.frame(&a, vec![]).shapes.is_empty());
    }

    #[test]
    fn probe_links_skew_and_hodograph_and_clears_on_exit() {
        let mut screen = Screen::new();
        let a = supercell();
        let out = screen.render(&a);
        let at = locate(&out, "700") + vec2(105., 0.);
        let out = screen.frame(&a, vec![Event::PointerMoved(at)]);
        assert_eq!(screen.state.hover_level_idx, Some(4));
        locate(&out, "P 700.0 hPa  Z 3000 m  WIND 200°/35.0 kt");
        locate(&out, "T 10.0  Td 4.0  Tw 7.0 °C  RH 72.0%");
        assert!(out.shapes.iter().any(|s|matches!(&s.shape,Shape::Circle(c) if c.radius == 6. && c.stroke.color == TEXT_PRIMARY)));
        screen.frame(&a, vec![Event::PointerGone]);
        assert_eq!(screen.state.hover_level_idx, None);
    }

    #[test]
    fn dock_and_release_keep_controls_operable() {
        let mut screen = Screen::new();
        let a = supercell();
        let out = screen.render(&a);
        let original = locate(&out, "CLOSE");
        screen.click(&a, "DOCK");
        let out = screen.render(&a);
        assert!(locate(&out, "CLOSE").x > original.x + 200.);
        screen.click(&a, "FLOAT");
        locate(&screen.render(&a), "DOCK");
        screen.click(&a, "LIVE RAOB");
        assert_eq!(screen.action, SharpUiAction::FetchNearestRaob);
    }

    #[test]
    fn wind_barbs_distinguish_calm_half_full_and_pennant() {
        let ctx = egui::Context::default();
        for (speed, lines, flags) in [
            (0., 0, 0),
            (5., 2, 0),
            (10., 2, 0),
            (50., 1, 1),
            (65., 3, 1),
        ] {
            let out = ctx.run_ui(RawInput::default(), |ui| {
                barb(ui.painter(), pos2(50., 50.), vec2(speed, 0.), false);
            });
            let lengths: Vec<_> = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::LineSegment { points, .. } => Some(points[0].distance(points[1])),
                    _ => None,
                })
                .collect();
            assert_eq!(lengths.len(), lines);
            assert_eq!(
                out.shapes
                    .iter()
                    .filter(|s| matches!(&s.shape,Shape::Path(path) if path.closed))
                    .count(),
                flags
            );
            if speed == 5. {
                assert!(lengths[1] < 5.);
            }
            if speed == 10. {
                assert!(lengths[1] > 8.);
            }
            if speed == 0. {
                assert!(
                    out.shapes
                        .iter()
                        .any(|s| matches!(s.shape, Shape::Circle(_)))
                );
            }
        }
    }

    #[test]
    fn coordinate_scales_and_interpolated_heights() {
        let r = Rect::from_min_size(pos2(20., 10.), vec2(900., 400.));
        let skew = Skew(r);
        assert_eq!(skew.point(1050., -40.), r.left_bottom());
        assert_eq!(skew.point(1050., 50.), r.right_bottom());
        assert!((skew.point(100., -40.).x - 848.).abs() < 0.001);
        assert!((skew.y(105000_f32.sqrt()) - r.center().y).abs() < 0.001);
        let winds = [vec2(-385., 20.), vec2(50., 310.), vec2(150., -270.)];
        let hodo = Hodo::fit(r, winds.into_iter());
        assert!(winds.iter().all(|v| r.contains(hodo.at(*v))));
        let a = supercell();
        let l = at_height(&a.levels, 750.).unwrap();
        assert_eq!(l.u_kt, 8.5);
        assert!((l.p_hpa - (945_f32 * 890.).sqrt()).abs() < 0.01);
    }
}
