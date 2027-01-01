//! Native sounding workstation. All coordinates are in egui points except
//! where pressure (hPa), temperature (C) or height (m AGL) is indicated.
use crate::theme::{
    ACCENT_AMBER, ACCENT_CRIMSON, ACCENT_CYAN, ACCENT_EMERALD, ACCENT_VIOLET, GLASS_ELEVATED,
    GLASS_RIM, GLASS_SPECULAR, RADIUS_CARD, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_kit;
use egui::{
    Align2, Color32, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2, pos2,
    vec2,
};
use rs_core::{
    SharpHazardType, SharpHodographMetrics, SharpLevel, SharpParcelKind, SharpParcelTrace,
    SharpSoundingAnalysis,
};
use std::sync::LazyLock;

const PLOT_BG: Color32 = Color32::from_rgb(5, 8, 15);
const PLOT_RADIUS: f32 = 8.;
const GRID: Color32 = Color32::from_rgba_unmultiplied_const(148, 163, 184, 22);
const STRIPE: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 6);
const TEMP: Color32 = ACCENT_CRIMSON;
const DEW: Color32 = ACCENT_EMERALD;
const VIRTUAL: Color32 = Color32::from_rgb(251, 137, 154);
const WET: Color32 = ACCENT_CYAN;
const PARCEL: Color32 = ACCENT_AMBER;
const MIXING_RATIOS: [f32; 6] = [2., 4., 8., 12., 16., 20.];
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

// The thermodynamic grid is independent of station, probe, and window size.
// Integrate once in unit coordinates and project into the current plot on resize.
struct SkewGrid {
    dry: Vec<Vec<Pos2>>,
    moist: Vec<Vec<Pos2>>,
    mixing: Vec<Vec<Pos2>>,
}

static SKEW_GRID: LazyLock<SkewGrid> = LazyLock::new(|| {
    let skew = Skew(Rect::from_min_size(Pos2::ZERO, Vec2::splat(1.)));
    let pressures: [f32; 81] = std::array::from_fn(|i| 1050.0 * 10.5_f32.powf(-(i as f32) / 80.0));
    let dry = (230..=460)
        .step_by(10)
        .map(|theta| {
            pressures
                .iter()
                .map(|&h| skew.point(h, theta as f32 * (h / 1000.).powf(0.2857) - 273.15))
                .collect()
        })
        .collect();
    let moist = (-10..=40)
        .step_by(5)
        .map(|base| {
            let mut t = base as f32 + 273.15;
            let mut line = Vec::with_capacity(pressures.len());
            line.push(skew.point(pressures[0], base as f32));
            for pair in pressures.windows(2) {
                let dl = (pair[1] / pair[0]).ln();
                let mid = t + 0.5 * dl * moist_slope(pair[0], t);
                t += dl * moist_slope((pair[0] * pair[1]).sqrt(), mid);
                line.push(skew.point(pair[1], t - 273.15));
            }
            line
        })
        .collect();
    let mixing = MIXING_RATIOS
        .into_iter()
        .map(|w| {
            pressures
                .iter()
                .copied()
                .take_while(|&h| h > 600.)
                .chain([600.])
                .map(|h| skew.mixing_point(h, w))
                .collect()
        })
        .collect();
    SkewGrid { dry, moist, mixing }
});

impl Skew {
    fn y(self, pressure: f32) -> f32 {
        self.0.top() + self.0.height() * (pressure / 100.0).ln() / 10.5_f32.ln()
    }

    fn point(self, pressure: f32, temp: f32) -> Pos2 {
        let y = self.y(pressure);
        let x = (temp + 40.0) / 90.0 + 0.92 * (self.0.bottom() - y) / self.0.height();
        pos2(self.0.left() + self.0.width() * x, y)
    }

    fn mixing_point(self, h: f32, w: f32) -> Pos2 {
        let log_e = (h * w / (622. + w) / 6.112).ln();
        self.point(h, 243.5 * log_e / (17.67 - log_e))
    }

    fn mesh(self, p: &Painter) {
        let r = self.0;
        let grid = p.with_clip_rect(r);
        // The hail growth zone follows the -30 and -10 °C isotherms.
        grid.add(Shape::convex_polygon(
            vec![
                self.point(1050., -30.),
                self.point(100., -30.),
                self.point(100., -10.),
                self.point(1050., -10.),
            ],
            ACCENT_VIOLET.gamma_multiply(0.085),
            Stroke::NONE,
        ));
        let project = |pt: &Pos2| r.min + pt.to_vec2() * r.size();
        for curve in &SKEW_GRID.dry {
            grid.line(
                curve.iter().map(project).collect(),
                (0.8, ACCENT_AMBER.gamma_multiply(0.13)),
            );
        }
        let mut line = Vec::new();
        let mut dashes = Vec::new();
        for (curves, stroke, dash) in [
            (
                &SKEW_GRID.moist,
                Stroke::new(0.85, ACCENT_CYAN.gamma_multiply(0.21)),
                4.,
            ),
            (
                &SKEW_GRID.mixing,
                Stroke::new(1., DEW.gamma_multiply(0.45)),
                2.5,
            ),
        ] {
            for curve in curves {
                line.clear();
                line.extend(curve.iter().map(project));
                Shape::dashed_line_many(&line, stroke, dash, dash * 0.65, &mut dashes);
            }
        }
        grid.extend(dashes);
        for h in [100, 200, 300, 400, 500, 600, 700, 800, 850, 900, 1000] {
            let y = self.y(h as f32);
            let major = matches!(h, 200 | 300 | 500 | 700 | 850 | 1000);
            let color = if major { GLASS_RIM } else { GRID };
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
            let stroke = if t == 0 {
                Stroke::new(1.25, ACCENT_CYAN)
            } else {
                Stroke::new(1., GRID)
            };
            grid.line_segment([bottom, self.point(100., t as f32)], stroke);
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
        p.rect_stroke(r, PLOT_RADIUS, (1., GLASS_RIM), StrokeKind::Inside);
    }

    // Slide captions along their curves when a level pill covers the 600 hPa end.
    fn mixing_labels(self, p: &Painter, mut occupied: Vec<Rect>) {
        for w in MIXING_RATIOS {
            let label = p.layout_no_wrap(w.to_string(), FontId::monospace(9.), DEW);
            for h in (600..=950).step_by(25) {
                let at = self.mixing_point(h as f32, w);
                let rect = Align2::CENTER_BOTTOM.anchor_size(at, label.size());
                if self.0.contains_rect(rect) && !occupied.iter().any(|r| r.intersects(rect)) {
                    occupied.push(rect.expand(1.));
                    p.galley(rect.min, label, DEW);
                    break;
                }
            }
        }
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
    if !origin.is_finite() || wind.abs().max_elem() > 1000. || !wind.is_finite() {
        return;
    }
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
    let frame = ui_kit::glass_frame(RADIUS_CARD, true);
    let margins = frame.total_margin().sum();
    let min_size = vec2(760., 540.) - margins;
    let mut window = egui::Window::new("SHARPPYRS")
        .id(id)
        .title_bar(false)
        .collapsible(false)
        .resizable(true)
        .default_size(vec2(920., 660.) - margins)
        .min_size(min_size)
        .frame(frame);
    if docked {
        window = window.anchor(Align2::RIGHT_TOP, Vec2::ZERO);
    }
    let mut action = SharpUiAction::None;
    window.show(ctx, |ui| {
        let size = ui.available_size().max(min_size);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let (header, mut body) = rect.split_top_bottom_at_y(rect.top() + 44.);
        let (event, toggle) = controls(ui, header, analysis, ui_state, docked);
        if toggle {
            ctx.data_mut(|data| data.insert_temp(dock_id, !docked));
            ctx.request_repaint();
        }
        action = event;
        body.min.y += 8.;
        if analysis.levels.is_empty() {
            if empty_sounding(ui, body) && action == SharpUiAction::None {
                action = SharpUiAction::FetchNearestRaob;
            }
            return;
        }
        let (mut left, right) = body.split_left_right_at_x(body.left() + body.width() * 0.54);
        left.max.x -= 8.;
        let (mut top, bottom) =
            right.split_top_bottom_at_y(right.bottom() - (body.height() * 0.49).max(268.));
        top.max.y -= 8.;
        // Paint before clipping to each card so the shadows extend into the gutters.
        for card in [left, top, bottom] {
            ui_kit::paint_glass_panel(ui.painter(), card, RADIUS_CARD, false);
        }
        let parcel = analysis.parcel(ui_state.selected_parcel);
        let skew = Skew(Rect::from_min_max(
            left.min + vec2(43., 52.),
            left.max - vec2(85., 30.),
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
        matrix(ui, bottom, analysis, ui_state.selected_parcel);
    });
    if action == SharpUiAction::Close {
        *open = false;
    }
    action
}

fn empty_sounding(ui: &mut egui::Ui, body: Rect) -> bool {
    let card = Rect::from_center_size(body.center(), vec2(548., 218.));
    let p = ui.painter_at(body);
    ui_kit::paint_glass_panel(&p, card, 18., true);
    let center = card.center();
    // A radiosonde above the call to action.
    let balloon = center - vec2(0., 70.);
    p.circle_filled(balloon, 22., ACCENT_CYAN.gamma_multiply(0.07));
    let rim = Stroke::new(1.5, ACCENT_CYAN);
    p.circle(
        balloon - vec2(0., 4.),
        9.,
        ACCENT_CYAN.gamma_multiply(0.16),
        rim,
    );
    p.vline(balloon.x, balloon.y + 5. ..=balloon.y + 11., rim);
    p.rect_filled(
        Rect::from_center_size(balloon + vec2(0., 13.), vec2(6., 4.)),
        1.,
        ACCENT_CYAN,
    );
    p.text(
        center - vec2(0., 20.),
        Align2::CENTER_CENTER,
        "No Sounding Levels Loaded",
        FontId::proportional(21.),
        TEXT_PRIMARY,
    );
    p.text(
        center + vec2(0., 10.),
        Align2::CENTER_CENTER,
        "Fetch nearest live NWS RAOB or click any point on an ArWen simulation",
        FontId::proportional(14.),
        TEXT_SECONDARY,
    );
    let button = Rect::from_center_size(center + vec2(0., 62.), vec2(208., 38.));
    for (spread, alpha) in [(7., 0.05), (3., 0.12)] {
        p.rect_filled(
            button.expand(spread),
            19. + spread,
            ACCENT_CYAN.gamma_multiply(alpha),
        );
    }
    ui.put(
        button,
        egui::Button::new(
            egui::RichText::new("Fetch Live NWS RAOB")
                .size(15.)
                .strong()
                .color(PLOT_BG),
        )
        .fill(ACCENT_CYAN)
        .corner_radius(19.)
        .min_size(button.size()),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
    .clicked()
}

fn controls(
    ui: &mut egui::Ui,
    r: Rect,
    a: &SharpSoundingAnalysis,
    state: &mut SharpUiState,
    docked: bool,
) -> (SharpUiAction, bool) {
    ui_kit::paint_glass_panel(ui.painter(), r, RADIUS_CARD, true);
    let mut bar = ui.new_child(
        egui::UiBuilder::new()
            .id_salt("sounding_controls")
            .max_rect(r.shrink2(vec2(10., 0.)))
            .layout(egui::Layout::right_to_left(egui::Align::Center)),
    );
    bar.spacing_mut().item_spacing.x = 6.;
    let close = ui_kit::pill_button(&mut bar, "CLOSE", false, ACCENT_CRIMSON).clicked();
    let toggle = ui_kit::pill_button(
        &mut bar,
        if docked { "FLOAT" } else { "DOCK" },
        docked,
        ACCENT_CYAN,
    )
    .clicked();
    if a.levels.is_empty() {
        text(
            ui.painter(),
            r.left_center() + vec2(14., 0.),
            Align2::LEFT_CENTER,
            "SHARPPYRS // SOUNDING STUDIO",
            13.,
            TEXT_PRIMARY,
        );
        return (
            if close {
                SharpUiAction::Close
            } else {
                SharpUiAction::None
            },
            toggle,
        );
    }
    let fetch = ui_kit::pill_button(&mut bar, "LIVE RAOB", false, ACCENT_EMERALD).clicked();
    bar.add_space(8.);
    for (kind, label) in PARCELS.into_iter().rev() {
        if ui_kit::pill_button(&mut bar, label, state.selected_parcel == kind, PARCEL).clicked() {
            state.selected_parcel = kind;
        }
    }
    let meta = bar.available_rect_before_wrap().shrink2(vec2(4., 0.));
    let coords = if (-90.0..=90.0).contains(&a.lat) && (-180.0..=180.0).contains(&a.lon) {
        format!(
            "| {:.2}{} {:.2}{} | {}",
            a.lat.abs(),
            if a.lat < 0. { "S" } else { "N" },
            a.lon.abs(),
            if a.lon < 0. { "W" } else { "E" },
            a.valid_utc
        )
    } else {
        format!("| {}", a.valid_utc)
    };
    let source = format!("SHARPPYRS // {} {}", a.station_label, a.source_label);
    let p = ui.painter_at(meta);
    let name = text(
        &p,
        meta.left_center() - vec2(0., 8.),
        Align2::LEFT_CENTER,
        &source,
        13.,
        TEXT_PRIMARY,
    );
    let info = text(
        &p,
        meta.left_center() + vec2(0., 8.),
        Align2::LEFT_CENTER,
        &coords,
        11.,
        ACCENT_CYAN,
    );
    if name.width().max(info.width()) > meta.width() {
        ui.interact(meta, ui.id().with("metadata"), Sense::hover())
            .on_hover_ui(|ui| {
                ui.label(format!("{source} {coords}"));
            });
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

fn panel(p: &Painter, r: Rect, title: &str, legend: &[(&str, Color32)]) -> Rect {
    let (head, plot) = r.shrink(6.).split_top_bottom_at_y(r.top() + 30.);
    let center = r.top() + 15.;
    text(
        p,
        pos2(head.left() + 6., center),
        Align2::LEFT_CENTER,
        title,
        11.5,
        TEXT_PRIMARY,
    );
    let mut at = pos2(head.right() - 6., center);
    for &(label, color) in legend.iter().rev() {
        let rect = text(p, at, Align2::RIGHT_CENTER, label, 10.5, color);
        p.rect_filled(
            Rect::from_center_size(pos2(rect.left() - 7., at.y), vec2(8., 3.)),
            1.5,
            color,
        );
        at.x = rect.left() - 19.;
    }
    let px = p.pixels_per_point().recip();
    p.rect(
        plot,
        PLOT_RADIUS,
        PLOT_BG,
        (px, GLASS_RIM),
        StrokeKind::Inside,
    );
    p.hline(
        plot.left() + PLOT_RADIUS..=plot.right() - PLOT_RADIUS,
        plot.top() + px * 0.5,
        (px, GLASS_SPECULAR),
    );
    plot.shrink(4.)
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
    let dz = b.z_agl_m - a.z_agl_m;
    if !dz.is_finite() || dz <= 0. || !(a.z_agl_m..=b.z_agl_m).contains(&z) {
        return None;
    }
    let f = (z - a.z_agl_m) / dz;
    // Missing pressure must not erase an otherwise valid wind, or vice versa.
    let pressure = if a.p_hpa.is_finite() && b.p_hpa.is_finite() && a.p_hpa > 0. && b.p_hpa > 0. {
        a.p_hpa * (b.p_hpa / a.p_hpa).powf(f)
    } else {
        f32::NAN
    };
    let wind = match (level_wind(a), level_wind(b)) {
        (Some(u), Some(v)) => u + (v - u) * f,
        _ => Vec2::splat(f32::NAN),
    };
    Some(SharpLevel {
        z_agl_m: z,
        p_hpa: pressure,
        u_kt: wind.x,
        v_kt: -wind.y,
        ..Default::default()
    })
}

fn env_temp(levels: &[SharpLevel], h: f32, virtual_t: bool) -> Option<f32> {
    if !visible_pressure(h) {
        return None;
    }
    let temp = |l: &SharpLevel| {
        let t = if virtual_t { l.tv_c } else { l.t_c };
        (t.abs() <= 200.).then_some(t)
    };
    let i = levels.partition_point(|l| l.p_hpa > h);
    let b = levels.get(i)?;
    if b.p_hpa == h {
        return temp(b);
    }
    let a = levels.get(i.checked_sub(1)?)?;
    if !a.p_hpa.is_finite() || b.p_hpa <= 0. || !(b.p_hpa..a.p_hpa).contains(&h) {
        return None;
    }
    let f = (h / a.p_hpa).ln() / (b.p_hpa / a.p_hpa).ln();
    Some(egui::lerp(temp(a)?..=temp(b)?, f))
}

// Two translucent shoulders leave a narrow, saturated core at any zoom.
fn halo(stroke: Stroke) -> [Stroke; 2] {
    [(6., 0.055), (2.5, 0.14)].map(|(extra, opacity)| {
        Stroke::new(stroke.width + extra, stroke.color.gamma_multiply(opacity))
    })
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
            continue;
        }
        if points.len() == 1 {
            p.circle_filled(points[0], stroke.width, stroke.color);
        } else if points.len() > 1 {
            let glows = halo(stroke).into_iter().filter(|_| stroke.color != VIRTUAL);
            for layer in glows.chain([stroke]) {
                if dash {
                    dashed(p, &points, layer, 5.);
                } else {
                    p.add(Shape::line(points.clone(), layer));
                }
            }
        }
        points.clear();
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

fn boundaries(
    p: &Painter,
    s: Skew,
    a: &SharpSoundingAnalysis,
    parcel: &SharpParcelTrace,
    probing: bool,
) -> Vec<Rect> {
    let x = s.0.right();
    // The engine also uses zero when a warm profile never reaches freezing.
    let freeze = a.freezing_level_m;
    let freeze_hpa = at_height(&a.levels, freeze)
        .filter(|_| freeze > 0. || a.levels.first().is_some_and(|l| l.t_c <= 0.))
        .map_or(f32::NAN, |l| l.p_hpa);
    let mut levels = [
        ("EL", parcel.el_hpa, parcel.el_m_agl, ACCENT_VIOLET),
        ("0C FRZ", freeze_hpa, freeze, ACCENT_CYAN),
        ("LFC", parcel.lfc_hpa, parcel.lfc_m_agl, PARCEL),
        ("LCL", parcel.lcl_hpa, parcel.lcl_m_agl, DEW),
    ];
    levels.sort_by(|a, b| a.1.total_cmp(&b.1));
    let visible = levels
        .into_iter()
        .filter(|&(_, h, _, _)| visible_pressure(h));
    let size = vec2(92., 16.);
    let step = size.y + 2.;
    let top = s.0.top() + if probing { 56. } else { 2. };
    let mut next = top + size.y * 0.5;
    let mut occupied = Vec::with_capacity(levels.len() + 1 + MIXING_RATIOS.len());
    // Reserve enough space below each pill for every remaining level, including
    // ties at the surface. The tick stays at the original log pressure.
    let count = visible.clone().count();
    for (i, (name, pressure, height, color)) in visible.enumerate() {
        let y = s.y(pressure);
        let limit = s.0.bottom() - 2. - size.y * 0.5 - (count - i - 1) as f32 * step;
        let center = y.min(limit).max(next);
        next = center + step;
        let rect = Align2::RIGHT_CENTER.anchor_size(pos2(x - 14., center), size);
        occupied.push(rect.expand(1.));
        p.hline(x - 5. ..=x, y, (1.5, color));
        p.line_segment([pos2(x - 5., y), rect.right_center()], (1., color));
        p.rect_filled(rect.expand(1.), 9., PLOT_BG);
        p.rect(
            rect,
            8.,
            GLASS_ELEVATED,
            (p.pixels_per_point().recip(), color.gamma_multiply(0.55)),
            StrokeKind::Inside,
        );
        text(
            p,
            rect.left_center() + vec2(6., 0.),
            Align2::LEFT_CENTER,
            name,
            10.,
            color,
        );
        text(
            p,
            rect.right_center() - vec2(6., 0.),
            Align2::RIGHT_CENTER,
            format!("{} m", number(height, 0)),
            10.,
            TEXT_PRIMARY,
        );
    }

    let h = &a.hodo;
    if visible_pressure(h.eil_top_hpa)
        && visible_pressure(h.eil_base_hpa)
        && h.eil_top_hpa < h.eil_base_hpa
    {
        let upper = s.y(h.eil_top_hpa);
        let base = s.y(h.eil_base_hpa);
        let bracket = x - 14. - size.x - 6.;
        p.add(Shape::line(
            vec![
                pos2(bracket - 6., upper),
                pos2(bracket, upper),
                pos2(bracket, base),
                pos2(bracket - 6., base),
            ],
            (1.5, ACCENT_CYAN),
        ));
        let label = text(
            p,
            pos2(
                bracket - 5.,
                ((upper + base) / 2.).clamp(top + 7., s.0.bottom() - 8.),
            ),
            Align2::RIGHT_CENTER,
            "EIL",
            11.,
            ACCENT_CYAN,
        );
        occupied.push(label.expand(1.));
    }
    occupied
}

fn staff(p: &Painter, s: Skew, a: &SharpSoundingAnalysis) {
    let x = s.0.right() + 26.;
    p.vline(x, s.0.y_range(), (1., GLASS_RIM));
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
    staff(p, s, a);
    if let Some(l) = probe {
        let y = s.y(l.p_hpa);
        p.hline(s.0.x_range(), y, (1., TEXT_PRIMARY.gamma_multiply(0.55)));
        if let Some(at) = sample(s, l.p_hpa, l.t_c) {
            let at = s.0.clamp(at);
            dashed(
                p,
                &[pos2(at.x, s.0.top()), pos2(at.x, s.0.bottom())],
                Stroke::new(1., TEXT_MUTED),
                4.,
            );
            p.circle_filled(at, 8., TEMP.gamma_multiply(0.22));
            p.circle(at, 4., TEMP, (1.5, TEXT_PRIMARY));
        }
        let box_r = Rect::from_min_size(
            s.0.min + vec2(8., 8.),
            vec2((s.0.width() - 16.).min(315.), 44.),
        );
        ui_kit::paint_glass_panel(p, box_r, RADIUS_CARD, true);
        let p = &p.with_clip_rect(box_r.shrink(4.));
        let size = ((box_r.width() - 20.) / 24.).min(11.);
        text(
            p,
            box_r.left_center() + vec2(10., -8.),
            Align2::LEFT_CENTER,
            format!(
                "P {} hPa  Z {} m  WIND {}°/{} kt",
                number(l.p_hpa, 1),
                number(l.z_agl_m, 0),
                number(l.wind_dir_deg, 0),
                number(l.wind_spd_kt, 1)
            ),
            size,
            TEXT_PRIMARY,
        );
        text(
            p,
            box_r.left_center() + vec2(10., 8.),
            Align2::LEFT_CENTER,
            format!(
                "T {}  Td {}  Tw {} °C  RH {}%",
                number(l.t_c, 1),
                number(l.td_c, 1),
                number(l.tw_c, 1),
                number(l.rh_pct, 1)
            ),
            size,
            ACCENT_CYAN,
        );
    }
    let occupied = boundaries(p, s, a, parcel, probe.is_some());
    s.mixing_labels(p, occupied);
}

const BANDS: [(f32, Color32); 5] = [
    (1000., TEMP),
    (3000., DEW),
    (6000., ACCENT_AMBER),
    (9000., ACCENT_CYAN),
    (12000., ACCENT_VIOLET),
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

    fn badge_rect(self, plot: Rect, winds: &[Rect]) -> Rect {
        // Prefer clear wind data, then preserve the compass and ring labels.
        [
            Align2::LEFT_TOP,
            Align2::RIGHT_TOP,
            Align2::LEFT_BOTTOM,
            Align2::RIGHT_BOTTOM,
        ]
        .into_iter()
        .map(|corner| corner.align_size_within_rect(vec2(116., 50.), plot.shrink(3.)))
        .min_by_key(|r| {
            let pad = r.expand(7.);
            let hits = winds.iter().filter(|pt| pad.intersects(**pt)).count();
            let crosses_axis =
                pad.x_range().contains(self.origin.x) || pad.y_range().contains(self.origin.y);
            (hits, crosses_axis)
        })
        .unwrap()
    }

    fn axes(self, p: &Painter, r: Rect) {
        let o = self.origin;
        for kt in [20, 40, 60, 80] {
            let radius = kt as f32 * self.scale;
            p.circle_stroke(o, radius, (3., ACCENT_CYAN.gamma_multiply(0.025)));
            p.circle_stroke(o, radius, (1., TEXT_MUTED.gamma_multiply(0.24)));
        }
        p.hline(r.x_range(), o.y, (1., GLASS_SPECULAR));
        p.vline(o.x, r.y_range(), (1., GLASS_SPECULAR));
    }

    fn axis_labels(self, p: &Painter, r: Rect, reserved: &mut Vec<Rect>) {
        let o = self.origin;
        let mut caption = |at, label: &str, size| {
            let galley = p.layout_no_wrap(label.into(), FontId::monospace(size), TEXT_MUTED);
            let rect = Rect::from_center_size(at, galley.size());
            if r.contains_rect(rect) && !reserved.iter().any(|prior| prior.intersects(rect)) {
                reserved.push(rect.expand(1.));
                p.galley(rect.min, galley, TEXT_MUTED);
            }
        };
        for (label, at) in [
            ("N", pos2(o.x, r.top() + 8.)),
            ("S", pos2(o.x, r.bottom() - 8.)),
            ("W", pos2(r.left() + 7., o.y)),
            ("E", pos2(r.right() - 7., o.y)),
        ] {
            caption(at, label, 11.);
        }
        let side = if o.x < r.center().x { 1. } else { -1. };
        let label_y = if o.y > r.center().y { 10. } else { -10. };
        for kt in [20, 40, 60, 80] {
            if self.scale * 20. < 15. && kt % 40 != 0 {
                continue;
            }
            let radius = kt as f32 * self.scale;
            caption(o + vec2(side * radius, label_y), &kt.to_string(), 10.);
        }
    }
}

fn critical_color(degrees: f32) -> Color32 {
    if (80. ..=100.).contains(&degrees) {
        ACCENT_EMERALD
    } else if (70. ..=110.).contains(&degrees) {
        ACCENT_AMBER
    } else {
        TEXT_SECONDARY
    }
}

fn hodo_badge(p: &Painter, badge: Rect, h: &SharpHodographMetrics) {
    let px = p.pixels_per_point().recip();
    p.rect(
        badge,
        7.,
        GLASS_ELEVATED,
        (px, GLASS_SPECULAR),
        StrokeKind::Inside,
    );
    let accent = critical_color(h.critical_angle_deg);
    p.hline(
        badge.left() + 7. ..=badge.right() - 7.,
        badge.top() + px * 0.5,
        (px, accent),
    );
    for (i, (label, value, suffix, color)) in [
        ("CRIT ANG", h.critical_angle_deg, "°", accent),
        ("0-500m SRH", h.srh_0_500m, "", ACCENT_CYAN),
        ("STRM %", h.streamwise_0_500m_pct, "%", TEXT_PRIMARY),
    ]
    .into_iter()
    .enumerate()
    {
        let y = badge.top() + 11. + i as f32 * 14.;
        text(
            p,
            pos2(badge.left() + 7., y),
            Align2::LEFT_CENTER,
            label,
            10.,
            TEXT_SECONDARY,
        );
        let mut reading = number(value, 0);
        let ink = if reading == "--" {
            TEXT_MUTED
        } else {
            reading.push_str(suffix);
            color
        };
        text(
            p,
            pos2(badge.right() - 7., y),
            Align2::RIGHT_CENTER,
            reading,
            11.,
            ink,
        );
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

fn hodo_label(
    p: &Painter,
    at: Pos2,
    label: &str,
    motion: Option<Color32>,
    winds: &[Rect],
    reserved: &mut Vec<Rect>,
) {
    let size = if motion.is_some() {
        vec2(26., 16.)
    } else {
        vec2(11., 13.)
    };
    let directions = [
        (1., -1.),
        (-1., -1.),
        (1., 1.),
        (-1., 1.),
        (0., -1.),
        (0., 1.),
        (1., 0.),
        (-1., 0.),
    ];
    // Prefer a close label, then try a longer leader in dense wind clusters.
    let best = [5., 16., 30., 46.]
        .into_iter()
        .flat_map(|gap| {
            directions.into_iter().map(move |(x, y)| {
                Rect::from_center_size(at + vec2(x, y) * (size * 0.5 + Vec2::splat(gap)), size)
            })
        })
        .filter(|r| {
            p.clip_rect().contains_rect(*r) && !reserved.iter().any(|prior| prior.intersects(*r))
        })
        .min_by_key(|r| winds.iter().filter(|prior| prior.intersects(*r)).count());
    if let Some(rect) = best {
        reserved.push(rect.expand(1.));
        if let Some(color) = motion {
            let rim = color.gamma_multiply(0.65);
            p.line_segment([at, rect.clamp(at)], (1., rim));
            p.rect_filled(rect, 8., PLOT_BG);
            p.rect(
                rect,
                8.,
                color.gamma_multiply(0.14),
                (1., rim),
                StrokeKind::Inside,
            );
        } else {
            if rect.distance_to_pos(at) > 10. {
                p.line_segment([at, rect.clamp(at)], (1., TEXT_MUTED));
            }
            p.rect_filled(rect, 5., Color32::from_black_alpha(155));
        }
        text(
            p,
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            10.5,
            motion.unwrap_or(TEXT_PRIMARY),
        );
    }
}

fn hodograph(p: &Painter, r: Rect, a: &SharpSoundingAnalysis, probe: Option<&SharpLevel>) {
    let plot = panel(
        p,
        r,
        "HODOGRAPH  kt",
        &[
            ("0-1", TEMP),
            ("1-3", DEW),
            ("3-6", ACCENT_AMBER),
            ("6-9", ACCENT_CYAN),
            ("9-12", ACCENT_VIOLET),
        ],
    );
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
            TEXT_SECONDARY,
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
                Stroke::new(1., ACCENT_CYAN.gamma_multiply(0.65)),
            ));
        }
        if let (Some(sfc), Some(half)) = (point_at(0.), point_at(500.)) {
            critical_arc(p, sfc, half, rm);
        }
    }
    let mut occupied = Vec::with_capacity(levels.len() + BANDS.len() + motions.len() + 5);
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
            occupied.push(Rect::from_center_size(
                start.lerp(end, 0.5),
                Vec2::splat(4.),
            ));
            let stroke = Stroke::new(2.4, color);
            for glow in halo(stroke) {
                p.line_segment([start, end], glow);
            }
            p.line_segment([start, end], stroke);
            if ceiling >= b.z_agl_m {
                break;
            }
            start = end;
        }
    }
    occupied.extend(
        motions
            .iter()
            .filter_map(|m| m.1)
            .map(|v| Rect::from_center_size(map.at(v), Vec2::splat(9.))),
    );
    let heights = [0, 1, 2, 3, 6].map(|km| (km, point_at(km as f32 * 1000.)));
    occupied.extend(
        heights
            .iter()
            .filter_map(|(_, point)| *point)
            .map(|pt| Rect::from_center_size(pt, Vec2::splat(6.))),
    );
    let badge = map.badge_rect(plot, &occupied);
    let mut reserved = Vec::with_capacity(1 + 8 + motions.len() + heights.len());
    reserved.push(badge.expand(2.));
    map.axis_labels(p, plot, &mut reserved);
    for (name, v, color) in motions {
        let Some(v) = v else {
            continue;
        };
        let at = map.at(v);
        match name {
            "MW" => {
                p.rect_stroke(
                    Rect::from_center_size(at, Vec2::splat(8.)),
                    2.,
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
        hodo_label(p, at, name, Some(color), &occupied, &mut reserved);
    }
    for (km, point) in heights {
        if let Some(at) = point {
            p.circle(at, 2.5, PLOT_BG, (1., TEXT_PRIMARY));
            hodo_label(p, at, &km.to_string(), None, &occupied, &mut reserved);
        }
    }
    if let Some(v) = probe.and_then(level_wind) {
        let pt = map.at(v);
        p.circle_filled(pt, 10., ACCENT_CYAN.gamma_multiply(0.24));
        p.circle_filled(pt, 6., PLOT_BG);
        p.circle_stroke(pt, 6., (1.8, TEXT_PRIMARY));
        p.circle_filled(pt, 2.5, ACCENT_CYAN);
    }
    hodo_badge(p, badge, h);
}

// Display thresholds affect ink only. Hazard classification comes from core.
fn ink(value: f32, amber: f32, alert: f32) -> Color32 {
    if !value.is_finite() {
        TEXT_MUTED
    } else if value >= alert {
        ACCENT_CRIMSON
    } else if value >= amber {
        ACCENT_AMBER
    } else {
        ACCENT_EMERALD
    }
}

fn efficiency_badge(ui: &egui::Ui, slot: Rect, ecape: f32, sbcape: f32) {
    let pct = if sbcape.is_finite() && sbcape > 0. && ecape.is_finite() && ecape >= 0. {
        Some(100. * f64::from(ecape) / f64::from(sbcape))
    } else {
        None
    };
    let label = match pct {
        Some(v) if v >= 999.5 => ">999%".into(),
        Some(v) => format!("{v:.0}%"),
        None => "--".into(),
    };
    let color = if pct.is_some() {
        ACCENT_CYAN
    } else {
        TEXT_MUTED
    };
    let p = ui.painter_at(slot);
    let height = slot.height().min(16.);
    let font = FontId::monospace((height * 0.74).min(11.));
    let galley = p.layout_no_wrap(label, font, color);
    let width = (galley.size().x + 10.).min(slot.width());
    let badge = Rect::from_center_size(
        slot.left_center() + vec2(width / 2., 0.),
        vec2(width, height),
    );
    p.rect(
        badge,
        height / 2.,
        color.gamma_multiply(0.12),
        (p.pixels_per_point().recip(), color.gamma_multiply(0.45)),
        StrokeKind::Inside,
    );
    p.galley(badge.center() - galley.size() / 2., galley, color);
    ui.interact(
        badge,
        ui.id().with("entrainment_efficiency"),
        Sense::hover(),
    )
    .on_hover_ui(|ui| {
        ui.label(format!(
            "Entrainment Efficiency\nECAPE / SBCAPE  {}",
            pct.map_or_else(|| "unavailable".into(), |v| format!("{v:.1}%"))
        ));
    });
}

fn matrix(ui: &egui::Ui, r: Rect, a: &SharpSoundingAnalysis, selected: SharpParcelKind) {
    let p = &ui.painter_at(r);
    let inner = r.shrink(8.);
    let (table, banner) = inner.split_top_bottom_at_y(inner.bottom() - 56.);
    let row = (table.height() - 10.) / 13.;
    let font = (row * 0.78).min(table.width() / 29.).clamp(11., 13.);
    // Anchor the right edge of every numeric column across all four parcels.
    let col =
        |i: usize| table.left() + table.width() * [0.075, 0.26, 0.40, 0.54, 0.67, 0.81, 0.975][i];
    let row_rect = |i: usize| {
        Rect::from_min_size(
            table.min + vec2(0., row * i as f32),
            vec2(table.width(), row),
        )
    };
    p.rect_filled(row_rect(0), 5., ACCENT_CYAN.gamma_multiply(0.09));
    for (i, name) in ["PCL", "CAPE", "CINH", "LCL", "LI", "LFC", "EL"]
        .iter()
        .enumerate()
    {
        text(
            p,
            pos2(col(i), row_rect(0).center().y),
            if i == 0 {
                Align2::CENTER_CENTER
            } else {
                Align2::RIGHT_CENTER
            },
            name,
            font,
            ACCENT_CYAN,
        );
    }
    for (i, (kind, _)) in PARCELS.into_iter().enumerate() {
        let parcel = a.parcel(kind);
        let active = kind == selected;
        let rect = row_rect(i + 1);
        if active {
            p.rect(
                rect,
                5.,
                PARCEL.gamma_multiply(0.13),
                (1., PARCEL.gamma_multiply(0.35)),
                StrokeKind::Inside,
            );
            let marker =
                Rect::from_center_size(rect.left_center() + vec2(2., 0.), vec2(3., row - 5.));
            p.rect_filled(marker, 1.5, PARCEL);
        } else if i % 2 == 1 {
            p.rect_filled(rect, 4., STRIPE);
        }
        let available =
            parcel.start_p_hpa > 0. || !parcel.trace_p_hpa.is_empty() || parcel.cape_jkg > 0.;
        let cell = |i, v, digits, color| {
            let reading = if available {
                number(v, digits)
            } else {
                "--".to_string()
            };
            text(
                p,
                pos2(col(i), rect.center().y),
                Align2::RIGHT_CENTER,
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
    for i in (1..8).step_by(2) {
        p.rect_filled(row_rect(i + 5).translate(vec2(0., 4.)), 4., STRIPE);
    }
    p.vline(table.center().x, top..=top + 8. * row, (1., GLASS_RIM));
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
            let reading = if label == "STP-E / SCP" {
                color = ink(v.max(a.scp / 3.), amber, alert);
                format!("{} / {}", number(v, 1), number(a.scp, 1))
            } else {
                if label == "CRIT°" {
                    color = critical_color(v);
                }
                format!("{}{unit}", number(v, digits))
            };
            let name = text(
                p,
                pos2(x + 6., y),
                Align2::LEFT_CENTER,
                label,
                font,
                TEXT_SECONDARY,
            );
            let value = text(
                p,
                pos2(x + table.width() * 0.5 - 6., y),
                Align2::RIGHT_CENTER,
                reading,
                font,
                color,
            );
            if label == "ECAPE" {
                let slot = Rect::from_min_max(
                    pos2(name.right() + 5., y - row / 2.),
                    pos2(value.left() - 4., y + row / 2.),
                );
                if slot.width() > 0. {
                    efficiency_badge(ui, slot, v, a.sb_parcel.cape_jkg);
                }
            }
        }
    }
    hazard_banner(p, banner, a);
}

fn hazard_banner(p: &Painter, banner: Rect, a: &SharpSoundingAnalysis) {
    let [red, green, blue] = a.hazard.banner_rgb();
    let hazard = Color32::from_rgb(red, green, blue);
    // Only the outer light breathes. Keep the text and the SPC color key steady.
    let pulse = if matches!(a.hazard, SharpHazardType::PdsTor | SharpHazardType::Tor)
        && p.clip_rect().intersects(banner)
    {
        p.ctx()
            .request_repaint_after(std::time::Duration::from_millis(33));
        let phase = p.ctx().input(|i| i.time.rem_euclid(2.)) as f32;
        0.5 + 0.5 * (phase * std::f32::consts::PI).sin()
    } else {
        0.
    };
    for (width, alpha) in [(5., 0.06), (2., 0.14)] {
        p.rect_stroke(
            banner,
            PLOT_RADIUS,
            (width, hazard.gamma_multiply(alpha * (1. + 2. * pulse))),
            StrokeKind::Outside,
        );
    }
    p.rect_filled(banner, PLOT_RADIUS, hazard);
    p.rect_filled(
        banner.shrink(1.5),
        PLOT_RADIUS - 1.5,
        PLOT_BG.gamma_multiply(0.87),
    );
    let title = format!("POSSIBLE HAZARD TYPE: {}", a.hazard.banner_label());
    let size = ((banner.width() - 20.) / (title.len() as f32 * 0.62)).min(16.);
    text(
        p,
        banner.center_top() + vec2(0., 14.),
        Align2::CENTER_CENTER,
        title,
        size,
        hazard.lerp_to_gamma(TEXT_PRIMARY, 0.48),
    );
    let reason = Rect::from_min_max(banner.min + vec2(6., 24.), banner.max - vec2(6., 4.));
    let mut job = egui::text::LayoutJob::simple(
        a.hazard_reason.clone(),
        FontId::proportional(11.5),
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
            freezing_level_m: 4666.67,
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
                srh_0_500m: 187.,
                streamwise_0_500m_pct: 94.,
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
        size: Vec2,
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
                size: vec2(1280., 900.),
                state: SharpUiState::default(),
                open: true,
                time: 0.,
                action: SharpUiAction::None,
            }
        }

        fn at_size(size: Vec2) -> Self {
            let mut screen = Self::new();
            // Leave room for egui's desktop margins around the default window.
            if size.x == 760. {
                screen.size = size;
            }
            screen
        }

        fn frame(&mut self, a: &SharpSoundingAnalysis, events: Vec<Event>) -> FullOutput {
            self.time += 0.25;
            let raw = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            self.ctx.run_ui(raw, |ui| {
                self.action = draw_sharppyrs_window(ui.ctx(), &mut self.open, a, &mut self.state);
            })
        }

        fn settle(&mut self, a: &SharpSoundingAnalysis) -> FullOutput {
            // First frame sizes the window, then let egui finish fading in.
            for _ in 0..2 {
                self.frame(a, vec![]);
            }
            self.frame(a, vec![])
        }

        fn render(&mut self, a: &SharpSoundingAnalysis) -> FullOutput {
            let output = self.settle(a);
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

    fn glass_around(out: &FullOutput, label: &str) -> Rect {
        let at = locate(out, label);
        out.shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Rect(r) if r.fill == GLASS_ELEVATED && r.rect.contains(at) => {
                    assert!(s.clip_rect.contains_rect(r.rect));
                    Some(r.rect)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing glass behind {label}"))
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
    fn banner_glow_pulses_only_for_tornado_hazards() {
        let ctx = egui::Context::default();
        let banner = Rect::from_min_size(pos2(20., 20.), vec2(340., 56.));
        let glow = |hazard, time| {
            let analysis = SharpSoundingAnalysis {
                hazard,
                ..Default::default()
            };
            let input = RawInput {
                time: Some(time),
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| hazard_banner(ui.painter(), banner, &analysis));
            out.shapes
                .iter()
                .find_map(|shape| match &shape.shape {
                    Shape::Rect(r) if r.rect == banner && r.stroke_kind == StrokeKind::Outside => {
                        Some(r.stroke.color.a())
                    }
                    _ => None,
                })
                .expect("outer hazard glow")
        };
        for (i, hazard) in [
            SharpHazardType::PdsTor,
            SharpHazardType::Tor,
            SharpHazardType::MrglTor,
            SharpHazardType::Svr,
            SharpHazardType::None,
        ]
        .into_iter()
        .enumerate()
        {
            let start = i as f64 * 2.;
            let peak = glow(hazard, start + 0.5);
            let trough = glow(hazard, start + 1.5);
            assert!(trough > 0);
            if matches!(hazard, SharpHazardType::PdsTor | SharpHazardType::Tor) {
                assert!(peak > trough);
            } else {
                assert_eq!(peak, trough);
            }
        }
    }

    #[test]
    fn empty_studio_fetches_without_drawing_charts() {
        let mut screen = Screen::new();
        let a = SharpSoundingAnalysis::default();
        let out = screen.settle(&a);
        locate(&out, "No Sounding Levels Loaded");
        locate(
            &out,
            "Fetch nearest live NWS RAOB or click any point on an ArWen simulation",
        );
        for label in ["ECAPE", "HODOGRAPH  kt", "SKEW-T LOG-P  hPa / °C"] {
            assert!(
                !out.shapes
                    .iter()
                    .any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.text() == label))
            );
        }
        screen.click(&a, "Fetch Live NWS RAOB");
        assert_eq!(screen.action, SharpUiAction::FetchNearestRaob);
        screen.frame(&a, vec![]);
        assert_eq!(screen.action, SharpUiAction::None);
        screen.click(&a, "CLOSE");
        assert_eq!(screen.action, SharpUiAction::Close);
    }

    #[test]
    fn workstation_labels_do_not_overlap() {
        for size in [vec2(920., 660.), vec2(760., 540.)] {
            let mut screen = Screen::at_size(size);
            let mut strong = supercell();
            strong.sb_parcel.ecape_jkg = 10300.;
            strong.hodo.srh_0_500m = -1100.;
            strong.sb_parcel.lcl_hpa = 890.1;
            strong.freezing_level_m = 4500.;
            for a in [SharpSoundingAnalysis::default(), supercell(), strong] {
                let out = screen.settle(&a);
                let window = screen
                    .ctx
                    .memory(|mem| mem.area_rect(egui::Id::new("sharppyrs_workstation")))
                    .unwrap();
                assert_eq!(window.size(), size);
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
                assert!(labels.len() > 4);
                for (i, (name, rect)) in labels.iter().enumerate() {
                    assert!(
                        window.contains_rect(*rect),
                        "{name} {rect:?} outside {window:?}"
                    );
                    for (other, b) in &labels[i + 1..] {
                        assert!(
                            !rect.intersects(*b),
                            "{size:?} {name} {rect:?} overlaps {other} {b:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn skew_tags_follow_selected_parcel_and_separate_close_levels() {
        for size in [vec2(920., 660.), vec2(760., 540.)] {
            let mut screen = Screen::at_size(size);
            let mut a = supercell();
            a.ml_parcel.lcl_hpa = 890.1;
            a.ml_parcel.lcl_m_agl = 999.;
            let surface = screen.settle(&a);
            assert!(glass_around(&surface, "LCL").contains(locate(&surface, "660 m")));
            screen.state.selected_parcel = SharpParcelKind::MixedLayer100hPa;
            let out = screen.frame(&a, vec![]);
            let tags = [
                ("EL", "12000 m"),
                ("0C FRZ", "4667 m"),
                ("LFC", "1000 m"),
                ("LCL", "999 m"),
            ]
            .map(|(name, height)| {
                let pill = glass_around(&out, name);
                assert!(pill.contains(locate(&out, height)));
                pill
            });
            for pair in tags.windows(2) {
                assert_eq!(pair[0].right(), pair[1].right());
                assert!(pair[0].bottom() < pair[1].top());
            }
            let tick_y = |color| {
                out.shapes
                    .iter()
                    .find_map(|s| match &s.shape {
                        Shape::LineSegment { points, stroke }
                            if *stroke == Stroke::new(1.5, color)
                                && points[0].y == points[1].y
                                && points[1].x > tags[0].right() =>
                        {
                            Some(points[0].y)
                        }
                        _ => None,
                    })
                    .expect("horizontal level tick")
            };
            assert!((tick_y(DEW) - tick_y(PARCEL)).abs() < 1.);
            assert!(tick_y(ACCENT_VIOLET) < tick_y(ACCENT_CYAN));
        }
    }

    #[test]
    fn coincident_skew_tags_stay_inside_both_pressure_limits() {
        let screen = Screen::new();
        let skew = Skew(Rect::from_min_size(pos2(20., 20.), vec2(260., 380.)));
        let mut a = supercell();
        a.levels[0].p_hpa = 1050.;
        a.levels[0].t_c = 0.;
        for (pressure, height) in [(100., 16000.), (1050., 0.)] {
            a.freezing_level_m = height;
            let parcel = SharpParcelTrace {
                el_hpa: pressure,
                el_m_agl: height,
                lfc_hpa: pressure,
                lfc_m_agl: height,
                lcl_hpa: pressure,
                lcl_m_agl: height,
                ..Default::default()
            };
            let out = screen.ctx.run_ui(RawInput::default(), |ui| {
                boundaries(ui.painter(), skew, &a, &parcel, true);
            });
            let mut pills = ["LCL", "LFC", "EL", "0C FRZ"].map(|label| glass_around(&out, label));
            pills.sort_by(|a, b| a.top().total_cmp(&b.top()));
            assert!(pills.iter().all(|r| skew.0.contains_rect(*r)));
            assert!(
                pills
                    .windows(2)
                    .all(|pair| pair[0].bottom() < pair[1].top())
            );
        }
    }

    #[test]
    fn hodograph_badge_renders_metrics_and_highlights_inclusive_angle_window() {
        for size in [vec2(920., 660.), vec2(760., 540.)] {
            let mut screen = Screen::at_size(size);
            let mut a = supercell();
            a.hodo.srh_0_500m = -1100.;
            let out = screen.settle(&a);
            for label in ["N", "S", "W", "E", "RM", "LM", "MW", "CU", "CD"] {
                locate(&out, label);
            }
            for (degrees, color) in [
                (69., TEXT_SECONDARY),
                (70., ACCENT_AMBER),
                (90., ACCENT_EMERALD),
                (110., ACCENT_AMBER),
                (111., TEXT_SECONDARY),
            ] {
                a.hodo.critical_angle_deg = degrees;
                let out = screen.frame(&a, vec![]);
                let badge = glass_around(&out, "CRIT ANG");
                let readings: Vec<_> = out
                    .shapes
                    .iter()
                    .filter_map(|s| match &s.shape {
                        Shape::Text(t) if badge.intersects(t.visual_bounding_rect()) => {
                            assert!(badge.contains_rect(t.visual_bounding_rect()));
                            Some((t.galley.text(), t.fallback_color))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    readings,
                    [
                        ("CRIT ANG", TEXT_SECONDARY),
                        (format!("{degrees}°").as_str(), color),
                        ("0-500m SRH", TEXT_SECONDARY),
                        ("-1100", ACCENT_CYAN),
                        ("STRM %", TEXT_SECONDARY),
                        ("94%", TEXT_PRIMARY),
                    ]
                );
            }
        }
    }

    #[test]
    fn efficiency_compares_selected_ecape_to_surface_cape() {
        let mut screen = Screen::new();
        let mut a = supercell();
        locate(&screen.render(&a), "75%");
        screen.state.selected_parcel = SharpParcelKind::MixedLayer100hPa;
        locate(&screen.frame(&a, vec![]), "68%");
        a.ml_parcel.ecape_jkg = 4800.;
        locate(&screen.frame(&a, vec![]), "104%");
        for invalid in [0., -1., f32::NAN, f32::INFINITY] {
            a.sb_parcel.cape_jkg = invalid;
            locate(&screen.frame(&a, vec![]), "--");
        }
    }

    #[test]
    fn invalid_coordinates_are_omitted_without_hiding_valid_time() {
        let mut a = supercell();
        a.lat = f64::NAN;
        a.lon = f64::INFINITY;
        let out = Screen::new().render(&a);
        locate(&out, &format!("| {}", a.valid_utc));
        for shape in out.shapes {
            if let Shape::Text(text) = shape.shape {
                assert!(!text.galley.text().contains("NaN"));
                assert!(!text.galley.text().contains("inf"));
            }
        }
    }

    #[test]
    fn invalid_interpolation_endpoints_do_not_create_false_samples() {
        let mut a = supercell();
        let levels = &mut a.levels[..2];
        levels[0].t_c = f32::MAX;
        levels[1].t_c = f32::MIN;
        levels[0].u_kt = f32::MAX;
        levels[1].u_kt = f32::MIN;
        assert!(env_temp(levels, 975., false).is_none());
        assert!(env_temp(levels, 975., true).is_some());
        let middle = at_height(levels, 250.).unwrap();
        assert!(level_wind(&middle).is_none());
        assert!(visible_pressure(middle.p_hpa));
        levels[1].z_agl_m = f32::INFINITY;
        assert!(at_height(levels, 250.).is_none());
        levels[1].p_hpa = 0.;
        assert!(env_temp(levels, 975., true).is_none());
    }

    #[test]
    fn single_and_extreme_profiles_tessellate() {
        let mut screen = Screen::new();
        let mut a = SharpSoundingAnalysis::default();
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
