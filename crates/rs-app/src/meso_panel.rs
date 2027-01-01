//! Floating mesoanalysis presets, overlay controls and domain maxima.

use egui::{Align, Color32, FontId, Layout, Ui, emath::GuiRounding, pos2, vec2};
use rs_core::{MesoField, MesoGrid2D, MesoOverlaySettings, MesoPreset};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CRIMSON, ACCENT_CYAN, ACCENT_EMERALD, GLASS_PILL, GLASS_RIM,
    GLASS_SPECULAR, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, mono_readout,
};
use crate::ui_kit;

#[derive(Debug, Default)]
pub struct MesoPanelAction {
    pub changed: bool,
    pub open_arwen_studio: bool,
    pub clear_sounding: bool,
    /// Enqueue `UiAction::RefreshBarnesSurface` even when no model grid is loaded.
    pub refresh_barnes_surface: bool,
}

const SOUNDING_HINT: &str = "Sample a Skew-T and hodograph on the map (S)";
const LAUNCH: &str = "Open ArWen Studio";
const BARNES: &str = "Live Barnes SFC (B)";

const CLASSIC: &[(MesoPreset, &str)] = &[
    (MesoPreset::SupercellStp, "TOR"),
    (MesoPreset::EhiSevere, "SVR"),
    (MesoPreset::SurfaceTemp, "SFC"),
    (MesoPreset::SurfaceTempTd, "Dryline"),
    (MesoPreset::InstabilityCape, "Thermo"),
    (MesoPreset::KinematicsShear, "Wind"),
];
const MORE: &[(MesoPreset, &str)] = &[
    (MesoPreset::SurfaceRh, "SFC RH"),
    (MesoPreset::SurfaceWind, "WND10"),
    (MesoPreset::UpdraftHelicity, "UH25"),
    (MesoPreset::Vorticity500, "500 VORT"),
    (MesoPreset::RadarOnly, "RADAR"),
];
const FRONTIER: &[(MesoPreset, &str)] = &[
    (MesoPreset::EntrainingCape, "ECAPE"),
    (MesoPreset::TornadoLowLevel, "0-500m TOR"),
    (MesoPreset::DynamicSuction, "VPPGF Suction"),
    (MesoPreset::BoundaryInitiation, "Dryline / Frnt"),
];

const FIELD_GROUPS: &[(&str, &[MesoField])] = &[
    (
        "Frontier SOTA",
        &[
            MesoField::Ecape,
            MesoField::Srh05,
            MesoField::EffectiveSrh,
            MesoField::StpEff,
            MesoField::Scp,
            MesoField::Vppgf,
            MesoField::StreamwiseFrac,
            MesoField::Dcape,
            MesoField::Mfc,
            MesoField::Frontogenesis,
        ],
    ),
    (
        "Surface & Boundary",
        &[
            MesoField::Temp2m,
            MesoField::Dewpoint2m,
            MesoField::Rh2m,
            MesoField::Wind10m,
            MesoField::Mslp,
            MesoField::RelVort500,
        ],
    ),
    (
        "Thermo & Severe",
        &[
            MesoField::SbCape,
            MesoField::MlCape,
            MesoField::Cape03,
            MesoField::SbCin,
            MesoField::Srh01,
            MesoField::Srh03,
            MesoField::Shear06,
            MesoField::Stp,
            MesoField::Ehi,
            MesoField::Uh25,
        ],
    ),
];

fn field_code(field: MesoField) -> &'static str {
    match field {
        MesoField::StreamwiseFrac => "STRMW%",
        MesoField::Rh2m => "RH",
        MesoField::Wind10m => "WND",
        MesoField::SbCin => "CIN",
        MesoField::Srh01 => "SRH1",
        MesoField::Srh03 => "SRH3",
        MesoField::Shear06 => "SHR6",
        MesoField::Uh25 => "UH",
        _ => field.code(),
    }
}

const DOCK_POS: egui::Pos2 = pos2(84.0, 64.0);
const DOCK_WIDTH: f32 = 430.0;
const DOCK_ID: &str = "meso_analysis_dock";
const TITLE: &str = "SOTA MESOANALYSIS";

/// The dock lives above the map without reserving any of the parent UI's space.
pub fn draw_meso_toolbar(
    ui: &mut egui::Ui,
    settings: &mut MesoOverlaySettings,
    grid: Option<&MesoGrid2D>,
    has_sounding: bool,
    barnes_status: Option<&str>,
) -> MesoPanelAction {
    let mut action = MesoPanelAction::default();
    let before = *settings;
    let width = (ui.ctx().content_rect().right() - DOCK_POS.x - 6.0).clamp(160.0, DOCK_WIDTH);

    egui::Area::new(egui::Id::new(DOCK_ID))
        .order(egui::Order::Foreground)
        .fixed_pos(DOCK_POS)
        .default_width(width)
        .show(ui.ctx(), |ui| {
            let frame =
                ui_kit::glass_frame(12.0, true).inner_margin(egui::Margin::symmetric(10, 7));
            let card = frame.show(ui, |ui| {
                ui.set_width(width - frame.total_margin().sum().x);
                ui.spacing_mut().item_spacing = vec2(6.0, 5.0);
                ui.spacing_mut().interact_size.y = 24.0;

                header(ui, settings, grid);
                section_divider(ui);
                preset_row(ui, settings, FRONTIER, ACCENT_AMBER);
                section_divider(ui);
                preset_row(ui, settings, CLASSIC, ACCENT_CYAN);
                section_divider(ui);
                field_row(ui, settings);
                section_divider(ui);
                action_row(ui, settings, has_sounding, &mut action);
                footer(ui, grid, barnes_status, &mut action);
            });
            let rect = card.response.rect;
            ui.painter().hline(
                rect.left() + 12.0..=rect.right() - 12.0,
                rect.top() + 0.5,
                egui::Stroke::new(1.0, GLASS_SPECULAR),
            );
        });
    action.changed = *settings != before;
    action
}

fn section_divider(ui: &Ui) {
    let scale = ui.painter().pixels_per_point();
    let y = ui.cursor().top() - ui.spacing().item_spacing.y * 0.5;
    ui.painter().hline(
        ui.max_rect().x_range(),
        y.round_to_pixel_center(scale),
        egui::Stroke::new(scale.recip(), Color32::from_white_alpha(14)),
    );
}

fn is_barnes(grid: &MesoGrid2D) -> bool {
    grid.source_label
        .split_whitespace()
        .next()
        .is_some_and(|name| name.eq_ignore_ascii_case("Barnes"))
}

fn header(ui: &mut Ui, settings: &mut MesoOverlaySettings, grid: Option<&MesoGrid2D>) {
    let (source, color) = match grid {
        Some(grid) if is_barnes(grid) => ("LIVE BARNES", ACCENT_EMERALD),
        Some(_) => ("ARWEN WRF", ACCENT_AMBER),
        None => ("STANDBY", TEXT_MUTED),
    };
    ui.horizontal_wrapped(|ui| {
        // Keep the card's clip rect so glyph overhangs survive native font hinting.
        let title = egui::RichText::new(TITLE)
            .size(10.5)
            .extra_letter_spacing(1.0)
            .color(TEXT_SECONDARY);
        ui.add(egui::Label::new(title).extend());
        ui.add(
            egui::Button::new(mono_readout(source, color).size(11.0))
                .sense(egui::Sense::hover())
                .wrap_mode(egui::TextWrapMode::Extend)
                .corner_radius(10.0)
                .fill(color.gamma_multiply(0.13))
                .stroke(egui::Stroke::new(1.0, GLASS_RIM))
                .small(),
        );

        // Match the shared pill's font and horizontal padding. Reserve both
        // power states so switching the overlay cannot change the row count.
        let pill_width = |label: &str| {
            let font = FontId::proportional(12.5);
            let galley = ui
                .painter()
                .layout_no_wrap(label.into(), font, TEXT_PRIMARY);
            galley.size().x.ceil() + 20.0
        };
        let switches = pill_width("Off").max(pill_width("On"))
            + ui.spacing().item_spacing.x
            + pill_width("Plot Only");
        if ui.available_size_before_wrap().x < switches {
            ui.end_row();
        }
        ui.add_space((ui.available_size_before_wrap().x - switches).max(0.0));
        let power = if settings.enabled { "On" } else { "Off" };
        if ui_kit::pill_button(ui, power, settings.enabled, ACCENT_EMERALD)
            .on_hover_text("Toggle the analysis overlay")
            .clicked()
        {
            settings.enabled = !settings.enabled;
        }
        if ui_kit::pill_button(ui, "Plot Only", settings.plot_only, ACCENT_CYAN)
            .on_hover_text("Show the analysis without radar echoes")
            .clicked()
        {
            settings.plot_only = !settings.plot_only;
            settings.enabled = true;
        }
    });
}

fn preset_hint(ui: &mut Ui, preset: MesoPreset) {
    let (title, detail) = match preset {
        MesoPreset::EntrainingCape => (
            "Peters (2023) | Entraining CAPE",
            "ECAPE estimates the buoyant energy left as an updraft mixes with surrounding air. \
             Contours show surface moisture flux convergence (MFC).",
        ),
        MesoPreset::TornadoLowLevel => (
            "Coffer (2019) | 0-500 m SRH + STP-Eff",
            "Storm-relative helicity measures how much streamwise vorticity a storm can ingest \
             near the ground. Effective-layer STP contours add shear, instability, inhibition and cloud-base height.",
        ),
        MesoPreset::DynamicSuction => (
            "3D non-hydrostatic VPPGF | Dynamic suction",
            "Positive values show upward acceleration from the vertical perturbation pressure gradient, \
             averaged from 0.5 to 3 km above ground. Contours show frontogenesis.",
        ),
        MesoPreset::BoundaryInitiation => (
            "Petterssen 2D frontogenesis + MFC",
            "Shading shows surface moisture flux convergence. Positive contours show where \
             horizontal flow sharpens the contrast between air masses along fronts and drylines.",
        ),
        _ => {
            ui.label(preset.label());
            return;
        }
    };
    ui.set_max_width((ui.ctx().content_rect().width() - 32.0).clamp(1.0, 300.0));
    ui.label(egui::RichText::new(title).strong().color(ACCENT_AMBER));
    ui.label(egui::RichText::new(detail).color(TEXT_PRIMARY));
}

fn preset_row(
    ui: &mut Ui,
    settings: &mut MesoOverlaySettings,
    presets: &[(MesoPreset, &str)],
    accent: Color32,
) {
    ui.horizontal_wrapped(|ui| {
        if ui.available_width() >= 400.0 {
            ui.spacing_mut().item_spacing.x = 20.0;
        }
        for &(preset, label) in presets {
            let mut candidate = *settings;
            preset.apply(&mut candidate);
            if ui_kit::pill_button(ui, label, candidate == *settings, accent)
                .on_hover_ui(|ui| preset_hint(ui, preset))
                .clicked()
            {
                *settings = candidate;
            }
        }
    });
}

fn field_row(ui: &mut Ui, settings: &mut MesoOverlaySettings) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let fill = field_menu(ui, "Fill", 134.0, &mut settings.fill_field, ACCENT_EMERALD);
        let contour = field_menu(
            ui,
            "Contour",
            154.0,
            &mut settings.contour_field,
            ACCENT_AMBER,
        );
        if fill || contour {
            settings.enabled = true;
        }
        let more = ui_kit::pill_button(ui, "More presets", false, ACCENT_CYAN);
        egui::Popup::from_toggle_button_response(&more)
            .frame(ui_kit::glass_frame(12.0, true))
            .show(|ui| {
                ui.set_width(207.0);
                preset_row(ui, settings, MORE, ACCENT_CYAN);
            });
    });
}

fn action_row(
    ui: &mut Ui,
    settings: &mut MesoOverlaySettings,
    has_sounding: bool,
    action: &mut MesoPanelAction,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let slider_width: f32 = if has_sounding { 90.0 } else { 142.0 };
        opacity_slider(
            ui,
            &mut settings.opacity,
            slider_width.min(ui.available_width()),
        );
        if ui_kit::pill_button(ui, "Barbs", settings.show_wind_barbs, ACCENT_CYAN)
            .on_hover_text("Show wind barbs")
            .clicked()
        {
            settings.show_wind_barbs = !settings.show_wind_barbs;
            settings.enabled = true;
        }
        if ui_kit::pill_button(ui, "Sounding", settings.sounding_click_mode, ACCENT_AMBER)
            .on_hover_text(SOUNDING_HINT)
            .clicked()
        {
            settings.sounding_click_mode = !settings.sounding_click_mode;
        }
        if has_sounding {
            action.clear_sounding = ui_kit::pill_button(ui, "Clear", false, TEXT_PRIMARY)
                .on_hover_text("Clear sounding")
                .clicked();
        }
        action.refresh_barnes_surface = ui_kit::pill_button(ui, BARNES, true, ACCENT_EMERALD)
            .on_hover_text("Refresh live ASOS/METAR Barnes surface analysis (B)")
            .clicked();
    });
}

fn footer(
    ui: &mut Ui,
    grid: Option<&MesoGrid2D>,
    barnes_status: Option<&str>,
    action: &mut MesoPanelAction,
) {
    if let Some(status) = barnes_status.map(str::trim).filter(|s| !s.is_empty()) {
        ui.add(egui::Label::new(mono_readout(status, ACCENT_EMERALD).size(11.0)).truncate())
            .on_hover_text(status);
    }
    if let Some(grid) = grid {
        ui.spacing_mut().interact_size.y = 17.0;
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.horizontal_wrapped(|ui| draw_maxima(ui, grid));
    } else {
        action.open_arwen_studio = ui_kit::pill_button(ui, LAUNCH, false, ACCENT_AMBER).clicked();
    }
}

fn field_picker(
    ui: &mut Ui,
    caption: &str,
    width: f32,
    active: bool,
    accent: Color32,
) -> egui::Popup<'static> {
    let (rect, button) = ui.allocate_exact_size(
        vec2(width.min(ui.available_width()), 24.0),
        egui::Sense::click(),
    );
    button.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::ComboBox, ui.is_enabled(), caption)
    });
    let popup = egui::Popup::from_toggle_button_response(&button);
    let open = popup.is_open();
    let focus = open || button.hovered() || button.has_focus();
    let rim = if focus {
        accent
    } else if active {
        accent.gamma_multiply(0.5)
    } else {
        GLASS_RIM
    };
    ui.painter().rect(
        rect,
        12.0,
        if focus {
            accent.gamma_multiply(0.14)
        } else {
            GLASS_PILL
        },
        egui::Stroke::new(1.0, rim),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        rect.left_center() + vec2(11.0, 0.0),
        egui::Align2::LEFT_CENTER,
        caption,
        FontId::proportional(12.5),
        if active { TEXT_PRIMARY } else { TEXT_MUTED },
    );
    let center = rect.right_center() - vec2(15.0, 0.0);
    let dy = if open { -1.8 } else { 1.8 };
    ui.painter().line(
        vec![
            center + vec2(-3.5, -dy),
            center + vec2(0.0, dy),
            center + vec2(3.5, -dy),
        ],
        egui::Stroke::new(1.5, accent),
    );
    popup
}

fn field_menu(
    ui: &mut Ui,
    label: &str,
    button_width: f32,
    field: &mut Option<MesoField>,
    accent: Color32,
) -> bool {
    let mut selected = false;
    let caption = format!("{label} [{}]", field.map_or("None", field_code));
    let popup = field_picker(ui, &caption, button_width, field.is_some(), accent);
    let width = (ui.ctx().content_rect().width() - 12.0).clamp(160.0, 380.0);
    let frame = ui_kit::glass_frame(12.0, true);
    popup.frame(frame).width(width).show(|ui| {
        ui.set_width(width - frame.total_margin().sum().x);
        ui.spacing_mut().item_spacing = vec2(5.0, 5.0);
        ui.spacing_mut().interact_size.y = 24.0;
        ui.horizontal(|ui| {
            ui_kit::section_eyebrow(ui, label);
            if ui_kit::pill_button(ui, "None", field.is_none(), accent).clicked() {
                selected = field.take().is_some();
            }
        });
        for &(group, fields) in FIELD_GROUPS {
            ui.label(
                egui::RichText::new(group)
                    .size(11.5)
                    .strong()
                    .color(TEXT_SECONDARY),
            );
            ui.horizontal_wrapped(|ui| {
                for &choice in fields {
                    if ui_kit::pill_button(ui, field_code(choice), *field == Some(choice), accent)
                        .on_hover_text(choice.label())
                        .clicked()
                    {
                        *field = Some(choice);
                        selected = true;
                    }
                }
            });
        }
    });
    selected
}

fn opacity_slider(ui: &mut Ui, opacity: &mut f32, width: f32) {
    ui.allocate_ui_with_layout(vec2(width, 28.0), Layout::top_down(Align::Min), |ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.spacing_mut().interact_size.y = 14.0;
        ui.spacing_mut().slider_width = width;
        ui.visuals_mut().selection.bg_fill = ACCENT_CYAN;
        ui.label(
            mono_readout(format!("Opacity {:3.0}%", *opacity * 100.0), TEXT_SECONDARY).size(10.5),
        );
        ui.add(
            egui::Slider::new(opacity, 0.2..=1.0)
                .show_value(false)
                .smart_aim(false)
                .trailing_fill(true),
        )
        .on_hover_text("Overlay opacity (20-100%)");
    });
}

// Display breaks in native field units, independent of warning criteria.
const BADGES: [(MesoField, &str, [f32; 3]); 5] = [
    (MesoField::Ecape, "ECAPE", [500.0, 1500.0, 3000.0]),
    (MesoField::Srh05, "SRH500", [50.0, 100.0, 200.0]),
    (MesoField::StpEff, "STP-E", [0.5, 1.0, 3.0]),
    (MesoField::Vppgf, "VPPGF", [2.0, 6.0, 10.0]),
    (MesoField::Dewpoint2m, "Td", [50.0, 60.0, 70.0]),
];

fn draw_maxima(ui: &mut Ui, grid: &MesoGrid2D) {
    // A snapshot can contain millions of cells. Scan once per grid, outside the UI data lock.
    let surface_only = is_barnes(grid);
    let cache_id = ui.id().with(("domain_maxima", surface_only));
    let cached = ui.data(|data| data.get_temp::<(u64, [f32; BADGES.len()])>(cache_id));
    let maxima = match cached {
        Some((id, values)) if id == grid.id => values,
        _ => {
            let values = BADGES.map(|(field, ..)| {
                // A surface-only Barnes grid zero-fills unavailable model fields.
                if surface_only && field != MesoField::Dewpoint2m {
                    f32::NAN
                } else {
                    grid.max_value(field)
                }
            });
            ui.data_mut(|data| data.insert_temp(cache_id, (grid.id, values)));
            values
        }
    };
    // The timestamp and five readings form two rows of three on desktop.
    let gap = ui.spacing().item_spacing.x;
    let columns = ((ui.available_width() + gap) / (110.0 + gap))
        .floor()
        .clamp(1.0, 3.0);
    let width = ((ui.available_width() + gap) / columns).floor() - gap;
    let size = vec2(width, ui.spacing().interact_size.y);
    let time = grid.timestamp_utc.format("%H:%MZ").to_string();
    ui.add_sized(
        size,
        egui::Label::new(mono_readout(time, ACCENT_CYAN).size(11.0)),
    )
    .on_hover_text(format!(
        "{} | {} UTC",
        grid.source_label,
        grid.timestamp_utc.format("%Y-%m-%d %H:%M")
    ));
    for ((field, label, [green, amber, red]), value) in BADGES.into_iter().zip(maxima) {
        let value_color = if !value.is_finite() {
            TEXT_MUTED
        } else if value >= red {
            ACCENT_CRIMSON
        } else if value >= amber {
            ACCENT_AMBER
        } else if value >= green {
            ACCENT_EMERALD
        } else {
            ACCENT_CYAN
        };
        let reading = if !value.is_finite() {
            "—".to_owned()
        } else if matches!(field, MesoField::StpEff | MesoField::Vppgf) {
            format!("{value:.1}")
        } else {
            format!("{value:.0}")
        };
        let format = |color| egui::TextFormat::simple(FontId::monospace(11.0), color);
        let caption = format!("Max {label} ");
        let line = format!("{caption}{reading}");
        let text_width = ui
            .painter()
            .layout_no_wrap(line, FontId::monospace(11.0), TEXT_PRIMARY)
            .size()
            .x;
        let mut job = egui::text::LayoutJob::default();
        job.append(&caption, 0.0, format(TEXT_SECONDARY));
        job.append(
            &reading,
            (width - text_width - 12.0).max(0.0),
            format(value_color),
        );
        let galley = ui.painter().layout_job(job);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Label, ui.is_enabled(), galley.text())
        });
        ui.painter().rect(
            rect,
            5.0,
            value_color.gamma_multiply(0.09),
            egui::Stroke::new(
                ui.painter().pixels_per_point().recip(),
                value_color.gamma_multiply(0.32),
            ),
            egui::StrokeKind::Inside,
        );
        let pos = rect.center() - galley.size() * 0.5;
        ui.painter().galley(pos, galley, value_color);
        response.on_hover_text(format!("{} {}", field.label(), field.unit()).trim_end());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape};

    fn grid() -> MesoGrid2D {
        MesoGrid2D {
            id: 1,
            nx: 2,
            ny: 1,
            dx_m: 1000.0,
            timestamp_utc: chrono::DateTime::UNIX_EPOCH,
            source_label: "test".into(),
            lats: vec![35.0; 2],
            lons: vec![-97.0, -96.99],
            lat_min: 35.0,
            lat_max: 35.0,
            lon_min: -97.0,
            lon_max: -96.99,
            u10_mps: vec![0.0; 2],
            v10_mps: vec![0.0; 2],
            u500_mps: vec![0.0; 2],
            v500_mps: vec![0.0; 2],
            refl_comp_dbz: vec![0.0; 2],
            sbcape: vec![f32::NAN, 2750.0],
            mlcape: vec![1500.0; 2],
            cape03: vec![150.0; 2],
            sbcin: vec![0.0; 2],
            srh01: vec![320.0, 100.0],
            srh03: vec![400.0; 2],
            shear06_kt: vec![0.0; 2],
            stp: vec![1.0, 6.26],
            ehi: vec![2.0, 4.0],
            uh25: vec![43.0, -100.0],
            t2_f: vec![0.0; 2],
            td2_f: vec![42.0, 38.0],
            rh2m: vec![55.0; 2],
            mslp_hpa: vec![1000.0; 2],
            wind10_kt: vec![0.0; 2],
            vort500: vec![-20.0, 40.0],
            ecape: vec![f32::NAN, 1750.0],
            srh05: vec![230.0, 100.0],
            esrh: vec![200.0; 2],
            stp_eff: vec![2.0, 3.26],
            scp: vec![6.0; 2],
            dcape: vec![800.0; 2],
            mfc: vec![4.0; 2],
            frontogenesis: vec![8.0; 2],
            streamwise_frac: vec![90.0; 2],
            vppgf: vec![5.0, f32::INFINITY],
        }
    }

    struct Dock {
        ctx: egui::Context,
        settings: MesoOverlaySettings,
        grid: Option<MesoGrid2D>,
        has_sounding: bool,
        barnes_status: Option<String>,
        width: f32,
    }

    impl Dock {
        fn new(width: f32) -> Self {
            let ctx = egui::Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            let mut dock = Self {
                ctx,
                settings: MesoOverlaySettings::default(),
                grid: Some(grid()),
                has_sounding: false,
                barnes_status: None,
                width,
            };
            // A new egui Area measures its contents in an invisible first pass.
            dock.frame(vec![]);
            dock
        }

        fn rect(&self) -> Rect {
            self.ctx
                .memory(|m| m.area_rect(egui::Id::new(DOCK_ID)))
                .unwrap()
        }

        fn frame(&mut self, events: Vec<Event>) -> (FullOutput, MesoPanelAction) {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(self.width, 600.0))),
                events,
                ..Default::default()
            };
            let mut action = MesoPanelAction::default();
            let output = self.ctx.run_ui(input, |ui| {
                let map = ui.available_rect_before_wrap();
                action = draw_meso_toolbar(
                    ui,
                    &mut self.settings,
                    self.grid.as_ref(),
                    self.has_sounding,
                    self.barnes_status.as_deref(),
                );
                assert_eq!(ui.available_rect_before_wrap(), map);
            });
            (output, action)
        }

        fn click(&mut self, label: &str) -> MesoPanelAction {
            let output = self.frame(vec![]).0;
            let pos = text(&output, label).visual_bounding_rect().center();
            let button = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            self.frame(vec![Event::PointerMoved(pos), button(true), button(false)])
                .1
        }
    }

    fn text<'a>(output: &'a FullOutput, label: &str) -> &'a egui::epaint::TextShape {
        // Prefer a popup choice over a matching preset underneath it.
        for shape in output.shapes.iter().rev() {
            if let Shape::Text(t) = &shape.shape
                && t.galley.text() == label
            {
                assert!(
                    shape.clip_rect.contains_rect(t.visual_bounding_rect()),
                    "clipped {label} at {:?} within {:?}",
                    t.visual_bounding_rect(),
                    shape.clip_rect
                );
                return t;
            }
        }
        panic!("missing {label}");
    }

    #[test]
    fn quick_and_overflow_presets_apply_their_overlays() {
        let mut bar = Dock::new(1600.0);
        let mut covered = Vec::new();
        for &(preset, label) in FRONTIER.iter().chain(CLASSIC).chain(MORE) {
            if MORE.contains(&(preset, label)) {
                bar.click("More presets");
            }
            let mut expected = bar.settings;
            preset.apply(&mut expected);
            assert!(bar.click(label).changed, "{label}");
            assert_eq!(bar.settings, expected, "{label}");
            assert!(!bar.frame(vec![]).1.changed);
            covered.push(preset);
        }
        assert_eq!(covered.len(), MesoPreset::ALL.len());
        assert!(MesoPreset::ALL.iter().all(|p| covered.contains(p)));
    }

    #[test]
    fn frontier_hover_explains_the_diagnostic_without_applying_it() {
        for (label, detail) in [
            ("ECAPE", "buoyant energy"),
            ("0-500m TOR", "streamwise vorticity"),
            ("VPPGF Suction", "pressure gradient"),
            ("Dryline / Frnt", "moisture flux convergence"),
        ] {
            let mut dock = Dock::new(360.0);
            dock.ctx.global_style_mut(|style| {
                style.interaction.tooltip_delay = 0.0;
                style.interaction.show_tooltips_only_when_still = false;
            });
            let before = dock.settings;
            let output = dock.frame(vec![]).0;
            let pos = text(&output, label).visual_bounding_rect().center();
            dock.frame(vec![Event::PointerMoved(pos)]);
            let output = dock.frame(vec![]).0;
            assert!(
                output.shapes.iter().any(|shape| {
                    matches!(&shape.shape, Shape::Text(t) if t.galley.text().contains(detail))
                }),
                "{label}"
            );
            assert_eq!(dock.settings, before);
        }
    }

    #[test]
    fn barnes_refresh_is_a_single_action_without_a_grid() {
        let mut bar = Dock::new(360.0);
        bar.grid = None;
        let before = bar.settings;
        let action = bar.click(BARNES);
        assert!(action.refresh_barnes_surface);
        assert!(!action.open_arwen_studio && !action.clear_sounding && !action.changed);
        assert_eq!(bar.settings, before);
        let status = "Barnes SFC 14:00Z / 138 stations";
        bar.barnes_status = Some(status.into());
        let (output, idle) = bar.frame(vec![]);
        assert!(!idle.refresh_barnes_surface);
        let format = &text(&output, status).galley.job.sections[0].format;
        assert_eq!(format.font_id.family, egui::FontFamily::Monospace);
        assert_eq!(format.color, ACCENT_EMERALD);
        bar.grid = Some(grid());
        assert!(bar.click(BARNES).refresh_barnes_surface);
    }

    #[test]
    fn plot_only_toggles_independently_and_enables_the_overlay() {
        let mut bar = Dock::new(360.0);
        let mut expected = bar.settings;
        for plot_only in [true, false] {
            assert!(bar.click("Plot Only").changed);
            expected.enabled = true;
            expected.plot_only = plot_only;
            assert_eq!(bar.settings, expected);
            let output = bar.frame(vec![]).0;
            text(&output, "On");
            text(&output, "Barbs");
        }
    }

    #[test]
    fn header_fits_both_font_stacks_across_dock_widths() {
        let mut dock = Dock::new(1280.0);
        for default_fonts in [false, true] {
            if default_fonts {
                dock.ctx.set_fonts(egui::FontDefinitions::default());
            }
            for source in ["ARWEN WRF", "LIVE BARNES", "STANDBY"] {
                dock.grid = match source {
                    "STANDBY" => None,
                    "LIVE BARNES" => Some(MesoGrid2D {
                        source_label: "Barnes ASOS/METAR".into(),
                        ..grid()
                    }),
                    _ => Some(grid()),
                };
                for scale in [1.0, 1.25, 1.5, 2.0] {
                    dock.ctx.set_pixels_per_point(scale);
                    dock.frame(vec![]);
                    for width in (250..=520).step_by(5) {
                        dock.width = width as f32;
                        dock.settings.enabled = width % 2 == 0;
                        let power = if dock.settings.enabled { "On" } else { "Off" };
                        let output = dock.frame(vec![]).0;
                        let rect = dock.rect();
                        assert!(rect.right() <= dock.width, "{width} {rect:?}");
                        let bounds = [TITLE, source, power, "Plot Only"]
                            .map(|label| text(&output, label).visual_bounding_rect());
                        for (i, label) in bounds.iter().enumerate() {
                            assert!(rect.contains_rect(*label), "{width} {label:?}");
                            assert!(bounds[..i].iter().all(|other| !other.intersects(*label)));
                        }
                        assert!((bounds[2].center().y - bounds[3].center().y).abs() <= 3.0);
                        if width == 520 {
                            assert!((bounds[0].center().y - bounds[3].center().y).abs() <= 3.0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn floating_card_keeps_rows_compact_and_the_entire_map_available() {
        let mut bar = Dock::new(1280.0);
        // Inspect the final divider alpha without the Area's entrance fade.
        bar.ctx.global_style_mut(|style| style.animation_time = 0.0);
        bar.has_sounding = true;
        let output = bar.frame(vec![]).0;
        let rect = bar.rect();
        assert_eq!(rect.min, pos2(84.0, 64.0));
        assert_eq!(rect.width(), 430.0);
        assert!(rect.height() <= 205.0, "{rect:?}");
        let dividers: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                Shape::LineSegment { points, stroke }
                    if stroke.color == Color32::from_white_alpha(14) && stroke.width == 1.0 =>
                {
                    Some(points[0].y)
                }
                _ => None,
            })
            .collect();
        assert_eq!(dividers.len(), 4);
        let rows = [TITLE, "ECAPE", "TOR", "Fill [STP]", "Barbs"];
        for (y, pair) in dividers.iter().zip(rows.windows(2)) {
            assert!(*y > text(&output, pair[0]).visual_bounding_rect().bottom());
            assert!(*y < text(&output, pair[1]).visual_bounding_rect().top());
        }
        for row in [
            &["SOTA MESOANALYSIS", "ARWEN WRF", "Off", "Plot Only"][..],
            &["ECAPE", "0-500m TOR", "VPPGF Suction", "Dryline / Frnt"],
            &["TOR", "SVR", "SFC", "Dryline", "Thermo", "Wind"],
            &["Fill [STP]", "Contour [SRH1]", "More presets"],
            &["Barbs", "Sounding", "Clear", BARNES],
        ] {
            let center_y = text(&output, row[0]).visual_bounding_rect().center().y;
            for label in row {
                let bounds = text(&output, label).visual_bounding_rect();
                assert!(rect.contains_rect(bounds), "{label}");
                assert!((bounds.center().y - center_y).abs() <= 3.0, "{label}");
            }
        }
        for row in [
            ["00:00Z", "Max ECAPE 1750", "Max SRH500 230"],
            ["Max STP-E 3.3", "Max VPPGF 5.0", "Max Td 42"],
        ] {
            let y = text(&output, row[0]).pos.y;
            for label in row {
                let badge = text(&output, label);
                assert!(rect.contains_rect(badge.visual_bounding_rect()), "{label}");
                assert!((badge.pos.y - y).abs() <= 1.0, "{label}");
            }
        }
    }

    #[test]
    fn badges_show_finite_domain_maxima_and_refresh_on_new_grid() {
        let mut bar = Dock::new(1600.0);
        let (output, _) = bar.frame(vec![]);
        text(&output, "00:00Z");
        for (label, color) in [
            ("Max ECAPE 1750", ACCENT_AMBER),
            ("Max SRH500 230", ACCENT_CRIMSON),
            ("Max STP-E 3.3", ACCENT_CRIMSON),
            ("Max VPPGF 5.0", ACCENT_EMERALD),
            ("Max Td 42", ACCENT_CYAN),
        ] {
            let badge = text(&output, label);
            let value = &badge.galley.job.sections.last().unwrap().format;
            assert_eq!(value.color, color);
            assert_eq!(value.font_id.family, egui::FontFamily::Monospace);
        }
        let next = bar.grid.as_mut().unwrap();
        next.id += 1;
        next.ecape.fill(f32::NAN);
        next.td2_f[1] = 72.0;
        bar.width = 360.0;
        let (wrapped, _) = bar.frame(vec![]);
        assert!(bar.rect().right() <= bar.width);
        text(&wrapped, "Max ECAPE —");
        text(&wrapped, "Max Td 72");
        bar.grid.as_mut().unwrap().source_label = "Barnes ASOS/METAR".into();
        let output = bar.frame(vec![]).0;
        for field in ["ECAPE", "SRH500", "STP-E", "VPPGF"] {
            text(&output, &format!("Max {field} —"));
        }
        text(&output, "Max Td 72");
    }

    #[test]
    fn empty_grid_offers_studio_before_overlay_is_enabled() {
        let mut bar = Dock::new(480.0);
        bar.grid = None;
        let (out, idle) = bar.frame(vec![]);
        text(&out, BARNES);
        text(&out, "STANDBY");
        assert!(!idle.open_arwen_studio);
        let action = bar.click(LAUNCH);
        assert!(action.open_arwen_studio);
        assert!(!action.changed && !action.clear_sounding);
    }

    #[test]
    fn source_tracks_the_grid_and_power_preserves_the_selected_plot() {
        let mut bar = Dock::new(1024.0);
        bar.barnes_status = Some("Fetching observations".into());
        text(&bar.frame(vec![]).0, "ARWEN WRF");
        bar.grid.as_mut().unwrap().source_label = "Barnes ASOS/METAR (138 stations)".into();
        text(&bar.frame(vec![]).0, "LIVE BARNES");
        assert!(bar.click("Dryline").changed);
        let enabled = bar.settings;
        assert!(bar.click("On").changed);
        assert_eq!(
            bar.settings,
            MesoOverlaySettings {
                enabled: false,
                ..enabled
            }
        );
        assert!(bar.click("Off").changed);
        assert_eq!(bar.settings, enabled);
    }

    #[test]
    fn opacity_drag_stops_at_twenty_and_one_hundred_percent() {
        let mut bar = Dock::new(800.0);
        let output = bar.frame(vec![]).0;
        let handle = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Circle(circle) => Some(circle.center),
                _ => None,
            })
            .expect("slider handle");
        bar.frame(vec![
            Event::PointerMoved(handle),
            Event::PointerButton {
                pos: handle,
                pressed: true,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]);
        for (offset, expected) in [(-100.0, 0.2), (100.0, 1.0)] {
            let (_, action) = bar.frame(vec![Event::PointerMoved(handle + vec2(offset, 0.0))]);
            assert!(action.changed);
            assert_eq!(bar.settings.opacity, expected);
        }
    }

    #[test]
    fn narrow_dock_keeps_the_rail_clear_and_popup_choices_reachable() {
        let mut dock = Dock::new(360.0);
        dock.has_sounding = true;
        dock.barnes_status = Some("Waiting for station observations. ".repeat(5));
        let output = dock.frame(vec![]).0;
        let rect = dock.rect();
        assert_eq!(rect.min, DOCK_POS);
        assert!(rect.right() <= dock.width);
        for label in ["Plot Only", "More presets", "Clear", BARNES, "Max Td 42"] {
            assert!(rect.contains_rect(text(&output, label).visual_bounding_rect()));
        }
        dock.click("Contour [SRH1]");
        assert!(dock.click("ECAPE").changed);
        assert_eq!(dock.settings.contour_field, Some(MesoField::Ecape));
        assert_eq!(dock.settings.fill_field, Some(MesoField::Stp));
        dock.click("Fill [STP]");
        assert!(dock.click("UH").changed);
        assert_eq!(dock.settings.fill_field, Some(MesoField::Uh25));
    }

    #[test]
    fn custom_fields_barbs_and_sounding_actions_are_independent() {
        let mut bar = Dock::new(800.0);
        bar.click("Thermo");
        bar.click("Fill [MLCAPE]");
        let menu = bar.frame(vec![]).0;
        text(&menu, "None");
        for &(group, _) in FIELD_GROUPS {
            text(&menu, group);
        }
        assert_eq!(
            FIELD_GROUPS.iter().map(|(_, f)| f.len()).sum::<usize>(),
            MesoField::ALL.len()
        );
        for &field in MesoField::ALL {
            text(&menu, field_code(field));
        }
        assert!(bar.click("RH").changed);
        assert_eq!(bar.settings.fill_field, Some(MesoField::Rh2m));
        assert!(bar.settings.enabled);
        bar.click("Contour [CIN]");
        assert!(bar.click("VPPGF").changed);
        assert_eq!(bar.settings.contour_field, Some(MesoField::Vppgf));
        bar.click("Contour [VPPGF]");
        assert!(bar.click("None").changed);
        assert_eq!(bar.settings.contour_field, None);
        assert!(bar.click("Barbs").changed);
        assert!(!bar.settings.show_wind_barbs);
        assert!(bar.click("Sounding").changed);
        assert!(bar.settings.sounding_click_mode);
        bar.has_sounding = true;
        let action = bar.click("Clear");
        assert!(action.clear_sounding && !action.changed);
        assert!(bar.click("Sounding").changed);
        assert!(!bar.settings.sounding_click_mode);
    }
}
