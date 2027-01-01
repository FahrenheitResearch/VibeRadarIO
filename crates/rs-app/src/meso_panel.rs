//! Floating mesoanalysis presets, overlay controls and domain maxima.

use std::sync::Arc;

use chrono::Timelike;
use egui::{Align, Color32, FontId, Id, Layout, Ui, emath::GuiRounding, pos2, vec2};
use rs_core::{MesoField, MesoGrid2D, MesoOverlaySettings, MesoPreset};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CRIMSON, ACCENT_CYAN, ACCENT_EMERALD, GLASS_PILL, GLASS_RIM,
    GLASS_SPECULAR, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, mono_readout,
};
use crate::ui_kit;

#[derive(Debug, Default)]
pub struct MesoPanelAction {
    pub changed: bool,
    /// Absolute SCIT request for callers that handle actions after drawing.
    /// Independent of the meso overlay power and boundary switches.
    pub show_storm_cones: Option<bool>,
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

/// Exercise the action-based SCIT path without a bound tracking switch.
#[cfg(test)]
pub fn draw_meso_toolbar(
    ui: &mut egui::Ui,
    settings: &mut MesoOverlaySettings,
    grid: Option<&MesoGrid2D>,
    has_sounding: bool,
    barnes_status: Option<&str>,
) -> MesoPanelAction {
    // Retain the last request for the action-based caller. The bound entry
    // point also reflects changes from shortcuts and the tactical drawer.
    let id = Id::new("meso_storm_cones");
    let mut tracking = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(true);
    let action = draw_meso_toolbar_with_tracking(
        ui,
        settings,
        grid,
        has_sounding,
        barnes_status,
        &mut tracking,
    );
    if let Some(requested) = action.show_storm_cones {
        ui.data_mut(|d| d.insert_temp(id, requested));
    }
    action
}

fn dock_entrance(ctx: &egui::Context) -> f32 {
    let layer = egui::LayerId::new(egui::Order::Foreground, Id::new(DOCK_ID));
    let slide = Id::new("meso_dock_slide");
    // The caller skips the entire toolbar while closed. Reset on the first
    // visible pass, including when reopening a previously measured Area.
    if !ctx.memory(|m| m.areas().visible_last_frame(&layer)) {
        ctx.animate_bool_with_time(slide, false, 0.0);
        ctx.request_repaint();
    }
    if ctx.global_style().animation_time == 0.0 {
        return 1.0;
    }
    egui::emath::easing::quadratic_out(ctx.animate_bool_with_time(slide, true, 0.15))
}

/// Bind SCIT directly to the same switch as the tactical storm cones.
pub fn draw_meso_toolbar_with_tracking(
    ui: &mut Ui,
    settings: &mut MesoOverlaySettings,
    grid: Option<&MesoGrid2D>,
    has_sounding: bool,
    barnes_status: Option<&str>,
    show_storm_cones: &mut bool,
) -> MesoPanelAction {
    let mut action = MesoPanelAction::default();
    let before = *settings;
    let tracking_before = *show_storm_cones;
    let width = (ui.ctx().content_rect().right() - DOCK_POS.x - 6.0).clamp(160.0, DOCK_WIDTH);
    let entrance = dock_entrance(ui.ctx());
    let scale = ui.painter().pixels_per_point();
    let pos = (DOCK_POS - vec2(16.0 * (1.0 - entrance), 0.0)).round_to_pixels(scale);

    // Move the Area itself so the hit targets travel with their labels.
    egui::Area::new(Id::new(DOCK_ID))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .fade_in(false)
        .default_width(width)
        .show(ui.ctx(), |ui| {
            ui.multiply_opacity(entrance);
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
                footer(
                    ui,
                    settings,
                    show_storm_cones,
                    grid,
                    barnes_status,
                    &mut action,
                );
            });
            let rect = card.response.rect;
            ui.painter().hline(
                rect.left() + 12.0..=rect.right() - 12.0,
                rect.top().round_to_pixels(scale) + 0.5 / scale,
                egui::Stroke::new(scale.recip(), GLASS_SPECULAR),
            );
        });
    action.changed = *settings != before;
    action.show_storm_cones = (*show_storm_cones != tracking_before).then_some(*show_storm_cones);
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
    settings: &mut MesoOverlaySettings,
    show_storm_cones: &mut bool,
    grid: Option<&MesoGrid2D>,
    barnes_status: Option<&str>,
    action: &mut MesoPanelAction,
) {
    if let Some(status) = barnes_status.map(str::trim).filter(|s| !s.is_empty()) {
        ui.add(egui::Label::new(mono_readout(status, ACCENT_EMERALD).size(11.0)).truncate())
            .on_hover_text(status);
    }
    if let Some(grid) = grid {
        ui.spacing_mut().interact_size.y = 18.0;
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        ui.horizontal_wrapped(|ui| draw_maxima(ui, settings, show_storm_cones, grid));
        // A peak click can change the active fill on this same pass.
        if settings.enabled
            && let Some(field) = settings.fill_field.or(settings.contour_field)
        {
            active_field_footer(ui, grid, field);
        }
    } else {
        action.open_arwen_studio = ui_kit::pill_button(ui, LAUNCH, false, ACCENT_AMBER).clicked();
    }
}

fn field_source(grid: &MesoGrid2D, field: MesoField) -> (String, Color32) {
    let barnes = is_barnes(grid);
    // Barnes zero-fills diagnostics that require a model column.
    let available = !barnes
        || matches!(
            field,
            MesoField::Temp2m
                | MesoField::Dewpoint2m
                | MesoField::Rh2m
                | MesoField::Mslp
                | MesoField::Wind10m
                | MesoField::Mfc
                | MesoField::Frontogenesis
        );
    let unit = match field.unit() {
        _ if !available => "N/A",
        "" => "unitless",
        unit => unit,
    };
    if barnes {
        return (format!("BARNES ASOS · {unit}"), ACCENT_EMERALD);
    }
    let dx = grid.dx_m.round();
    let caption = if !dx.is_finite() || dx <= 0.0 {
        format!("ARWEN WRF · {unit}")
    } else if dx % 1000.0 == 0.0 {
        format!("ARWEN {}KM · {unit}", dx / 1000.0)
    } else {
        format!("ARWEN {dx}M · {unit}")
    };
    (caption, ACCENT_AMBER)
}

fn active_field_footer(ui: &mut Ui, grid: &MesoGrid2D, field: MesoField) {
    let (caption, accent) = field_source(grid, field);
    ui.horizontal(|ui| {
        let scale = ui.painter().pixels_per_point();
        let width = ui.available_width();
        let font = FontId::monospace(11.0);
        let mut galley = ui.painter().layout_no_wrap(caption, font, accent);
        // Keep even the longest native units intact on a narrow dock.
        if galley.size().x > width - 12.0 {
            let size = 11.0 * (width - 12.0) / galley.size().x;
            galley =
                ui.painter()
                    .layout_no_wrap(galley.text().into(), FontId::monospace(size), accent);
        }
        let size = vec2((galley.size().x + 12.0).min(width), 18.0);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Label, ui.is_enabled(), galley.text())
        });
        let rect = rect.round_to_pixels(scale);
        ui.painter().rect(
            rect,
            9.0,
            accent.gamma_multiply(0.13),
            egui::Stroke::new(scale.recip(), accent.gamma_multiply(0.5)),
            egui::StrokeKind::Inside,
        );
        let pos = (rect.center() - galley.size() * 0.5).round_to_pixels(scale);
        ui.painter().galley(pos, galley, accent);
        response.on_hover_ui(|ui| {
            ui.label(field.label());
            ui.label(&grid.source_label);
        });
        if ui.available_width() >= 48.0 {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(field.label())
                        .size(11.0)
                        .color(TEXT_SECONDARY),
                )
                .truncate(),
            );
        }
    });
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
const PEAKS: [(MesoField, &str, [f32; 3], &str); 4] = [
    (
        MesoField::StpEff,
        "Max STP-Eff ",
        [0.5, 1.0, 3.0],
        "The dimensionless Significant Tornado Parameter combines mixed-layer CAPE, inhibition and cloud-base height with effective SRH and bulk shear. Elevated inflow or shear below 12.5 m/s gives zero.",
    ),
    (
        MesoField::Ecape,
        "Max ECAPE ",
        [500.0, 1500.0, 3000.0],
        "Buoyant energy of a surface parcel after entrainment of environmental air. The calculation uses storm-relative inflow in the lowest kilometre.",
    ),
    (
        MesoField::Srh05,
        "Max 0–500m SRH ",
        [50.0, 100.0, 200.0],
        "The vertical integral of storm-relative wind dotted with horizontal vorticity from the surface to 500 m above ground, using Bunkers right-moving storm motion.",
    ),
    (
        MesoField::Vppgf,
        "Max VPPGF ",
        [2.0, 6.0, 10.0],
        "Vertical acceleration from the dynamic perturbation pressure gradient, averaged over 0.5–3 km above ground. Positive values indicate upward acceleration.",
    ),
];

fn peak_color(value: f32, [green, amber, red]: [f32; 3]) -> Color32 {
    if !value.is_finite() {
        TEXT_MUTED
    } else if value >= red {
        ACCENT_CRIMSON
    } else if value >= amber {
        ACCENT_AMBER
    } else if value >= green {
        ACCENT_EMERALD
    } else {
        ACCENT_CYAN
    }
}

fn peak_reading(value: f32, decimals: usize) -> String {
    if !value.is_finite() {
        "—".into()
    } else if value.abs() >= 100_000.0 {
        format!("{value:.0e}")
    } else {
        format!("{value:.decimals$}")
    }
}

struct PeakSnapshot {
    grid_id: u64,
    readings: [(String, Color32, bool); PEAKS.len()],
    dewpoint: String,
    dewpoint_color: Color32,
}

// Scan and format once per grid, outside the UI data lock. Arc keeps cache
// hits from copying the formatted strings on each pass.
fn peak_snapshot(ui: &Ui, grid: &MesoGrid2D) -> Arc<PeakSnapshot> {
    let surface_only = is_barnes(grid);
    let id = ui.id().with(("domain_maxima", surface_only));
    if let Some(snapshot) = ui.data(|d| d.get_temp::<Arc<PeakSnapshot>>(id))
        && snapshot.grid_id == grid.id
    {
        return snapshot;
    }
    let readings = PEAKS.map(|(field, _, breaks, _)| {
        // Surface-only grids zero-fill fields that require a model column.
        let value = if surface_only {
            f32::NAN
        } else {
            grid.max_value(field)
        };
        let decimals = usize::from(matches!(field, MesoField::StpEff | MesoField::Vppgf));
        (
            peak_reading(value, decimals),
            peak_color(value, breaks),
            value.is_finite(),
        )
    });
    let dewpoint = grid.max_value(MesoField::Dewpoint2m);
    let snapshot = Arc::new(PeakSnapshot {
        grid_id: grid.id,
        readings,
        dewpoint: format!("Max Td {}", peak_reading(dewpoint, 0)),
        dewpoint_color: peak_color(dewpoint, [50.0, 60.0, 70.0]),
    });
    ui.data_mut(|d| d.insert_temp(id, Arc::clone(&snapshot)));
    snapshot
}

fn paint_peak(
    ui: &Ui,
    response: &egui::Response,
    caption: &str,
    reading: &str,
    value_color: Color32,
    active: bool,
    accent: Color32,
) {
    let painter = ui.painter();
    let scale = painter.pixels_per_point();
    let px = scale.recip();
    let rect = response.rect.round_to_pixels(scale);
    let focus = response.hovered() || response.has_focus();
    let rim = if active {
        accent
    } else if focus {
        accent.gamma_multiply(0.65)
    } else {
        GLASS_RIM
    };
    let face = GLASS_PILL.lerp_to_gamma(
        accent,
        if active {
            0.14
        } else if focus {
            0.08
        } else {
            0.0
        },
    );
    painter.rect(
        rect,
        5.0,
        face,
        egui::Stroke::new(px, rim),
        egui::StrokeKind::Inside,
    );
    painter.hline(
        rect.left() + 6.0..=rect.right() - 6.0,
        rect.top() + px * 0.5,
        egui::Stroke::new(px, GLASS_SPECULAR),
    );

    let label = egui::TextFormat::simple(FontId::proportional(11.0), TEXT_SECONDARY);
    let value = egui::TextFormat::simple(FontId::monospace(11.0), value_color);
    let mut job = egui::text::LayoutJob {
        text: String::with_capacity(caption.len() + reading.len()),
        sections: Vec::with_capacity(2),
        ..Default::default()
    };
    // Reuse the last gap, not the galley (its font atlas may change). Only
    // remeasure if the rendered text no longer fits the two 7-point insets.
    let gap_id = response.id.with("peak_gap");
    let gap = ui.data(|d| d.get_temp::<f32>(gap_id)).unwrap_or_default();
    job.append(caption, 0.0, label);
    job.append(reading, gap, value);
    let mut galley = painter.layout_job(job);
    let adjusted = (gap + rect.width() - 14.0 - galley.size().x).max(0.0);
    if (adjusted - gap).abs() > px * 0.5 {
        let mut job = (*galley.job).clone();
        job.sections[1].leading_space = adjusted;
        galley = painter.layout_job(job);
        ui.data_mut(|d| d.insert_temp(gap_id, adjusted));
    }
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            active,
            galley.text(),
        )
    });
    let pos = (rect.center() - galley.size() * 0.5).round_to_pixels(scale);
    painter.galley(pos, galley, TEXT_PRIMARY);
}

fn draw_maxima(
    ui: &mut Ui,
    settings: &mut MesoOverlaySettings,
    tracking: &mut bool,
    grid: &MesoGrid2D,
) {
    let snapshot = peak_snapshot(ui, grid);

    // Three columns on desktop. Wrap whole buttons, never individual glyphs.
    let gap = ui.spacing().item_spacing.x;
    let columns = ((ui.available_width() + gap) / (130.0 + gap))
        .floor()
        .clamp(1.0, 3.0);
    let width = ((ui.available_width() + gap) / columns).floor() - gap;
    let size = vec2(width, ui.spacing().interact_size.y);
    let (stamp, time) = ui.allocate_exact_size(size, egui::Sense::hover());
    let scale = ui.painter().pixels_per_point();
    let center = stamp.center().round_to_pixels(scale);
    ui.painter().text(
        pos2(stamp.left() + 4.0, center.y),
        egui::Align2::LEFT_CENTER,
        format_args!(
            "{:02}:{:02}Z",
            grid.timestamp_utc.hour(),
            grid.timestamp_utc.minute()
        ),
        FontId::monospace(11.0),
        ACCENT_CYAN,
    );
    ui.painter().text(
        pos2(stamp.right() - 4.0, center.y),
        egui::Align2::RIGHT_CENTER,
        &snapshot.dewpoint,
        FontId::monospace(11.0),
        snapshot.dewpoint_color,
    );
    time.on_hover_ui(|ui| {
        ui.set_max_width(ui.spacing().tooltip_width);
        ui.label(format!(
            "{} | {} UTC\nMaximum 2 m dewpoint (°F)",
            grid.source_label,
            grid.timestamp_utc.format("%Y-%m-%d %H:%M")
        ));
    });

    // Resolve all clicks before painting so only the new fill is lit on this pass.
    let buttons = PEAKS.map(|(field, ..)| {
        let (_, response) = ui.allocate_exact_size(size, egui::Sense::click());
        if response.clicked() {
            settings.fill_field = Some(field);
            settings.enabled = true;
        }
        response
    });
    for (((field, label, _, detail), (reading, color, available)), response) in
        PEAKS.into_iter().zip(&snapshot.readings).zip(buttons)
    {
        paint_peak(
            ui,
            &response,
            label,
            reading,
            *color,
            settings.enabled && settings.fill_field == Some(field),
            ACCENT_CYAN,
        );
        response.on_hover_ui(|ui| {
            ui.set_max_width((ui.ctx().content_rect().width() - 32.0).clamp(1.0, 300.0));
            let title = format!("{} {}", field.label(), field.unit());
            ui.label(
                egui::RichText::new(title.trim_end())
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.label(detail);
            if !available {
                ui.label("Unavailable in this grid.");
            }
        });
    }
    let (_, scit) = ui.allocate_exact_size(size, egui::Sense::click());
    if scit.clicked() {
        *tracking = !*tracking;
    }
    paint_peak(
        ui,
        &scit,
        "SCIT ",
        if *tracking { "On" } else { "Off" },
        if *tracking { ACCENT_AMBER } else { TEXT_MUTED },
        *tracking,
        ACCENT_AMBER,
    );
    scit.on_hover_text("Storm Cell Identification and Tracking\nTracks radar reflectivity cores of at least 45 dBZ and 8 km² across up to six volume scans. Toggle storm tracks and forecast cones.");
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
        height: f32,
        scale: f32,
        tracking: Option<bool>,
    }

    impl Dock {
        fn new(width: f32) -> Self {
            let ctx = egui::Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            ctx.global_style_mut(|style| style.animation_time = 0.0);
            let mut dock = Self {
                ctx,
                settings: MesoOverlaySettings::default(),
                grid: Some(grid()),
                has_sounding: false,
                barnes_status: None,
                width,
                height: 600.0,
                scale: 1.0,
                tracking: Some(true),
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
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    vec2(self.width, self.height),
                )),
                events,
                ..Default::default()
            };
            input
                .viewports
                .get_mut(&egui::ViewportId::ROOT)
                .unwrap()
                .native_pixels_per_point = Some(self.scale);
            let mut action = MesoPanelAction::default();
            let output = self.ctx.run_ui(input, |ui| {
                let map = ui.available_rect_before_wrap();
                action = if let Some(tracking) = &mut self.tracking {
                    draw_meso_toolbar_with_tracking(
                        ui,
                        &mut self.settings,
                        self.grid.as_ref(),
                        self.has_sounding,
                        self.barnes_status.as_deref(),
                        tracking,
                    )
                } else {
                    draw_meso_toolbar(
                        ui,
                        &mut self.settings,
                        self.grid.as_ref(),
                        self.has_sounding,
                        self.barnes_status.as_deref(),
                    )
                };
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
    fn peak_buttons_select_only_the_fill_and_scit_toggles_independently() {
        let mut dock = Dock::new(1280.0);
        dock.settings.plot_only = true;
        dock.settings.sounding_click_mode = true;
        let before = dock.settings;
        for (label, field) in [
            ("Max STP-Eff 3.3", MesoField::StpEff),
            ("Max ECAPE 1750", MesoField::Ecape),
            ("Max 0–500m SRH 230", MesoField::Srh05),
            ("Max VPPGF 5.0", MesoField::Vppgf),
        ] {
            assert!(dock.click(label).changed);
            assert_eq!(
                dock.settings,
                MesoOverlaySettings {
                    enabled: true,
                    fill_field: Some(field),
                    ..before
                }
            );
            assert!(!dock.click(label).changed);
            assert_eq!(dock.tracking, Some(true));
        }
        let selected = dock.settings;
        for (label, expected) in [("SCIT On", false), ("SCIT Off", true)] {
            assert!(!dock.click(label).changed);
            assert_eq!(dock.tracking, Some(expected));
            assert_eq!(dock.settings, selected);
        }
    }

    #[test]
    fn scit_emits_one_request_per_click_without_changing_overlay_power() {
        let mut dock = Dock::new(1280.0);
        dock.tracking = None;
        let before = dock.settings;
        for (label, expected) in [("SCIT On", false), ("SCIT Off", true)] {
            let action = dock.click(label);
            assert_eq!(action.show_storm_cones, Some(expected));
            assert!(!action.changed);
            assert_eq!(dock.frame(vec![]).1.show_storm_cones, None);
            assert_eq!(dock.settings, before);
        }
    }

    #[test]
    fn peak_tooltips_explain_the_physics_without_selecting() {
        let mut dock = Dock::new(1280.0);
        dock.ctx.global_style_mut(|style| {
            style.interaction.tooltip_delay = 0.0;
            style.interaction.show_tooltips_only_when_still = false;
        });
        let before = dock.settings;
        for (label, detail) in [
            ("Max STP-Eff 3.3", "12.5 m/s"),
            ("Max ECAPE 1750", "entrainment"),
            ("Max 0–500m SRH 230", "Bunkers"),
            ("Max VPPGF 5.0", "0.5–3 km"),
            ("SCIT On", "45 dBZ"),
        ] {
            let output = dock.frame(vec![]).0;
            let pos = text(&output, label).visual_bounding_rect().center();
            dock.frame(vec![Event::PointerMoved(pos)]);
            // Allow the previous tooltip to close and the next Area to measure.
            dock.frame(vec![]);
            let output = dock.frame(vec![]).0;
            assert!(
                output.shapes.iter().any(|shape| {
                    matches!(&shape.shape, Shape::Text(t) if t.galley.text().contains(detail))
                }),
                "missing {detail} for {label}"
            );
            assert_eq!(dock.settings, before);
            assert_eq!(dock.tracking, Some(true));
        }
    }

    #[test]
    fn native_4k_hidpi_dock_has_single_line_text_and_pixel_aligned_peaks() {
        let mut dock = Dock::new(1920.0);
        dock.has_sounding = true;
        dock.settings.enabled = true;
        dock.settings.fill_field = Some(MesoField::Srh05);
        #[cfg(windows)]
        dock.ctx.fonts(|fonts| {
            for (family, face) in [
                (egui::FontFamily::Proportional, "SegUIVar.ttf"),
                (egui::FontFamily::Monospace, "CascadiaMono.ttf"),
            ] {
                if std::path::Path::new(r"C:\Windows\Fonts")
                    .join(face)
                    .exists()
                {
                    assert_eq!(fonts.definitions().families[&family][0], face);
                }
            }
        });
        for scale in [1.0, 1.25, 1.5, 2.0] {
            dock.scale = scale;
            dock.width = 3840.0 / scale;
            dock.height = 2160.0 / scale;
            let output = dock.frame(vec![]).0;
            assert_eq!(output.pixels_per_point, scale);
            let mut seen = Vec::new();
            for shape in &output.shapes {
                let Shape::Text(t) = &shape.shape else {
                    continue;
                };
                let bounds = t.visual_bounding_rect();
                let label = t.galley.text();
                assert!(
                    shape.clip_rect.contains_rect(bounds) && dock.rect().contains_rect(bounds),
                    "{scale}x clipped {label} {bounds:?} in {:?}",
                    shape.clip_rect
                );
                assert!(
                    t.galley.rows.len() == 1 && !t.galley.elided,
                    "{scale}x wrapped {label}"
                );
                assert!(
                    seen.iter().all(|b| !bounds.intersects(*b)),
                    "{scale}x overlap {label}"
                );
                seen.push(bounds);
            }
            for (label, color) in [
                ("Max STP-Eff 3.3", GLASS_RIM),
                ("Max ECAPE 1750", GLASS_RIM),
                ("Max 0–500m SRH 230", ACCENT_CYAN),
                ("Max VPPGF 5.0", GLASS_RIM),
                ("SCIT On", ACCENT_AMBER),
            ] {
                let ink = text(&output, label).visual_bounding_rect();
                assert!(output.shapes.iter().any(|s| {
                    matches!(&s.shape, Shape::Rect(r) if r.rect.shrink(1.0 / scale).contains_rect(ink)
                        && r.rect == r.rect.round_to_pixels(scale)
                        && r.stroke == egui::Stroke::new(1.0 / scale, color))
                }), "{scale}x {label} {ink:?}");
            }
        }
    }

    #[test]
    fn dock_reopens_with_clickable_peaks_during_the_slide() {
        let mut dock = Dock::new(1280.0);
        dock.ctx
            .global_style_mut(|style| style.animation_time = 0.15);
        for label in ["Max ECAPE 1750", "Max STP-Eff 3.3"] {
            let _ = dock.ctx.run_ui(RawInput::default(), |_| {});
            dock.frame(vec![]);
            let start = dock.rect().left();
            assert!(start < DOCK_POS.x);
            let output = dock.frame(vec![]).0;
            let alpha = text(&output, label).fallback_color.a();
            assert!(alpha > 0 && alpha < 255);
            assert!(dock.click(label).changed);
            assert!(dock.rect().left() > start && dock.rect().left() < DOCK_POS.x);
            for _ in 0..6 {
                dock.frame(vec![]);
            }
            assert_eq!(dock.rect().min, DOCK_POS);
            assert_eq!(text(&dock.frame(vec![]).0, label).fallback_color.a(), 255);
        }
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
                    dock.scale = scale;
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
            ["00:00Z", "Max STP-Eff 3.3", "Max ECAPE 1750"],
            ["Max 0–500m SRH 230", "Max VPPGF 5.0", "SCIT On"],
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
            ("Max 0–500m SRH 230", ACCENT_CRIMSON),
            ("Max STP-Eff 3.3", ACCENT_CRIMSON),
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
        for field in ["ECAPE", "0–500m SRH", "STP-Eff", "VPPGF"] {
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
    fn footer_tracks_active_layer_grid_spacing_and_barnes_availability() {
        let mut dock = Dock::new(1280.0);
        dock.barnes_status = Some("Fetching observations".into());
        dock.click("Max ECAPE 1750");
        text(&dock.frame(vec![]).0, "ARWEN 1KM · J/kg");
        dock.grid.as_mut().unwrap().dx_m = 750.0;
        dock.settings.fill_field = None;
        dock.settings.contour_field = Some(MesoField::Vppgf);
        text(&dock.frame(vec![]).0, "ARWEN 750M · 1e-2 m/s²");
        dock.settings.fill_field = Some(MesoField::StpEff);
        text(&dock.frame(vec![]).0, "ARWEN 750M · unitless");

        dock.grid.as_mut().unwrap().source_label = "Barnes ASOS/METAR (138 stations)".into();
        text(&dock.frame(vec![]).0, "BARNES ASOS · N/A");
        dock.click("Dryline");
        text(&dock.frame(vec![]).0, "BARNES ASOS · °F");
        for enabled in [false, true] {
            dock.settings.enabled = enabled;
            if enabled {
                dock.settings.fill_field = None;
                dock.settings.contour_field = None;
            }
            assert!(!dock.frame(vec![]).0.shapes.iter().any(|s| {
                matches!(&s.shape, Shape::Text(t) if t.galley.text().starts_with("BARNES ASOS ·"))
            }));
        }
    }

    #[test]
    fn source_pill_preserves_native_units_and_pixel_alignment_across_dpi() {
        let mut dock = Dock::new(1280.0);
        dock.settings.enabled = true;
        dock.height = 1080.0;
        for scale in [1.0, 1.25, 1.5, 2.0] {
            dock.scale = scale;
            for width in [250.0, 360.0, 1280.0] {
                dock.width = width;
                for (source, field, caption, accent) in [
                    ("ArWen", MesoField::Srh05, "ARWEN 1KM · m²/s²", ACCENT_AMBER),
                    (
                        "Barnes ASOS/METAR",
                        MesoField::Frontogenesis,
                        "BARNES ASOS · K/100km/3h",
                        ACCENT_EMERALD,
                    ),
                ] {
                    dock.grid.as_mut().unwrap().source_label = source.into();
                    dock.settings.fill_field = Some(field);
                    let output = dock.frame(vec![]).0;
                    let pill = text(&output, caption);
                    let format = &pill.galley.job.sections[0].format;
                    assert_eq!(format.font_id.family, egui::FontFamily::Monospace);
                    assert_eq!(format.color, accent);
                    assert!(pill.galley.rows.len() == 1 && !pill.galley.elided);
                    let ink = pill.visual_bounding_rect();
                    assert!(dock.rect().contains_rect(ink) && dock.rect().right() <= width);
                    assert!(output.shapes.iter().any(|s| {
                        matches!(&s.shape, Shape::Rect(r) if r.rect.shrink(1.0 / scale).contains_rect(ink)
                            && r.rect == r.rect.round_to_pixels(scale)
                            && r.stroke == egui::Stroke::new(1.0 / scale, accent.gamma_multiply(0.5)))
                    }), "{scale}x {width} {caption} {ink:?}");
                }
            }
        }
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
