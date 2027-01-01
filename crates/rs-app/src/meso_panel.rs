//! WOOF / ArWen plot presets, mesoanalysis controls, and domain maxima.

use egui::{Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, Ui, vec2};
use rs_core::{MesoField, MesoGrid2D, MesoOverlaySettings, MesoPreset};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_SVR, ACCENT_WARN_TOR, BG_CANVAS,
    BG_PANEL, BG_SURFACE, TEXT_MUTED, TEXT_PRIMARY, draw_bevel_rect, mono_readout, pill_badge,
};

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
const BARNES: &str = "[LIVE BARNES SFC (B)]";

const CLASSIC: &[(MesoPreset, &str)] = &[
    (MesoPreset::SupercellStp, "TOR"),
    (MesoPreset::EhiSevere, "SVR"),
    (MesoPreset::SurfaceTemp, "SFC"),
    (MesoPreset::SurfaceTempTd, "DRYLINE"),
    (MesoPreset::InstabilityCape, "THERMO"),
    (MesoPreset::KinematicsShear, "WIND"),
    (MesoPreset::SurfaceRh, "SFC RH"),
    (MesoPreset::SurfaceWind, "WND10"),
    (MesoPreset::UpdraftHelicity, "UH25"),
    (MesoPreset::Vorticity500, "500 VORT"),
    (MesoPreset::RadarOnly, "RADAR"),
];
const FRONTIER: &[(MesoPreset, &str)] = &[
    (MesoPreset::EntrainingCape, "ECAPE"),
    (MesoPreset::TornadoLowLevel, "TOR 0-500m"),
    (MesoPreset::DynamicSuction, "VPPGF SUCTION"),
    (MesoPreset::BoundaryInitiation, "DRYLINE/FRNT"),
];

const FIELD_GROUPS: &[(&str, &[MesoField])] = &[
    (
        "FRONTIER SOTA",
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
        "SURFACE / BOUNDARY",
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
        "THERMO / SEVERE",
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

/// Draw before the central map. A live grid keeps the controls available in radar-only mode.
pub fn draw_meso_toolbar(
    ui: &mut egui::Ui,
    settings: &mut MesoOverlaySettings,
    grid: Option<&MesoGrid2D>,
    has_sounding: bool,
    barnes_status: Option<&str>,
) -> MesoPanelAction {
    let mut action = MesoPanelAction::default();
    let before = *settings;
    let panel = egui::Panel::top("meso_analysis_bar")
        .frame(
            Frame::new()
                .fill(BG_PANEL)
                .inner_margin(Margin::symmetric(5, 4)),
        )
        .show_inside(ui, |ui| {
            compact_controls(ui);
            ui.horizontal_wrapped(|ui| {
                row_label(ui, "CLASSIC", ACCENT_PHOSPHOR);
                presets(ui, settings, CLASSIC, ACCENT_PHOSPHOR);
                if chip(ui, "PLOT ONLY", settings.plot_only, ACCENT_PHOSPHOR)
                    .on_hover_text("Show the analysis without radar echoes")
                    .clicked()
                {
                    settings.plot_only = !settings.plot_only;
                    settings.enabled = true;
                }
                ui.separator();
                action.refresh_barnes_surface = panel_button(ui, BARNES, false, ACCENT_PHOSPHOR)
                    .on_hover_text("Refresh live ASOS/METAR Barnes surface analysis (B)")
                    .clicked();
                if let Some(status) = barnes_status.filter(|s| !s.is_empty()) {
                    ui.add(
                        egui::Label::new(mono_readout(status, ACCENT_PHOSPHOR).size(11.0)).wrap(),
                    );
                }
                if let Some(grid) = grid {
                    let valid = grid.timestamp_utc.format("%H:%MZ").to_string();
                    ui.allocate_ui_with_layout(
                        vec2(55.0, ui.spacing().interact_size.y),
                        Layout::left_to_right(Align::Center),
                        |ui| pill_badge(ui, &valid, BG_SURFACE, ACCENT_CYAN),
                    )
                    .response
                    .on_hover_text(format!(
                        "Analysis valid {} UTC",
                        grid.timestamp_utc.format("%Y-%m-%d %H:%M")
                    ));
                    draw_maxima(ui, grid);
                } else {
                    action.open_arwen_studio =
                        panel_button(ui, LAUNCH, false, TEXT_PRIMARY).clicked();
                }
            });
            ui.horizontal_wrapped(|ui| {
                row_label(ui, "SOTA FRONTIER", ACCENT_AMBER);
                presets(ui, settings, FRONTIER, ACCENT_AMBER);
                ui.separator();
                let fill_selected =
                    field_menu(ui, "FILL", &mut settings.fill_field, ACCENT_PHOSPHOR);
                let contour_selected =
                    field_menu(ui, "CONTOUR", &mut settings.contour_field, ACCENT_AMBER);
                if fill_selected || contour_selected {
                    settings.enabled = true;
                }
                if chip(ui, "BARBS", settings.show_wind_barbs, ACCENT_PHOSPHOR).clicked() {
                    settings.show_wind_barbs = !settings.show_wind_barbs;
                    settings.enabled = true;
                }
                opacity_slider(ui, &mut settings.opacity);
                ui.separator();
                if chip(ui, "SOUNDING", settings.sounding_click_mode, ACCENT_AMBER)
                    .on_hover_text(SOUNDING_HINT)
                    .clicked()
                {
                    settings.sounding_click_mode = !settings.sounding_click_mode;
                }
                if has_sounding {
                    action.clear_sounding = panel_button(ui, "CLEAR", false, TEXT_PRIMARY)
                        .on_hover_text("Clear sounding")
                        .clicked();
                }
            });
            // The first pass after wrapping is clipped to the previous panel height.
            if ui.min_rect().bottom() > ui.clip_rect().bottom() {
                ui.ctx().request_discard("mesoanalysis toolbar wrapped");
            }
        });
    draw_bevel_rect(
        ui.painter(),
        panel.response.rect,
        Color32::TRANSPARENT,
        false,
    );
    action.changed = *settings != before;
    action
}

fn compact_controls(ui: &mut Ui) {
    ui.spacing_mut().item_spacing = vec2(2.0, 2.0);
    ui.spacing_mut().button_padding = vec2(4.0, 1.0);
    ui.spacing_mut().interact_size.y = 21.0;
    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
}

fn row_label(ui: &mut Ui, label: &str, color: Color32) {
    ui.add_sized(
        [98.0, 21.0],
        egui::Label::new(mono_readout(label, color).size(11.0)),
    );
}

fn presets(
    ui: &mut Ui,
    settings: &mut MesoOverlaySettings,
    presets: &[(MesoPreset, &str)],
    accent: Color32,
) {
    for &(preset, label) in presets {
        let mut candidate = *settings;
        preset.apply(&mut candidate);
        if chip(ui, label, candidate == *settings, accent)
            .on_hover_text(preset.label())
            .clicked()
        {
            *settings = candidate;
        }
    }
}

fn chip(ui: &mut Ui, label: &str, active: bool, accent: Color32) -> egui::Response {
    panel_button(
        ui,
        label,
        active,
        if active { accent } else { TEXT_PRIMARY },
    )
}

fn panel_button(ui: &mut Ui, label: &str, active: bool, color: Color32) -> egui::Response {
    let response = ui.add(
        egui::Button::new(mono_readout(label, color).size(11.0))
            .selected(active)
            .corner_radius(CornerRadius::ZERO),
    );
    draw_bevel_rect(
        ui.painter(),
        response.rect,
        Color32::TRANSPARENT,
        active || response.is_pointer_button_down_on(),
    );
    response
}

fn field_menu(ui: &mut Ui, label: &str, field: &mut Option<MesoField>, accent: Color32) -> bool {
    let mut selected = false;
    let caption = format!("{label} [{}]", field.map_or("NONE", field_code));
    let button = chip(ui, &caption, field.is_some(), accent);
    let width = (ui.ctx().content_rect().width() - 28.0).clamp(120.0, 450.0);
    egui::Popup::from_toggle_button_response(&button)
        .width(width)
        .show(|ui| {
            ui.set_width(width);
            compact_controls(ui);
            ui.horizontal(|ui| {
                ui.label(mono_readout(label, accent).size(11.0));
                if chip(ui, "NONE", field.is_none(), accent).clicked() {
                    selected = field.take().is_some();
                    ui.close();
                }
            });
            for &(group, fields) in FIELD_GROUPS {
                ui.label(mono_readout(group, TEXT_MUTED).size(11.0));
                ui.horizontal_wrapped(|ui| {
                    for &choice in fields {
                        if chip(ui, field_code(choice), *field == Some(choice), accent)
                            .on_hover_text(choice.label())
                            .clicked()
                        {
                            *field = Some(choice);
                            selected = true;
                            ui.close();
                        }
                    }
                });
            }
        });
    selected
}

fn opacity_slider(ui: &mut Ui, opacity: &mut f32) {
    ui.allocate_ui_with_layout(
        vec2(136.0, ui.spacing().interact_size.y),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(mono_readout("OPACITY", TEXT_MUTED).size(11.0));
            ui.spacing_mut().slider_width = 52.0;
            let mut percent = *opacity * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut percent, 20.0..=100.0)
                        .fixed_decimals(0)
                        .suffix("%"),
                )
                .changed()
            {
                *opacity = percent / 100.0;
            }
        },
    );
}

// Amber, red and magenta display breaks in each field's native units.
const BADGES: [(MesoField, &str, [f32; 3]); 4] = [
    (MesoField::SbCape, "CAPE", [2000.0, 4000.0, 5000.0]),
    (MesoField::Srh01, "SRH", [150.0, 300.0, 450.0]),
    (MesoField::Stp, "STP", [1.0, 3.0, 6.0]),
    (MesoField::Uh25, "UH", [50.0, 100.0, 200.0]),
];
const MAGENTA: Color32 = Color32::from_rgb(232, 121, 249);

fn draw_maxima(ui: &mut Ui, grid: &MesoGrid2D) {
    // A snapshot can contain millions of cells. Scan once per grid, outside the UI data lock.
    let cache_id = ui.id().with("domain_maxima");
    let cached = ui.data(|data| data.get_temp::<(u64, [f32; 4])>(cache_id));
    let maxima = match cached {
        Some((id, values)) if id == grid.id => values,
        _ => {
            let values = BADGES.map(|(field, ..)| grid.max_value(field));
            ui.data_mut(|data| data.insert_temp(cache_id, (grid.id, values)));
            values
        }
    };
    for ((field, label, [amber, red, magenta]), value) in BADGES.into_iter().zip(maxima) {
        let value_color = if !value.is_finite() {
            TEXT_MUTED
        } else if value >= magenta {
            MAGENTA
        } else if value >= red {
            ACCENT_WARN_TOR
        } else if value >= amber {
            ACCENT_WARN_SVR
        } else {
            ACCENT_PHOSPHOR
        };
        let reading = if !value.is_finite() {
            "—".to_owned()
        } else if field == MesoField::Stp {
            format!("{value:.1}")
        } else {
            format!("{value:.0}")
        };
        // Normal readings light only the digits. Escalate the entire label at a break.
        let label_color = if value_color == ACCENT_PHOSPHOR {
            TEXT_PRIMARY
        } else {
            value_color
        };
        let format = |color| egui::TextFormat::simple(FontId::monospace(11.0), color);
        let mut job = egui::text::LayoutJob::default();
        job.append(&format!("MAX {label} "), 0.0, format(label_color));
        job.append(&reading, 0.0, format(value_color));
        let galley = ui.painter().layout_job(job);
        let size = vec2(galley.size().x + 6.0, ui.spacing().interact_size.y);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Label, ui.is_enabled(), galley.text())
        });
        draw_bevel_rect(ui.painter(), rect, BG_CANVAS, true);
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
            td2_f: vec![0.0; 2],
            rh2m: vec![55.0; 2],
            mslp_hpa: vec![1000.0; 2],
            wind10_kt: vec![0.0; 2],
            vort500: vec![-20.0, 40.0],
            ecape: vec![1500.0; 2],
            srh05: vec![100.0; 2],
            esrh: vec![200.0; 2],
            stp_eff: vec![2.0; 2],
            scp: vec![6.0; 2],
            dcape: vec![800.0; 2],
            mfc: vec![4.0; 2],
            frontogenesis: vec![8.0; 2],
            streamwise_frac: vec![90.0; 2],
            vppgf: vec![5.0; 2],
        }
    }

    struct Toolbar {
        ctx: egui::Context,
        settings: MesoOverlaySettings,
        grid: Option<MesoGrid2D>,
        has_sounding: bool,
        barnes_status: Option<String>,
        width: f32,
        height: f32,
    }

    impl Toolbar {
        fn new(width: f32) -> Self {
            let ctx = egui::Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            Self {
                ctx,
                settings: MesoOverlaySettings::default(),
                grid: Some(grid()),
                has_sounding: false,
                barnes_status: None,
                width,
                height: 0.0,
            }
        }

        fn frame(&mut self, events: Vec<Event>) -> (FullOutput, MesoPanelAction) {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(self.width, 600.0))),
                events,
                ..Default::default()
            };
            let mut action = MesoPanelAction::default();
            let output = self.ctx.run_ui(input, |ui| {
                let top = ui.cursor().top();
                action = draw_meso_toolbar(
                    ui,
                    &mut self.settings,
                    self.grid.as_ref(),
                    self.has_sounding,
                    self.barnes_status.as_deref(),
                );
                self.height = ui.cursor().top() - top;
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
        for shape in &output.shapes {
            if let Shape::Text(t) = &shape.shape
                && t.galley.text() == label
            {
                assert!(
                    shape.clip_rect.contains_rect(t.visual_bounding_rect()),
                    "clipped {label}"
                );
                return t;
            }
        }
        panic!("missing {label}");
    }

    #[test]
    fn every_preset_applies_and_highlights_its_overlay() {
        let mut bar = Toolbar::new(1600.0);
        let mut covered = Vec::new();
        for (group, accent) in [(CLASSIC, ACCENT_PHOSPHOR), (FRONTIER, ACCENT_AMBER)] {
            for &(preset, label) in group {
                let mut expected = bar.settings;
                preset.apply(&mut expected);
                assert!(bar.click(label).changed, "{label}");
                assert_eq!(bar.settings, expected, "{label}");
                let (output, idle) = bar.frame(vec![]);
                assert!(!idle.changed);
                assert_eq!(
                    text(&output, label).galley.job.sections[0].format.color,
                    accent
                );
                covered.push(preset);
            }
        }
        assert_eq!(covered.len(), MesoPreset::ALL.len());
        assert!(MesoPreset::ALL.iter().all(|p| covered.contains(p)));
    }

    #[test]
    fn barnes_refresh_is_a_single_action_without_a_grid() {
        let mut bar = Toolbar::new(360.0);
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
        assert_eq!(format.color, ACCENT_PHOSPHOR);
        bar.grid = Some(grid());
        assert!(bar.click(BARNES).refresh_barnes_surface);
    }

    #[test]
    fn plot_only_toggles_independently_and_enables_the_overlay() {
        let mut bar = Toolbar::new(360.0);
        let mut expected = bar.settings;
        for plot_only in [true, false] {
            assert!(bar.click("PLOT ONLY").changed);
            expected.enabled = true;
            expected.plot_only = plot_only;
            assert_eq!(bar.settings, expected);
            let output = bar.frame(vec![]).0;
            let toggle = text(&output, "PLOT ONLY");
            assert_eq!(
                toggle.galley.job.sections[0].format.color,
                if plot_only {
                    ACCENT_PHOSPHOR
                } else {
                    TEXT_PRIMARY
                }
            );
            text(&output, "BARBS");
        }
    }

    #[test]
    fn workstation_row_keeps_controls_and_severity_readouts_aligned() {
        let mut bar = Toolbar::new(1280.0);
        let compact = bar.frame(vec![]).0;
        assert_eq!(bar.height, 52.0);
        text(&compact, "MAX UH 43");
        bar.width = 1366.0;
        bar.has_sounding = true;
        let output = bar.frame(vec![]).0;
        assert_eq!(bar.height, 52.0);
        for (label, color) in [
            ("MAX CAPE 2750", ACCENT_WARN_SVR),
            ("MAX SRH 320", ACCENT_WARN_TOR),
            ("MAX STP 6.3", MAGENTA),
            ("MAX UH 43", ACCENT_PHOSPHOR),
        ] {
            let badge = text(&output, label);
            let value = &badge.galley.job.sections.last().unwrap().format;
            assert_eq!(value.color, color);
            assert_eq!(value.font_id.family, egui::FontFamily::Monospace);
            assert!((badge.pos.y - text(&output, "TOR").pos.y).abs() <= 1.0);
        }
    }

    #[test]
    fn badges_show_finite_domain_maxima_and_refresh_on_new_grid() {
        let mut bar = Toolbar::new(1600.0);
        let (output, _) = bar.frame(vec![]);
        assert_eq!(bar.height, 52.0);
        text(&output, "00:00Z");
        for (label, color) in [
            ("MAX CAPE 2750", ACCENT_WARN_SVR),
            ("MAX SRH 320", ACCENT_WARN_TOR),
            ("MAX STP 6.3", MAGENTA),
            ("MAX UH 43", TEXT_PRIMARY),
        ] {
            assert_eq!(
                text(&output, label).galley.job.sections[0].format.color,
                color
            );
        }
        let next = bar.grid.as_mut().unwrap();
        next.id += 1;
        next.sbcape.fill(f32::NAN);
        next.uh25[1] = 265.0;
        bar.width = 360.0;
        let (wrapped, _) = bar.frame(vec![]);
        assert!(bar.height > 52.0);
        text(&wrapped, "MAX CAPE —");
        text(&wrapped, "MAX UH 265");
    }

    #[test]
    fn empty_grid_offers_studio_before_overlay_is_enabled() {
        let mut bar = Toolbar::new(480.0);
        bar.grid = None;
        let (out, idle) = bar.frame(vec![]);
        text(&out, BARNES);
        assert!(!idle.open_arwen_studio);
        let action = bar.click(LAUNCH);
        assert!(action.open_arwen_studio);
        assert!(!action.changed && !action.clear_sounding);
    }

    #[test]
    fn opacity_drag_stops_at_twenty_and_one_hundred_percent() {
        let mut bar = Toolbar::new(800.0);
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
    fn custom_fields_barbs_and_sounding_actions_are_independent() {
        let mut bar = Toolbar::new(800.0);
        bar.click("THERMO");
        bar.click("FILL [MLCAPE]");
        let menu = bar.frame(vec![]).0;
        text(&menu, "NONE");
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
        bar.click("CONTOUR [CIN]");
        assert!(bar.click("VPPGF").changed);
        assert_eq!(bar.settings.contour_field, Some(MesoField::Vppgf));
        bar.click("CONTOUR [VPPGF]");
        assert!(bar.click("NONE").changed);
        assert_eq!(bar.settings.contour_field, None);
        assert!(bar.click("BARBS").changed);
        assert!(!bar.settings.show_wind_barbs);
        assert!(bar.click("SOUNDING").changed);
        assert!(bar.settings.sounding_click_mode);
        bar.has_sounding = true;
        let action = bar.click("CLEAR");
        assert!(action.clear_sounding && !action.changed);
        assert!(bar.click("SOUNDING").changed);
        assert!(!bar.settings.sounding_click_mode);
    }
}
