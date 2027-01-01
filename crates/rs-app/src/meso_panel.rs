//! WOOF / ArWen plot presets, mesoanalysis controls, and domain maxima.

use egui::{Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, RichText, Ui, vec2};
use rs_core::{MesoField, MesoGrid2D, MesoOverlaySettings, MesoPreset};

use crate::theme::{
    ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_SVR, ACCENT_WARN_TOR, BG_CANVAS, BG_PANEL,
    BG_SURFACE, TEXT_MUTED, TEXT_PRIMARY, draw_bevel_rect, mono_readout, pill_badge,
};

#[derive(Debug, Default)]
pub struct MesoPanelAction {
    pub changed: bool,
    pub open_arwen_studio: bool,
    pub clear_sounding: bool,
}

const SOUNDING_HINT: &str = "Sample a Skew-T and hodograph on the map (S)";
const LAUNCH: &str = "Open ArWen Studio";

/// Draw before the central map. A live grid keeps the controls available in radar-only mode.
pub fn draw_meso_toolbar(
    ui: &mut egui::Ui,
    settings: &mut MesoOverlaySettings,
    grid: Option<&MesoGrid2D>,
    has_sounding: bool,
) -> MesoPanelAction {
    let mut action = MesoPanelAction::default();
    let before = *settings;
    egui::Panel::top("meso_analysis_bar")
        .min_size(34.0)
        .frame(
            Frame::new()
                .fill(BG_PANEL)
                .inner_margin(Margin::symmetric(5, 6)),
        )
        .show_inside(ui, |ui| {
            ui.spacing_mut().item_spacing = vec2(2.0, 2.0);
            ui.spacing_mut().button_padding = vec2(3.0, 1.0);
            ui.spacing_mut().interact_size.y = 21.0;
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.horizontal_wrapped(|ui| {
                for &preset in MesoPreset::ALL {
                    let label = match preset {
                        MesoPreset::SurfaceTemp => "TMP",
                        MesoPreset::SurfaceTempTd => "DP",
                        MesoPreset::SurfaceRh => "RH",
                        MesoPreset::SurfaceWind => "WND",
                        MesoPreset::SupercellStp => "STP",
                        MesoPreset::InstabilityCape => "CAPE",
                        MesoPreset::KinematicsShear => "Shear",
                        MesoPreset::UpdraftHelicity => "UH",
                        MesoPreset::EhiSevere => "EHI",
                        MesoPreset::Vorticity500 => "500 Vort",
                        MesoPreset::RadarOnly => "Off",
                    };
                    // Derive the highlight from the same rules as the click, including barbs.
                    let mut candidate = before;
                    preset.apply(&mut candidate);
                    if panel_button(ui, label, candidate == before)
                        .on_hover_text(preset.label())
                        .clicked()
                    {
                        *settings = candidate;
                    }
                }
                ui.separator();
                let fill_changed = field_combo(ui, "Fill", &mut settings.fill_field);
                let contour_changed = field_combo(ui, "Contour", &mut settings.contour_field);
                if fill_changed || contour_changed {
                    settings.enabled = true;
                }
                // Keep both display switches on the same row when the toolbar wraps.
                ui.allocate_ui_with_layout(
                    vec2(146.0, ui.spacing().interact_size.y),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        if panel_button(ui, "Wind Barbs", settings.show_wind_barbs).clicked() {
                            settings.show_wind_barbs = !settings.show_wind_barbs;
                            settings.enabled = true;
                        }
                        if panel_button(ui, "Plot Only", settings.plot_only)
                            .on_hover_text("Show full WOOF model plot without radar echoes")
                            .clicked()
                        {
                            settings.plot_only = !settings.plot_only;
                            settings.enabled = true;
                        }
                    },
                );
                opacity_slider(ui, &mut settings.opacity);
                ui.separator();
                if panel_button(ui, "Sounding", settings.sounding_click_mode)
                    .on_hover_text(SOUNDING_HINT)
                    .clicked()
                {
                    settings.sounding_click_mode = !settings.sounding_click_mode;
                }
                if has_sounding {
                    action.clear_sounding = panel_button(ui, "Clear", false)
                        .on_hover_text("Clear sounding")
                        .clicked();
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
                    ui.label(
                        RichText::new("Awaiting WRF output")
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                    action.open_arwen_studio = panel_button(ui, LAUNCH, false).clicked();
                }
            });
            // The first pass after wrapping is clipped to the previous panel height.
            if ui.min_rect().bottom() > ui.clip_rect().bottom() {
                ui.ctx().request_discard("mesoanalysis toolbar wrapped");
            }
        });
    action.changed = *settings != before;
    action
}

fn panel_button(ui: &mut Ui, label: &str, active: bool) -> egui::Response {
    let color = if active { ACCENT_CYAN } else { TEXT_PRIMARY };
    let response = ui.add(
        egui::Button::new(mono_readout(label, color).size(11.0))
            .selected(active)
            .corner_radius(CornerRadius::same(1)),
    );
    draw_bevel_rect(
        ui.painter(),
        response.rect,
        Color32::TRANSPARENT,
        active || response.is_pointer_button_down_on(),
    );
    response
}

// Keep the label and its widget together when wrapping to the next row.
fn field_combo(ui: &mut Ui, label: &str, field: &mut Option<MesoField>) -> bool {
    let before = *field;
    ui.allocate_ui_with_layout(
        vec2(108.0, ui.spacing().interact_size.y),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new(label).small().color(TEXT_MUTED));
            egui::ComboBox::from_id_salt(label)
                .width(64.0)
                .height(380.0)
                .selected_text(
                    mono_readout(field.map_or("None", MesoField::code), TEXT_PRIMARY).size(11.0),
                )
                .show_ui(ui, |ui| {
                    ui.spacing_mut().interact_size.y = 19.0;
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.spacing_mut().button_padding.y = 2.0;
                    ui.selectable_value(field, None, "None");
                    for &choice in MesoField::ALL {
                        ui.selectable_value(field, Some(choice), choice.code())
                            .on_hover_text(choice.label());
                    }
                });
        },
    );
    *field != before
}

fn opacity_slider(ui: &mut Ui, opacity: &mut f32) {
    ui.allocate_ui_with_layout(
        vec2(136.0, ui.spacing().interact_size.y),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.label(RichText::new("Opacity").small().color(TEXT_MUTED));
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
        }
    }

    struct Toolbar {
        ctx: egui::Context,
        settings: MesoOverlaySettings,
        grid: Option<MesoGrid2D>,
        has_sounding: bool,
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
        for (label, preset, fill, plot_only) in [
            ("TMP", MesoPreset::SurfaceTemp, MesoField::Temp2m, true),
            ("DP", MesoPreset::SurfaceTempTd, MesoField::Dewpoint2m, true),
            ("RH", MesoPreset::SurfaceRh, MesoField::Rh2m, true),
            ("WND", MesoPreset::SurfaceWind, MesoField::Wind10m, true),
            ("STP", MesoPreset::SupercellStp, MesoField::Stp, false),
            (
                "CAPE",
                MesoPreset::InstabilityCape,
                MesoField::MlCape,
                false,
            ),
            (
                "Shear",
                MesoPreset::KinematicsShear,
                MesoField::Shear06,
                false,
            ),
            ("UH", MesoPreset::UpdraftHelicity, MesoField::Uh25, false),
            ("EHI", MesoPreset::EhiSevere, MesoField::Ehi, false),
            (
                "500 Vort",
                MesoPreset::Vorticity500,
                MesoField::RelVort500,
                true,
            ),
        ] {
            let mut expected = bar.settings;
            preset.apply(&mut expected);
            assert!(bar.click(label).changed, "{label}");
            assert_eq!(bar.settings, expected);
            assert!(bar.settings.enabled);
            assert_eq!(bar.settings.fill_field, Some(fill));
            assert_eq!(bar.settings.plot_only, plot_only);
            let (output, idle) = bar.frame(vec![]);
            assert!(!idle.changed);
            assert_eq!(
                text(&output, label).galley.job.sections[0].format.color,
                ACCENT_CYAN
            );
        }
        assert!(bar.click("Off").changed);
        assert!(!bar.settings.enabled && !bar.settings.plot_only);
        let output = bar.frame(vec![]).0;
        assert_eq!(
            text(&output, "Off").galley.job.sections[0].format.color,
            ACCENT_CYAN
        );
    }

    #[test]
    fn plot_only_toggles_independently_and_enables_the_overlay() {
        let mut bar = Toolbar::new(360.0);
        let mut expected = bar.settings;
        for plot_only in [true, false] {
            assert!(bar.click("Plot Only").changed);
            expected.enabled = true;
            expected.plot_only = plot_only;
            assert_eq!(bar.settings, expected);
            let output = bar.frame(vec![]).0;
            let toggle = text(&output, "Plot Only");
            assert_eq!(
                toggle.galley.job.sections[0].format.color,
                if plot_only { ACCENT_CYAN } else { TEXT_PRIMARY }
            );
            assert_eq!(toggle.pos.y, text(&output, "Wind Barbs").pos.y);
        }
    }

    #[test]
    fn workstation_row_keeps_controls_and_severity_readouts_aligned() {
        let mut bar = Toolbar::new(1280.0);
        let compact = bar.frame(vec![]).0;
        assert_eq!(bar.height, 34.0);
        text(&compact, "MAX UH 43");
        bar.width = 1366.0;
        bar.has_sounding = true;
        let output = bar.frame(vec![]).0;
        assert_eq!(bar.height, 34.0);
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
            assert!((badge.pos.y - text(&output, "TMP").pos.y).abs() <= 1.0);
        }
    }

    #[test]
    fn badges_show_finite_domain_maxima_and_refresh_on_new_grid() {
        let mut bar = Toolbar::new(1600.0);
        let (output, _) = bar.frame(vec![]);
        assert_eq!(bar.height, 34.0);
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
        assert!(bar.height > 34.0);
        text(&wrapped, "MAX CAPE —");
        text(&wrapped, "MAX UH 265");
    }

    #[test]
    fn empty_grid_offers_studio_before_overlay_is_enabled() {
        let mut bar = Toolbar::new(480.0);
        bar.grid = None;
        let (out, idle) = bar.frame(vec![]);
        text(&out, "Awaiting WRF output");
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
        // Start with a fill code distinct from the preset pills.
        bar.click("CAPE");
        bar.click("MLCAPE");
        let menu = bar.frame(vec![]).0;
        text(&menu, "None");
        for field in MesoField::ALL {
            text(&menu, field.code());
        }
        assert!(bar.click("RH2M").changed);
        assert_eq!(bar.settings.fill_field, Some(MesoField::Rh2m));
        assert!(bar.settings.enabled);
        bar.click("SBCIN");
        assert!(bar.click("None").changed);
        assert_eq!(bar.settings.contour_field, None);
        assert!(bar.click("Wind Barbs").changed);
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
