//! ArWen configuration and live telemetry. The caller owns the simulation and handles actions.

use std::fmt::Write as _;
use std::sync::{Arc, LazyLock};

use egui::{
    Align, Align2, Button, Color32, ComboBox, DragValue, FontId, Frame, Id, Label, Layout, Modal,
    ProgressBar, RichText, ScrollArea, Sense, Slider, Stroke, StrokeKind, TextEdit, Ui, vec2,
};
use rs_arwen::RapidCycleConfig;
use rs_core::{
    ArwenBootstrapStatus, ArwenInitSource, ArwenLaunchMode, ArwenPhysicsSuite, ArwenRunConfig,
    ArwenSimBackend, ArwenStatus, ArwenTileConfig, ArwenTileMode, ArwenTileStore,
    ArwenTileWriteMode, FlashDaConfig,
};

use crate::da_hud::Measurement;
use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_SMW, ACCENT_WARN_TOR, BG_CANVAS,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, mono_readout, pill_badge,
};
use crate::ui_kit;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArwenStudioAction {
    /// Start the selected real data source with automatic mesoanalysis.
    /// The host owns overlay settings independently of ArwenRunConfig.
    StartSim,
    StopSim,
    SwitchToLiveRadar,
    ProbeExternalArwen,
    CopyTilesToml(String),
    InstallFullStack,
    InstallArwenGpuwm,
    RunArwenSetup,
    DownloadWpsGeog,
    CancelBootstrap,
}

const ACTION_HEIGHT: f32 = 38.0;
const INLINE_STORAGE_WIDTH: f32 = 820.0;
const STORAGE_BADGE: &str = "C: AUTO-PRUNE ON · ZERO DISK BLOAT";
const FULL_SETUP: &str = "One-Click Setup ArWen 3.1.5 + WRF Geog (~1.3 GB)";
const FLASH_DA: &str = "FlashDA + 4DEnVar (7s)";
const FLASH_GPU: &str = "Built-in FlashDA + 4DEnVar targets < 7s on 8–10 GB consumer NVIDIA GPUs, including the RTX 3080.";
const DA_MISSING: &str =
    "WOOF-RDA 4D-Var is not installed. Choose built-in FlashDA for radar assimilation.";

// Keep the current host entry point while exposing the unversioned API.
pub use draw_arwen_studio_modal as draw_arwen_studio_modal_v2;

/// Edit the run configuration in place and return the requested host operation, if any.
pub fn draw_arwen_studio_modal(
    ctx: &egui::Context,
    open: &mut bool,
    cfg: &mut ArwenRunConfig,
    status: &ArwenStatus,
    gpu_vram_gb: f32,
) -> Option<ArwenStudioAction> {
    if !*open {
        return None;
    }
    let screen = ctx.content_rect();
    if !screen.is_finite() || !screen.is_positive() {
        return None;
    }

    // Repair invalid inputs before egui computes slider positions or launch reads them.
    static DEFAULTS: LazyLock<ArwenRunConfig> = LazyLock::new(ArwenRunConfig::default);
    let defaults = &*DEFAULTS;
    for (value, fallback) in [
        (&mut cfg.duration_hours, defaults.duration_hours),
        (&mut cfg.scan_interval_min, defaults.scan_interval_min),
        (&mut cfg.wall_cadence_sec, defaults.wall_cadence_sec),
        (
            &mut cfg.flash_da.localization_h_km,
            defaults.flash_da.localization_h_km,
        ),
        (
            &mut cfg.flash_da.target_vram_gb,
            defaults.flash_da.target_vram_gb,
        ),
    ] {
        if !value.is_finite() {
            *value = fallback;
        }
    }

    let frame = Frame::new().corner_radius(14).inner_margin(18);
    let size = ((screen.size() - vec2(20.0, 20.0)).min(vec2(1050.0, 980.0))
        - frame.total_margin().sum())
    .max(egui::Vec2::ZERO);
    let mut action = None;
    let modal = Modal::new(Id::new("arwen_studio"))
        .backdrop_color(Color32::from_black_alpha(116))
        .frame(frame)
        .show(ctx, |ui| {
            ui.set_width(size.x);
            ui.set_height(size.y);
            let sheet = egui::Rect::from_min_size(ui.min_rect().min, size).expand(18.0);
            ui_kit::paint_glass_panel(ui.painter(), sheet, 14.0, true);
            ui.spacing_mut().item_spacing = vec2(8.0, 7.0);
            ui.spacing_mut().button_padding = vec2(8.0, 4.0);
            if header(ui, status, gpu_vram_gb) {
                *open = false;
            }
            ui.separator();
            // Keep transport and validation outside the scrolling workspace.
            let mut footer_height = ACTION_HEIGHT + 20.0 + 3.0 * ui.spacing().item_spacing.y;
            if ui.available_width() < INLINE_STORAGE_WIDTH {
                footer_height += 24.0 + ui.spacing().item_spacing.y;
            }
            ScrollArea::both()
                .id_salt("arwen_settings")
                .auto_shrink([false, false])
                .max_height((ui.available_height() - footer_height).max(0.0))
                .show(ui, |ui| {
                    ui.set_width((ui.available_width() - 6.0).max(480.0));
                    ui.add_space(3.0);
                    telemetry_card(ui, status);
                    let forecast = matches!(
                        cfg.launch_mode,
                        ArwenLaunchMode::Hrrr1kmLive | ArwenLaunchMode::ReanalysisHistorical
                    ) || (cfg.launch_mode == ArwenLaunchMode::FlashDaNowcast
                        && status.bootstrap.ready_for_real_runs());
                    if forecast {
                        preset_heading(ui, gpu_vram_gb);
                        gpu_preset_strip(ui, cfg, gpu_vram_gb);
                        vram_gauge(ui, cfg, status, gpu_vram_gb);
                    }
                    mode_cards(ui, cfg);
                    let setup = !status.bootstrap.ready_for_real_runs()
                        || status.bootstrap.probing
                        || status.bootstrap.installing;
                    if setup {
                        action = runtime_card(ui, status);
                    }
                    mode_controls(ui, cfg, status);
                    if cfg.launch_mode != ArwenLaunchMode::WatchWrfoutDir
                        && tile_controls(ui, cfg, status, gpu_vram_gb)
                    {
                        action = Some(ArwenStudioAction::CopyTilesToml(tiles_toml(&cfg.tiles)));
                    }
                    export_controls(ui, cfg, status.files_exported);
                    if !setup && let Some(command) = runtime_card(ui, status) {
                        action = Some(command);
                    }
                    ui.add_space(4.0);
                });
            if let Some(command) = action_row(ui, cfg, status) {
                action = Some(command);
            }
        });
    if modal.should_close() {
        *open = false;
    }
    action
}

fn readiness(status: &ArwenStatus, gb: f32) -> (String, Color32) {
    let health = &status.bootstrap;
    if health.probing {
        return ("CHECKING RUNTIME".into(), ACCENT_AMBER);
    }
    if health.installing {
        return ("SETTING UP".into(), ACCENT_AMBER);
    }
    if !health.ready_for_real_runs() {
        return ("SETUP NEEDED".into(), ACCENT_AMBER);
    }

    let mut label = format!("READY · GPUWM {}", health.gpuwm_version);
    // The host supplies capacity separately. Never infer a model from its VRAM.
    let mut words = status.external_gpuwm_info.split_whitespace();
    if let Some((family, model)) = words
        .find(|w| matches!(*w, "RTX" | "GTX"))
        .zip(words.next())
        .filter(|(_, model)| model.starts_with(|c: char| c.is_ascii_digit()))
    {
        let _ = write!(label, " · {family} {model}");
    } else if gb.is_finite() && gb > 0.0 {
        let _ = write!(label, " · {gb:.1} GB");
    }
    (label, ACCENT_PHOSPHOR)
}

fn header(ui: &mut Ui, status: &ArwenStatus, gb: f32) -> bool {
    let (label, color) = readiness(status, gb);
    let stacked = ui.available_width() < 720.0;
    let close = ui
        .horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let close = ui_kit::pill_button(ui, "Close", false, ACCENT_CYAN)
                    .on_hover_text("Close (Esc)")
                    .clicked();
                if !stacked {
                    pill_badge(ui, &label, BG_CANVAS, color);
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.add(
                        Label::new(
                            RichText::new("ARWEN & FLASHDA MISSION CONTROL")
                                .family(egui::FontFamily::Proportional)
                                .size(if stacked { 15.0 } else { 18.0 })
                                .strong()
                                .color(TEXT_PRIMARY),
                        )
                        .truncate(),
                    );
                });
                close
            })
            .inner
        })
        .inner;
    if stacked {
        pill_badge(ui, &label, BG_CANVAS, color);
    }
    close
}

fn studio_card<R>(ui: &mut Ui, contents: impl FnOnce(&mut Ui) -> R) -> R {
    ui_kit::glass_frame(11.0, false)
        .inner_margin(egui::Margin::symmetric(13, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            contents(ui)
        })
        .inner
}

fn cuda_package(health: &ArwenBootstrapStatus) -> u32 {
    if health.recommended_pip_cmd.contains("all-cu12")
        || (!health.recommended_pip_cmd.contains("all-cu13") && health.cuda_major < 13)
    {
        12
    } else {
        13
    }
}

fn runtime_card(ui: &mut Ui, status: &ArwenStatus) -> Option<ArwenStudioAction> {
    use ArwenStudioAction::*;
    let health = &status.bootstrap;
    let mut action = None;

    studio_card(ui, |ui| {
        if health.probing {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Checking Python, CUDA, physics tables and geography…");
            });
            return;
        }
        let upgrade = health.upgrade_available();
        let version = match health.gpuwm_version.as_str() {
            "" => "gpuwm".into(),
            v if upgrade => format!("gpuwm {v} (upgrade available)"),
            v => format!("gpuwm {v}"),
        };
        let cuda = if health.cuda_major > 0 {
            format!("CuPy CUDA {}", health.cuda_major)
        } else {
            "CuPy CUDA".into()
        };
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    !health.installing,
                    Button::new("Probe ArWen").corner_radius(12),
                )
                .on_hover_text(&status.external_gpuwm_info)
                .clicked()
            {
                action = Some(ProbeExternalArwen);
            }
            for (name, ok, detail) in [
                ("Python", health.python_ok, health.python_info.as_str()),
                (
                    version.as_str(),
                    health.gpuwm_ok && !upgrade,
                    health.gpuwm_info.as_str(),
                ),
                (cuda.as_str(), health.cupy_ok, ""),
                (
                    "Bridges & Tables",
                    health.bridges_ok && health.tables_ok,
                    "",
                ),
                ("WPS_GEOG", health.geog_ok, health.geog_path.as_str()),
            ] {
                let color = if ok { ACCENT_PHOSPHOR } else { ACCENT_WARN_SMW };
                let pill = ui.scope(|ui| pill_badge(ui, name, BG_CANVAS, color));
                if !detail.is_empty() {
                    pill.response.on_hover_text(detail);
                }
            }
        });

        if health.installing {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(200));
            ui.horizontal(|ui| {
                let bar = if health.install_progress.is_finite() {
                    ProgressBar::new(health.install_progress).show_percentage()
                } else {
                    ProgressBar::new(0.0).text("--%")
                };
                ui.add(bar.desired_width(175.0).animate(true));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Cancel").clicked() {
                        action = Some(CancelBootstrap);
                    }
                    ui.add(Label::new(&health.install_stage).truncate())
                        .on_hover_text(&health.install_stage);
                });
            });
            for line in health.install_log.iter().rev().take(4).rev() {
                ui.add(
                    Label::new(RichText::new(line).small().monospace().color(TEXT_MUTED))
                        .truncate(),
                )
                .on_hover_text(line);
            }
            return;
        }

        if !health.install_stage.is_empty() {
            ui.add(Label::new(RichText::new(&health.install_stage).small()).truncate())
                .on_hover_ui(|ui| {
                    ui.label(health.install_log.join("\n"));
                });
        }
        if health.ready_for_real_runs() {
            pill_badge(
                ui,
                "READY · HRRR / FlashDA / Reanalysis / Hunt",
                BG_CANVAS,
                ACCENT_PHOSPHOR,
            );
        } else {
            let button = Button::new(RichText::new(FULL_SETUP).strong().color(BG_CANVAS))
                .fill(ACCENT_CYAN)
                .corner_radius(9)
                .min_size(vec2(ui.available_width(), 30.0));
            if ui.add_enabled(!status.running, button)
                .on_hover_text("Create a private Python environment, install gpuwm and CuPy, stage bridges and tables, then fetch WRF geography.")
                .clicked() {
                action = Some(InstallFullStack);
            }
        }
        ui.horizontal_wrapped(|ui| {
            let install = if upgrade {
                "Upgrade to ArWen 3.1.5"
            } else {
                "Install ArWen 3.1.5"
            };
            if (!health.ready_for_real_runs() || upgrade)
                && ui
                    .add_enabled(!status.running, Button::new(install))
                    .on_hover_ui(|ui| {
                        ui.label(format!(
                            "Managed venv · gpuwm[all-cu{}]==3.1.5 + setup",
                            cuda_package(health)
                        ));
                    })
                    .clicked()
            {
                action = Some(InstallArwenGpuwm);
            }
            let available = health.gpuwm_ok || !health.gpuwm_version.is_empty();
            if ui
                .add_enabled(available && !status.running, Button::new("Run gpuwm setup"))
                .on_hover_text("Stage bridges and Thompson, P3 and Noah tables")
                .clicked()
            {
                action = Some(RunArwenSetup);
            }
            if ui
                .add_enabled(
                    available && !status.running,
                    Button::new("Download WRF Geog"),
                )
                .on_hover_text("gpuwm fetch-geog --datasets wrf")
                .clicked()
            {
                action = Some(DownloadWpsGeog);
            }
            if !health.recommended_pip_cmd.is_empty()
                && ui
                    .small_button("Copy pip command")
                    .on_hover_text(&health.recommended_pip_cmd)
                    .clicked()
            {
                ui.ctx().copy_text(health.recommended_pip_cmd.clone());
            }
        });
        if let Some(error) = &health.last_error {
            ui.add(Label::new(RichText::new(error).color(ACCENT_WARN_SMW)).truncate())
                .on_hover_text(error);
        }
    });
    action
}

// The run config has one cycle, site and source. Preserve separate analysis and
// radar DA inputs so an archive date cannot accidentally become a live window.
fn select_mode(ui: &Ui, cfg: &mut ArwenRunConfig, mode: ArwenLaunchMode) {
    use ArwenLaunchMode::*;
    if mode == cfg.launch_mode {
        return;
    }
    let id = Id::new("arwen_inputs");
    ui.data_mut(|data| {
        // The nowcast worker fixes its HRRR grid at 1 km. Restore the forecast
        // spacing when leaving this tab, including sub-km configurations.
        if mode == FlashDaNowcast {
            data.insert_temp(id.with("forecast_dx"), cfg.dx_m);
        } else if cfg.launch_mode == FlashDaNowcast {
            cfg.dx_m = data.get_temp(id.with("forecast_dx")).unwrap_or(cfg.dx_m);
        }
        if (mode == WatchWrfoutDir) != (cfg.launch_mode == WatchWrfoutDir) {
            std::mem::swap(
                &mut cfg.arwen_python_or_dir,
                data.get_temp_mut_or_default(id.with("path")),
            );
        }
        data.insert_temp(
            id.with(cfg.launch_mode.label()),
            (
                cfg.site_id.clone(),
                cfg.init_source,
                cfg.reanalysis_cycle_utc.clone(),
            ),
        );
        let inputs = data.get_temp(id.with(mode.label())).unwrap_or_else(|| {
            let cycle = if mode == ReanalysisHistorical {
                ""
            } else {
                "latest"
            };
            (cfg.site_id.clone(), ArwenInitSource::Hrrr, cycle.to_owned())
        });
        (cfg.site_id, cfg.init_source, cfg.reanalysis_cycle_utc) = inputs;
    });
    cfg.launch_mode = mode;
}

fn mode_cards(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    use ArwenLaunchMode::*;
    let modes = [
        (FlashDaNowcast, FLASH_DA),
        (Hrrr1kmLive, "Live HRRR"),
        (HuntStorm, "Hunt Nest"),
        (ReanalysisHistorical, "Reanalysis (ERA5/HRRR)"),
        (WatchWrfoutDir, "Watch Dir"),
    ];
    let mut selected = cfg.launch_mode;
    let compact = ui.available_width() < 820.0;
    if compact {
        ui_kit::segmented_control(ui, "launch_live", &modes[..3], &mut selected, ACCENT_CYAN);
    }
    ui.horizontal(|ui| {
        if ui.available_width() >= 940.0 {
            ui_kit::section_eyebrow(ui, "Launch mode");
        }
        let items = if compact { &modes[3..] } else { &modes[..] };
        ui_kit::segmented_control(ui, "launch_mode", items, &mut selected, ACCENT_CYAN);
        // Keep optional external assimilation separate from the five primary modes.
        if ui_kit::pill_button(ui, "Radar DA", selected == RadarDaLetkf, ACCENT_CYAN)
            .on_hover_text(RadarDaLetkf.label())
            .clicked()
        {
            selected = RadarDaLetkf;
        }
    });
    select_mode(ui, cfg, selected);
    cfg.backend = if cfg.launch_mode == WatchWrfoutDir {
        ArwenSimBackend::WatchWrfinOutDir
    } else {
        ArwenSimBackend::ExternalArwenGpuwm
    };
}

fn site_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, status: &ArwenStatus) {
    ui.horizontal(|ui| {
        ui.label(if cfg.launch_mode == ArwenLaunchMode::RadarDaLetkf {
            "Anchor site"
        } else {
            "Radar site"
        });
        let response = ui.add(
            TextEdit::singleline(&mut cfg.site_id)
                .desired_width(75.0)
                .hint_text("KTLX"),
        );
        if let Some(site) = rs_ingest::find_site(&cfg.site_id) {
            cfg.center_lat = site.lat;
            cfg.center_lon = site.lon;
            if !response.has_focus() {
                cfg.site_id.clone_from(&site.id);
            }
            ui.monospace(format!("{:.4}°, {:.4}°", site.lat, site.lon))
                .on_hover_text(&site.name);
        } else {
            ui.colored_label(ACCENT_WARN_SMW, "Unknown radar site");
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (text, color) = if status.meso_ready {
                ("Real-time mesoanalysis · READY", ACCENT_PHOSPHOR)
            } else if status.running {
                ("Real-time mesoanalysis · Waiting", ACCENT_WARN_SMW)
            } else {
                ("Real-time mesoanalysis · Auto", ACCENT_CYAN)
            };
            let label = if ui.available_width() < 230.0 {
                text.trim_start_matches("Real-time mesoanalysis · ")
            } else {
                text
            };
            ui.scope(|ui| pill_badge(ui, label, BG_CANVAS, color))
                .response
                .on_hover_text(text);
        });
    });
}

fn mode_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, status: &ArwenStatus) {
    use ArwenLaunchMode::*;
    studio_card(ui, |ui| {
        match cfg.launch_mode {
            FlashDaNowcast => {
                cfg.init_source = ArwenInitSource::Hrrr;
                cfg.dx_m = 1000;
                if cfg.reanalysis_cycle_utc != "latest" {
                    cfg.reanalysis_cycle_utc = "latest".into();
                }
                if status.bootstrap.ready_for_real_runs() {
                    ui.label(mono_readout(
                        "LIVE   HRRR 1 km   /   Latest cycle",
                        ACCENT_PHOSPHOR,
                    ));
                } else {
                    ui.add(Label::new("Standalone nowcast uses the latest loaded radar reflectivity scan. Set up ArWen to add the HRRR 1 km forecast.").wrap());
                }
            }
            Hrrr1kmLive => {
                use ArwenInitSource::{Hrrr, HrrrPrs};
                if !matches!(cfg.init_source, Hrrr | HrrrPrs) {
                    cfg.init_source = Hrrr;
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("Source");
                    ui.selectable_value(&mut cfg.init_source, Hrrr, Hrrr.label());
                    ui.selectable_value(&mut cfg.init_source, HrrrPrs, HrrrPrs.label());
                });
                if cfg.reanalysis_cycle_utc != "latest" {
                    cfg.reanalysis_cycle_utc = "latest".into();
                }
            }
            HuntStorm => hunt_controls(ui, cfg),
            ReanalysisHistorical => historical_controls(ui, cfg),
            RadarDaLetkf => rda_controls(ui, cfg, &status.bootstrap),
            WatchWrfoutDir => {
                ui.label(
                    "Stream wrfout_d0* files from an ArWen or WRF forecast into 2D, 3D and RHI.",
                );
                ui.horizontal(|ui| {
                    ui.label("wrfout directory");
                    ui.add(
                        TextEdit::singleline(&mut cfg.arwen_python_or_dir)
                            .desired_width(f32::INFINITY)
                            .hint_text("Existing model output folder"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Poll interval");
                    ui.add(Slider::new(&mut cfg.wall_cadence_sec, 0.2..=5.0).suffix(" s"));
                });
            }
        }
        site_controls(ui, cfg, status);
        // The core defaults to enabled for nowcasts. Forecasts opt in independently
        // so visiting the dedicated tab never enables DA on an archived run.
        let enabled = match cfg.launch_mode {
            FlashDaNowcast => true,
            Hrrr1kmLive | ReanalysisHistorical => {
                let id = Id::new(("arwen_flash_da", cfg.launch_mode.label()));
                let mut enabled = ui.data(|data| data.get_temp::<bool>(id).unwrap_or(false));
                if ui
                    .checkbox(&mut enabled, "Enable FlashDA + 4DEnVar")
                    .changed()
                {
                    ui.data_mut(|data| data.insert_temp(id, enabled));
                }
                enabled
            }
            HuntStorm | RadarDaLetkf | WatchWrfoutDir => false,
        };
        // Instant extrapolation is also read independently by the run worker.
        // Keep the user's preference while preventing it on opted-out runs.
        if enabled != cfg.flash_da.enabled {
            let id = Id::new("arwen_instant_nowcast");
            if enabled {
                cfg.flash_da.instant_5min_nowcast =
                    ui.data(|data| data.get_temp(id).unwrap_or(true));
            } else {
                ui.data_mut(|data| data.insert_temp(id, cfg.flash_da.instant_5min_nowcast));
                cfg.flash_da.instant_5min_nowcast = false;
            }
            cfg.flash_da.enabled = enabled;
        }
        if enabled {
            flash_da_controls(ui, &mut cfg.flash_da);
        }
        if matches!(
            cfg.launch_mode,
            Hrrr1kmLive | HuntStorm | ReanalysisHistorical
        ) || (cfg.launch_mode == FlashDaNowcast && status.bootstrap.ready_for_real_runs())
        {
            forecast_controls(ui, cfg);
        }
        if cfg.launch_mode != WatchWrfoutDir {
            ui.horizontal(|ui| {
                ui.label("gpuwm path");
                ui.add(
                    TextEdit::singleline(&mut cfg.arwen_python_or_dir)
                        .hint_text("gpuwm or Python")
                        .desired_width((ui.available_width() * 0.4).min(340.0)),
                );
                ui.label("WPS_GEOG path");
                ui.add(
                    TextEdit::singleline(&mut cfg.geog_root)
                        .hint_text("Automatic")
                        .desired_width(f32::INFINITY),
                );
            });
        }
    });
}

const OUTBREAKS: [(&str, &str, &str, ArwenInitSource); 4] = [
    (
        "Greenfield",
        "2024-05-21 18:00Z",
        "KDMX",
        ArwenInitSource::Hrrr,
    ),
    (
        "Rolling Fork",
        "2023-03-24 21:00Z",
        "KDGX",
        ArwenInitSource::Hrrr,
    ),
    (
        "Mayfield",
        "2021-12-10 21:00Z",
        "KPAH",
        ArwenInitSource::Hrrr,
    ),
    ("Moore", "2013-05-20 18:00Z", "KTLX", ArwenInitSource::Era5),
];

const FORECAST_SOURCES: [ArwenInitSource; 4] = [
    ArwenInitSource::Hrrr,
    ArwenInitSource::HrrrPrs,
    ArwenInitSource::Gfs,
    ArwenInitSource::Era5,
];

fn hunt_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    use ArwenInitSource::{Gfs, Hrrr, HrrrPrs};
    ui.horizontal_wrapped(|ui| {
        ui.label("Source");
        ui.selectable_value(&mut cfg.init_source, Hrrr, "HRRR");
        ui.selectable_value(&mut cfg.init_source, HrrrPrs, "HRRR-PRS")
            .on_hover_text(HrrrPrs.label());
        ui.selectable_value(&mut cfg.init_source, Gfs, "GFS");
        ui.separator();
        ui.label("Cycle");
        let latest = cfg.reanalysis_cycle_utc == "latest";
        if ui.selectable_label(latest, "Latest").clicked() {
            cfg.reanalysis_cycle_utc = "latest".into();
        }
        if ui.selectable_label(!latest, "Historical").clicked() && latest {
            cfg.reanalysis_cycle_utc.clear();
        }
        if cfg.reanalysis_cycle_utc != "latest" {
            cycle_input(ui, "UTC", &mut cfg.reanalysis_cycle_utc);
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Hunt Duration");
        let mut full = cfg.hunt_minutes == 0;
        if ui.checkbox(&mut full, "Full Storm").changed() {
            cfg.hunt_minutes = if full { 0 } else { 30 };
        }
        if !full {
            ui.add(Slider::new(&mut cfg.hunt_minutes, 10..=180).suffix(" min"));
        }
        ui.separator();
        ui.label("Storm Count");
        for count in 1..=3 {
            ui.selectable_value(&mut cfg.hunt_storms, count, count.to_string());
        }
    });
}

fn historical_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    if cfg.reanalysis_cycle_utc == "latest" {
        cfg.reanalysis_cycle_utc.clear();
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Init source");
        for source in FORECAST_SOURCES {
            ui.selectable_value(
                &mut cfg.init_source,
                source,
                source.as_cli_str().to_ascii_uppercase(),
            )
            .on_hover_text(source.label());
        }
        cycle_input(ui, "Cycle UTC", &mut cfg.reanalysis_cycle_utc);
    });
    ui.horizontal(|ui| {
        ui.label("Outbreaks");
        for (name, date, site, source) in OUTBREAKS {
            if ui
                .button(name)
                .on_hover_ui(|ui| {
                    ui.label(format!("{date} · {site} · {}", source.label()));
                })
                .clicked()
            {
                cfg.reanalysis_cycle_utc = date.into();
                cfg.init_source = source;
                cfg.site_id = site.into();
            }
        }
    });
}

fn cycle_input(ui: &mut Ui, label: &str, cycle: &mut String) {
    ui.label(label);
    ui.add(
        TextEdit::singleline(cycle)
            .desired_width(145.0)
            .hint_text("YYYY-MM-DD HH:00Z"),
    );
}

fn forecast_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    ui.separator();
    if ui.available_width() < 780.0 {
        domain_controls(ui, cfg);
        physics_controls(ui, cfg);
    } else {
        ui.columns(2, |cols| {
            domain_controls(&mut cols[0], cfg);
            physics_controls(&mut cols[1], cfg);
        });
    }
}

fn domain_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    ui_kit::section_eyebrow(ui, "Domain");
    ui.horizontal(|ui| {
        ui.label("Grid spacing");
        if cfg.launch_mode == ArwenLaunchMode::FlashDaNowcast {
            ui.label(mono_readout("1 km · HRRR", ACCENT_CYAN));
        } else {
            for (dx, label) in [(3000, "3 km"), (1000, "1 km"), (500, "500 m")] {
                ui.selectable_value(&mut cfg.dx_m, dx, label);
            }
        }
    });
    let dx = f64::from(cfg.dx_m.max(1)) / 1000.0;
    if cfg.launch_mode == ArwenLaunchMode::HuntStorm {
        ui.horizontal(|ui| {
            ui.label("Max extent");
            let mut extent = f64::from(cfg.domain_nx.max(cfg.domain_ny)) * dx;
            if ui
                .add(
                    DragValue::new(&mut extent)
                        .range(dx..=60000.0_f64.max(dx))
                        .suffix(" km"),
                )
                .changed()
            {
                cfg.domain_nx = (extent / dx).round() as u32;
                cfg.domain_ny = cfg.domain_nx;
            }
        });
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Grid cells");
        ui.add(
            DragValue::new(&mut cfg.domain_nx)
                .prefix("nx ")
                .range(1..=u32::MAX),
        );
        ui.label("×");
        ui.add(
            DragValue::new(&mut cfg.domain_ny)
                .prefix("ny ")
                .range(1..=u32::MAX),
        );
        ui.label(mono_readout(
            format!(
                "{} × {} km",
                f64::from(cfg.domain_nx) * dx,
                f64::from(cfg.domain_ny) * dx
            ),
            ACCENT_CYAN,
        ));
    });
    ui.horizontal(|ui| {
        for km in [300, 600, 800, 1000] {
            let edge = (km * 1000 / cfg.dx_m.max(1)).max(64);
            let selected = cfg.domain_nx == edge && cfg.domain_ny == edge;
            if ui_kit::pill_button(ui, &format!("{km} km"), selected, ACCENT_CYAN).clicked() {
                cfg.domain_nx = edge;
                cfg.domain_ny = edge;
            }
        }
    });
}

fn physics_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    ui_kit::section_eyebrow(ui, "Physics & timing");
    ui.horizontal(|ui| {
        ui.label("Physics suite");
        ComboBox::from_id_salt("wrf_physics")
            .selected_text(cfg.physics.label())
            .width(244.0)
            .show_ui(ui, |ui| {
                for &suite in ArwenPhysicsSuite::ALL {
                    ui.selectable_value(&mut cfg.physics, suite, suite.label());
                }
            });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().slider_width = 85.0;
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label("Forecast");
        ui.add(
            Slider::new(&mut cfg.duration_hours, 1.0..=48.0)
                .step_by(1.0)
                .suffix(" h"),
        );
        for hours in [3, 6, 12, 18, 36] {
            ui.selectable_value(&mut cfg.duration_hours, hours as f32, format!("{hours}h"));
        }
    });
    ui.horizontal(|ui| {
        ui.label("Output cadence");
        ui.add(
            Slider::new(&mut cfg.scan_interval_min, 1.0..=30.0)
                .step_by(1.0)
                .suffix(" min"),
        );
    });
}

// The scheduler has its own settings. Keep them with this studio session, separate
// from forecast extrapolation, the assimilation window and the saved run schema.
const RAPID_SETTINGS: &str = "arwen_rapid_cycle";

pub(crate) fn rapid_cycle_config(ctx: &egui::Context, da: &FlashDaConfig) -> RapidCycleConfig {
    let mut config = ctx.data(|data| {
        data.get_temp::<RapidCycleConfig>(Id::new(RAPID_SETTINGS))
            .unwrap_or_default()
    });
    config.enabled &= da.enabled;
    config
}

fn rapid_refresh_controls(ui: &mut Ui, da: &FlashDaConfig) {
    let mut cycle = rapid_cycle_config(ui.ctx(), da);
    let previous = cycle;
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui_kit::section_eyebrow(ui, "Rapid-Refresh");
        ui.label(RichText::new("Scheduler preview").size(12.0).color(TEXT_SECONDARY))
            .on_hover_text("These settings stay in Mission Control. Launch currently uses the FlashDA settings above.");
    });
    let radius = da.localization_h_km;
    let controls = [
        (
            "5-Min Rapid-Refresh Auto-Cycling",
            &mut cycle.enabled,
            format!(
                "{} min cadence · {} min DA window",
                cycle.min_cycle_interval_secs / 60,
                da.da_window_minutes
            ),
            "Cycle on a new radar scan after the minimum interval. The instant nowcast controls forecast frames separately.",
        ),
        (
            "Adaptive Core Localization",
            &mut cycle.adaptive_core_localization,
            format!("≥45 dBZ · 0.55×–1.0× · {:.1}–{radius:.1} km", radius * 0.55),
            "Strong cores reduce the horizontal localization radius according to peak reflectivity and core coverage.",
        ),
        (
            "Live ASOS/METAR Barnes Surface Blending",
            &mut cycle.blend_surface_barnes,
            format!(
                "{:.0}% weight · when reports arrive",
                cycle.surface_blend_weight * 100.0
            ),
            "Blend available station observations into the background before radar assimilation.",
        ),
    ];
    let wide = ui.available_width() >= 900.0;
    ui.columns(if wide { 3 } else { 1 }, |cols| {
        for (i, (label, selected, detail, hint)) in controls.into_iter().enumerate() {
            let ui = &mut cols[if wide { i } else { 0 }];
            if ui_kit::pill_button(ui, label, *selected, ACCENT_CYAN)
                .on_hover_text(hint)
                .clicked()
            {
                *selected = !*selected;
            }
            let (state, color) = if !*selected {
                ("OFF", TEXT_MUTED)
            } else if i != 0 && !previous.enabled {
                ("PAUSED", ACCENT_AMBER)
            } else {
                ("ON", ACCENT_PHOSPHOR)
            };
            ui_kit::telemetry_chip(ui, state, &detail, color);
        }
    });
    if cycle != previous {
        ui.data_mut(|data| data.insert_temp(Id::new(RAPID_SETTINGS), cycle));
    }
    ui.add_space(4.0);
}

fn flash_da_controls(ui: &mut Ui, da: &mut FlashDaConfig) {
    ui.separator();
    ui.add(Label::new(RichText::new(FLASH_GPU).color(TEXT_SECONDARY).size(12.0)).wrap());
    let wide = ui.available_width() >= 600.0;
    ui.columns(if wide { 2 } else { 1 }, |cols| {
        cols[0].checkbox(&mut da.enable_4denvar, "Stage 2 4DEnVar Refinement");
        cols[0].checkbox(
            &mut da.diabatic_cloud_init,
            "Diabatic Cloud/Hydrometeor Init",
        );
        cols[0].checkbox(&mut da.clear_air_suppression, "Clear-Air Suppression");
        let second = &mut cols[usize::from(wide)];
        second.checkbox(
            &mut da.mass_continuity_damping,
            "3D Anelastic Mass-Continuity Damper",
        );
        if second
            .checkbox(&mut da.instant_5min_nowcast, "Instant 5-min Nowcast (+60m)")
            .on_hover_text("Adds 5-minute frames to Live and Reanalysis runs. The dedicated FlashDA mode always generates a nowcast from loaded reflectivity.")
            .changed()
            && da.instant_5min_nowcast
        {
            da.nowcast_lead_minutes = 60;
        }
    });
    let slider_layout = if ui.available_width() >= 680.0 {
        Layout::left_to_right(Align::Center)
    } else {
        Layout::top_down(Align::Min)
    };
    ui.with_layout(slider_layout, |ui| {
        ui.spacing_mut().slider_width = 72.0;
        ui.add(Slider::new(&mut da.ensemble_members, 4..=24).text("Ensemble K"));
        ui.add(
            Slider::new(&mut da.localization_h_km, 6.0..=40.0)
                .step_by(1.0)
                .suffix(" km")
                .text("H-Loc"),
        );
        ui.add(Slider::new(&mut da.max_radar_sites, 1..=4).text("Max Radars"));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("VRAM Target");
        for gb in [8, 10, 16, 24] {
            if ui
                .add(
                    Button::new(format!("{gb} GB"))
                        .selected(da.target_vram_gb == gb as f32)
                        .corner_radius(12),
                )
                .clicked()
            {
                da.target_vram_gb = gb as f32;
            }
        }
    });
    rapid_refresh_controls(ui, da);
}

fn rda_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, health: &ArwenBootstrapStatus) {
    use ArwenInitSource::{Gfs, Hrrr, Rrfs};
    ui.label(mono_readout("WOOF-RDA 4D-Var", ACCENT_PHOSPHOR).strong());
    ui.label("The optional woof-rda CLI can use 8–10 GB or larger consumer GPUs for tiled or compact runs.");
    ui.label(FLASH_GPU);
    if ui
        .add(
            Button::new(mono_readout(
                format!("Switch to {FLASH_DA}"),
                ACCENT_PHOSPHOR,
            ))
            .stroke(Stroke::new(1.0, ACCENT_PHOSPHOR))
            .corner_radius(12),
        )
        .clicked()
    {
        select_mode(ui, cfg, ArwenLaunchMode::FlashDaNowcast);
        return;
    }
    if health.woof_rda_detected {
        ui.label(mono_readout(&health.woof_rda_info, ACCENT_PHOSPHOR));
        if !matches!(cfg.init_source, Hrrr | Rrfs) {
            cfg.init_source = Hrrr;
        }
        if cfg.reanalysis_cycle_utc == "latest" {
            cfg.reanalysis_cycle_utc.clear();
        }
        ui.horizontal(|ui| {
            ui.strong("4D-Var background");
            ui.selectable_value(&mut cfg.init_source, Hrrr, "HRRR");
            ui.selectable_value(&mut cfg.init_source, Rrfs, "RRFS");
            cycle_input(ui, "Analysis UTC", &mut cfg.reanalysis_cycle_utc);
        });
        for (name, path, hint) in [
            (
                "Mesh receipt",
                &mut cfg.rda_mesh_receipt,
                "mesh_receipt.json",
            ),
            (
                "Observations",
                &mut cfg.rda_obs_dir,
                "WOOF-RDA observations directory",
            ),
        ] {
            ui.horizontal(|ui| {
                ui.label(name);
                ui.add(
                    TextEdit::singleline(path)
                        .desired_width(f32::INFINITY)
                        .hint_text(hint),
                );
            });
        }
        return;
    }
    let Some(path) = &health.checkout_da_path else {
        if !health.probing {
            ui.colored_label(ACCENT_WARN_SMW, DA_MISSING);
        }
        return;
    };
    ui.label(mono_readout(
        format!("Checkout LETKF · {path}"),
        ACCENT_PHOSPHOR,
    ));
    if !matches!(cfg.init_source, Hrrr | Gfs) {
        cfg.init_source = Hrrr;
    }
    let live = cfg.reanalysis_cycle_utc == "latest";
    ui.horizontal(|ui| {
        ui.strong("GPU LETKF radar assimilation");
        ui.separator();
        ui.label("Background");
        ui.selectable_value(&mut cfg.init_source, Hrrr, "HRRR");
        ui.selectable_value(&mut cfg.init_source, Gfs, "GFS");
    });
    ui.horizontal(|ui| {
        ui.label("Cycle mode");
        if ui.selectable_label(live, "Live Continuous").clicked() {
            cfg.reanalysis_cycle_utc = "latest".into();
        }
        if ui.selectable_label(!live, "Historical").clicked() && live {
            cfg.reanalysis_cycle_utc.clear();
        }
        if cfg.reanalysis_cycle_utc != "latest" {
            cycle_input(ui, "Window end UTC", &mut cfg.reanalysis_cycle_utc);
        }
    });
    ui.horizontal(|ui| {
        ui.label("Ensemble members");
        ui.add(Slider::new(&mut cfg.rda_members, 6..=36));
        ui.label("Free forecast legs");
        ui.add(Slider::new(&mut cfg.rda_free_legs, 1..=12));
    });
    ui.horizontal(|ui| {
        if cfg.reanalysis_cycle_utc != "latest" {
            ui.checkbox(&mut cfg.rda_multi_radar, "Discover nearby radars");
        } else {
            ui.label("Leg duration");
            ui.add(
                DragValue::new(&mut cfg.rda_leg_seconds)
                    .range(60..=3600)
                    .suffix(" s"),
            );
        }
        ui.checkbox(&mut cfg.rda_dealias, "Dealias radial velocity");
    });
}

fn tiles_toml(tiles: &ArwenTileConfig) -> String {
    let mut toml = format!("[tiles]\nmode = \"{}\"\n", tiles.mode.as_toml_str());
    // TILES.md rejects manual tile dimensions and buffers for auto and off.
    if tiles.mode == ArwenTileMode::On {
        toml.push_str(&format!(
            "tile_nx = {}\ntile_ny = {}\nnbuffers = {}\nstore = \"{}\"\nwrite_mode = \"{}\"\n",
            tiles.tile_nx,
            tiles.tile_ny,
            tiles.nbuffers,
            tiles.store.as_toml_str(),
            tiles.write_mode.as_toml_str()
        ));
    }
    toml
}

struct GpuPreset {
    label: &'static str,
    detail: &'static str,
    edge_km: u32,
    source: Option<ArwenInitSource>,
    min_gb: Option<u32>,
}

const GPU_PRESETS: [GpuPreset; 4] = [
    GpuPreset {
        label: "8 GB Fast 5m",
        detail: "200 km · RTX 3070/4060",
        edge_km: 200,
        source: Some(ArwenInitSource::HrrrPrs),
        min_gb: Some(8),
    },
    GpuPreset {
        label: "10 GB RTX 3080 5m",
        detail: "260 km · ~15-35s/5m",
        edge_km: 260,
        source: Some(ArwenInitSource::HrrrPrs),
        min_gb: Some(10),
    },
    GpuPreset {
        label: "16 GB+ 5m",
        detail: "380 km · RTX 4080/5080",
        edge_km: 380,
        source: Some(ArwenInitSource::Hrrr),
        min_gb: Some(16),
    },
    // Coverage only. Keep the selected forecast source, including archived data.
    GpuPreset {
        label: "600 km Regional",
        detail: "600 km · Host Stream",
        edge_km: 600,
        source: None,
        min_gb: None,
    },
];

impl GpuPreset {
    fn apply(&self, cfg: &mut ArwenRunConfig) {
        cfg.dx_m = 1000;
        cfg.domain_nx = self.edge_km;
        cfg.domain_ny = self.edge_km;
        cfg.scan_interval_min = 5.0;
        if cfg.launch_mode != ArwenLaunchMode::FlashDaNowcast {
            cfg.init_source = self.source.unwrap_or(cfg.init_source);
        }
        // Auto still passes store and write mode to the runner. Clear any device override.
        cfg.tiles = ArwenTileConfig::default();
    }

    fn matches(&self, cfg: &ArwenRunConfig) -> bool {
        cfg.dx_m == 1000
            && cfg.domain_nx == self.edge_km
            && cfg.domain_ny == self.edge_km
            && cfg.scan_interval_min == 5.0
            && (cfg.launch_mode == ArwenLaunchMode::FlashDaNowcast
                || self.source.is_none_or(|source| source == cfg.init_source))
            && cfg.tiles.mode == ArwenTileMode::Auto
            && cfg.tiles.store == ArwenTileStore::Host
            && cfg.tiles.write_mode == ArwenTileWriteMode::Ring
    }
}

fn vram_headroom(resident: f32, gb: f32) -> (&'static str, Color32) {
    if !gb.is_finite() || gb <= 0.0 || !resident.is_finite() || resident <= 0.0 {
        ("VRAM UNKNOWN", TEXT_MUTED)
    } else if resident < 0.80 * gb {
        ("SAFE HEADROOM", ACCENT_PHOSPHOR)
    } else if resident <= 0.95 * gb {
        ("TIGHT · TILE STREAM", ACCENT_AMBER)
    } else {
        ("REQUIRES TILES", ACCENT_WARN_TOR)
    }
}

fn gpu_preset_strip(ui: &mut Ui, cfg: &mut ArwenRunConfig, gb: f32) {
    // The planner's pre-tiling resident estimate depends only on grid dimensions.
    // Retain only the four estimates.
    static RESIDENT: LazyLock<[f32; GPU_PRESETS.len()]> = LazyLock::new(|| {
        let mut preview = ArwenRunConfig::default();
        GPU_PRESETS.map(|preset| {
            preset.apply(&mut preview);
            rs_arwen::plan_arwen_tiles(&preview, f32::MAX).resident_vram_gb
        })
    });
    let count = if ui.available_width() < 740.0 { 2 } else { 4 };
    let width = (ui.available_width() + ui.spacing().item_spacing.x) / count as f32
        - ui.spacing().item_spacing.x;
    for (row, estimates) in GPU_PRESETS.chunks(count).zip(RESIDENT.chunks(count)) {
        ui.horizontal(|ui| {
            for (preset, &resident) in row.iter().zip(estimates) {
                let (rect, response) = ui.allocate_exact_size(vec2(width, 100.0), Sense::click());
                if response.clicked() {
                    preset.apply(cfg);
                }
                let selected = preset.matches(cfg);
                let reading = if gb.is_finite() && gb > 0.0 {
                    format!("Resident {resident:.1} / {gb:.1} GB")
                } else {
                    format!("Resident ~{resident:.1} GB")
                };
                let (badge, accent) = if preset.min_gb.is_some() {
                    vram_headroom(resident, gb)
                } else {
                    ("AUTO TILES", ACCENT_CYAN)
                };
                response.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::WidgetType::RadioButton,
                        ui.is_enabled(),
                        selected,
                        format!("{} · {} · {reading} · {badge}", preset.label, preset.detail),
                    )
                });
                let painter = ui.painter();
                let hover = response.hovered() || response.has_focus();
                if selected {
                    painter.rect_stroke(
                        rect,
                        11.0,
                        Stroke::new(4.0, ACCENT_CYAN.gamma_multiply(0.16)),
                        StrokeKind::Outside,
                    );
                }
                ui_kit::paint_glass_panel(painter, rect, 11.0, true);
                if selected || hover {
                    painter.rect(
                        rect,
                        11.0,
                        ACCENT_CYAN.gamma_multiply(if selected { 0.13 } else { 0.06 }),
                        Stroke::new(
                            1.0,
                            ACCENT_CYAN.gamma_multiply(if selected { 1.0 } else { 0.55 }),
                        ),
                        StrokeKind::Inside,
                    );
                }
                let ink = if selected { ACCENT_CYAN } else { TEXT_PRIMARY };
                let led = rect.right_top() + vec2(-15.0, 17.0);
                if selected {
                    painter.circle_filled(led, 6.5, ACCENT_CYAN.gamma_multiply(0.2));
                    painter.circle_filled(led, 3.2, ACCENT_CYAN);
                } else {
                    painter.circle_stroke(led, 3.0, Stroke::new(1.0, TEXT_MUTED));
                }
                for (y, text, font, color) in [
                    (17.0, preset.label, FontId::proportional(14.5), ink),
                    (38.0, preset.detail, FontId::monospace(12.0), TEXT_SECONDARY),
                    (
                        57.0,
                        reading.as_str(),
                        FontId::monospace(11.5),
                        TEXT_SECONDARY,
                    ),
                ] {
                    painter.text(
                        rect.left_top() + vec2(13.0, y),
                        Align2::LEFT_CENTER,
                        text,
                        font,
                        color,
                    );
                }
                ui_kit::badge_pill(painter, rect.left_top() + vec2(13.0, 81.0), badge, accent);
                response.on_hover_ui(|ui| {
                    let km = preset.edge_km;
                    ui.monospace(format!("{km} × {km} km · 1 km grid · 5 min · Auto tiles"));
                    ui.label(match preset.source {
                        Some(ArwenInitSource::HrrrPrs)
                            if cfg.launch_mode != ArwenLaunchMode::FlashDaNowcast =>
                        {
                            "HRRR-PRS · 5× smaller download"
                        }
                        Some(_) => "HRRR · Full model levels",
                        None => "Keeps the current source. Streams from host RAM if needed.",
                    });
                    ui.label(format!("Estimated peak before tiling: {resident:.2} GB."));
                    if gb.is_finite() && gb > 0.0 {
                        ui.label(format!(
                            "{:.1}% of detected VRAM. Auto tiles remain enabled.",
                            100.0 * f64::from(resident) / f64::from(gb)
                        ));
                    }
                });
            }
        });
    }
}

fn preset_heading(ui: &mut Ui, gb: f32) {
    let known = gb.is_finite() && gb > 0.0;
    let recommendation = if known {
        let label = GPU_PRESETS
            .iter()
            .rev()
            .find(|p| p.min_gb.is_some_and(|min| gb.round() >= min as f32))
            .map_or("Auto tiles", |p| p.label);
        format!("Recommended for your GPU · {gb:.1} GB · {label}")
    } else {
        "Recommended for your GPU · VRAM unknown".into()
    };
    ui.horizontal(|ui| {
        ui_kit::section_eyebrow(ui, "5-min GPU presets");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                Label::new(
                    RichText::new(&recommendation)
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                )
                .truncate(),
            )
            .on_hover_text(recommendation);
        });
    });
}

// The gauge and tile editor can run on opposite sides of a configuration edit.
// Share one report per context while checking all planner inputs at each use.
fn tile_preview(
    ctx: &egui::Context,
    cfg: &ArwenRunConfig,
    gb: f32,
) -> Arc<rs_arwen::TilePlanReport> {
    let budget = if gb.is_finite() && gb > 0.0 { gb } else { 0.0 };
    let key = (cfg.domain_nx, cfg.domain_ny, cfg.tiles, budget);
    let build = || (key, Arc::new(rs_arwen::plan_arwen_tiles(cfg, budget)));
    ctx.data_mut(|data| {
        let cached = data.get_temp_mut_or_insert_with(Id::new("arwen_tile_preview"), build);
        if cached.0 != key {
            *cached = build();
        }
        Arc::clone(&cached.1)
    })
}

fn vram_gauge(ui: &mut Ui, cfg: &ArwenRunConfig, status: &ArwenStatus, gb: f32) {
    let plan = tile_preview(ui.ctx(), cfg, gb);
    let known = gb.is_finite() && gb > 0.0;
    // During a run the form can be edited for the next launch. Prefer the
    // worker's active estimate over a preview of those edits.
    let live =
        status.running && status.estimated_vram_gb.is_finite() && status.estimated_vram_gb > 0.0;
    let (mode, color) = if live {
        if known && status.estimated_vram_gb > gb {
            ("LIVE · OVER BUDGET", ACCENT_WARN_SMW)
        } else if status.tile_streaming_active {
            ("LIVE · TILED", ACCENT_AMBER)
        } else {
            ("LIVE · RESIDENT", ACCENT_PHOSPHOR)
        }
    } else if !known && cfg.tiles.mode != ArwenTileMode::On {
        ("PLAN UNKNOWN", TEXT_MUTED)
    } else if known && plan.will_stream && plan.tile_vram_gb > gb {
        ("TILES EXCEED VRAM", ACCENT_WARN_SMW)
    } else if plan.will_stream {
        match cfg.tiles.store {
            ArwenTileStore::Host => (
                if cfg.tiles.mode == ArwenTileMode::Auto {
                    "HOST-TILED AUTO"
                } else {
                    "HOST-TILED MANUAL"
                },
                ACCENT_AMBER,
            ),
            ArwenTileStore::Device => ("DEVICE-TILED", ACCENT_CYAN),
        }
    } else if plan.resident_vram_gb > gb {
        ("EXCEEDS VRAM · TILES OFF", ACCENT_WARN_SMW)
    } else if cfg.scan_interval_min == 5.0 {
        ("RESIDENT FAST 5m", ACCENT_PHOSPHOR)
    } else {
        ("RESIDENT", ACCENT_PHOSPHOR)
    };
    let peak = if live {
        status.estimated_vram_gb
    } else if plan.will_stream {
        plan.tile_vram_gb
    } else {
        plan.resident_vram_gb
    };
    let reading = if known {
        format!("{peak:.1} / {gb:.1} GB")
    } else {
        "VRAM unknown".into()
    };
    ui.horizontal(|ui| {
        let width = ui.available_width() - 194.0;
        let (rect, _) = ui.allocate_exact_size(vec2(width, 26.0), Sense::hover());
        ui_kit::paint_meter_bar(
            ui.painter(),
            rect,
            if known { peak.min(gb) / gb } else { 0.0 },
            color,
            "VRAM BUDGET",
            &reading,
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            pill_badge(ui, mode, BG_CANVAS, color);
        });
    })
    .response
    .on_hover_ui(|ui| {
        if live {
            ui.label("Estimated GPU memory for the current run.");
        } else if known {
            ui.label(&plan.summary);
        } else {
            ui.label("GPU memory could not be detected.");
        }
    });
}

fn tile_controls(
    ui: &mut Ui,
    cfg: &mut ArwenRunConfig,
    status: &ArwenStatus,
    gpu_vram_gb: f32,
) -> bool {
    studio_card(ui, |ui| {
        let tiles = &mut cfg.tiles;
        let copy = ui
            .horizontal(|ui| {
                if ui.available_width() >= 640.0 {
                    ui_kit::section_eyebrow(ui, "Tile streaming");
                }
                for (mode, label) in [
                    (ArwenTileMode::Auto, "Auto (Default)"),
                    (ArwenTileMode::On, "Force On"),
                    (ArwenTileMode::Off, "Off"),
                ] {
                    if ui_kit::pill_button(ui, label, tiles.mode == mode, ACCENT_CYAN).clicked() {
                        tiles.mode = mode;
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.button("Copy [tiles] TOML")
                        .on_hover_ui(|ui| {
                            ui.monospace(tiles_toml(tiles));
                        })
                        .clicked()
                })
                .inner
            })
            .inner;
        if tiles.mode == ArwenTileMode::Auto {
            ui.small("gpuwm domain --tiles auto budgets VRAM per tile, so 600+ km domains keep their full size.");
        }
        if tiles.mode == ArwenTileMode::On {
            ui.horizontal(|ui| {
                ui.label("Tile size");
                for edge in [128, 256, 512] {
                    let selected = tiles.tile_nx == edge && tiles.tile_ny == edge;
                    if ui.selectable_label(selected, format!("{edge}²")).clicked() {
                        tiles.tile_nx = edge;
                        tiles.tile_ny = edge;
                    }
                }
                let mut double = tiles.nbuffers == 2;
                if ui.checkbox(&mut double, "Double-Buffer").changed() {
                    tiles.nbuffers = if double { 2 } else { 1 };
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Store");
                ui.selectable_value(&mut tiles.store, ArwenTileStore::Host, "Host Pinned RAM");
                ui.selectable_value(&mut tiles.store, ArwenTileStore::Device, "Device VRAM");
                ui.separator();
                ui.label("Write mode");
                ui.selectable_value(&mut tiles.write_mode, ArwenTileWriteMode::Ring, "Ring");
                ui.selectable_value(&mut tiles.write_mode, ArwenTileWriteMode::Shadow, "Shadow");
            });
        }
        let plan = tile_preview(ui.ctx(), cfg, gpu_vram_gb);
        vram_readout(ui, cfg, status, gpu_vram_gb, &plan);
        copy
    })
}

fn vram_readout(
    ui: &mut Ui,
    cfg: &ArwenRunConfig,
    status: &ArwenStatus,
    available: f32,
    plan: &rs_arwen::TilePlanReport,
) {
    let resident = plan.resident_vram_gb;
    let known = available.is_finite() && available > 0.0;
    let live = status.running && cfg.backend == ArwenSimBackend::ExternalArwenGpuwm;
    let (label, color) = if live {
        if status.tile_streaming_active {
            ("Tile streaming active", ACCENT_PHOSPHOR)
        } else {
            ("Tile streaming inactive", TEXT_MUTED)
        }
    } else if cfg.tiles.mode == ArwenTileMode::On {
        ("Tile streaming forced", ACCENT_CYAN)
    } else if !known {
        ("GPU VRAM unknown", TEXT_MUTED)
    } else if resident <= available {
        ("Fits Resident", ACCENT_PHOSPHOR)
    } else if cfg.tiles.mode == ArwenTileMode::Auto {
        ("Auto · Will stream tiles", ACCENT_CYAN)
    } else {
        ("Exceeds VRAM · Streaming off", ACCENT_WARN_SMW)
    };
    ui.horizontal_wrapped(|ui| {
        let reading = if known {
            format!("Resident ~{resident:.2} GiB · GPU {available:.1} GB")
        } else {
            format!("Resident ~{resident:.2} GiB · GPU unknown")
        };
        ui.label(RichText::new(reading).monospace().small().color(TEXT_MUTED));
        if !live {
            ui.label(RichText::new("ArWen preview").small().color(TEXT_MUTED));
        }
        pill_badge(ui, label, BG_CANVAS, color);
    })
    .response
    .on_hover_ui(|ui| {
        ui.label(
            "Estimate for 49 levels. Actual memory use depends on the tile plan, physics and GPU.",
        );
        if live && status.estimated_vram_gb.is_finite() && status.estimated_vram_gb > 0.0 {
            ui.label(mono_readout(
                format!("Live ArWen estimate {:.2} GB", status.estimated_vram_gb),
                ACCENT_PHOSPHOR,
            ));
        }
    });
}

fn export_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, files: usize) {
    studio_card(ui, |ui| {
        ui.checkbox(
            &mut cfg.export_radar_files,
            "Export radar volumes (.nc CfRadial + .vrio)",
        );
        if !cfg.export_radar_files && files == 0 {
            return;
        }
        ui.horizontal(|ui| {
            ui.label("Output directory");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                pill_badge(
                    ui,
                    &format!("Files written: {files}"),
                    BG_CANVAS,
                    ACCENT_CYAN,
                );
                ui.add_enabled(
                    cfg.export_radar_files,
                    TextEdit::singleline(&mut cfg.export_dir)
                        .desired_width(f32::INFINITY)
                        .hint_text("Radar output folder"),
                );
            });
        });
    });
}

fn launch_error(cfg: &ArwenRunConfig, health: &ArwenBootstrapStatus) -> Option<&'static str> {
    use ArwenLaunchMode::*;
    if rs_ingest::find_site(&cfg.site_id).is_none() {
        return Some("Choose a radar site from the catalog.");
    }
    // FlashDA can run directly on a loaded reflectivity scan without gpuwm.
    if cfg.launch_mode == FlashDaNowcast {
        return None;
    }
    if cfg.launch_mode == WatchWrfoutDir {
        return cfg
            .arwen_python_or_dir
            .trim()
            .is_empty()
            .then_some("Enter a wrfout directory.");
    }
    if cfg.launch_mode == RadarDaLetkf {
        if !health.woof_rda_detected && health.checkout_da_path.is_none() {
            return Some(DA_MISSING);
        }
        if health.woof_rda_detected
            && (cfg.rda_mesh_receipt.trim().is_empty() || cfg.rda_obs_dir.trim().is_empty())
        {
            return Some("Choose a mesh receipt and observations directory.");
        }
    }
    let cycle = &cfg.reanalysis_cycle_utc;
    let historical = cfg.launch_mode == ReanalysisHistorical
        || (matches!(cfg.launch_mode, RadarDaLetkf | HuntStorm) && cycle != "latest");
    if historical
        && (cycle.len() != 17
            || chrono::NaiveDateTime::parse_from_str(cycle, "%Y-%m-%d %H:%MZ").is_err()
            || (cfg.launch_mode != RadarDaLetkf && !cycle.ends_with(":00Z")))
    {
        return Some(if cfg.launch_mode != RadarDaLetkf {
            "Enter a UTC cycle as YYYY-MM-DD HH:00Z."
        } else {
            "Enter a UTC window end as YYYY-MM-DD HH:MMZ."
        });
    }
    if health.probing {
        return Some("Checking the ArWen runtime…");
    }
    if cfg.launch_mode == RadarDaLetkf && health.woof_rda_detected {
        return health.installing.then_some("Wait for setup to finish.");
    }
    if cfg.launch_mode != RadarDaLetkf
        && (health.gpuwm_version.starts_with("1.") || health.gpuwm_version.starts_with("0."))
    {
        return Some("This checkout predates gpuwm prep and sim. Upgrade to ArWen 3.1.5.");
    }
    if health.upgrade_available()
        && (cfg.launch_mode == HuntStorm || cfg.physics == ArwenPhysicsSuite::HrrrNext)
    {
        return Some("Upgrade to ArWen 3.1.5 for Hunt or HRRR-Next.");
    }
    // gpuwm hunt and go fetch regional geography on demand.
    let regional = cfg.launch_mode == HuntStorm
        || (matches!(cfg.launch_mode, Hrrr1kmLive | ReanalysisHistorical)
            && cfg.physics == ArwenPhysicsSuite::HrrrNext);
    let ready = health.gpuwm_ok
        && health.cupy_ok
        && health.bridges_ok
        && health.tables_ok
        && (regional || health.geog_ok);
    if health.installing || (health.probed && !ready) {
        return Some("Finish runtime setup and probe ArWen before launching.");
    }
    None
}

fn rms_reduction(before: f32, after: f32) -> Option<f64> {
    // A zero background has no relative change. Preserve regressions in the
    // readout even though the progress rail can only show positive reductions.
    (before.is_finite() && before > 0.0 && after.is_finite() && after >= 0.0)
        .then(|| (f64::from(before) - f64::from(after)) / f64::from(before))
}

fn rms_meter(ui: &mut Ui, velocity: bool, before: f32, after: f32) {
    let (before_value, after_value) = (Measurement(before), Measurement(after));
    let (name, values, accent) = if velocity {
        (
            "Radial Velocity",
            format!("VR RMS {before_value:.2} -> {after_value:.2} m/s"),
            ACCENT_CYAN,
        )
    } else {
        (
            "Reflectivity",
            format!("dBZ RMS {before_value:.2} -> {after_value:.2}"),
            ACCENT_PHOSPHOR,
        )
    };
    let reduction = rms_reduction(before, after);
    let (change, color) = match reduction {
        Some(r) if r < 0.0 => (format!("{:.2}% increase", -100.0 * r), ACCENT_AMBER),
        Some(r) => (format!("{:.2}% reduction", 100.0 * r), accent),
        None => ("Reduction unavailable".into(), TEXT_MUTED),
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(name).strong());
        ui.label(mono_readout(values, TEXT_SECONDARY));
        ui.label(mono_readout(change, color).strong());
    });
    let (rail, _) = ui.allocate_exact_size(vec2(ui.available_width(), 10.0), Sense::hover());
    let fraction = reduction.unwrap_or_default().max(0.0) as f32;
    ui_kit::paint_meter_bar(ui.painter(), rail, fraction, color, "", "");
}

fn telemetry_card(ui: &mut Ui, status: &ArwenStatus) {
    let da = &status.da;
    let has_da = *da != rs_core::FlashDaTelemetry::default();
    if !status.running
        && status.phase.is_empty()
        && status.elapsed_secs == 0.0
        && status.eta_secs.is_none()
        && !has_da
        && status.recent_log.is_empty()
    {
        return;
    }

    studio_card(ui, |ui| {
        let phase = if status.phase.is_empty() {
            &status.stage
        } else {
            &status.phase
        };
        let elapsed = Measurement(status.elapsed_secs);
        let timing = match status.eta_secs {
            Some(s) if s.is_finite() && s >= 0.0 => {
                format!("Elapsed {elapsed:.1} s   ETA {s:.1} s")
            }
            _ => format!("Elapsed {elapsed:.1} s   ETA --"),
        };
        ui.horizontal_wrapped(|ui| {
            pill_badge(ui, "SIM", BG_CANVAS, ACCENT_AMBER);
            if status.running {
                pill_badge(ui, "LIVE TELEMETRY", BG_CANVAS, ACCENT_PHOSPHOR);
            }
            ui.label(mono_readout(timing, ACCENT_AMBER));
            ui.add(Label::new(mono_readout(phase, TEXT_PRIMARY)).wrap());
        });
        if has_da {
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui_kit::section_eyebrow(ui, "FlashDA innovations");
                let (device, color) = if da.used_cuda {
                    ("GPU", ACCENT_PHOSPHOR)
                } else {
                    ("CPU", ACCENT_CYAN)
                };
                pill_badge(ui, device, BG_CANVAS, color);
                ui.label(mono_readout(
                    format!("Super-obs {}", da.superobs_count),
                    TEXT_PRIMARY,
                ));
                if !da.stage_label.is_empty() {
                    ui.add(Label::new(mono_readout(&da.stage_label, TEXT_PRIMARY)).wrap());
                }
            });
            let wide = ui.available_width() >= 920.0;
            ui.columns(if wide { 2 } else { 1 }, |cols| {
                rms_meter(&mut cols[0], false, da.bg_refl_rms_dbz, da.an_refl_rms_dbz);
                rms_meter(
                    &mut cols[usize::from(wide)],
                    true,
                    da.bg_vel_rms_mps,
                    da.an_vel_rms_mps,
                );
            });
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                // The consumer GPU target is a reference, independent of the
                // hardware used for this run and the worker's measured time.
                pill_badge(ui, "RTX 3080 target · 0.3s", BG_CANVAS, ACCENT_CYAN);
                if da.total_da_ms.is_finite() && da.total_da_ms > 0.0 {
                    let (state, color) = if da.total_da_ms <= 300.0 {
                        ("ON TARGET", ACCENT_PHOSPHOR)
                    } else {
                        ("OVER TARGET", ACCENT_AMBER)
                    };
                    ui.label(mono_readout(
                        format!("DA {:.1} ms · {state}", da.total_da_ms),
                        color,
                    ));
                }
                for metric in [
                    format!("Stage 1 {:.1} ms", Measurement(da.stage1_ms)),
                    format!(
                        "Stage 2 4DEnVar {:.1} ms",
                        Measurement(da.stage2_4denvar_ms)
                    ),
                    format!("Peak VRAM {:.0} MB", Measurement(da.peak_vram_mb)),
                ] {
                    ui.label(mono_readout(metric, TEXT_SECONDARY));
                }
            });
        }
        if !status.recent_log.is_empty() {
            egui::CollapsingHeader::new("Console · Last 6 lines")
                .id_salt("arwen_console")
                .default_open(true)
                .show(ui, |ui| {
                    Frame::new()
                        .fill(BG_CANVAS)
                        .corner_radius(7)
                        .inner_margin(8)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.spacing_mut().item_spacing.y = 2.0;
                            for line in status.recent_log.iter().rev().take(6).rev() {
                                ui.add(
                                    Label::new(mono_readout(line, TEXT_SECONDARY).size(11.5))
                                        .truncate(),
                                )
                                .on_hover_text(line);
                            }
                        });
                });
        }
    });
}

fn storage_badge(ui: &mut Ui, mode: ArwenLaunchMode) {
    let (label, hint) = if mode == ArwenLaunchMode::WatchWrfoutDir {
        (
            "Watch directory · Read only",
            "Watched files are never pruned.",
        )
    } else {
        (
            STORAGE_BADGE,
            "Generated wrfout scratch files are automatically pruned after decoding into RAM/VRAM. Hunts can retain them until completion. Radar exports and watched files are preserved.",
        )
    };
    ui.scope(|ui| pill_badge(ui, label, BG_CANVAS, ACCENT_PHOSPHOR))
        .response
        .on_hover_text(hint);
}

fn action_row(
    ui: &mut Ui,
    cfg: &ArwenRunConfig,
    status: &ArwenStatus,
) -> Option<ArwenStudioAction> {
    use ArwenStudioAction::*;
    let mut action = None;
    let error = if status.running {
        None
    } else {
        launch_error(cfg, &status.bootstrap)
    };
    let inline_storage = ui.available_width() >= INLINE_STORAGE_WIDTH;
    ui.horizontal(|ui| {
        let label = match cfg.launch_mode {
            ArwenLaunchMode::Hrrr1kmLive => "Launch Live HRRR",
            ArwenLaunchMode::FlashDaNowcast => "Launch 5-Min FlashDA Sim",
            ArwenLaunchMode::HuntStorm => "Launch Hunt",
            ArwenLaunchMode::ReanalysisHistorical => "Launch Reanalysis",
            ArwenLaunchMode::RadarDaLetkf => "Launch ArWen Radar DA",
            ArwenLaunchMode::WatchWrfoutDir => "Watch Directory",
        };
        let enabled = !status.running && error.is_none();
        let width = (ui.available_width() - 243.0).clamp(140.0, 330.0);
        let color = ACCENT_PHOSPHOR.lerp_to_gamma(ACCENT_CYAN, 0.23);
        let primary = Button::new(
            RichText::new(label)
                .family(egui::FontFamily::Proportional)
                .size(14.0)
                .color(BG_CANVAS)
                .strong(),
        )
        .min_size(vec2(width, ACTION_HEIGHT))
        .corner_radius(12)
        .fill(color)
        .truncate();
        let launch = ui
            .add_enabled(enabled, primary)
            .on_disabled_hover_text(error.unwrap_or("A simulation is running."));
        if enabled {
            let intensity = if launch.hovered() { 0.28 } else { 0.14 };
            ui.painter().rect_stroke(
                launch.rect,
                12,
                Stroke::new(4.0, color.gamma_multiply(intensity)),
                StrokeKind::Outside,
            );
            ui.painter().hline(
                launch.rect.x_range().shrink(12.0),
                launch.rect.top() + 0.5,
                Stroke::new(1.0, Color32::from_white_alpha(100)),
            );
        }
        if launch.clicked() {
            action = Some(StartSim);
        }
        let stop = Button::new(RichText::new("Stop").color(BG_CANVAS).strong())
            .min_size(vec2(76.0, ACTION_HEIGHT))
            .corner_radius(12)
            .fill(ACCENT_WARN_TOR);
        if ui.add_enabled(status.running, stop).clicked() {
            action = Some(StopSim);
        }
        if ui_kit::pill_button(ui, "Return to live radar", false, ACCENT_CYAN).clicked() {
            action = Some(SwitchToLiveRadar);
        }
        if inline_storage {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                storage_badge(ui, cfg.launch_mode);
            });
        }
    });
    if !inline_storage {
        storage_badge(ui, cfg.launch_mode);
    }
    let stage = match status.stage.as_str() {
        "" if status.running => "Running",
        "" => "Idle",
        stage => stage,
    };
    let telemetry = || {
        format!(
            "{stage} · {:+.0} min · {} scans · Cycle {} · {} members · {} files",
            Measurement(status.sim_lead_minutes),
            status.frames_generated,
            status.rda_cycle,
            status.rda_members_done,
            status.files_exported
        )
    };
    ui.horizontal(|ui| {
        let color = if status.da.active {
            ACCENT_PHOSPHOR
        } else if status.running {
            ACCENT_AMBER
        } else {
            TEXT_MUTED
        };

        if let Some(message) = error
            .or_else(|| (!status.last_message.is_empty()).then_some(status.last_message.as_str()))
        {
            if ui.available_width() > 820.0 {
                let telemetry = telemetry();
                ui.add_sized(
                    [ui.available_width() * 0.51, 18.0],
                    Label::new(mono_readout(&telemetry, color)).truncate(),
                )
                .on_hover_text(&telemetry);
                ui.separator();
            }
            ui.add(
                Label::new(
                    RichText::new(message)
                        .monospace()
                        .color(if error.is_some() {
                            ACCENT_WARN_SMW
                        } else {
                            TEXT_MUTED
                        }),
                )
                .truncate(),
            )
            .on_hover_text(message);
        } else {
            let telemetry = telemetry();
            ui.add(Label::new(mono_readout(&telemetry, color)).truncate())
                .on_hover_text(telemetry);
        }
    });
    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape};

    #[test]
    fn tile_plans_follow_mode_and_estimate_resident_memory() {
        let mut tiles = ArwenTileConfig::default();
        assert_eq!(tiles_toml(&tiles), "[tiles]\nmode = \"auto\"\n");
        tiles.mode = ArwenTileMode::Off;
        assert_eq!(tiles_toml(&tiles), "[tiles]\nmode = \"off\"\n");
        tiles.mode = ArwenTileMode::On;
        assert_eq!(
            tiles_toml(&tiles),
            "[tiles]\nmode = \"on\"\ntile_nx = 128\ntile_ny = 128\nnbuffers = 1\nstore = \"host\"\nwrite_mode = \"ring\"\n"
        );
        let mut app = Studio::new();
        app.cfg.domain_nx = 1000;
        app.cfg.domain_ny = 500;
        let plan = rs_arwen::plan_arwen_tiles(&app.cfg, app.gpu_vram_gb);
        let text = app.text();
        assert!(text.contains(&format!("Resident ~{:.2} GiB", plan.resident_vram_gb)));
        assert_eq!(text.contains("Auto · Will stream tiles"), plan.will_stream);
    }

    #[derive(Default)]
    struct Studio {
        ctx: egui::Context,
        open: bool,
        cfg: ArwenRunConfig,
        status: ArwenStatus,
        gpu_vram_gb: f32,
    }

    impl Studio {
        fn new() -> Self {
            let mut app = Self {
                open: true,
                gpu_vram_gb: 8.0,
                ..Default::default()
            };
            crate::theme::apply_radarscope_theme(&app.ctx);
            app.frame(vec![]);
            app
        }

        fn frame(&mut self, events: Vec<Event>) -> (egui::FullOutput, Option<ArwenStudioAction>) {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1200.0, 1000.0))),
                events,
                ..Default::default()
            };
            let mut action = None;
            let out = self.ctx.run_ui(input, |ui| {
                action = draw_arwen_studio_modal_v2(
                    ui.ctx(),
                    &mut self.open,
                    &mut self.cfg,
                    &self.status,
                    self.gpu_vram_gb,
                );
            });
            (out, action)
        }

        fn click(&mut self, label: &str) -> Option<ArwenStudioAction> {
            let (out, _) = self.frame(vec![]);
            self.frame(Self::click_events(&out, label)).1
        }

        fn click_events(out: &egui::FullOutput, label: &str) -> Vec<Event> {
            let pos = out
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == label => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing control {label}"));
            let button = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            vec![Event::PointerMoved(pos), button(true), button(false)]
        }

        fn text(&mut self) -> String {
            self.frame(vec![])
                .0
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    Shape::Text(t) => Some(t.galley.text()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
    }

    use ArwenStudioAction::*;

    #[test]
    fn mission_header_tracks_runtime_and_closes_without_dispatch() {
        let mut app = Studio::new();
        let initial = app.text();
        assert!(initial.contains("ARWEN & FLASHDA MISSION CONTROL"));
        assert!(initial.contains("SETUP NEEDED"));
        assert!(initial.contains("C: AUTO-PRUNE ON · ZERO DISK BLOAT"));
        app.status.bootstrap = ArwenBootstrapStatus {
            gpuwm_version: "3.1.5".into(),
            gpuwm_ok: true,
            cupy_ok: true,
            bridges_ok: true,
            tables_ok: true,
            geog_ok: true,
            ..Default::default()
        };
        app.gpu_vram_gb = 10.0;
        assert!(app.text().contains("READY · GPUWM 3.1.5 · 10.0 GB"));
        app.status.external_gpuwm_info = "NVIDIA GeForce RTX 3080".into();
        assert!(app.text().contains("READY · GPUWM 3.1.5 · RTX 3080"));
        app.click(FLASH_DA);
        app.click("10 GB RTX 3080 5m");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Hrrr);
        assert!(GPU_PRESETS[1].matches(&app.cfg));
        assert_eq!(app.click("Close"), None);
        assert!(!app.open);
    }

    #[test]
    fn headroom_tiers_follow_resident_plans_and_storage_respects_watch_mode() {
        assert_eq!(
            vram_headroom(7.99, 10.0),
            ("SAFE HEADROOM", ACCENT_PHOSPHOR)
        );
        for peak in [8.0, 9.5] {
            assert_eq!(
                vram_headroom(peak, 10.0),
                ("TIGHT · TILE STREAM", ACCENT_AMBER)
            );
        }
        assert_eq!(
            vram_headroom(9.51, 10.0),
            ("REQUIRES TILES", ACCENT_WARN_TOR)
        );
        for gb in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(vram_headroom(4.0, gb), ("VRAM UNKNOWN", TEXT_MUTED));
        }

        let mut app = Studio::new();
        // At 7 GB the three domains span all tiers, even though Auto tiles the largest.
        app.gpu_vram_gb = 7.0;
        let text = app.text();
        assert!(text.contains("C: AUTO-PRUNE ON · ZERO DISK BLOAT"));
        for (preset, badge) in
            GPU_PRESETS
                .iter()
                .zip(["SAFE HEADROOM", "TIGHT · TILE STREAM", "REQUIRES TILES"])
        {
            let mut preview = app.cfg.clone();
            preset.apply(&mut preview);
            let resident = rs_arwen::plan_arwen_tiles(&preview, 7.0).resident_vram_gb;
            assert!(text.contains(&format!(
                "{}\nResident {resident:.1} / 7.0 GB\n{badge}",
                preset.detail
            )));
        }
        app.gpu_vram_gb = 16.0;
        assert_eq!(app.text().matches("SAFE HEADROOM").count(), 3);
        app.gpu_vram_gb = f32::NAN;
        assert_eq!(app.text().matches("VRAM UNKNOWN").count(), 3);
        app.click("Watch Dir");
        let watch = app.text();
        assert!(watch.contains("Watch directory · Read only"));
        assert!(!watch.contains(STORAGE_BADGE));
    }

    #[test]
    fn gpu_cards_and_storage_pill_fit_at_native_dpi() {
        for scale in [1.0, 1.25, 1.5, 1.75, 2.0] {
            let ctx = egui::Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            for width in [480.0, 739.0, 740.0, 819.0, 820.0, 1008.0] {
                let mut input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 450.0))),
                    ..Default::default()
                };
                input
                    .viewports
                    .get_mut(&egui::ViewportId::ROOT)
                    .unwrap()
                    .native_pixels_per_point = Some(scale);
                let out = ctx.run_ui(input, |ui| {
                    ui.spacing_mut().item_spacing = vec2(8.0, 7.0);
                    ui.spacing_mut().button_padding = vec2(8.0, 4.0);
                    let mut cfg = ArwenRunConfig::default();
                    gpu_preset_strip(ui, &mut cfg, 7.0);
                    action_row(ui, &cfg, &ArwenStatus::default());
                });
                assert_eq!(out.pixels_per_point, scale);
                #[cfg(windows)]
                if std::path::Path::new(r"C:\Windows\Fonts\SegUIVar.ttf").is_file() {
                    ctx.fonts(|fonts| {
                        assert_eq!(
                            fonts.definitions().families[&egui::FontFamily::Proportional][0],
                            "SegUIVar.ttf"
                        );
                    });
                }
                let mut storage = false;
                let mut card_texts = 0;
                let mut card = Rect::NOTHING;
                for shape in &out.shapes {
                    if let Shape::Rect(r) = &shape.shape
                        && (r.rect.height() - 100.0).abs() < 1.0
                    {
                        card = r.rect.shrink(4.0);
                    }
                    let Shape::Text(t) = &shape.shape else {
                        continue;
                    };
                    let label = t.galley.text();
                    let bounds = t.visual_bounding_rect();
                    if label == STORAGE_BADGE {
                        storage = true;
                    } else if card_texts < 4 * GPU_PRESETS.len() {
                        assert!(
                            card.contains_rect(bounds),
                            "{label} at {width} pt, {scale}x: {bounds:?} in {card:?}"
                        );
                        card_texts += 1;
                    } else {
                        continue;
                    }
                    assert!(
                        !t.galley.elided
                            && t.galley.rows.len() == 1
                            && shape.clip_rect.contains_rect(bounds),
                        "{label} at {width} pt, {scale}x: {bounds:?}"
                    );
                }
                assert!(storage && card_texts == 4 * GPU_PRESETS.len());
            }
        }
    }

    #[test]
    fn gauge_uses_planned_peak_then_tracks_running_worker() {
        let mut app = Studio::new();
        app.gpu_vram_gb = 10.0;
        for (label, tiled) in [("10 GB RTX 3080 5m", false), ("600 km Regional", true)] {
            app.click(label);
            let plan = rs_arwen::plan_arwen_tiles(&app.cfg, app.gpu_vram_gb);
            let peak = if tiled {
                plan.tile_vram_gb
            } else {
                plan.resident_vram_gb
            };
            assert!(app.text().contains(&format!("{peak:.1} / 10.0 GB")));
        }
        app.status.running = true;
        app.status.estimated_vram_gb = 6.2;
        let live = app.text();
        assert!(live.contains("6.2 / 10.0 GB") && live.contains("LIVE · RESIDENT"));
        app.status.tile_streaming_active = true;
        assert!(app.text().contains("LIVE · TILED"));
        assert_eq!(app.click("Launch Live HRRR"), None);
        assert_eq!(app.click("Stop"), Some(StopSim));
    }

    #[test]
    fn compact_host_keeps_transport_visible_and_dispatches_watch() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut open = true;
        let mut cfg = ArwenRunConfig {
            launch_mode: ArwenLaunchMode::WatchWrfoutDir,
            arwen_python_or_dir: "forecast".into(),
            ..Default::default()
        };
        let mut frame = |events, running| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(580.0, 430.0))),
                events,
                ..Default::default()
            };
            let status = ArwenStatus {
                running,
                ..Default::default()
            };
            let mut action = None;
            let output = ctx.run_ui(input, |ui| {
                action = draw_arwen_studio_modal_v2(ui.ctx(), &mut open, &mut cfg, &status, 8.0);
            });
            (output, action)
        };
        frame(vec![], false);
        for (label, running, action) in [
            ("Probe ArWen", false, ArwenStudioAction::ProbeExternalArwen),
            ("Watch Directory", false, ArwenStudioAction::StartSim),
            ("Stop", true, ArwenStudioAction::StopSim),
            (
                "Return to live radar",
                true,
                ArwenStudioAction::SwitchToLiveRadar,
            ),
        ] {
            let (out, _) = frame(vec![], running);
            assert_eq!(
                frame(Studio::click_events(&out, label), running).1,
                Some(action)
            );
        }
    }

    #[test]
    fn copies_the_probe_recommendation_verbatim() {
        let mut app = Studio::new();
        let command = "'/data/arwen-venv/bin/python' -m pip install --require-virtualenv --upgrade \"gpuwm[all-cu12]==3.1.5\"";
        app.status.bootstrap.recommended_pip_cmd = command.into();
        let (out, _) = app.frame(vec![]);
        let (out, action) = app.frame(Studio::click_events(&out, "Copy pip command"));
        assert_eq!(action, None);
        assert!(
            out.platform_output
                .commands
                .iter()
                .any(|c| matches!(c, egui::OutputCommand::CopyText(s) if s == command))
        );
    }

    #[test]
    fn live_radar_sync_forecast_presets_and_transport() {
        let mut app = Studio::new();
        app.cfg.site_id = "kdmx".into();
        app.cfg.init_source = ArwenInitSource::Gfs;
        app.cfg.reanalysis_cycle_utc = "2024-05-21 18:00Z".into();
        app.frame(vec![]);
        let site = rs_ingest::find_site("KDMX").unwrap();
        assert_eq!(
            (app.cfg.center_lat, app.cfg.center_lon),
            (site.lat, site.lon)
        );
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::Hrrr1kmLive);
        assert_eq!(app.cfg.backend, ArwenSimBackend::ExternalArwenGpuwm);
        assert_eq!(app.cfg.init_source, ArwenInitSource::Hrrr);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        assert_eq!(app.cfg.physics, ArwenPhysicsSuite::Nssl2Mom);
        app.click(ArwenInitSource::HrrrPrs.label());
        app.frame(vec![]);
        assert_eq!(app.cfg.init_source, ArwenInitSource::HrrrPrs);
        app.click(ArwenInitSource::Hrrr.label());
        for h in [6, 12, 18, 36, 3] {
            app.click(&format!("{h}h"));
            assert_eq!(app.cfg.duration_hours, h as f32);
        }
        app.click("500 m");
        assert_eq!(app.cfg.dx_m, 500);
        assert_eq!(app.click("Launch Live HRRR"), Some(StartSim));
        app.status.running = true;
        app.status.stage = "Cycling".into();
        app.status.rda_cycle = 3;
        assert!(
            app.text()
                .contains("Cycling · +0 min · 0 scans · Cycle 3 · 0 members · 0 files")
        );
        assert_eq!(app.click("Stop"), Some(StopSim));
        assert_eq!(app.click("Return to live radar"), Some(SwitchToLiveRadar));
        app.frame(vec![Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }]);
        assert!(!app.open);
    }

    #[test]
    fn flash_da_nowcast_configures_and_launches_without_external_radar_da() {
        let mut app = Studio::new();
        app.status.bootstrap.probed = true;
        app.click("500 m");
        app.click("FlashDA + 4DEnVar (7s)");
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::FlashDaNowcast);
        assert!(app.cfg.flash_da.enabled);
        assert_eq!(app.cfg.dx_m, 1000);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        assert_eq!(app.cfg.backend, ArwenSimBackend::ExternalArwenGpuwm);
        let text = app.text();
        assert!(text.contains("Standalone nowcast"));
        for label in [
            "Ensemble K",
            "H-Loc",
            "Max Radars",
            "VRAM Target",
            "RTX 3080",
        ] {
            assert!(text.contains(label), "missing {label}");
        }
        assert!(!text.contains(DA_MISSING));
        for toggle in [
            "Stage 2 4DEnVar Refinement",
            "Diabatic Cloud/Hydrometeor Init",
            "Clear-Air Suppression",
            "3D Anelastic Mass-Continuity Damper",
            "Instant 5-min Nowcast (+60m)",
        ] {
            app.click(toggle);
        }
        let da = &app.cfg.flash_da;
        assert!(!da.enable_4denvar && !da.diabatic_cloud_init && !da.clear_air_suppression);
        assert!(!da.mass_continuity_damping && !da.instant_5min_nowcast);
        for gb in [10, 16, 24, 8] {
            app.click(&format!("{gb} GB"));
            assert_eq!(app.cfg.flash_da.target_vram_gb, gb as f32);
        }
        for (k, radius, radars, expected) in
            [(1, 1.0, 0, (4, 6.0, 1)), (25, 41.0, 5, (24, 40.0, 4))]
        {
            app.cfg.flash_da.ensemble_members = k;
            app.cfg.flash_da.localization_h_km = radius;
            app.cfg.flash_da.max_radar_sites = radars;
            app.frame(vec![]);
            let da = &app.cfg.flash_da;
            assert_eq!(
                (
                    da.ensemble_members,
                    da.localization_h_km,
                    da.max_radar_sites
                ),
                expected
            );
        }
        assert_eq!(app.click("Launch 5-Min FlashDA Sim"), Some(StartSim));
        app.click("Live HRRR");
        assert_eq!(app.cfg.dx_m, 500);
        assert_eq!(app.click("Launch Live HRRR"), None);
    }

    #[test]
    fn live_and_reanalysis_opt_in_independently_of_nowcast() {
        let mut app = Studio::new();
        assert!(!app.cfg.flash_da.enabled);
        assert!(!app.cfg.flash_da.instant_5min_nowcast);
        app.click("Enable FlashDA + 4DEnVar");
        assert!(app.cfg.flash_da.instant_5min_nowcast);
        app.click("Instant 5-min Nowcast (+60m)");
        app.click("10 GB");
        assert!(app.cfg.flash_da.enabled);
        assert_eq!(app.click("Launch Live HRRR"), Some(StartSim));
        app.click("Reanalysis (ERA5/HRRR)");
        assert!(!app.cfg.flash_da.enabled);
        app.click("Greenfield");
        app.click("Enable FlashDA + 4DEnVar");
        assert!(app.cfg.flash_da.enabled);
        assert_eq!(app.cfg.flash_da.target_vram_gb, 10.0);
        assert_eq!(app.click("Launch Reanalysis"), Some(StartSim));
        app.click("Enable FlashDA + 4DEnVar");
        app.click(FLASH_DA);
        assert!(app.cfg.flash_da.enabled);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        app.click("Reanalysis (ERA5/HRRR)");
        assert!(!app.cfg.flash_da.enabled);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "2024-05-21 18:00Z");
        app.click("Live HRRR");
        assert!(app.cfg.flash_da.enabled);
        assert!(!app.cfg.flash_da.instant_5min_nowcast);
        app.click("Hunt Nest");
        assert!(!app.cfg.flash_da.enabled);
        assert!(!app.text().contains("Enable FlashDA"));
    }

    #[test]
    fn legacy_radar_da_explains_consumer_gpu_options_and_switches_in_one_click() {
        let mut app = Studio::new();
        app.status.bootstrap.probed = true;
        app.click("Radar DA");
        let text = app.text();
        for phrase in [
            "8–10 GB consumer NVIDIA GPUs",
            "RTX 3080",
            "< 7s",
            "woof-rda CLI",
            "tiled or compact",
        ] {
            assert!(text.contains(phrase), "missing {phrase}");
        }
        assert!(!text.contains("96 GB"));
        assert_eq!(app.click("Switch to FlashDA + 4DEnVar (7s)"), None);
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::FlashDaNowcast);
        assert!(app.cfg.flash_da.enabled);
        assert_eq!(app.click("Launch 5-Min FlashDA Sim"), Some(StartSim));
    }

    #[test]
    fn rapid_preferences_follow_flash_da_without_changing_forecast_settings() {
        let mut app = Studio::new();
        app.click(FLASH_DA);
        app.cfg.flash_da.localization_h_km = 20.0;
        let original = app.cfg.flash_da.clone();
        assert!(app.text().contains("11.0–20.0 km"));
        app.click("Live ASOS/METAR Barnes Surface Blending");
        app.click("Adaptive Core Localization");
        let cycle = rapid_cycle_config(&app.ctx, &app.cfg.flash_da);
        assert!(cycle.enabled);
        assert!(!cycle.blend_surface_barnes && !cycle.adaptive_core_localization);
        app.click("5-Min Rapid-Refresh Auto-Cycling");
        assert!(!rapid_cycle_config(&app.ctx, &app.cfg.flash_da).enabled);
        assert_eq!(app.cfg.flash_da, original);
        app.click("5-Min Rapid-Refresh Auto-Cycling");
        app.click("Live HRRR");
        assert!(!rapid_cycle_config(&app.ctx, &app.cfg.flash_da).enabled);
        app.click(FLASH_DA);
        assert_eq!(rapid_cycle_config(&app.ctx, &app.cfg.flash_da), cycle);
    }

    #[test]
    fn flash_da_labels_fit_at_native_dpi() {
        for scale in [1.0, 1.25, 1.5, 1.75, 2.0] {
            let ctx = egui::Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            for width in [450.0, 600.0, 900.0, 950.0, 980.0] {
                let mut input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 1100.0))),
                    ..Default::default()
                };
                input
                    .viewports
                    .get_mut(&egui::ViewportId::ROOT)
                    .unwrap()
                    .native_pixels_per_point = Some(scale);
                let out = ctx.run_ui(input, |ui| {
                    ui.spacing_mut().item_spacing = vec2(8.0, 7.0);
                    flash_da_controls(ui, &mut FlashDaConfig::default());
                    assert!(
                        ui.min_rect().width() <= width + 1.0,
                        "{width} {:?}",
                        ui.min_rect()
                    );
                    telemetry_card(
                        ui,
                        &ArwenStatus {
                            running: true,
                            phase: "Assimilating observations".into(),
                            da: rs_core::FlashDaTelemetry {
                                bg_refl_rms_dbz: 12.5,
                                an_refl_rms_dbz: 4.25,
                                bg_vel_rms_mps: 6.0,
                                an_vel_rms_mps: 2.5,
                                total_da_ms: 300.0,
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                    );
                });
                assert_eq!(out.pixels_per_point, scale);
                for shape in &out.shapes {
                    if let Shape::Text(t) = &shape.shape
                        && !t.galley.text().trim().is_empty()
                    {
                        let bounds = t.visual_bounding_rect();
                        assert!(
                            !t.galley.elided
                                && shape.clip_rect.expand(1.0).contains_rect(bounds)
                                && bounds.right() <= width + 1.0,
                            "{} at {width} pt, {scale}x: {bounds:?} in {:?}",
                            t.galley.text(),
                            shape.clip_rect
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rms_handles_missing_baselines_and_regressions() {
        assert_eq!(rms_reduction(0.0, 0.0), None);
        assert_eq!(rms_reduction(1.0, -1.0), None);
        assert_eq!(rms_reduction(f32::INFINITY, 1.0), None);
        assert_eq!(rms_reduction(1.0, f32::NAN), None);
        assert_eq!(rms_reduction(1.0, 0.0), Some(1.0));
        assert_eq!(rms_reduction(2.0, 3.0), Some(-0.5));
        let mut app = Studio::new();
        app.status.da.bg_vel_rms_mps = 2.0;
        app.status.da.an_vel_rms_mps = 3.0;
        app.status.da.total_da_ms = 300.0;
        let text = app.text();
        assert!(text.contains("50.00% increase") && text.contains("Reduction unavailable"));
        assert!(text.contains("DA 300.0 ms · ON TARGET"));
    }

    #[test]
    fn invalid_samples_and_settings_use_placeholders_and_defaults() {
        let mut app = Studio::new();
        let defaults = ArwenRunConfig::default();
        app.cfg.duration_hours = f32::NAN;
        app.cfg.wall_cadence_sec = f32::NEG_INFINITY;
        app.cfg.scan_interval_min = 7.0;
        app.cfg.flash_da.localization_h_km = f32::INFINITY;
        app.cfg.flash_da.target_vram_gb = f32::NAN;
        app.status.elapsed_secs = f32::NAN;
        app.status.eta_secs = Some(f32::INFINITY);
        app.status.sim_lead_minutes = f32::NEG_INFINITY;
        app.status.da.stage1_ms = f32::NAN;
        app.status.da.stage2_4denvar_ms = f32::NEG_INFINITY;
        app.status.da.peak_vram_mb = f32::INFINITY;
        let text = app.text();
        assert!(text.contains("Elapsed — s   ETA --"));
        assert!(text.contains("Stage 1 — ms") && text.contains("Peak VRAM — MB"));
        assert!(!text.contains("NaN") && !text.contains("inf"));
        assert_eq!(app.cfg.duration_hours, defaults.duration_hours);
        assert_eq!(app.cfg.wall_cadence_sec, defaults.wall_cadence_sec);
        assert_eq!(app.cfg.scan_interval_min, 7.0);
        assert_eq!(
            app.cfg.flash_da.localization_h_km,
            defaults.flash_da.localization_h_km
        );
        assert_eq!(
            app.cfg.flash_da.target_vram_gb,
            defaults.flash_da.target_vram_gb
        );

        app.status = ArwenStatus::default();
        app.status.bootstrap.installing = true;
        for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            app.status.bootstrap.install_progress = sample;
            assert!(app.text().contains("--%"));
        }
    }

    #[test]
    fn telemetry_shows_innovations_timing_and_only_the_last_six_run_lines() {
        let mut app = Studio::new();
        app.status = ArwenStatus {
            running: true,
            phase: "Assimilating observations".into(),
            elapsed_secs: 5.5,
            eta_secs: Some(1.2),
            recent_log: (0..8).map(|n| format!("run {n}")).collect(),
            da: rs_core::FlashDaTelemetry {
                active: true,
                used_cuda: true,
                superobs_count: 2841,
                bg_refl_rms_dbz: 12.5,
                an_refl_rms_dbz: 4.25,
                bg_vel_rms_mps: 6.0,
                an_vel_rms_mps: 2.5,
                stage1_ms: 425.0,
                stage2_4denvar_ms: 825.5,
                total_da_ms: 1250.5,
                peak_vram_mb: 7410.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let text = app.text();
        for phrase in [
            "Assimilating observations",
            "Super-obs 2841",
            "Console · Last 6 lines",
            "Elapsed 5.5 s",
            "ETA 1.2 s",
            "dBZ RMS 12.50 -> 4.25",
            "VR RMS 6.00 -> 2.50 m/s",
            "66.00% reduction",
            "58.33% reduction",
            "RTX 3080 target · 0.3s",
            "DA 1250.5 ms · OVER TARGET",
            "Stage 1 425.0 ms",
            "Stage 2 4DEnVar 825.5 ms",
            "Peak VRAM 7410 MB",
            "run 2\nrun 3\nrun 4\nrun 5\nrun 6\nrun 7",
        ] {
            assert!(text.contains(phrase), "missing {phrase}");
        }
        assert!(text.lines().any(|line| line == "GPU"));
        app.status.da.used_cuda = false;
        assert!(app.text().lines().any(|line| line == "CPU"));
        assert!(!text.contains("run 1"));
        assert_eq!(app.click("Stop"), Some(StopSim));
        app.status.running = false;
        app.status.da.active = false;
        app.status.eta_secs = None;
        let completed = app.text();
        assert!(completed.contains("ETA --") && completed.contains("Peak VRAM 7410 MB"));
    }

    #[test]
    fn consumer_gpu_presets_apply_in_one_click() {
        use ArwenInitSource::{Hrrr, HrrrPrs};
        let mut app = Studio::new();
        app.click("Enable FlashDA + 4DEnVar");
        app.click("10 GB");
        for (label, gb, edge, initial, source) in [
            ("8 GB Fast 5m", 8.0, 200, Hrrr, HrrrPrs),
            ("10 GB RTX 3080 5m", 10.0, 260, Hrrr, HrrrPrs),
            ("16 GB+ 5m", 16.0, 380, HrrrPrs, Hrrr),
            ("600 km Regional", 10.0, 600, HrrrPrs, HrrrPrs),
        ] {
            app.gpu_vram_gb = gb;
            app.cfg.dx_m = 500;
            app.cfg.domain_nx = 123;
            app.cfg.domain_ny = 456;
            app.cfg.scan_interval_min = 12.0;
            app.cfg.init_source = initial;
            app.cfg.tiles.mode = ArwenTileMode::On;
            app.cfg.tiles.store = ArwenTileStore::Device;
            app.cfg.tiles.write_mode = ArwenTileWriteMode::Shadow;
            assert_eq!(app.click(label), None);
            let text = app.text();
            let cfg = &app.cfg;
            assert_eq!((cfg.dx_m, cfg.domain_nx, cfg.domain_ny), (1000, edge, edge));
            assert_eq!(cfg.scan_interval_min, 5.0);
            assert_eq!(cfg.init_source, source);
            assert_eq!(cfg.tiles.mode, ArwenTileMode::Auto);
            assert_eq!(cfg.tiles.store, ArwenTileStore::Host);
            assert_eq!(cfg.tiles.write_mode, ArwenTileWriteMode::Ring);
            assert!(cfg.flash_da.enabled);
            assert_eq!(cfg.flash_da.target_vram_gb, 10.0);
            if edge == 600 {
                assert!(text.contains("HOST-TILED AUTO"));
            } else {
                assert!(text.contains("RESIDENT FAST 5m"));
                assert!(text.contains(&format!("Recommended for your GPU · {gb:.1} GB · {label}")));
            }
        }
    }

    #[test]
    fn tile_preview_reuses_only_matching_planner_inputs() {
        let ctx = egui::Context::default();
        let mut cfg = ArwenRunConfig::default();
        let initial = tile_preview(&ctx, &cfg, 8.0);
        assert!(Arc::ptr_eq(&initial, &tile_preview(&ctx, &cfg, 8.0)));
        cfg.domain_nx /= 2;
        let resized = tile_preview(&ctx, &cfg, 8.0);
        assert!(resized.resident_vram_gb < initial.resident_vram_gb);
        cfg.tiles.mode = ArwenTileMode::On;
        let forced = tile_preview(&ctx, &cfg, 8.0);
        assert!(forced.will_stream && !Arc::ptr_eq(&resized, &forced));
        let unknown = tile_preview(&ctx, &cfg, f32::NAN);
        assert!(!Arc::ptr_eq(&forced, &unknown));
        assert!(Arc::ptr_eq(
            &unknown,
            &tile_preview(&ctx, &cfg, f32::INFINITY)
        ));
    }

    #[test]
    fn gpu_preview_tracks_domain_cadence_and_tile_overrides() {
        let mut app = Studio::new();
        assert!(app.text().contains("HOST-TILED AUTO"));
        app.gpu_vram_gb = 16.0;
        assert!(app.text().contains("RESIDENT FAST 5m"));
        app.cfg.scan_interval_min = 10.0;
        assert!(!app.text().contains("FAST 5m"));
        app.click("Force On");
        assert!(app.text().contains("HOST-TILED MANUAL"));
        app.click("Device VRAM");
        assert!(app.text().contains("DEVICE-TILED"));
        app.click("Off");
        app.gpu_vram_gb = 8.0;
        assert!(app.text().contains("EXCEEDS VRAM · TILES OFF"));
        app.click("Auto (Default)");
        app.gpu_vram_gb = 2.0;
        assert!(app.text().contains("TILES EXCEED VRAM"));
        app.gpu_vram_gb = f32::NAN;
        let text = app.text();
        assert!(text.contains("VRAM unknown") && text.contains("PLAN UNKNOWN"));
    }

    #[test]
    fn regional_gpu_preset_preserves_archived_inputs() {
        let mut app = Studio::new();
        app.click("Reanalysis (ERA5/HRRR)");
        app.click("Moore");
        app.click("500 m");
        app.click("Off");
        app.click("600 km Regional");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Era5);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "2013-05-20 18:00Z");
        assert_eq!(app.cfg.site_id, "KTLX");
        assert_eq!(app.cfg.dx_m, 1000);
        assert_eq!(app.cfg.tiles.mode, ArwenTileMode::Auto);
        assert!(app.text().contains("HOST-TILED AUTO"));
    }

    #[test]
    fn regional_presets_use_grid_spacing_and_show_actual_extent() {
        let mut app = Studio::new();
        assert_eq!(
            (app.cfg.domain_nx, app.cfg.domain_ny, app.cfg.dx_m),
            (600, 600, 1000)
        );
        assert!(app.text().contains("600 × 600 km"));

        app.click("300 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (300, 300));
        assert!(app.text().contains("Fits Resident"));
        app.click("500 m");
        app.cfg.domain_ny = 301;
        assert!(app.text().contains("150 × 150.5 km"));
        app.click("600 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (1200, 1200));
        assert!(app.text().contains("600 × 600 km"));

        app.click("3 km");
        app.click("800 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (266, 266));
        assert!(app.text().contains("798 × 798 km"));
        app.click("Reanalysis (ERA5/HRRR)");
        app.click("1000 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (333, 333));
        app.cfg.dx_m = 5000;
        app.click("300 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (64, 64));
    }

    #[test]
    fn hunt_selects_forecast_and_storm_controls() {
        let mut app = Studio::new();
        app.click("Hunt Nest");
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::HuntStorm);
        assert_eq!((app.cfg.hunt_minutes, app.cfg.hunt_storms), (30, 1));
        app.click("Full Storm");
        app.click("3");
        app.click("GFS");
        assert_eq!((app.cfg.hunt_minutes, app.cfg.hunt_storms), (0, 3));
        assert_eq!(app.cfg.init_source, ArwenInitSource::Gfs);
        app.click("Historical");
        assert_eq!(app.click("Launch Hunt"), None);
        app.cfg.reanalysis_cycle_utc = "2024-05-21 18:00Z".into();
        assert_eq!(app.click("Launch Hunt"), Some(StartSim));
        app.click("Latest");
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        app.click("Full Storm");
        assert_eq!(app.cfg.hunt_minutes, 30);
    }

    #[test]
    fn archived_cycles_and_radar_da_keep_distinct_inputs() {
        use ArwenLaunchMode::*;
        let mut app = Studio::new();
        app.click("Reanalysis (ERA5/HRRR)");
        assert_eq!(app.cfg.launch_mode, ReanalysisHistorical);
        assert_eq!(app.click("Launch Reanalysis"), None);
        for (name, cycle, site, source) in OUTBREAKS {
            app.click(name);
            assert_eq!(app.cfg.init_source, source);
            assert_eq!(app.cfg.site_id, site);
            assert_eq!(app.cfg.reanalysis_cycle_utc, cycle);
            assert_eq!(app.click("Launch Reanalysis"), Some(StartSim));
        }
        for source in FORECAST_SOURCES {
            app.click(&source.as_cli_str().to_ascii_uppercase());
            assert_eq!(app.cfg.init_source, source);
        }
        app.click("Radar DA");
        assert!(app.text().contains("WOOF-RDA 4D-Var"));
        assert_eq!(app.click("Launch ArWen Radar DA"), None);
        app.status.bootstrap.checkout_da_path = Some("tools/da_nowcast_auto.py".into());
        assert_eq!(app.cfg.launch_mode, RadarDaLetkf);
        assert_eq!(app.cfg.init_source, ArwenInitSource::Hrrr);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        assert_eq!(
            (
                app.cfg.rda_members,
                app.cfg.rda_free_legs,
                app.cfg.rda_leg_seconds
            ),
            (10, 6, 900)
        );
        app.click("GFS");
        app.click("Dealias radial velocity");
        app.click("Historical");
        app.click("Discover nearby radars");
        assert!(!app.cfg.rda_multi_radar && !app.cfg.rda_dealias);
        assert_eq!(app.click("Launch ArWen Radar DA"), None);
        app.cfg.reanalysis_cycle_utc = "2024-05-21 18:15Z".into();
        assert_eq!(app.click("Launch ArWen Radar DA"), Some(StartSim));
        app.click("Reanalysis (ERA5/HRRR)");
        assert_eq!(app.cfg.reanalysis_cycle_utc, "2013-05-20 18:00Z");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Era5);
        app.click("Radar DA");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Gfs);
        app.click("Live Continuous");
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        assert_eq!(app.click("Launch ArWen Radar DA"), Some(StartSim));
    }

    #[test]
    fn watch_folder_is_independent_of_runtime_and_executable() {
        let mut app = Studio::new();
        app.cfg.arwen_python_or_dir = "gpuwm".into();
        app.status.bootstrap.probed = true;
        app.click("Watch Dir");
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::WatchWrfoutDir);
        assert_eq!(app.cfg.backend, ArwenSimBackend::WatchWrfinOutDir);
        assert!(app.cfg.arwen_python_or_dir.is_empty());
        assert_eq!(app.click("Watch Directory"), None);
        app.cfg.arwen_python_or_dir = "forecasts".into();
        assert_eq!(app.click("Watch Directory"), Some(StartSim));
        app.click("Live HRRR");
        assert_eq!(app.cfg.arwen_python_or_dir, "gpuwm");
        assert_eq!(app.cfg.backend, ArwenSimBackend::ExternalArwenGpuwm);
        app.click("Watch Dir");
        assert_eq!(app.cfg.arwen_python_or_dir, "forecasts");
    }

    #[test]
    fn installer_follows_health_and_shows_only_the_latest_four_lines() {
        let mut app = Studio::new();
        app.status.bootstrap.probing = true;
        assert!(app.text().contains("Checking Python"));
        assert!(!app.text().contains("Install ArWen"));
        assert_eq!(app.click("Launch Live HRRR"), None);
        app.status.bootstrap.probing = false;
        assert_eq!(app.click("Probe ArWen"), Some(ProbeExternalArwen));
        assert_eq!(app.click(FULL_SETUP), Some(InstallFullStack));
        assert_eq!(app.click("Install ArWen 3.1.5"), Some(InstallArwenGpuwm));
        app.status.bootstrap.gpuwm_ok = true;
        app.status.bootstrap.gpuwm_version = "2.6.1".into();
        assert!(app.text().contains("gpuwm 2.6.1 (upgrade available)"));
        assert_eq!(app.click("Upgrade to ArWen 3.1.5"), Some(InstallArwenGpuwm));
        app.status.bootstrap.gpuwm_version = "3.1.5".into();
        app.status.bootstrap.cupy_ok = true;
        assert_eq!(app.click("Run gpuwm setup"), Some(RunArwenSetup));
        app.status.bootstrap.bridges_ok = true;
        app.status.bootstrap.tables_ok = true;
        assert!(app.text().contains("WPS_GEOG path"));
        assert_eq!(app.click("Download WRF Geog"), Some(DownloadWpsGeog));
        let b = &mut app.status.bootstrap;
        b.installing = true;
        b.install_progress = 0.42;
        b.install_stage = "Downloading geography".into();
        b.install_log = (0..6).map(|n| format!("log {n}")).collect();
        let text = app.text();
        assert!(text.contains("Downloading geography"));
        assert!(!text.contains("log 1"));
        assert!(text.contains("log 2\nlog 3\nlog 4\nlog 5"));
        assert_eq!(app.click("Cancel"), Some(CancelBootstrap));
        app.status.bootstrap.installing = false;
        app.status.bootstrap.geog_ok = true;
        assert!(!app.text().contains(FULL_SETUP));
        assert!(
            app.text()
                .contains("READY · HRRR / FlashDA / Reanalysis / Hunt")
        );
    }

    #[test]
    fn standalone_radar_da_needs_its_own_cycle_inputs() {
        let mut app = Studio::new();
        app.status.bootstrap.woof_rda_detected = true;
        app.status.bootstrap.woof_rda_info = "/opt/bin/woof-rda".into();
        app.click("Radar DA");
        assert!(app.text().contains("/opt/bin/woof-rda"));
        assert_eq!(app.click("Launch ArWen Radar DA"), None);
        app.cfg.rda_mesh_receipt = "mesh.json".into();
        app.cfg.rda_obs_dir = "obs".into();
        app.cfg.reanalysis_cycle_utc = "2024-05-21 18:15Z".into();
        assert_eq!(app.click("Launch ArWen Radar DA"), Some(StartSim));
    }

    #[test]
    fn tile_preview_yields_to_live_streaming_status() {
        let mut app = Studio::new();
        let preview = app.text();
        assert!(preview.contains("gpuwm domain --tiles auto"));
        assert!(preview.contains("Auto · Will stream tiles"));
        app.status.running = true;
        assert!(app.text().contains("Tile streaming inactive"));
        app.status.tile_streaming_active = true;
        assert!(app.text().contains("Tile streaming active"));
    }

    #[test]
    fn tile_controls_emit_only_applicable_fields_and_toggle_export() {
        let mut app = Studio::new();
        app.click("Force On");
        app.click("512²");
        app.click("Double-Buffer");
        app.click("Device VRAM");
        app.click("Shadow");
        let Some(CopyTilesToml(toml)) = app.click("Copy [tiles] TOML") else {
            panic!("expected tile configuration");
        };
        assert!(toml.contains("tile_nx = 512\ntile_ny = 512\nnbuffers = 2"));
        assert!(toml.contains("store = \"device\"\nwrite_mode = \"shadow\""));
        for (label, mode) in [("Off", "off"), ("Auto (Default)", "auto")] {
            app.click(label);
            assert_eq!(
                app.click("Copy [tiles] TOML"),
                Some(CopyTilesToml(format!("[tiles]\nmode = \"{mode}\"\n")))
            );
        }
        app.click("Export radar volumes (.nc CfRadial + .vrio)");
        assert!(app.cfg.export_radar_files);
    }
}
