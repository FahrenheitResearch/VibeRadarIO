//! ArWen configuration and live telemetry. The caller owns the simulation and handles actions.

use egui::{
    Align, Button, Color32, ComboBox, CornerRadius, DragValue, Frame, Id, Label, Layout, Modal,
    ProgressBar, RichText, ScrollArea, Slider, Stroke, TextEdit, Ui, vec2,
};
use rs_core::{
    ArwenBootstrapStatus, ArwenInitSource, ArwenLaunchMode, ArwenPhysicsSuite, ArwenRunConfig,
    ArwenSimBackend, ArwenStatus, ArwenTileConfig, ArwenTileMode, ArwenTileStore,
    ArwenTileWriteMode, FlashDaConfig,
};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, ACCENT_PHOSPHOR, ACCENT_WARN_SMW, ACCENT_WARN_TOR, BG_ACTIVE,
    BG_CANVAS, BG_PANEL, BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, card_frame,
    draw_bevel_rect, mono_readout, pill_badge, section_header,
};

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

const ACTION_HEIGHT: f32 = 36.0;
const FULL_SETUP: &str = "One-Click Setup ArWen 3.1.5 + WRF Geog (~1.3 GB)";
const FLASH_DA: &str = "FlashDA 7s + 4DEnVar";
const FLASH_GPU: &str = "Built-in FlashDA + 4DEnVar targets < 7s on 8–10 GB consumer NVIDIA GPUs, including the RTX 3080.";
const DA_MISSING: &str =
    "WOOF-RDA 4D-Var is not installed. Choose built-in FlashDA for radar assimilation.";

/// Edit the run configuration in place and return the requested host operation, if any.
pub fn draw_arwen_studio_modal_v2(
    ctx: &egui::Context,
    open: &mut bool,
    cfg: &mut ArwenRunConfig,
    status: &ArwenStatus,
    gpu_vram_gb: f32,
) -> Option<ArwenStudioAction> {
    if !*open {
        return None;
    }

    let frame = Frame::new()
        .fill(BG_PANEL)
        .corner_radius(CornerRadius::same(2))
        .inner_margin(8);
    let size = (ctx.content_rect().size().min(vec2(740.0, 860.0)) - frame.total_margin().sum())
        .max(egui::Vec2::ZERO);
    let mut action = None;
    let modal = Modal::new(Id::new("arwen_studio"))
        .backdrop_color(Color32::from_black_alpha(135))
        .frame(frame)
        .show(ctx, |ui| {
            ui.set_width(size.x);
            ui.set_height(size.y);
            let header_size = vec2(ui.available_width(), ui.spacing().interact_size.y);
            ui.allocate_ui_with_layout(header_size, Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(
                        Button::new(mono_readout("×", TEXT_MUTED))
                            .corner_radius(CornerRadius::same(1)),
                    )
                    .on_hover_text("Close (Esc)")
                    .clicked()
                {
                    *open = false;
                }
                if ui.available_width() > 380.0 {
                    ui.label(RichText::new("Esc").small().monospace().color(TEXT_MUTED));
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.add(
                        Label::new(
                            mono_readout("ArWen Studio", TEXT_PRIMARY)
                                .size(16.0)
                                .strong(),
                        )
                        .truncate(),
                    );
                });
            });

            // Keep telemetry and the stop button reachable while the settings scroll.
            let footer_height =
                ACTION_HEIGHT + ui.spacing().interact_size.y + 2.0 * ui.spacing().item_spacing.y;
            ScrollArea::both()
                .id_salt("arwen_settings")
                .auto_shrink([false, false])
                .max_height((ui.available_height() - footer_height).max(0.0))
                .show(ui, |ui| {
                    ui.set_width((ui.available_width() - 6.0).max(600.0));
                    telemetry_card(ui, status);
                    action = runtime_card(ui, status);
                    mode_cards(ui, cfg);
                    mode_controls(ui, cfg, status);
                    if tile_controls(ui, cfg, status, gpu_vram_gb) {
                        action = Some(ArwenStudioAction::CopyTilesToml(tiles_toml(&cfg.tiles)));
                    }
                    export_controls(ui, cfg, status.files_exported);
                });
            if let Some(command) = action_row(ui, cfg, status) {
                action = Some(command);
            }
        });
    draw_bevel_rect(
        &ctx.layer_painter(modal.response.layer_id),
        modal.response.rect,
        Color32::TRANSPARENT,
        false,
    );
    if modal.should_close() {
        *open = false;
    }
    action
}

fn studio_card<R>(ui: &mut Ui, contents: impl FnOnce(&mut Ui) -> R) -> R {
    let card = card_frame().stroke(Stroke::NONE).show(ui, |ui| {
        ui.set_width(ui.available_width());
        contents(ui)
    });
    draw_bevel_rect(
        ui.painter(),
        card.response.rect,
        Color32::TRANSPARENT,
        false,
    );
    card.inner
}

fn choice(label: &str, selected: bool) -> Button<'_> {
    let color = if selected {
        ACCENT_PHOSPHOR
    } else {
        TEXT_PRIMARY
    };
    Button::new(mono_readout(label, color).size(11.5).strong())
        .selected(selected)
        .fill(if selected { BG_ACTIVE } else { BG_SURFACE })
        .stroke(Stroke::new(
            1.0,
            if selected {
                ACCENT_PHOSPHOR
            } else {
                BORDER_SUBTLE
            },
        ))
        .corner_radius(CornerRadius::same(1))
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
    section_header(ui, "ArWen 3.1.5 Runtime Health");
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
            if ui
                .add_enabled(!health.installing, Button::new("Probe ArWen"))
                .on_hover_text(&status.external_gpuwm_info)
                .clicked()
            {
                action = Some(ProbeExternalArwen);
            }
        });

        if health.installing {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(200));
            ui.horizontal(|ui| {
                ui.add(
                    ProgressBar::new(health.install_progress.clamp(0.0, 1.0))
                        .desired_width(175.0)
                        .show_percentage()
                        .animate(true),
                );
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
                .on_hover_text(health.install_log.join("\n"));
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
                .fill(ACCENT_PHOSPHOR)
                .min_size(vec2(ui.available_width(), 32.0));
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
                    .on_hover_text(format!(
                        "Managed venv · gpuwm[all-cu{}]==3.1.5 + setup",
                        cuda_package(health)
                    ))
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
    section_header(ui, "LAUNCH MODE");
    let width = (ui.available_width() - 2.0 * ui.spacing().item_spacing.x) / 3.0;
    for row in [
        [
            (Hrrr1kmLive, "HRRR 1 km"),
            (FlashDaNowcast, FLASH_DA),
            (ReanalysisHistorical, "Reanalysis"),
        ],
        [
            (HuntStorm, "Hunt 300m/100m"),
            (RadarDaLetkf, "Radar DA"),
            (WatchWrfoutDir, "Watch Dir"),
        ],
    ] {
        ui.horizontal(|ui| {
            for (mode, label) in row {
                if ui
                    .add_sized([width, 24.0], choice(label, cfg.launch_mode == mode))
                    .on_hover_text(if mode == FlashDaNowcast {
                        FLASH_GPU
                    } else {
                        mode.label()
                    })
                    .clicked()
                {
                    select_mode(ui, cfg, mode);
                }
            }
        });
    }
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
            pill_badge(ui, text, BG_CANVAS, color);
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
                    ui.label("Standalone nowcast uses the latest loaded radar reflectivity scan. Set up ArWen to add the HRRR 1 km forecast.");
                }
            }
            Hrrr1kmLive => {
                use ArwenInitSource::{Hrrr, HrrrPrs};
                if !matches!(cfg.init_source, Hrrr | HrrrPrs) {
                    cfg.init_source = Hrrr;
                }
                ui.horizontal(|ui| {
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
                        .hint_text("gpuwm or Python executable (optional)")
                        .desired_width(210.0),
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
    ui.horizontal(|ui| {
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
    ui.horizontal(|ui| {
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
    ui.horizontal(|ui| {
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
                .on_hover_text(format!("{date} · {site} · {}", source.label()))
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
    ui.horizontal(|ui| {
        ui.label("Forecast duration");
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
        if cfg.launch_mode != ArwenLaunchMode::FlashDaNowcast {
            ui.label("Grid spacing");
            for (dx, label) in [(3000, "3 km"), (1000, "1 km"), (500, "500 m")] {
                ui.selectable_value(&mut cfg.dx_m, dx, label);
            }
        }
    });
    let hunt = cfg.launch_mode == ArwenLaunchMode::HuntStorm;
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
        if hunt {
            ui.label("Max extent");
            let dx = f64::from(cfg.dx_m) / 1000.0;
            let mut extent = f64::from(cfg.domain_nx.max(cfg.domain_ny)) * dx;
            if ui
                .add(
                    DragValue::new(&mut extent)
                        .range(dx..=60000.0)
                        .suffix(" km"),
                )
                .changed()
            {
                cfg.domain_nx = (extent / dx).round() as u32;
                cfg.domain_ny = cfg.domain_nx;
            }
        }
    });
    if hunt {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Domain");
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
        let extent_km = |cells: u32| f64::from(cells) * f64::from(cfg.dx_m) / 1000.0;
        ui.label(mono_readout(
            format!(
                "{} × {} km",
                extent_km(cfg.domain_nx),
                extent_km(cfg.domain_ny)
            ),
            ACCENT_CYAN,
        ));
        ui.separator();
        for km in [300, 600, 800, 1000] {
            let edge = (km * 1000 / cfg.dx_m.max(1)).max(64);
            let selected = cfg.domain_nx == edge && cfg.domain_ny == edge;
            if ui.add(choice(&format!("{km} km"), selected)).clicked() {
                cfg.domain_nx = edge;
                cfg.domain_ny = edge;
            }
        }
    });
}

fn flash_da_controls(ui: &mut Ui, da: &mut FlashDaConfig) {
    ui.separator();
    ui.label(mono_readout(FLASH_GPU, ACCENT_PHOSPHOR).size(11.0));
    ui.columns(2, |cols| {
        cols[0].checkbox(&mut da.enable_4denvar, "Stage 2 4DEnVar Refinement");
        cols[0].checkbox(
            &mut da.diabatic_cloud_init,
            "Diabatic Cloud/Hydrometeor Init",
        );
        cols[0].checkbox(&mut da.clear_air_suppression, "Clear-Air Suppression");
        cols[1].checkbox(
            &mut da.mass_continuity_damping,
            "3D Anelastic Mass-Continuity Damper",
        );
        if cols[1]
            .checkbox(&mut da.instant_5min_nowcast, "Instant 5-min Nowcast (+60m)")
            .on_hover_text("Adds 5-minute frames to Live and Reanalysis runs. The dedicated FlashDA mode always generates a nowcast from loaded reflectivity.")
            .changed()
            && da.instant_5min_nowcast
        {
            da.nowcast_lead_minutes = 60;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().slider_width = 72.0;
        ui.add(Slider::new(&mut da.ensemble_members, 4..=24).text("Ensemble K"));
        ui.separator();
        ui.add(
            Slider::new(&mut da.localization_h_km, 6.0..=40.0)
                .step_by(1.0)
                .suffix(" km")
                .text("H-Loc"),
        );
        ui.separator();
        ui.add(Slider::new(&mut da.max_radar_sites, 1..=4).text("Max Radars"));
    });
    ui.horizontal(|ui| {
        ui.label("VRAM Target");
        for gb in [8, 10, 16, 24] {
            if ui
                .add(choice(&format!("{gb} GB"), da.target_vram_gb == gb as f32))
                .clicked()
            {
                da.target_vram_gb = gb as f32;
            }
        }
    });
    ui.separator();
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
            .corner_radius(CornerRadius::same(1)),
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
    edge_km: u32,
    source: Option<ArwenInitSource>,
    min_gb: Option<u32>,
}

const GPU_PRESETS: [GpuPreset; 4] = [
    GpuPreset {
        label: "8GB Fast 5m",
        edge_km: 200,
        source: Some(ArwenInitSource::HrrrPrs),
        min_gb: Some(8),
    },
    GpuPreset {
        label: "10GB RTX3080 5m",
        edge_km: 260,
        source: Some(ArwenInitSource::HrrrPrs),
        min_gb: Some(10),
    },
    GpuPreset {
        label: "16GB+ 5m",
        edge_km: 380,
        source: Some(ArwenInitSource::Hrrr),
        min_gb: Some(16),
    },
    // Coverage only. Keep the selected forecast source, including archived data.
    GpuPreset {
        label: "600km Tiled",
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
        cfg.init_source = self.source.unwrap_or(cfg.init_source);
        // Auto still passes store and write mode to the runner. Clear any device override.
        cfg.tiles = ArwenTileConfig::default();
    }

    fn matches(&self, cfg: &ArwenRunConfig) -> bool {
        cfg.dx_m == 1000
            && cfg.domain_nx == self.edge_km
            && cfg.domain_ny == self.edge_km
            && cfg.scan_interval_min == 5.0
            && self.source.is_none_or(|source| source == cfg.init_source)
            && cfg.tiles.mode == ArwenTileMode::Auto
            && cfg.tiles.store == ArwenTileStore::Host
            && cfg.tiles.write_mode == ArwenTileWriteMode::Ring
    }
}

fn gpu_preset_strip(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    section_header(ui, "CONSUMER GPU  /  5-MIN PRESETS");
    let count = GPU_PRESETS.len() as f32;
    let width = (ui.available_width() - (count - 1.0) * ui.spacing().item_spacing.x) / count;
    ui.horizontal(|ui| {
        for preset in &GPU_PRESETS {
            let selected = preset.matches(cfg);
            let response = ui.add_sized([width, 24.0], choice(preset.label, selected));
            draw_bevel_rect(ui.painter(), response.rect, Color32::TRANSPARENT, selected);
            if response.clicked() {
                preset.apply(cfg);
            }
            response.on_hover_ui(|ui| {
                let km = preset.edge_km;
                ui.monospace(format!("{km} × {km} km · 1 km grid · 5 min · Auto tiles"));
                ui.label(match preset.source {
                    Some(ArwenInitSource::HrrrPrs) => "HRRR-PRS · 5× smaller download",
                    Some(_) => "HRRR · Full model levels",
                    None => "Keeps the current source. Streams from host RAM if needed.",
                });
            });
        }
    });
}

fn gpu_recommendation(ui: &mut Ui, cfg: &ArwenRunConfig, gb: f32, plan: &rs_arwen::TilePlanReport) {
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
    let (mode, color) = if !known && cfg.tiles.mode != ArwenTileMode::On {
        ("PLAN UNKNOWN", TEXT_MUTED)
    } else if known && plan.will_stream && plan.tile_vram_gb > gb {
        ("TILES EXCEED VRAM", ACCENT_WARN_SMW)
    } else if plan.will_stream {
        match cfg.tiles.store {
            ArwenTileStore::Host => ("HOST-TILED (LARGE REGIONAL)", ACCENT_CYAN),
            ArwenTileStore::Device => ("DEVICE-TILED", ACCENT_CYAN),
        }
    } else if plan.resident_vram_gb > gb {
        ("EXCEEDS VRAM · TILES OFF", ACCENT_WARN_SMW)
    } else if cfg.scan_interval_min == 5.0 {
        ("RESIDENT (FAST 5m)", ACCENT_PHOSPHOR)
    } else {
        ("RESIDENT", ACCENT_PHOSPHOR)
    };
    ui.horizontal_wrapped(|ui| {
        pill_badge(ui, &recommendation, BG_CANVAS, TEXT_PRIMARY);
        ui.label(mono_readout("PREVIEW", TEXT_MUTED).size(11.0));
        pill_badge(ui, mode, BG_CANVAS, color);
    })
    .response
    .on_hover_ui(|ui| {
        if known {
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
    // Hunt manages nested domains and dedicated FlashDA forces full HRRR at launch.
    let presets = matches!(
        cfg.launch_mode,
        ArwenLaunchMode::Hrrr1kmLive | ArwenLaunchMode::ReanalysisHistorical
    );
    if presets {
        gpu_preset_strip(ui, cfg);
    }
    let plan = rs_arwen::plan_arwen_tiles(cfg, gpu_vram_gb);
    if presets {
        gpu_recommendation(ui, cfg, gpu_vram_gb, &plan);
    }
    section_header(ui, "TILE STREAMING");
    studio_card(ui, |ui| {
        let tiles = &mut cfg.tiles;
        let copy = ui
            .horizontal(|ui| {
                for (mode, label) in [
                    (ArwenTileMode::Auto, "Auto (Default)"),
                    (ArwenTileMode::On, "Force On"),
                    (ArwenTileMode::Off, "Off"),
                ] {
                    if ui.add(choice(label, tiles.mode == mode)).clicked() {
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
            ui.label("Auto streams tiles when the full domain exceeds available VRAM.");
            ui.small("gpuwm domain --tiles auto budgets VRAM per tile, so 600+ km domains keep their full size.");
        }
        ui.add_enabled_ui(tiles.mode == ArwenTileMode::On, |ui| {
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
            ui.horizontal(|ui| {
                ui.label("Store");
                ui.selectable_value(&mut tiles.store, ArwenTileStore::Host, "Host Pinned RAM");
                ui.selectable_value(&mut tiles.store, ArwenTileStore::Device, "Device VRAM");
                ui.separator();
                ui.label("Write mode");
                ui.selectable_value(&mut tiles.write_mode, ArwenTileWriteMode::Ring, "Ring");
                ui.selectable_value(&mut tiles.write_mode, ArwenTileWriteMode::Shadow, "Shadow");
            });
        })
        .response
        .on_disabled_hover_text("Choose Force On to set manual tile options.");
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
        let budget = if known {
            format!("{available:.1} GB")
        } else {
            "unknown".to_owned()
        };
        ui.label(
            RichText::new(format!("Resident ~{resident:.2} GiB · GPU {budget}"))
                .monospace()
                .small()
                .color(TEXT_MUTED),
        );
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
        if live && status.estimated_vram_gb > 0.0 {
            ui.label(mono_readout(
                format!("Live ArWen estimate {:.2} GB", status.estimated_vram_gb),
                ACCENT_PHOSPHOR,
            ));
        }
    });
}

fn export_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, files: usize) {
    section_header(ui, "RADAR EXPORT");
    studio_card(ui, |ui| {
        ui.checkbox(
            &mut cfg.export_radar_files,
            "Export radar volumes (.nc CfRadial + .vrio)",
        );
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
    section_header(ui, "RUN TELEMETRY");
    studio_card(ui, |ui| {
        let phase = if status.phase.is_empty() {
            &status.stage
        } else {
            &status.phase
        };
        let eta = status
            .eta_secs
            .map_or_else(|| "--".into(), |s| format!("{s:.1} s"));
        ui.horizontal(|ui| {
            pill_badge(ui, "SIM", BG_CANVAS, ACCENT_AMBER);
            if status.running {
                pill_badge(ui, "LIVE TELEMETRY", BG_CANVAS, ACCENT_PHOSPHOR);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(mono_readout(
                    format!("Elapsed {:.1} s   ETA {eta}", status.elapsed_secs),
                    ACCENT_AMBER,
                ));
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.add(Label::new(mono_readout(phase, TEXT_PRIMARY)).truncate())
                        .on_hover_text(phase);
                });
            });
        });
        if has_da {
            if !da.stage_label.is_empty() {
                ui.add(Label::new(mono_readout(&da.stage_label, ACCENT_PHOSPHOR)).truncate())
                    .on_hover_text(&da.stage_label);
            }
            ui.label(mono_readout(
                format!(
                    "DA  BG -> ANALYSIS    dBZ RMS {:.2} -> {:.2}    VR RMS {:.2} -> {:.2} m/s",
                    da.bg_refl_rms_dbz, da.an_refl_rms_dbz, da.bg_vel_rms_mps, da.an_vel_rms_mps
                ),
                ACCENT_PHOSPHOR,
            ));
            ui.label(mono_readout(
                format!(
                    "Stage 1 {:.1} ms    Stage 2 4DEnVar {:.1} ms    Peak VRAM {:.0} MB",
                    da.stage1_ms, da.stage2_4denvar_ms, da.peak_vram_mb
                ),
                ACCENT_PHOSPHOR,
            ));
        }
        if !status.recent_log.is_empty() {
            let log = Frame::new()
                .fill(BG_CANVAS)
                .corner_radius(CornerRadius::same(1))
                .inner_margin(4)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    for line in status.recent_log.iter().rev().take(6).rev() {
                        ui.add(Label::new(mono_readout(line, TEXT_MUTED).size(11.0)).truncate())
                            .on_hover_text(line);
                    }
                });
            draw_bevel_rect(ui.painter(), log.response.rect, Color32::TRANSPARENT, true);
        }
    });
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
    ui.horizontal(|ui| {
        let (label, color, command) = if status.running {
            ("Stop Simulation", ACCENT_WARN_TOR, StopSim)
        } else {
            let label = match cfg.launch_mode {
                ArwenLaunchMode::Hrrr1kmLive => "Launch Live HRRR",
                ArwenLaunchMode::FlashDaNowcast => "Launch FlashDA Nowcast",
                ArwenLaunchMode::HuntStorm => "Launch Hunt",
                ArwenLaunchMode::ReanalysisHistorical => "Launch Reanalysis",
                ArwenLaunchMode::RadarDaLetkf => "Launch ArWen Radar DA",
                ArwenLaunchMode::WatchWrfoutDir => "Watch Directory",
            };
            (label, ACCENT_PHOSPHOR, StartSim)
        };
        let width = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
        let primary = Button::new(mono_readout(label, BG_CANVAS).strong())
            .min_size(vec2(width, ACTION_HEIGHT))
            .fill(color)
            .wrap();
        if ui
            .add_enabled(error.is_none(), primary)
            .on_disabled_hover_text(error.unwrap_or_default())
            .clicked()
        {
            action = Some(command);
        }
        if ui
            .add_sized(
                [width, ACTION_HEIGHT],
                choice("Return to live radar", false).wrap(),
            )
            .clicked()
        {
            action = Some(SwitchToLiveRadar);
        }
    });
    let stage = match status.stage.as_str() {
        "" if status.running => "Running",
        "" => "Idle",
        stage => stage,
    };
    let telemetry = format!(
        "{stage} · {:+.0} min · {} scans · Cycle {} · {} members · {} files",
        status.sim_lead_minutes,
        status.frames_generated,
        status.rda_cycle,
        status.rda_members_done,
        status.files_exported
    );
    ui.horizontal(|ui| {
        let color = if status.da.active {
            ACCENT_PHOSPHOR
        } else if status.running {
            ACCENT_AMBER
        } else {
            TEXT_MUTED
        };
        ui.add(Label::new(mono_readout(&telemetry, color)).truncate())
            .on_hover_text(telemetry);
        if let Some(message) = error
            .or_else(|| (!status.last_message.is_empty()).then_some(status.last_message.as_str()))
        {
            ui.separator();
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
            ("Stop Simulation", true, ArwenStudioAction::StopSim),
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
        assert_eq!(app.click("Stop Simulation"), Some(StopSim));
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
        app.click("FlashDA 7s + 4DEnVar");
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
        assert_eq!(app.click("Launch FlashDA Nowcast"), Some(StartSim));
        app.click("HRRR 1 km");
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
        app.click("Reanalysis");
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
        app.click("Reanalysis");
        assert!(!app.cfg.flash_da.enabled);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "2024-05-21 18:00Z");
        app.click("HRRR 1 km");
        assert!(app.cfg.flash_da.enabled);
        assert!(!app.cfg.flash_da.instant_5min_nowcast);
        app.click("Hunt 300m/100m");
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
        assert_eq!(app.click("Switch to FlashDA 7s + 4DEnVar"), None);
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::FlashDaNowcast);
        assert!(app.cfg.flash_da.enabled);
        assert_eq!(app.click("Launch FlashDA Nowcast"), Some(StartSim));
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
                bg_refl_rms_dbz: 12.5,
                an_refl_rms_dbz: 4.25,
                bg_vel_rms_mps: 6.0,
                an_vel_rms_mps: 2.5,
                stage1_ms: 425.0,
                stage2_4denvar_ms: 825.5,
                peak_vram_mb: 7410.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let text = app.text();
        for phrase in [
            "Assimilating observations",
            "Elapsed 5.5 s",
            "ETA 1.2 s",
            "dBZ RMS 12.50 -> 4.25",
            "VR RMS 6.00 -> 2.50 m/s",
            "Stage 1 425.0 ms",
            "Stage 2 4DEnVar 825.5 ms",
            "Peak VRAM 7410 MB",
            "run 2\nrun 3\nrun 4\nrun 5\nrun 6\nrun 7",
        ] {
            assert!(text.contains(phrase), "missing {phrase}");
        }
        assert!(!text.contains("run 1"));
        assert_eq!(app.click("Stop Simulation"), Some(StopSim));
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
            ("8GB Fast 5m", 8.0, 200, Hrrr, HrrrPrs),
            ("10GB RTX3080 5m", 10.0, 260, Hrrr, HrrrPrs),
            ("16GB+ 5m", 16.0, 380, HrrrPrs, Hrrr),
            ("600km Tiled", 10.0, 600, HrrrPrs, HrrrPrs),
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
                assert!(text.contains("HOST-TILED (LARGE REGIONAL)"));
            } else {
                assert!(text.contains("RESIDENT (FAST 5m)"));
                assert!(text.contains(&format!("Recommended for your GPU · {gb:.1} GB · {label}")));
            }
        }
    }

    #[test]
    fn gpu_preview_tracks_domain_cadence_and_tile_overrides() {
        let mut app = Studio::new();
        assert!(app.text().contains("HOST-TILED (LARGE REGIONAL)"));
        app.gpu_vram_gb = 16.0;
        assert!(app.text().contains("RESIDENT (FAST 5m)"));
        app.cfg.scan_interval_min = 10.0;
        assert!(!app.text().contains("FAST 5m"));
        app.click("Force On");
        assert!(app.text().contains("HOST-TILED (LARGE REGIONAL)"));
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
        app.click("Reanalysis");
        app.click("Moore");
        app.click("500 m");
        app.click("Off");
        app.click("600km Tiled");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Era5);
        assert_eq!(app.cfg.reanalysis_cycle_utc, "2013-05-20 18:00Z");
        assert_eq!(app.cfg.site_id, "KTLX");
        assert_eq!(app.cfg.dx_m, 1000);
        assert_eq!(app.cfg.tiles.mode, ArwenTileMode::Auto);
        assert!(app.text().contains("HOST-TILED (LARGE REGIONAL)"));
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
        app.click("Reanalysis");
        app.click("1000 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (333, 333));
        app.cfg.dx_m = 5000;
        app.click("300 km");
        assert_eq!((app.cfg.domain_nx, app.cfg.domain_ny), (64, 64));
    }

    #[test]
    fn hunt_selects_forecast_and_storm_controls() {
        let mut app = Studio::new();
        app.click("Hunt 300m/100m");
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
        app.click("Reanalysis");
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
        app.click("Reanalysis");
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
        app.click("HRRR 1 km");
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
