//! ArWen configuration and live telemetry. The caller owns the simulation and handles actions.

use egui::{
    Align, Button, Color32, ComboBox, DragValue, Frame, Id, Label, Layout, Modal, ProgressBar,
    RichText, ScrollArea, Slider, Stroke, TextEdit, Ui, vec2,
};
use rs_core::{
    ArwenBootstrapStatus, ArwenInitSource, ArwenLaunchMode, ArwenPhysicsSuite, ArwenRunConfig,
    ArwenSimBackend, ArwenStatus, ArwenTileConfig, ArwenTileMode, ArwenTileStore,
    ArwenTileWriteMode,
};

use crate::theme::{
    ACCENT_CYAN, ACCENT_WARN_FFW, ACCENT_WARN_SMW, ACCENT_WARN_TOR, BG_ACTIVE, BG_CANVAS, BG_PANEL,
    BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, card_frame, pill_badge, section_header,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArwenModalAction {
    StartSim,
    StopSim,
    SwitchToLiveRadar,
    ProbeExternalArwen,
    CopyTilesToml(String),
}

/// Full command set for hosts with bootstrap support. The original host exhaustively
/// matches ArwenModalAction, so keep its interface separate until it migrates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArwenStudioAction {
    /// Start the selected real data source with automatic mesoanalysis.
    /// The host owns overlay settings independently of ArwenRunConfig.
    StartSim,
    StopSim,
    SwitchToLiveRadar,
    ProbeExternalArwen,
    CopyTilesToml(String),
    InstallArwenGpuwm,
    RunArwenSetup,
    DownloadWpsGeog,
    CancelBootstrap,
}

const ACTION_HEIGHT: f32 = 36.0;

/// Compatibility entry point for the five-command host. Once the host consumes
/// ArwenStudioAction directly it can own bootstrap jobs alongside its probes.
pub fn draw_arwen_studio_modal(
    ctx: &egui::Context,
    open: &mut bool,
    cfg: &mut ArwenRunConfig,
    status: &ArwenStatus,
    gpu_vram_gb: f32,
) -> Option<ArwenModalAction> {
    if !*open {
        return None;
    }
    let job = ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<legacy::Job>(Id::new("arwen_bootstrap"))
            .clone()
    });
    let local = job.lock().health.clone().map(|bootstrap| ArwenStatus {
        bootstrap,
        ..status.clone()
    });
    let snapshot = local.as_ref().unwrap_or(status);
    use ArwenStudioAction::*;
    match draw_arwen_studio_modal_v2(ctx, open, cfg, snapshot, gpu_vram_gb)? {
        StartSim => {
            // This host's old bridge silently runs a test case without both
            // real-data prerequisites. Never present that as a forecast.
            if cfg.launch_mode != ArwenLaunchMode::WatchWrfoutDir && !legacy::real_plan_available()
            {
                job.lock().health = Some(ArwenBootstrapStatus {
                    last_error: Some("This bridge requires ARWEN_REAL_DATA and a WPS_GEOG directory visible to gpuwm.".into()),
                    ..snapshot.bootstrap.clone()
                });
                return None;
            }
            Some(ArwenModalAction::StartSim)
        }
        StopSim => Some(ArwenModalAction::StopSim),
        SwitchToLiveRadar => Some(ArwenModalAction::SwitchToLiveRadar),
        ProbeExternalArwen => {
            // The original probe only reports gpuwm discovery. Preserve the
            // completed install steps until a full health probe is available.
            if status.bootstrap.probed {
                job.lock().health = None;
            }
            Some(ArwenModalAction::ProbeExternalArwen)
        }
        CopyTilesToml(text) => Some(ArwenModalAction::CopyTilesToml(text)),
        CancelBootstrap => {
            job.lock().cancel = true;
            None
        }
        action @ (InstallArwenGpuwm | RunArwenSetup | DownloadWpsGeog) => {
            legacy::start(ctx.clone(), job, cfg, snapshot.bootstrap.clone(), action);
            None
        }
    }
}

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
        .stroke(Stroke::new(1.2, BORDER_SUBTLE))
        .corner_radius(10)
        .inner_margin(12);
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
                    .add(Button::new(RichText::new("✕").color(TEXT_MUTED)).corner_radius(5))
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
                        Label::new(RichText::new("ArWen Mission Control").heading().strong())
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
                    action = runtime_card(ui, cfg, status);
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
    if modal.should_close() {
        *open = false;
    }
    action
}

fn choice(label: &str, selected: bool) -> Button<'_> {
    Button::new(RichText::new(label).size(11.5).strong().color(if selected {
        ACCENT_CYAN
    } else {
        TEXT_PRIMARY
    }))
    .selected(selected)
    .fill(if selected { BG_ACTIVE } else { BG_SURFACE })
    .stroke(Stroke::new(
        1.0,
        if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
    ))
    .corner_radius(6)
}

fn cuda_package(health: &ArwenBootstrapStatus) -> u32 {
    if health.recommended_pip_cmd.contains("all-cu12")
        || (!health.recommended_pip_cmd.contains("all-cu13") && health.cuda_major == 12)
    {
        12
    } else {
        13
    }
}

fn runtime_card(
    ui: &mut Ui,
    cfg: &mut ArwenRunConfig,
    status: &ArwenStatus,
) -> Option<ArwenStudioAction> {
    use ArwenStudioAction::*;
    let health = &status.bootstrap;
    let mut action = None;
    section_header(ui, "RUNTIME HEALTH");
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let cuda = if health.cuda_major > 0 {
            format!("CuPy CUDA {}", health.cuda_major)
        } else {
            "CuPy CUDA".into()
        };
        ui.horizontal_wrapped(|ui| {
            for (name, ok, detail) in [
                ("Python", health.python_ok, health.python_info.as_str()),
                ("ArWen (gpuwm)", health.gpuwm_ok, health.gpuwm_info.as_str()),
                (cuda.as_str(), health.cupy_ok, ""),
                (
                    "Bridges & Tables",
                    health.bridges_ok && health.tables_ok,
                    "",
                ),
                ("WPS_GEOG", health.geog_ok, health.geog_path.as_str()),
            ] {
                let color = if ok { ACCENT_WARN_FFW } else { ACCENT_WARN_SMW };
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

        let install = !health.gpuwm_ok || !health.cupy_ok;
        let setup = !health.bridges_ok || !health.tables_ok;
        let cuda = cuda_package(health);
        if health.ready_for_real_runs() {
            pill_badge(
                ui,
                "ArWen Ready · Real HRRR / NSSL2 / WoFS-RDA Online",
                BG_CANVAS,
                ACCENT_WARN_FFW,
            );
        } else {
            let (label, command, hint) = if install {
                (
                    format!("Install ArWen (CUDA {cuda})"),
                    InstallArwenGpuwm,
                    "Install gpuwm and CuPy, then run gpuwm setup",
                )
            } else if setup {
                (
                    "Run gpuwm setup (Bridges + Tables)".into(),
                    RunArwenSetup,
                    "gpuwm setup",
                )
            } else {
                (
                    "Download WPS_GEOG (~2 GB one-time)".into(),
                    DownloadWpsGeog,
                    "gpuwm fetch-geog",
                )
            };
            ui.horizontal(|ui| {
                let button = Button::new(RichText::new(label).strong().color(BG_CANVAS))
                    .fill(ACCENT_CYAN)
                    .min_size(vec2(0.0, 28.0));
                if ui.add(button).on_hover_text(hint).clicked() {
                    action = Some(command);
                }
                if install {
                    let pip = if health.recommended_pip_cmd.is_empty() {
                        format!("pip install \"gpuwm[all-cu{cuda}]\"")
                    } else {
                        health.recommended_pip_cmd.clone()
                    };
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Copy pip command").clicked() {
                            ui.ctx().copy_text(pip.clone());
                        }
                        ui.add(Label::new(RichText::new(&pip).monospace().small()).truncate())
                            .on_hover_text(pip);
                    });
                } else if !setup {
                    ui.label("WPS_GEOG path");
                    ui.add(
                        TextEdit::singleline(&mut cfg.geog_root)
                            .hint_text("Existing folder")
                            .desired_width(f32::INFINITY),
                    );
                }
            });
        }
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
    for row in [
        [
            (Hrrr1kmLive, "⚡ Live HRRR 1 km + NSSL2"),
            (ReanalysisHistorical, "🕰 Historical Reanalysis"),
        ],
        [
            (WofsRdaRadarDa, "🛰 WoFS-RDA Radar DA"),
            (WatchWrfoutDir, "📂 Watch wrfout Dir"),
        ],
    ] {
        ui.horizontal(|ui| {
            let width = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
            for (mode, name) in row {
                if ui
                    .add_sized([width, 32.0], choice(name, cfg.launch_mode == mode))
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
        ui.label(if cfg.launch_mode == ArwenLaunchMode::WofsRdaRadarDa {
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
                ("Real-time mesoanalysis · Ready", ACCENT_WARN_FFW)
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
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        match cfg.launch_mode {
            Hrrr1kmLive => {
                cfg.init_source = ArwenInitSource::Hrrr;
                if cfg.reanalysis_cycle_utc != "latest" {
                    cfg.reanalysis_cycle_utc = "latest".into();
                }
            }
            ReanalysisHistorical => historical_controls(ui, cfg),
            WofsRdaRadarDa => rda_controls(ui, cfg),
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
        if matches!(cfg.launch_mode, Hrrr1kmLive | ReanalysisHistorical) {
            forecast_controls(ui, cfg);
        }
        if cfg.launch_mode != WatchWrfoutDir {
            ui.horizontal(|ui| {
                ui.label("gpuwm path");
                ui.add(
                    TextEdit::singleline(&mut cfg.arwen_python_or_dir)
                        .hint_text("gpuwm or Python executable (optional)")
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

fn historical_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    if cfg.reanalysis_cycle_utc == "latest" {
        cfg.reanalysis_cycle_utc.clear();
    }
    ui.horizontal(|ui| {
        ui.label("Init source");
        for &source in ArwenInitSource::ALL {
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
        ui.label("Grid spacing");
        for (dx, label) in [(3000, "3 km"), (1000, "1 km"), (500, "500 m")] {
            ui.selectable_value(&mut cfg.dx_m, dx, label);
        }
    });
    ui.horizontal(|ui| {
        ui.label("Physics suite");
        ComboBox::from_id_salt("wrf_physics")
            .selected_text(cfg.physics.label())
            .width(226.0)
            .show_ui(ui, |ui| {
                for &suite in ArwenPhysicsSuite::ALL {
                    ui.selectable_value(&mut cfg.physics, suite, suite.label());
                }
            });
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
    });
}

fn rda_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    use ArwenInitSource::{Gfs, Hrrr};
    if !matches!(cfg.init_source, Hrrr | Gfs) {
        cfg.init_source = Hrrr;
    }
    let live = cfg.reanalysis_cycle_utc == "latest";
    ui.horizontal(|ui| {
        ui.strong("GPU LETKF radar assimilation");
        ui.monospace(if live {
            "tools/da_nowcast_auto"
        } else {
            "tools/da_nowcast"
        });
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
            cycle_input(ui, "--window-end UTC", &mut cfg.reanalysis_cycle_utc);
        }
    });
    ui.horizontal(|ui| {
        ui.label("Ensemble members");
        ui.add(Slider::new(&mut cfg.rda_members, 6..=36));
        ui.label("Free forecast legs");
        ui.add(Slider::new(&mut cfg.rda_free_legs, 1..=12));
        ui.label(format!("× {} min", cfg.rda_leg_seconds as f32 / 60.0));
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut cfg.rda_multi_radar, "Multi-radar (--discover-sites)");
        ui.checkbox(
            &mut cfg.rda_dealias,
            "Radial velocity dealiasing (--dealias)",
        );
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

fn tile_controls(
    ui: &mut Ui,
    cfg: &mut ArwenRunConfig,
    status: &ArwenStatus,
    gpu_vram_gb: f32,
) -> bool {
    section_header(ui, "ARWEN OUT-OF-CORE [tiles] TILE STREAMING");
    card_frame()
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let tiles = &mut cfg.tiles;
            let copy = ui
                .horizontal(|ui| {
                    for (mode, label) in [
                        (ArwenTileMode::Auto, "Auto (Recommended)"),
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
                    ui.selectable_value(
                        &mut tiles.write_mode,
                        ArwenTileWriteMode::Shadow,
                        "Shadow",
                    );
                });
            })
            .response
            .on_disabled_hover_text("Choose Force On to set manual tile options.");
            vram_readout(ui, cfg, status, gpu_vram_gb);
            copy
        })
        .inner
}

fn resident_gb(nx: u32, ny: u32) -> f32 {
    2.6 + nx as f32 * ny as f32 * 49.0 * 580.0 / 1e9
}

fn vram_readout(ui: &mut Ui, cfg: &ArwenRunConfig, status: &ArwenStatus, available: f32) {
    let resident = resident_gb(cfg.domain_nx, cfg.domain_ny);
    let known = available.is_finite() && available > 0.0;
    let live = status.running && cfg.backend == ArwenSimBackend::ExternalArwenGpuwm;
    let streaming = if live {
        status.tile_streaming_active
    } else {
        cfg.tiles.mode == ArwenTileMode::On
            || (cfg.tiles.mode == ArwenTileMode::Auto && known && resident > available)
    };
    let (label, color) = if streaming {
        let text =
            if cfg.tiles.mode == ArwenTileMode::On && cfg.tiles.store == ArwenTileStore::Device {
                "Tile Streaming Active · Store in VRAM"
            } else {
                "Tile Streaming Active -> ~2.9 GB VRAM on any NVIDIA GPU!"
            };
        (text, ACCENT_WARN_SMW)
    } else if !known {
        ("GPU VRAM unknown", TEXT_MUTED)
    } else if resident <= available {
        ("Fits Resident", ACCENT_WARN_FFW)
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
            RichText::new(format!("Resident ~{resident:.2} GB · GPU {budget}"))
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
            ui.label(format!(
                "Live ArWen estimate: {:.2} GB",
                status.estimated_vram_gb
            ));
        }
    });
}

fn export_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, files: usize) {
    section_header(ui, "WRITE RADAR FILES AS WE GO");
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.checkbox(
            &mut cfg.export_radar_files,
            "Export simulated radar volumes to disk (.nc CfRadial + .vrio) as scans generate",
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
    if cfg.launch_mode == WatchWrfoutDir {
        return cfg
            .arwen_python_or_dir
            .trim()
            .is_empty()
            .then_some("Enter a wrfout directory.");
    }
    let cycle = &cfg.reanalysis_cycle_utc;
    let historical = cfg.launch_mode == ReanalysisHistorical
        || (cfg.launch_mode == WofsRdaRadarDa && cycle != "latest");
    if historical
        && (cycle.len() != 17
            || chrono::NaiveDateTime::parse_from_str(cycle, "%Y-%m-%d %H:%MZ").is_err()
            || (cfg.launch_mode == ReanalysisHistorical && !cycle.ends_with(":00Z")))
    {
        return Some(if cfg.launch_mode == ReanalysisHistorical {
            "Enter a UTC cycle as YYYY-MM-DD HH:00Z."
        } else {
            "Enter a UTC window end as YYYY-MM-DD HH:MMZ."
        });
    }
    if health.installing || (health.probed && !health.ready_for_real_runs()) {
        return Some("Finish runtime setup and probe ArWen before launching.");
    }
    None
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
            ("■ Stop Simulation", ACCENT_WARN_TOR, StopSim)
        } else {
            let label = match cfg.launch_mode {
                ArwenLaunchMode::Hrrr1kmLive => "▶ Launch Live HRRR",
                ArwenLaunchMode::ReanalysisHistorical => "▶ Launch Reanalysis",
                ArwenLaunchMode::WofsRdaRadarDa => "▶ Launch WoFS-RDA",
                ArwenLaunchMode::WatchWrfoutDir => "▶ Watch Directory",
            };
            (label, ACCENT_WARN_FFW, StartSim)
        };
        let width = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
        let primary = Button::new(RichText::new(label).strong().color(BG_CANVAS))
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
                choice("📡 Switch Back to Live NEXRAD (467 Sites)", false).wrap(),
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
        "Stage {stage} · Lead {:+.0} min · Frames {} · Cycles {} · Exported {}",
        status.sim_lead_minutes, status.frames_generated, status.rda_cycle, status.files_exported
    );
    ui.horizontal(|ui| {
        ui.add(Label::new(RichText::new(&telemetry).monospace().color(ACCENT_CYAN)).truncate())
            .on_hover_text(telemetry);
        if let Some(message) = error
            .or_else(|| (!status.last_message.is_empty()).then_some(status.last_message.as_str()))
        {
            ui.separator();
            ui.add(
                Label::new(RichText::new(message).color(if error.is_some() {
                    ACCENT_WARN_SMW
                } else {
                    TEXT_MUTED
                }))
                .truncate(),
            )
            .on_hover_text(message);
        }
    });
    action
}

// The legacy host has no installer command or progress channel. Keep the
// fallback isolated from v2 so a host using it never starts a second job.
mod legacy {
    use super::*;
    use parking_lot::Mutex;
    use std::env;
    use std::io::{self, BufRead, BufReader};
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::{thread, time::Duration};

    #[derive(Default)]
    pub(super) struct State {
        pub health: Option<ArwenBootstrapStatus>,
        pub cancel: bool,
    }
    pub(super) type Job = Arc<Mutex<State>>;

    pub(super) fn real_plan_available() -> bool {
        // Mirror the legacy bridge's paths exactly. It does not read cfg.geog_root.
        let path = |name: &str| {
            env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        path("ARWEN_REAL_DATA").is_some()
            && [
                path("GPUWM_GEOG_ROOT"),
                path("GPUWM_CASE_DATA_ROOT").map(|p| p.join("WPS_GEOG")),
                path(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
                    .map(|p| p.join("Downloads").join("WPS_GEOG")),
            ]
            .into_iter()
            .flatten()
            .any(|p| p.is_dir())
    }

    pub(super) fn start(
        ctx: egui::Context,
        job: Job,
        cfg: &ArwenRunConfig,
        mut health: ArwenBootstrapStatus,
        action: ArwenStudioAction,
    ) {
        use ArwenStudioAction::*;
        let cuda = cuda_package(&health);
        let mut python = env::var_os("GPUWM_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                if cfg!(windows) {
                    "python".into()
                } else {
                    "python3".into()
                }
            });
        if cfg.launch_mode != ArwenLaunchMode::WatchWrfoutDir
            && !cfg.arwen_python_or_dir.trim().is_empty()
        {
            python = PathBuf::from(cfg.arwen_python_or_dir.trim().trim_matches('"'));
            if python
                .file_stem()
                .is_some_and(|s| s.eq_ignore_ascii_case("gpuwm"))
            {
                python.set_file_name(if cfg!(windows) {
                    "python.exe"
                } else {
                    "python3"
                });
            }
        }
        let geog = cfg.geog_root.clone();
        health.installing = true;
        health.last_error = None;
        health.install_log.clear();
        health.install_progress = 0.0;
        *job.lock() = State {
            health: Some(health),
            cancel: false,
        };
        thread::spawn(move || {
            let run = |stage: &str, args: &[&str]| {
                let mut cmd = Command::new(&python);
                if !geog.trim().is_empty() {
                    cmd.env("GPUWM_GEOG_ROOT", geog.trim());
                }
                cmd.args(args);
                job.lock().health.as_mut().unwrap().install_stage = stage.into();
                run_command(cmd, &job, &ctx)
            };
            let result = (|| -> io::Result<()> {
                if action == InstallArwenGpuwm {
                    run(
                        "Installing gpuwm and CuPy",
                        &["-m", "pip", "install", &format!("gpuwm[all-cu{cuda}]")],
                    )?;
                    run(
                        "Checking CuPy and CUDA",
                        &["-c", "import gpuwm, cupy; cupy.cuda.Device(0).use()"],
                    )?;
                    let mut state = job.lock();
                    let h = state.health.as_mut().unwrap();
                    h.python_ok = true;
                    h.gpuwm_ok = true;
                    h.cupy_ok = true;
                    h.cuda_major = cuda;
                    h.install_progress = 0.5;
                }
                if action == DownloadWpsGeog {
                    run("Downloading WPS_GEOG", &["-m", "gpuwm.cli", "fetch-geog"])?;
                    job.lock().health.as_mut().unwrap().geog_ok = true;
                } else {
                    run(
                        "Setting up bridges and tables",
                        &["-m", "gpuwm.cli", "setup"],
                    )?;
                    let mut state = job.lock();
                    let h = state.health.as_mut().unwrap();
                    h.bridges_ok = true;
                    h.tables_ok = true;
                }
                Ok(())
            })();
            let mut state = job.lock();
            let health = state.health.as_mut().unwrap();
            health.installing = false;
            if let Err(err) = result {
                let detail = health
                    .install_log
                    .last()
                    .map(String::as_str)
                    .unwrap_or_default();
                health.last_error = Some(format!("{} · {err} {detail}", health.install_stage));
            }
            drop(state);
            ctx.request_repaint();
        });
    }

    fn run_command(mut cmd: Command, job: &Job, ctx: &egui::Context) -> io::Result<()> {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let cancelled = || io::Error::new(io::ErrorKind::Interrupted, "Cancelled");
        if job.lock().cancel {
            return Err(cancelled());
        }
        let mut child = cmd
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let read = |stream: Box<dyn io::Read + Send>| {
            let job = job.clone();
            thread::spawn(move || {
                for line in BufReader::new(stream).lines().map_while(Result::ok) {
                    let mut state = job.lock();
                    let log = &mut state.health.as_mut().unwrap().install_log;
                    if log.len() >= 4 {
                        log.remove(0);
                    }
                    log.push(line);
                }
            })
        };
        let stdout = read(Box::new(child.stdout.take().unwrap()));
        let stderr = read(Box::new(child.stderr.take().unwrap()));
        ctx.request_repaint();
        let status = loop {
            if job.lock().cancel {
                let _ = child.kill();
                let _ = child.wait();
                break Err(cancelled());
            }
            match child.try_wait() {
                Ok(Some(exit)) if exit.success() => break Ok(()),
                Ok(Some(exit)) => break Err(io::Error::other(exit.to_string())),
                Ok(None) => thread::sleep(Duration::from_millis(100)),
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(error);
                }
            }
        };
        let _ = stdout.join();
        let _ = stderr.join();
        status
    }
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
        tiles.store = ArwenTileStore::Device;
        tiles.write_mode = ArwenTileWriteMode::Shadow;
        assert_eq!(
            tiles_toml(&tiles),
            "[tiles]\nmode = \"on\"\ntile_nx = 256\ntile_ny = 256\nnbuffers = 2\nstore = \"device\"\nwrite_mode = \"shadow\"\n"
        );
        assert!((resident_gb(1000, 500) - 16.81).abs() < 0.001);
    }

    #[derive(Default)]
    struct Studio {
        ctx: egui::Context,
        open: bool,
        cfg: ArwenRunConfig,
        status: ArwenStatus,
    }

    impl Studio {
        fn new() -> Self {
            let mut app = Self {
                open: true,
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
                    8.0,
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
    fn compact_legacy_host_keeps_transport_visible_and_dispatches_watch() {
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
                action = draw_arwen_studio_modal(ui.ctx(), &mut open, &mut cfg, &status, 8.0);
            });
            (output, action)
        };
        frame(vec![], false);
        for (label, running, action) in [
            ("Probe ArWen", false, ArwenModalAction::ProbeExternalArwen),
            ("▶ Watch Directory", false, ArwenModalAction::StartSim),
            ("■ Stop Simulation", true, ArwenModalAction::StopSim),
            (
                "📡 Switch Back to Live NEXRAD (467 Sites)",
                true,
                ArwenModalAction::SwitchToLiveRadar,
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
        let command = "python -m pip install gpuwm[all-cu12]";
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
        for h in [6, 12, 18, 36, 3] {
            app.click(&format!("{h}h"));
            assert_eq!(app.cfg.duration_hours, h as f32);
        }
        app.click("500 m");
        assert_eq!(app.cfg.dx_m, 500);
        assert_eq!(app.click("▶ Launch Live HRRR"), Some(StartSim));
        app.status.running = true;
        app.status.stage = "Cycling".into();
        app.status.rda_cycle = 3;
        assert!(
            app.text()
                .contains("Stage Cycling · Lead +0 min · Frames 0 · Cycles 3 · Exported 0")
        );
        assert_eq!(app.click("■ Stop Simulation"), Some(StopSim));
        assert_eq!(
            app.click("📡 Switch Back to Live NEXRAD (467 Sites)"),
            Some(SwitchToLiveRadar)
        );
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
    fn archived_cycles_and_radar_da_keep_distinct_inputs() {
        use ArwenLaunchMode::*;
        let mut app = Studio::new();
        app.click("🕰 Historical Reanalysis");
        assert_eq!(app.cfg.launch_mode, ReanalysisHistorical);
        assert_eq!(app.click("▶ Launch Reanalysis"), None);
        for (name, cycle, site, source) in OUTBREAKS {
            app.click(name);
            assert_eq!(app.cfg.init_source, source);
            assert_eq!(app.cfg.site_id, site);
            assert_eq!(app.cfg.reanalysis_cycle_utc, cycle);
            assert_eq!(app.click("▶ Launch Reanalysis"), Some(StartSim));
        }
        for &source in ArwenInitSource::ALL {
            app.click(&source.as_cli_str().to_ascii_uppercase());
            assert_eq!(app.cfg.init_source, source);
        }
        app.click("🛰 WoFS-RDA Radar DA");
        assert_eq!(app.cfg.launch_mode, WofsRdaRadarDa);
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
        app.click("Multi-radar (--discover-sites)");
        app.click("Radial velocity dealiasing (--dealias)");
        assert!(!app.cfg.rda_multi_radar && !app.cfg.rda_dealias);
        app.click("Historical");
        assert_eq!(app.click("▶ Launch WoFS-RDA"), None);
        app.cfg.reanalysis_cycle_utc = "2024-05-21 18:15Z".into();
        assert_eq!(app.click("▶ Launch WoFS-RDA"), Some(StartSim));
        app.click("🕰 Historical Reanalysis");
        assert_eq!(app.cfg.reanalysis_cycle_utc, "2013-05-20 18:00Z");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Rrfs);
        app.click("🛰 WoFS-RDA Radar DA");
        assert_eq!(app.cfg.init_source, ArwenInitSource::Gfs);
        app.click("Live Continuous");
        assert_eq!(app.cfg.reanalysis_cycle_utc, "latest");
        assert_eq!(app.click("▶ Launch WoFS-RDA"), Some(StartSim));
    }

    #[test]
    fn watch_folder_is_independent_of_runtime_and_executable() {
        let mut app = Studio::new();
        app.cfg.arwen_python_or_dir = "gpuwm".into();
        app.status.bootstrap.probed = true;
        app.click("📂 Watch wrfout Dir");
        assert_eq!(app.cfg.launch_mode, ArwenLaunchMode::WatchWrfoutDir);
        assert_eq!(app.cfg.backend, ArwenSimBackend::WatchWrfinOutDir);
        assert!(app.cfg.arwen_python_or_dir.is_empty());
        assert_eq!(app.click("▶ Watch Directory"), None);
        app.cfg.arwen_python_or_dir = "forecasts".into();
        assert_eq!(app.click("▶ Watch Directory"), Some(StartSim));
        app.click("⚡ Live HRRR 1 km + NSSL2");
        assert_eq!(app.cfg.arwen_python_or_dir, "gpuwm");
        assert_eq!(app.cfg.backend, ArwenSimBackend::ExternalArwenGpuwm);
        app.click("📂 Watch wrfout Dir");
        assert_eq!(app.cfg.arwen_python_or_dir, "forecasts");
    }

    #[test]
    fn installer_follows_health_and_shows_only_the_latest_four_lines() {
        let mut app = Studio::new();
        assert_eq!(app.click("Probe ArWen"), Some(ProbeExternalArwen));
        for cuda in [13, 12] {
            app.status.bootstrap.cuda_major = cuda;
            assert_eq!(
                app.click(&format!("Install ArWen (CUDA {cuda})")),
                Some(InstallArwenGpuwm)
            );
            assert!(app.text().contains(&format!("gpuwm[all-cu{cuda}]")));
        }
        app.status.bootstrap.gpuwm_ok = true;
        assert_eq!(
            app.click("Install ArWen (CUDA 12)"),
            Some(InstallArwenGpuwm)
        );
        app.status.bootstrap.cupy_ok = true;
        assert_eq!(
            app.click("Run gpuwm setup (Bridges + Tables)"),
            Some(RunArwenSetup)
        );
        app.status.bootstrap.bridges_ok = true;
        assert_eq!(
            app.click("Run gpuwm setup (Bridges + Tables)"),
            Some(RunArwenSetup)
        );
        app.status.bootstrap.tables_ok = true;
        assert!(app.text().contains("WPS_GEOG path"));
        assert_eq!(
            app.click("Download WPS_GEOG (~2 GB one-time)"),
            Some(DownloadWpsGeog)
        );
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
        assert!(
            app.text()
                .contains("ArWen Ready · Real HRRR / NSSL2 / WoFS-RDA Online")
        );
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
        assert!(toml.contains("tile_nx = 512\ntile_ny = 512\nnbuffers = 1"));
        assert!(toml.contains("store = \"device\"\nwrite_mode = \"shadow\""));
        for (label, mode) in [("Off", "off"), ("Auto (Recommended)", "auto")] {
            app.click(label);
            assert_eq!(
                app.click("Copy [tiles] TOML"),
                Some(CopyTilesToml(format!("[tiles]\nmode = \"{mode}\"\n")))
            );
        }
        app.click(
            "Export simulated radar volumes to disk (.nc CfRadial + .vrio) as scans generate",
        );
        assert!(app.cfg.export_radar_files);
    }
}
