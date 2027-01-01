//! ArWen configuration and live telemetry. The caller owns the simulation and handles actions.

use egui::{
    Align, Button, Color32, ComboBox, DragValue, Frame, Id, Label, Layout, Modal, RichText,
    ScrollArea, Slider, Stroke, TextEdit, Ui, vec2,
};
use rs_core::{
    ArwenPhysicsSuite, ArwenRunConfig, ArwenSimBackend, ArwenStatus, ArwenTileConfig,
    ArwenTileMode, ArwenTileStore, ArwenTileWriteMode,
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

const SCENARIOS: [&str; 3] = [
    "Classic EF5 Supercell (Hook + TDS)",
    "Splitting Supercell Pair (Left/Right Movers)",
    "Derecho Bow Echo & Bookend Vortices",
];
const ACTION_HEIGHT: f32 = 36.0;

/// Edit the run configuration in place and return the requested host operation, if any.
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

    let frame = Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.2, BORDER_SUBTLE))
        .corner_radius(10)
        .inner_margin(12);
    let size = (ctx.content_rect().size().min(vec2(640.0, 560.0)) - frame.total_margin().sum())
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
                        Label::new(
                            RichText::new("🌋 ArWen GPU WRF Live Simulator & Radar Forge")
                                .heading()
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
                    ui.set_width((ui.available_width() - 6.0).max(560.0));
                    backend_cards(ui, cfg);
                    match cfg.backend {
                        ArwenSimBackend::BuiltInLiveStormSim => scenario_controls(ui, cfg),
                        _ => {
                            if domain_controls(ui, cfg, status) {
                                action = Some(ArwenModalAction::ProbeExternalArwen);
                            }
                        }
                    }
                    if tile_controls(ui, cfg, status, gpu_vram_gb) {
                        action = Some(ArwenModalAction::CopyTilesToml(tiles_toml(&cfg.tiles)));
                    }
                    export_controls(ui, cfg, status.files_exported);
                });
            if let Some(command) = action_row(ui, status) {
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

fn backend_cards(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    use ArwenSimBackend::*;
    let modes = [
        (BuiltInLiveStormSim, "⚡ Live 3D Storm Sim (Zero-Install)"),
        (ExternalArwenGpuwm, "🚀 Real ArWen GPU WRF (CUDA)"),
        (WatchWrfinOutDir, "📂 Watch wrfout Dir"),
    ];
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 2.0 * ui.spacing().item_spacing.x) / 3.0;
        for (mode, name) in modes {
            if ui
                .add_sized([width, 40.0], choice(name, cfg.backend == mode).wrap())
                .clicked()
            {
                // The shared config slot is an executable in one mode and a directory in the other.
                if (cfg.backend == WatchWrfinOutDir) != (mode == WatchWrfinOutDir) {
                    let id = ui.make_persistent_id("alternate_arwen_path");
                    ui.data_mut(|data| {
                        std::mem::swap(
                            &mut cfg.arwen_python_or_dir,
                            data.get_temp_mut_or_default(id),
                        );
                    });
                }
                cfg.backend = mode;
            }
        }
    });
    let detail = match cfg.backend {
        BuiltInLiveStormSim => {
            "Real-time 3D convective storm physics with a 12-tilt dual-pol radar forward simulator."
        }
        ExternalArwenGpuwm => {
            "Supervise gpuwm on Windows or Linux with [tiles] streaming and live REFL_10CM + U/V/W polar radar."
        }
        WatchWrfinOutDir => "Follow new wrfout files as an existing ArWen or WRF forecast runs.",
    };
    ui.label(RichText::new(detail).size(11.5).color(TEXT_MUTED));
}

fn scenario_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig) {
    section_header(ui, "STORM SCENARIO");
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ComboBox::from_id_salt("storm_scenario")
            .width(ui.available_width())
            .show_index(ui, &mut cfg.scenario_idx, SCENARIOS.len(), |i| {
                SCENARIOS.get(i).copied().unwrap_or("Select a scenario")
            });
        ui.horizontal(|ui| {
            ui.label("Scan interval");
            ui.add(Slider::new(&mut cfg.scan_interval_min, 1.0..=5.0).suffix(" min"));
            ui.add_space(12.0);
            ui.label("Wall cadence");
            ui.add(Slider::new(&mut cfg.wall_cadence_sec, 0.2..=2.0).suffix(" s/scan"));
        });
    });
}

fn domain_controls(ui: &mut Ui, cfg: &mut ArwenRunConfig, status: &ArwenStatus) -> bool {
    section_header(ui, "MODEL DOMAIN");
    card_frame()
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label("Physics");
                ComboBox::from_id_salt("wrf_physics")
                    .selected_text(cfg.physics.label())
                    .width(215.0)
                    .show_ui(ui, |ui| {
                        for &suite in ArwenPhysicsSuite::ALL {
                            ui.selectable_value(&mut cfg.physics, suite, suite.label());
                        }
                    });
                ui.label("Grid spacing");
                for (dx, label) in [(3000, "3 km"), (1000, "1 km"), (500, "500 m")] {
                    ui.selectable_value(&mut cfg.dx_m, dx, label);
                }
            });
            ui.horizontal(|ui| {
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
                let (label, color) = if status.external_gpuwm_detected {
                    ("Detected", ACCENT_WARN_FFW)
                } else {
                    ("Install: pip install gpuwm[all-cu13]", ACCENT_CYAN)
                };
                let badge = ui.scope(|ui| pill_badge(ui, label, BG_CANVAS, color));
                if !status.external_gpuwm_info.is_empty() {
                    badge.response.on_hover_text(&status.external_gpuwm_info);
                }
            });
            ui.horizontal(|ui| {
                let (name, hint) = if cfg.backend == ArwenSimBackend::WatchWrfinOutDir {
                    ("wrfout directory", "Directory containing wrfout_d0* files")
                } else {
                    ("gpuwm path", "gpuwm or Python executable (optional)")
                };
                ui.label(name);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let probe = ui.button("Probe ArWen").clicked();
                    ui.add(
                        TextEdit::singleline(&mut cfg.arwen_python_or_dir)
                            .hint_text(hint)
                            .desired_width(f32::INFINITY),
                    );
                    probe
                })
                .inner
            })
            .inner
        })
        .inner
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

fn action_row(ui: &mut Ui, status: &ArwenStatus) -> Option<ArwenModalAction> {
    let mut action = None;
    ui.horizontal(|ui| {
        let (label, color, command) = if status.running {
            (
                "■ Stop Simulation",
                ACCENT_WARN_TOR,
                ArwenModalAction::StopSim,
            )
        } else {
            (
                "▶ Launch Live Weather Simulation",
                ACCENT_WARN_FFW,
                ArwenModalAction::StartSim,
            )
        };
        let width = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
        let primary = Button::new(RichText::new(label).strong().color(BG_CANVAS))
            .fill(color)
            .wrap();
        if ui.add_sized([width, ACTION_HEIGHT], primary).clicked() {
            action = Some(command);
        }
        if ui
            .add_sized(
                [width, ACTION_HEIGHT],
                choice("📡 Switch Back to Live NEXRAD (467 Sites)", false).wrap(),
            )
            .clicked()
        {
            action = Some(ArwenModalAction::SwitchToLiveRadar);
        }
    });
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!(
                "Lead: {:+.0} min · Frames: {} · Exported: {}",
                status.sim_lead_minutes, status.frames_generated, status.files_exported
            ))
            .monospace()
            .color(ACCENT_CYAN),
        );
        if !status.last_message.is_empty() {
            ui.separator();
            ui.add(Label::new(RichText::new(&status.last_message).color(TEXT_MUTED)).truncate())
                .on_hover_text(&status.last_message);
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
        tiles.store = ArwenTileStore::Device;
        tiles.write_mode = ArwenTileWriteMode::Shadow;
        assert_eq!(
            tiles_toml(&tiles),
            "[tiles]\nmode = \"on\"\ntile_nx = 256\ntile_ny = 256\nnbuffers = 2\nstore = \"device\"\nwrite_mode = \"shadow\"\n"
        );
        assert!((resident_gb(1000, 500) - 16.81).abs() < 0.001);
    }

    #[test]
    fn studio_switches_backends_emits_actions_and_closes_on_escape() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut cfg = ArwenRunConfig {
            arwen_python_or_dir: "gpuwm".into(),
            ..Default::default()
        };
        let mut open = true;
        let mut frame = |events, running| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1200.0, 800.0))),
                events,
                ..Default::default()
            };
            let status = ArwenStatus {
                running,
                ..Default::default()
            };
            let mut action = None;
            let out = ctx.run_ui(input, |ui| {
                action = draw_arwen_studio_modal(ui.ctx(), &mut open, &mut cfg, &status, 8.0);
            });
            (out, action)
        };
        // Let egui measure and center the modal before targeting visible button text.
        frame(vec![], false);
        let mut click = |label: &str, running| {
            let (out, _) = frame(vec![], running);
            let pos = out
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text().contains(label) => {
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
            frame(
                vec![Event::PointerMoved(pos), button(true), button(false)],
                running,
            )
            .1
        };
        use ArwenModalAction::*;
        assert_eq!(click("Launch Live Weather", false), Some(StartSim));
        assert_eq!(click("Stop Simulation", true), Some(StopSim));
        assert_eq!(click("Real ArWen", false), None);
        assert_eq!(click("Probe ArWen", false), Some(ProbeExternalArwen));
        assert_eq!(click("500 m", false), None);
        assert_eq!(click("Force On", false), None);
        assert_eq!(click("512²", false), None);
        assert_eq!(click("Double-Buffer", false), None);
        let Some(CopyTilesToml(toml)) = click("Copy [tiles]", false) else {
            panic!("expected tile configuration");
        };
        assert!(toml.contains("tile_nx = 512\ntile_ny = 512\nnbuffers = 1"));
        assert_eq!(click("Export simulated radar", false), None);
        assert_eq!(click("Watch wrfout", false), None);
        assert_eq!(click("Switch Back", false), Some(SwitchToLiveRadar));
        let esc = Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        assert_eq!(frame(vec![esc], false).1, None);
        assert!(!open);
        assert_eq!(cfg.backend, ArwenSimBackend::WatchWrfinOutDir);
        assert!(cfg.arwen_python_or_dir.is_empty());
        assert!(cfg.export_radar_files);
        assert_eq!(cfg.dx_m, 500);
    }
}
