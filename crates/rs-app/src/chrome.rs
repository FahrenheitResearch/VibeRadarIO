//! Radar workstation controls, frame transport and live instrument readouts.

use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, Panel, ProgressBar,
    RichText, ScrollArea, Sense, Slider, Stroke, TextEdit, Ui, vec2,
};
use rs_core::{BackendTelemetry, CompactFrame, Product, RenderMode};
use rs_ingest::find_site;
use rs_map::BasemapStyle;

use crate::state::{
    CompareMode, DataFeedMode, LoopMode, PaneLayout, UiAction, UiCommand, UiState, ViewMode,
};
use crate::theme::{
    ACCENT_AMBER, ACCENT_CUDA, ACCENT_CYAN, ACCENT_LIVE, ACCENT_PHOSPHOR, ACCENT_WARN_SVR,
    ACCENT_WARN_TOR, BG_ACTIVE, BG_CANVAS, BG_HOVER, BG_PANEL, BG_SURFACE, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, card_frame, draw_bevel_rect, kv_row, mono_readout, pill_badge,
    tactical_led,
};

/// Live engine snapshot passed each frame to the top toolbar, bottom transport, and right drawer.
pub struct ChromeContext<'a> {
    pub frame: Option<&'a CompactFrame>,
    pub frame_count: usize,
    pub ram_bytes: usize,
    pub telemetry: &'a BackendTelemetry,
    pub basemap_style: &'a mut BasemapStyle,
    pub alert_count: usize,
    pub detection_count: usize,
    pub alerts_updating: bool,
    pub arwen_running: bool,
    pub meso_ready: bool,
    pub mping: &'a rs_map::MpingManager,
}

const FPS_PRESETS: &[f32] = &[10.0, 30.0, 60.0];
const CONTROL_RADIUS: CornerRadius = CornerRadius::same(1);

/// Keep the primary map tools on a single row even at the minimum window width.
pub fn draw_top_bar(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    let bar = Panel::top("recast_top_bar")
        .exact_size(36.0)
        .frame(
            Frame::new()
                .fill(BG_PANEL)
                .inner_margin(Margin::symmetric(4, 2)),
        )
        .show_inside(ui, |ui| {
            ui.spacing_mut().interact_size.y = 22.0;
            ui.spacing_mut().button_padding = vec2(4.0, 1.0);
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.horizontal_centered(|ui| {
                let width = ui.available_width();
                let compact = state.comparing() && width < 1210.0;
                if compact {
                    ui.spacing_mut().button_padding.x = 3.0;
                    ui.spacing_mut().item_spacing.x = 2.0;
                }
                let site = if compact {
                    state.current_site_id.clone()
                } else {
                    format_site_pill(&state.current_site_id)
                };
                if ui
                    .add(compact_button(&site, state.site_picker.open, ACCENT_CYAN))
                    .on_hover_text("Choose radar site (Ctrl+K)")
                    .clicked()
                {
                    state.site_picker.open = true;
                }

                let feed = match state.feed_mode {
                    DataFeedMode::Live => {
                        ui.ctx()
                            .request_repaint_after(std::time::Duration::from_millis(80));
                        led_button(ui, "LIVE", ACCENT_PHOSPHOR)
                    }
                    DataFeedMode::ArwenSim => led_button(ui, "ARWEN SIM", ACCENT_AMBER),
                    mode => ui.add(compact_button(mode.label(), false, ACCENT_CYAN)),
                }
                .on_hover_text("Change data feed");
                egui::Popup::menu(&feed).show(|ui| {
                    ui.set_min_width(145.0);
                    if ui.button("Live radar").clicked() {
                        commands.push(UiCommand::FetchLiveNow);
                    }
                    if ui.button("Latest 12 volumes").clicked() {
                        commands.push(UiCommand::FetchRecentLoop(12));
                    }
                    if ui.button("Archive…").clicked() {
                        state.archive_modal.open = true;
                    }
                    if ui.button("ArWen Studio…").clicked() {
                        state.arwen_modal_open = true;
                    }
                });

                toolbar_divider(ui);
                segmented(ui, |ui| {
                    for (mode, label) in [
                        (ViewMode::Map2D, "2D"),
                        (ViewMode::Split2D3D, "SPLIT"),
                        (ViewMode::Volume3D, "3D"),
                    ] {
                        if ui
                            .add(segment(label, state.view_mode == mode))
                            .on_hover_text("Cycle views (3)")
                            .clicked()
                        {
                            state.view_mode = mode;
                            if mode != ViewMode::Map2D {
                                state.set_layout(state.layout);
                            }
                        }
                    }
                });
                toolbar_divider(ui);

                if ui
                    .add(compact_button("RHI", state.rhi_open, ACCENT_CYAN))
                    .on_hover_text("Draw a cross-section (X)")
                    .clicked()
                {
                    if state.rhi_open {
                        state.close_rhi();
                    } else if state.rhi_line.is_none() {
                        state.begin_rhi_line();
                    } else {
                        state.rhi_open = true;
                    }
                }
                if ui
                    .add(compact_button("MESO", state.meso_bar_open, ACCENT_CYAN))
                    .on_hover_text("Mesoanalysis (M)")
                    .clicked()
                {
                    state.toggle_meso(cctx.meso_ready);
                }
                if beveled_button(ui, compact_button("SFC OI", false, ACCENT_PHOSPHOR))
                    .on_hover_text(
                        "Live keyless NOAA/AWC ASOS/METAR 2-pass Barnes surface mesoanalysis (B)",
                    )
                    .clicked()
                {
                    commands.push(UiAction::RefreshBarnesSurface);
                }
                let studio = if cctx.arwen_running {
                    led_button(ui, "ARWEN", ACCENT_AMBER)
                } else {
                    ui.add(compact_button("ARWEN", state.arwen_modal_open, ACCENT_CYAN))
                }
                .on_hover_text("ArWen Studio (A)");
                if studio.clicked() {
                    state.arwen_modal_open = !state.arwen_modal_open;
                }
                let ruler_threshold = if state.comparing() { 1230.0 } else { 1040.0 };
                if width > ruler_threshold
                    && ui
                        .add(compact_button("RULER", state.ruler.active, ACCENT_CYAN))
                        .on_hover_text("Measure distance and bearing (R)")
                        .clicked()
                {
                    state.toggle_ruler();
                }

                toolbar_divider(ui);
                segmented(ui, |ui| {
                    for &layout in PaneLayout::ALL {
                        let code = layout.pane_count().to_string();
                        if ui
                            .add(segment(&code, !state.comparing() && state.layout == layout))
                            .on_hover_text(format!("{} pane ({code})", layout.label()))
                            .clicked()
                        {
                            state.set_layout(layout);
                        }
                    }
                });

                if ui
                    .add(compact_button("Compare", state.comparing(), ACCENT_CYAN))
                    .on_hover_text("Compare observed and simulated radar (C)")
                    .clicked()
                {
                    state.toggle_compare_mode();
                }
                if state.comparing() {
                    segmented(ui, |ui| {
                        for (mode, label) in [
                            (CompareMode::SideBySide, "Split"),
                            (CompareMode::Swipe, "Swipe"),
                        ] {
                            if ui.add(segment(label, state.compare_mode == mode)).clicked() {
                                state.compare_mode = mode;
                            }
                        }
                    });
                    if ui
                        .add(compact_button("Match NEXRAD", false, ACCENT_CYAN))
                        .on_hover_text(
                            "Fetch real NEXRAD scans matching the ArWen simulation window",
                        )
                        .clicked()
                    {
                        commands.push(UiCommand::FetchMatchingObsForSim);
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(compact_button(
                            "PANEL",
                            state.show_right_drawer,
                            ACCENT_CYAN,
                        ))
                        .on_hover_text("Inspector and controls (Tab)")
                        .clicked()
                    {
                        state.show_right_drawer = !state.show_right_drawer;
                    }
                    draw_toolbar_telemetry(ui, state, cctx);
                });
            });
        });
    draw_bevel_rect(ui.painter(), bar.response.rect, Color32::TRANSPARENT, false);
}

fn draw_toolbar_telemetry(ui: &mut Ui, state: &mut UiState, cctx: &ChromeContext<'_>) {
    let t = cctx.telemetry;
    let using_cuda = t.cuda_available && state.render_mode == RenderMode::CudaPtx;
    let backend = if using_cuda { "CUDA" } else { "CPU" };
    let label = format!("{backend} · {:.2} ms", t.last_render_us / 1000.0);
    // Keep the lamp to the left of its label, even on the right-aligned toolbar.
    let width = readout_width(ui, &label) + 16.0 + ui.spacing().item_spacing.x;
    if width > ui.available_width() {
        return;
    }
    let layout = Layout::left_to_right(Align::Center);
    let renderer = ui
        .allocate_ui_with_layout(vec2(width, 24.0), layout, |ui| {
            if using_cuda {
                led_button(ui, &label, ACCENT_PHOSPHOR)
            } else {
                ui.add_enabled(
                    t.cuda_available,
                    egui::Button::new(mono_readout(label, TEXT_PRIMARY))
                        .corner_radius(CONTROL_RADIUS)
                        .min_size(vec2(width, 24.0)),
                )
            }
        })
        .inner;
    if renderer
        .on_hover_text("Switch CUDA / CPU (G)")
        .on_disabled_hover_text("CUDA unavailable")
        .clicked()
    {
        state.toggle_renderer();
    }

    // The transport and inspector retain the full readouts on narrow layouts.
    let mut line = format!(
        "{}  {:>3.0} FPS",
        frame_clock(cctx.frame),
        state.clamped_fps()
    );
    let mut width = readout_width(ui, &line) + 10.0;
    if width > ui.available_width() {
        return;
    }
    if t.cuda_available && t.vram_total_mb > 0 {
        let vram = format!(
            "  VRAM {:.1}/{:.1} GB FREE",
            t.vram_free_mb as f64 / 1024.0,
            t.vram_total_mb as f64 / 1024.0
        );
        let extra = readout_width(ui, &vram);
        if width + extra <= ui.available_width() {
            line.push_str(&vram);
            width += extra;
        }
    }
    ui.allocate_ui_with_layout(vec2(width, 24.0), layout, |ui| {
        let well = Frame::new()
            .fill(BG_CANVAS)
            .inner_margin(Margin::symmetric(5, 1))
            .show(ui, |ui| {
                ui.label(mono_readout(line, ACCENT_CYAN));
            });
        draw_bevel_rect(ui.painter(), well.response.rect, Color32::TRANSPARENT, true);
        well.response.on_hover_text("Frame UTC · Playback rate");
    });
}

fn readout_width(ui: &Ui, text: &str) -> f32 {
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, TEXT_PRIMARY)
        .size()
        .x
}

fn frame_clock(frame: Option<&CompactFrame>) -> String {
    frame.map_or_else(
        || "--:--:--Z".into(),
        |f| f.timestamp_utc.format("%H:%M:%SZ").to_string(),
    )
}

fn led_button(ui: &mut Ui, label: &str, color: Color32) -> egui::Response {
    let response = Frame::new()
        .fill(BG_CANVAS)
        .stroke(Stroke::new(1.0, color))
        .corner_radius(CONTROL_RADIUS)
        .inner_margin(Margin::symmetric(4, 0))
        .show(ui, |ui| {
            ui.style_mut().interaction.selectable_labels = false;
            tactical_led(ui, color, label);
        })
        .response
        .interact(Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), label)
    });
    if response.hovered() || response.has_focus() {
        draw_bevel_rect(
            ui.painter(),
            response.rect,
            Color32::TRANSPARENT,
            response.is_pointer_button_down_on(),
        );
    }
    response
}

fn segmented(ui: &mut Ui, contents: impl FnOnce(&mut Ui)) {
    let group = Frame::new()
        .fill(BG_CANVAS)
        .corner_radius(CONTROL_RADIUS)
        .inner_margin(1)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 1.0;
            ui.horizontal(contents);
        });
    draw_bevel_rect(
        ui.painter(),
        group.response.rect,
        Color32::TRANSPARENT,
        true,
    );
}

fn segment(label: &str, active: bool) -> egui::Button<'_> {
    egui::Button::new(RichText::new(label).size(11.5).strong().color(if active {
        ACCENT_CYAN
    } else {
        TEXT_MUTED
    }))
    .fill(if active {
        BG_ACTIVE
    } else {
        Color32::TRANSPARENT
    })
    .corner_radius(CONTROL_RADIUS)
    .stroke(Stroke::new(
        1.0,
        if active { ACCENT_CYAN } else { BORDER_SUBTLE },
    ))
    .min_size(vec2(24.0, 22.0))
}

fn beveled_button(ui: &mut Ui, button: egui::Button<'_>) -> egui::Response {
    let response = ui.add(button.stroke(Stroke::NONE));
    draw_bevel_rect(
        ui.painter(),
        response.rect,
        Color32::TRANSPARENT,
        response.is_pointer_button_down_on(),
    );
    response
}

fn draw_status_row(ui: &mut Ui, state: &UiState, commands: &mut Vec<UiCommand>) {
    let pruned = state.disk_reclaimed_mb > 0.1;
    if state.status_banner.is_empty() && state.barnes_status.is_none() && !pruned {
        return;
    }
    ui.horizontal(|ui| {
        // Reserve the cache action first so long status messages can't push it offscreen.
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if pruned {
                let label = format!("C: AUTO-PRUNED {:.0}MB", state.disk_reclaimed_mb);
                let chip = egui::Button::new(mono_readout(label, TEXT_MUTED).size(11.0))
                    .corner_radius(CONTROL_RADIUS)
                    .fill(BG_SURFACE);
                if beveled_button(ui, chip)
                    .on_hover_text("Stop any active ArWen run and purge remaining disk cache now")
                    .clicked()
                {
                    commands.push(UiAction::PurgeArwenDiskCache);
                }
            }
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                if let Some(status) = &state.barnes_status {
                    ui.scope(|ui| {
                        if !state.status_banner.is_empty() {
                            ui.set_max_width(ui.available_width() * 0.65);
                        }
                        ui.add(egui::Label::new(mono_readout(status, ACCENT_PHOSPHOR)).truncate())
                            .on_hover_text(status);
                    });
                }
                if !state.status_banner.is_empty() {
                    let banner = RichText::new(&state.status_banner)
                        .small()
                        .color(TEXT_MUTED);
                    ui.add(egui::Label::new(banner).truncate())
                        .on_hover_text(&state.status_banner);
                }
            });
        });
    });
}

/// Render the classic RadarScope bottom playback transport bar with timeline scrubber,
/// exact UTC timestamp, FPS controls, and live async ingest progress bar.
pub fn draw_bottom_transport(
    ui: &mut egui::Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    let panel_frame = Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(5, 2));

    Panel::bottom("recast_bottom_transport")
        .frame(panel_frame)
        .show_inside(ui, |ui| {
            draw_status_row(ui, state, commands);
            // Optional slim cyan ingest progress strip
            let mut cancel_clicked = false;
            if let Some((done, total, msg)) = &state.loading_progress {
                ui.horizontal(|ui| {
                    let frac = if *total > 0 {
                        (*done as f32 / *total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let text = if *total > 0 {
                        format!("{msg}  ({done}/{total})")
                    } else {
                        msg.clone()
                    };
                    let bar_w = (ui.available_width() - 68.0).max(120.0);
                    ui.add(
                        ProgressBar::new(frac)
                            .fill(ACCENT_CYAN)
                            .corner_radius(CONTROL_RADIUS)
                            .desired_width(bar_w)
                            .desired_height(15.0)
                            .text(
                                RichText::new(text)
                                    .font(FontId::new(10.5, FontFamily::Monospace))
                                    .color(TEXT_PRIMARY),
                            ),
                    );
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Cancel")
                                    .font(FontId::new(10.5, FontFamily::Proportional))
                                    .color(ACCENT_WARN_TOR),
                            )
                            .fill(Color32::from_rgb(0x2B, 0x13, 0x18))
                            .stroke(Stroke::new(
                                1.0,
                                Color32::from_rgba_unmultiplied(0xFF, 0x2E, 0x4C, 120),
                            ))
                            .corner_radius(CONTROL_RADIUS)
                            .min_size(vec2(56.0, 16.0)),
                        )
                        .clicked()
                    {
                        cancel_clicked = true;
                    }
                });
                ui.add_space(4.0);
            }
            if cancel_clicked {
                commands.push(UiCommand::CancelLoading);
            }

            // Main playback transport controls + full-width timeline scrubber + UTC + FPS
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let has_frames = cctx.frame_count > 0;
                let last_idx = cctx.frame_count.saturating_sub(1);

                // First frame
                if ui
                    .add_enabled(has_frames, transport_icon_btn("|‹", false))
                    .on_hover_text("Jump to First Frame")
                    .clicked()
                {
                    state.playing = false;
                    state.current_frame_idx = 0;
                    commands.push(UiCommand::JumpToFrame(0));
                }

                // Step previous
                if ui
                    .add_enabled(has_frames, transport_icon_btn("‹", false))
                    .on_hover_text("Previous Frame (Left Arrow)")
                    .clicked()
                {
                    state.playing = false;
                    state.step_prev(cctx.frame_count);
                    commands.push(UiCommand::JumpToFrame(state.current_frame_idx));
                }

                // Play / Pause
                let play_glyph = if state.playing { "Pause" } else { "Play" };
                let play_btn = egui::Button::new(
                    RichText::new(play_glyph)
                        .font(FontId::new(13.0, FontFamily::Proportional))
                        .strong()
                        .color(if state.playing {
                            ACCENT_CYAN
                        } else {
                            TEXT_PRIMARY
                        }),
                )
                .fill(if state.playing { BG_ACTIVE } else { BG_SURFACE })
                .stroke(Stroke::new(
                    1.0,
                    if state.playing {
                        ACCENT_CYAN
                    } else {
                        BORDER_SUBTLE
                    },
                ))
                .corner_radius(CONTROL_RADIUS)
                .min_size(vec2(32.0, 24.0));

                if ui
                    .add_enabled(cctx.frame_count > 1, play_btn)
                    .on_hover_text("Play / Pause Loop (Space)")
                    .clicked()
                {
                    state.playing = !state.playing;
                }

                // Step next
                if ui
                    .add_enabled(has_frames, transport_icon_btn("›", false))
                    .on_hover_text("Next Frame (Right Arrow)")
                    .clicked()
                {
                    state.playing = false;
                    state.step_next(cctx.frame_count);
                    commands.push(UiCommand::JumpToFrame(state.current_frame_idx));
                }

                // Last frame
                if ui
                    .add_enabled(has_frames, transport_icon_btn("›|", false))
                    .on_hover_text("Jump to Latest Frame")
                    .clicked()
                {
                    state.playing = false;
                    state.current_frame_idx = last_idx;
                    commands.push(UiCommand::JumpToFrame(last_idx));
                }

                // Loop / Rock mode toggle
                let is_rock = state.loop_mode == LoopMode::Rock;
                let mode_text = if is_rock { "Rock" } else { "Loop" };
                if ui
                    .add(compact_button(mode_text, is_rock, ACCENT_CYAN))
                    .on_hover_text("Toggle Forward Loop vs Ping-Pong Rock playback")
                    .clicked()
                {
                    state.loop_mode = match state.loop_mode {
                        LoopMode::Forward => LoopMode::Rock,
                        LoopMode::Rock => LoopMode::Forward,
                    };
                }

                ui.add_space(4.0);

                // A fixed number of digits keeps the scrubber still as the frame changes.
                let total = format_thousands(cctx.frame_count as u64);
                let current = (state.current_frame_idx.min(last_idx) + 1).min(cctx.frame_count);
                let frame_idx_label = format!(
                    "{:>width$} / {total}",
                    format_thousands(current as u64),
                    width = total.len()
                );

                let utc_label = match cctx.frame {
                    Some(f) => f.timestamp_utc.format("%Y-%m-%d %H:%M:%SZ").to_string(),
                    None => "---- -- -- --:--:--Z".to_owned(),
                };

                let source_badge = match (state.feed_mode, cctx.frame) {
                    (_, Some(frame)) if state.comparing() => {
                        if frame.is_arwen_model() { "SIM" } else { "OBS" }.to_owned()
                    }
                    (DataFeedMode::Archive, Some(frame)) => frame
                        .vcp
                        .map(|vcp| format!("VCP {vcp}"))
                        .unwrap_or_else(|| "LEVEL II".into()),
                    (DataFeedMode::ArwenSim, Some(frame)) => {
                        truncate_badge(&frame.source_label, 16)
                    }
                    (mode, _) => mode.label().to_owned(),
                };

                // Allow for both dividers, badge and drag padding, and the three presets.
                let right_reserved = readout_width(ui, &frame_idx_label)
                    + readout_width(ui, &utc_label)
                    + readout_width(ui, &source_badge)
                    + readout_width(ui, "120 FPS")
                    + 30.0
                    + 24.0 * FPS_PRESETS.len() as f32
                    + 10.0 * ui.spacing().item_spacing.x;
                let slider_w = (ui.available_width() - right_reserved).max(90.0);

                let mut scrub_idx = state.current_frame_idx.min(last_idx);
                ui.scope(|ui| {
                    ui.spacing_mut().slider_width = slider_w;
                    let slider = Slider::new(&mut scrub_idx, 0..=last_idx)
                        .show_value(false)
                        .trailing_fill(true);
                    let resp = ui.add_enabled(cctx.frame_count > 1, slider);
                    if resp.changed() {
                        state.current_frame_idx = scrub_idx;
                        commands.push(UiCommand::JumpToFrame(scrub_idx));
                    }
                });

                ui.add_space(4.0);

                // Frame counter
                ui.label(mono_readout(frame_idx_label, ACCENT_CYAN).strong());

                toolbar_divider(ui);

                // Exact UTC timestamp
                ui.label(mono_readout(utc_label, TEXT_PRIMARY));

                // Compact source badge
                let (src_bg, src_fg) = source_badge_colors(&source_badge, state.feed_mode);
                let badge = ui.scope(|ui| pill_badge(ui, &source_badge, src_bg, src_fg));
                if let Some(frame) = cctx.frame {
                    badge.response.on_hover_text(&frame.source_label);
                }

                toolbar_divider(ui);

                // FPS drag value + quick presets (10 / 30 / 60)
                ui.style_mut().drag_value_text_style = egui::TextStyle::Monospace;
                ui.add(
                    egui::DragValue::new(&mut state.playback_fps)
                        .range(1.0..=120.0)
                        .speed(0.5)
                        .fixed_decimals(0)
                        .suffix(" FPS"),
                )
                .on_hover_text("Playback speed (1–120 FPS)");

                for &preset in FPS_PRESETS {
                    let selected = (state.playback_fps - preset).abs() < 0.5;
                    let btn = egui::Button::new(
                        RichText::new(format!("{preset:.0}"))
                            .font(FontId::new(10.5, FontFamily::Monospace))
                            .color(if selected { ACCENT_CYAN } else { TEXT_MUTED }),
                    )
                    .fill(if selected { BG_ACTIVE } else { BG_SURFACE })
                    .stroke(Stroke::new(
                        1.0,
                        if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
                    ))
                    .corner_radius(CONTROL_RADIUS)
                    .min_size(vec2(24.0, 20.0));
                    if ui.add(btn).clicked() {
                        state.playback_fps = preset;
                    }
                }
            });
        });
}

/// Render the collapsible 272px right-hand inspector & control drawer:
/// Products, Elevation Tilts, Rendering & Processing, Map & Overlays, CUDA PTX Engine & Frame Ring,
/// and Local Folder Loader.
pub fn draw_right_drawer(
    ui: &mut egui::Ui,
    state: &mut UiState,
    cctx: &mut ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    if !state.show_right_drawer {
        return;
    }

    let panel_frame = Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(4, 3));

    Panel::right("recast_right_drawer")
        .frame(panel_frame)
        .resizable(false)
        .exact_size(272.0)
        .show_inside(ui, |ui| {
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;

                    draw_flash_da(ui);
                    if ui
                        .add_enabled(
                            cctx.frame.is_some(),
                            compact_button("Export Scan (.nc)", false, ACCENT_CYAN),
                        )
                        .on_hover_text("Save the current volume as CfRadial NetCDF")
                        .clicked()
                    {
                        commands.push(UiCommand::ExportCurrentFrameNc);
                    }
                    draw_products_section(ui, state);
                    draw_tilts_section(ui, state, cctx.frame);
                    draw_rendering_section(ui, state);
                    draw_overlays_section(ui, state, cctx, commands);
                    draw_cuda_engine_section(ui, state, cctx, commands);
                    draw_local_folder_section(ui, state, commands);
                });
        });
}

fn inspector_header(ui: &mut Ui, title: &str, controls: impl FnOnce(&mut Ui)) {
    let strip = Frame::new()
        .fill(BG_ACTIVE)
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(mono_readout(title, ACCENT_CYAN).size(11.0).strong());
                controls(ui);
            });
        });
    draw_bevel_rect(
        ui.painter(),
        strip.response.rect,
        Color32::TRANSPARENT,
        false,
    );
}

fn draw_flash_da(ui: &mut Ui) {
    // The host supplies the current ArwenStatus.da snapshot before drawing the inspector.
    let Some(da) = ui.data(|data| {
        data.get_temp::<rs_core::FlashDaTelemetry>(egui::Id::new("flash_da_telemetry"))
    }) else {
        return;
    };
    if da.total_da_ms > 0.0 {
        let color = if da.active {
            ACCENT_AMBER
        } else {
            ACCENT_PHOSPHOR
        };
        let summary = format!(
            "DA {:.1}s · dBZ {:.1}→{:.1} · VR {:.1}→{:.1}",
            da.total_da_ms / 1000.0,
            da.bg_refl_rms_dbz,
            da.an_refl_rms_dbz,
            da.bg_vel_rms_mps,
            da.an_vel_rms_mps
        );
        let well = Frame::new()
            .fill(BG_CANVAS)
            .inner_margin(Margin::symmetric(5, 2))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                tactical_led(ui, color, "FLASHDA");
                ui.label(mono_readout(summary, TEXT_PRIMARY).size(10.5))
                    .on_hover_text(
                        "Background → analysis RMS error · dBZ reflectivity · VR velocity (m/s)",
                    );
            });
        draw_bevel_rect(ui.painter(), well.response.rect, Color32::TRANSPARENT, true);
    }
}

fn draw_products_section(ui: &mut Ui, state: &mut UiState) {
    inspector_header(ui, "PRODUCTS", |ui| {
        let pane_count = state.pane_count();
        if pane_count > 1 {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for idx in (0..pane_count).rev() {
                    let active = state.active_pane == idx;
                    let label = if state.comparing() {
                        ["OBS", "SIM"][idx].to_owned()
                    } else {
                        format!("P{}", idx + 1)
                    };
                    let btn = egui::Button::new(
                        RichText::new(label)
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .strong()
                            .color(if active { ACCENT_CYAN } else { TEXT_MUTED }),
                    )
                    .fill(if active { BG_ACTIVE } else { BG_SURFACE })
                    .stroke(Stroke::new(
                        1.0,
                        if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                    ))
                    .corner_radius(CONTROL_RADIUS)
                    .min_size(vec2(22.0, 17.0));
                    if ui.add(btn).clicked() {
                        state.active_pane = idx;
                    }
                }
            });
        }
    });

    card_frame().show(ui, |ui| {
        let active_product = state.active_product();
        let col_w = ((ui.available_width() - 4.0) * 0.5).max(80.0);

        egui::Grid::new("drawer_products_grid")
            .num_columns(2)
            .spacing(vec2(4.0, 2.0))
            .show(ui, |ui| {
                for (i, &product) in Product::ALL.iter().enumerate() {
                    let selected = active_product == product;
                    let btn = egui::Button::new(
                        RichText::new(format!(
                            "{:<3} {}",
                            product.short_code(),
                            product_brief_label(product)
                        ))
                        .font(FontId::new(11.0, FontFamily::Monospace))
                        .strong()
                        .color(if selected {
                            ACCENT_CYAN
                        } else {
                            TEXT_PRIMARY
                        }),
                    )
                    .fill(if selected { BG_ACTIVE } else { BG_CANVAS })
                    .stroke(Stroke::new(
                        1.0,
                        if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
                    ))
                    .corner_radius(CONTROL_RADIUS)
                    .min_size(vec2(col_w, 20.0));

                    if ui.add(btn).on_hover_text(product.display_name()).clicked() {
                        state.set_active_product(product);
                    }

                    if i % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
    });
}

fn draw_tilts_section(ui: &mut Ui, state: &mut UiState, frame: Option<&CompactFrame>) {
    if state.active_product().is_multi_tilt_derived() {
        ui.small("Uses all reflectivity tilts");
        return;
    }
    inspector_header(ui, "ELEVATION TILT", |_| {});
    card_frame().show(ui, |ui| {
        let tilts = frame
            .map(|f| f.available_tilts(state.active_product()))
            .unwrap_or_default();

        if tilts.is_empty() {
            ui.label(
                RichText::new("No elevation sweeps loaded")
                    .font(FontId::new(11.0, FontFamily::Proportional))
                    .color(TEXT_MUTED),
            );
            return;
        }

        let best_tilt = tilts
            .iter()
            .copied()
            .min_by(|a, b| {
                (*a - state.target_tilt_deg)
                    .abs()
                    .total_cmp(&(*b - state.target_tilt_deg).abs())
            })
            .unwrap_or(state.target_tilt_deg);

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 2.0);
            for tilt in tilts {
                let selected = (tilt - best_tilt).abs() < 0.05;
                let btn = egui::Button::new(
                    RichText::new(format!("{tilt:.1}°"))
                        .font(FontId::new(11.0, FontFamily::Monospace))
                        .strong()
                        .color(if selected { ACCENT_CYAN } else { TEXT_PRIMARY }),
                )
                .fill(if selected { BG_ACTIVE } else { BG_CANVAS })
                .stroke(Stroke::new(
                    1.0,
                    if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
                ))
                .corner_radius(CONTROL_RADIUS)
                .min_size(vec2(39.0, 19.0));

                if ui.add(btn).clicked() {
                    state.target_tilt_deg = tilt;
                }
            }
        });
    });
}

fn draw_rendering_section(ui: &mut Ui, state: &mut UiState) {
    inspector_header(ui, "RENDERING & PROCESSING", |_| {});
    card_frame().show(ui, |ui| {
        // Native Crisp vs Bilinear Smooth segmented toggle
        let half_w = ((ui.available_width() - 4.0) * 0.5).max(80.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Native Crisp")
                            .font(FontId::new(11.0, FontFamily::Proportional))
                            .strong()
                            .color(if !state.smooth_bilinear {
                                ACCENT_CYAN
                            } else {
                                TEXT_MUTED
                            }),
                    )
                    .fill(if !state.smooth_bilinear {
                        BG_ACTIVE
                    } else {
                        BG_CANVAS
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if !state.smooth_bilinear {
                            ACCENT_CYAN
                        } else {
                            BORDER_SUBTLE
                        },
                    ))
                    .corner_radius(CONTROL_RADIUS)
                    .min_size(vec2(half_w, 20.0)),
                )
                .clicked()
            {
                state.smooth_bilinear = false;
            }

            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Bilinear Smooth")
                            .font(FontId::new(11.0, FontFamily::Proportional))
                            .strong()
                            .color(if state.smooth_bilinear {
                                ACCENT_CYAN
                            } else {
                                TEXT_MUTED
                            }),
                    )
                    .fill(if state.smooth_bilinear {
                        BG_ACTIVE
                    } else {
                        BG_CANVAS
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if state.smooth_bilinear {
                            ACCENT_CYAN
                        } else {
                            BORDER_SUBTLE
                        },
                    ))
                    .corner_radius(CONTROL_RADIUS)
                    .min_size(vec2(half_w, 20.0)),
                )
                .clicked()
            {
                state.smooth_bilinear = true;
            }
        });

        ui.checkbox(&mut state.dealias_enabled, "Dealias VEL / SRV")
            .on_hover_text("Unfold Nyquist-aliased Doppler velocities in real time");

        // Opacity slider (25%..=100%)
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Opacity")
                    .font(FontId::new(11.5, FontFamily::Proportional))
                    .color(TEXT_MUTED),
            );
            let mut pct = (state.radar_opacity * 100.0).clamp(25.0, 100.0);
            ui.scope(|ui| {
                ui.spacing_mut().slider_width = (ui.available_width() - 48.0).max(80.0);
                if ui
                    .add(
                        Slider::new(&mut pct, 25.0..=100.0)
                            .fixed_decimals(0)
                            .suffix("%"),
                    )
                    .changed()
                {
                    state.radar_opacity = (pct * 0.01).clamp(0.25, 1.0);
                }
            });
        });

        // Storm Motion vector for GPU/CPU SRV
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Storm Motion")
                    .font(FontId::new(11.5, FontFamily::Proportional))
                    .color(TEXT_MUTED),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.storm_motion.heading_deg)
                        .range(0.0..=359.0)
                        .speed(1.0)
                        .fixed_decimals(0)
                        .suffix("°"),
                )
                .on_hover_text("Storm motion heading (degrees clockwise from north)");

                ui.add(
                    egui::DragValue::new(&mut state.storm_motion.speed_mps)
                        .range(0.0..=60.0)
                        .speed(0.25)
                        .fixed_decimals(1)
                        .suffix(" m/s"),
                )
                .on_hover_text("Storm translation speed for Storm-Relative Velocity (SRV)");
            });
        });
    });
}

fn draw_overlays_section(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &mut ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    inspector_header(ui, "MAP & OVERLAYS", |_| {});
    card_frame().show(ui, |ui| {

        // Basemap style selector
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Basemap")
                    .font(FontId::new(11.5, FontFamily::Proportional))
                    .color(TEXT_MUTED),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::ComboBox::from_id_salt("basemap_style_selector")
                    .width(152.0)
                    .selected_text(basemap_short_label(*cctx.basemap_style))
                    .show_ui(ui, |ui| {
                        for &style in BasemapStyle::all() {
                            ui.selectable_value(
                                cctx.basemap_style,
                                style,
                                basemap_short_label(style),
                            );
                        }
                    });
            });
        });

        // Compact 2-column checkboxes
        egui::Grid::new("overlays_checkbox_grid")
            .num_columns(2)
            .spacing(vec2(8.0, 2.0))
            .show(ui, |ui| {
                ui.checkbox(&mut state.overlays.show_us_states, "US States");
                ui.checkbox(&mut state.overlays.show_cities, "Cities");
                ui.end_row();

                ui.checkbox(&mut state.overlays.show_sites, "Radar Sites");
                ui.checkbox(&mut state.overlays.show_range_rings, "Range Rings");
                ui.end_row();

                ui.checkbox(&mut state.overlays.show_inspector, "Cursor HUD");
                ui.checkbox(&mut state.overlays.show_colorbar, "Colorbar");
                ui.end_row();

                ui.checkbox(&mut state.overlays.show_rotation_tracks, "Rotation Tracks")
                    .on_hover_text("Show up to 12 recent sampled scans with rotation through the selected frame");
                ui.checkbox(&mut state.overlays.show_basemap, "Map Tiles");
                ui.end_row();
            });

        ui.separator();

        ui.horizontal(|ui| {
            ui.checkbox(&mut state.overlays.show_mping, "mPING Reports");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let busy = cctx.mping.is_refreshing();
                let error = cctx.mping.last_error().map(|message| {
                    if message.contains("401") || message.contains("403") {
                        format!("{message}. Set MPING_API_KEY for authorized access and restart the app.")
                    } else {
                        message
                    }
                });
                let label = if busy { "…" } else if error.is_some() { "Retry" } else { "Refresh" };
                if ui.add_enabled(!busy, compact_button(label, false, ACCENT_CYAN))
                    .on_hover_text(error.unwrap_or_else(|| "Refresh live mPING reports".into()))
                    .clicked()
                {
                    commands.push(UiCommand::RefreshMping);
                }
                pill_badge(ui, &cctx.mping.reports().len().to_string(), BG_CANVAS, ACCENT_CYAN);
            });
        });

        // NWS Warnings row with live count + Refresh button
        ui.horizontal(|ui| {
            ui.checkbox(&mut state.overlays.show_warnings, "NWS Warnings");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let refresh_lbl = if cctx.alerts_updating { "…" } else { "Refresh" };
                if ui
                    .add_enabled(
                        !cctx.alerts_updating,
                        egui::Button::new(
                            RichText::new(refresh_lbl)
                                .font(FontId::new(11.0, FontFamily::Proportional))
                                .color(ACCENT_CYAN),
                        )
                        .fill(BG_CANVAS)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CONTROL_RADIUS)
                        .min_size(vec2(22.0, 19.0)),
                    )
                    .on_hover_text("Refresh live NWS active warning polygons")
                    .clicked()
                {
                    commands.push(UiCommand::RefreshWarnings);
                }

                let (w_bg, w_fg) = if cctx.alert_count > 0 {
                    (Color32::from_rgb(0x36, 0x26, 0x0C), ACCENT_WARN_SVR)
                } else {
                    (BG_CANVAS, TEXT_MUTED)
                };
                pill_badge(ui, &cctx.alert_count.to_string(), w_bg, w_fg);
            });
        });

        // GPU TDS / Meso / Hail Markers row with live count
        ui.horizontal(|ui| {
            ui.checkbox(&mut state.overlays.show_detections, "TDS / Meso / Hail");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (d_bg, d_fg) = if cctx.detection_count > 0 {
                    (Color32::from_rgb(0x38, 0x12, 0x19), ACCENT_WARN_TOR)
                } else {
                    (BG_CANVAS, TEXT_MUTED)
                };
                pill_badge(ui, &cctx.detection_count.to_string(), d_bg, d_fg);
            });
        });
    });
}

fn draw_cuda_engine_section(
    ui: &mut Ui,
    state: &mut UiState,
    cctx: &ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    inspector_header(ui, "CUDA PTX ENGINE & FRAME RING", |_| {});
    card_frame().show(ui, |ui| {
        let t = cctx.telemetry;

        if t.cuda_available {
            let gpu_str = format!(
                "{} (sm_{}{})",
                compact_gpu_name(&t.cuda_device_name),
                t.cuda_compute_cap.0,
                t.cuda_compute_cap.1
            );
            kv_row(ui, "GPU", &gpu_str, ACCENT_CUDA);

            let vram_str = format!(
                "{:.1} / {:.1} GB free",
                t.vram_free_mb as f64 / 1024.0,
                t.vram_total_mb as f64 / 1024.0
            );
            kv_row(ui, "VRAM", &vram_str, TEXT_PRIMARY);

            let ring_str = format!(
                "{} sw ({:.0} MB)",
                format_thousands(t.vram_resident_sweeps as u64),
                t.vram_ring_used_mb
            );
            kv_row(ui, "VRAM Ring", &ring_str, ACCENT_CUDA);
        } else {
            kv_row(ui, "Backend", "CPU Rayon (No CUDA)", TEXT_MUTED);
        }

        let ram_mb = cctx.ram_bytes as f64 / (1024.0 * 1024.0);
        let ram_str = format!(
            "{} fr ({ram_mb:.1} MB)",
            format_thousands(cctx.frame_count as u64)
        );
        kv_row(ui, "RAM Ring", &ram_str, ACCENT_CYAN);

        kv_row(
            ui,
            "PTX Launches",
            &format_thousands(t.ptx_kernel_launches),
            TEXT_PRIMARY,
        );

        let render_str = format!(
            "{:.0} µs ({:.2} ms)",
            t.last_render_us,
            t.last_render_us / 1000.0
        );
        let render_color = if state.render_mode == RenderMode::CudaPtx && t.cuda_available {
            ACCENT_CUDA
        } else {
            ACCENT_CYAN
        };
        kv_row(ui, "Last Render", &render_str, render_color);

        if t.last_detect_us > 0.0 {
            kv_row(
                ui,
                "Storm Detect",
                &format!("{:.0} µs", t.last_detect_us),
                TEXT_MUTED,
            );
        }

        if let Some(err) = &t.last_error {
            ui.label(
                RichText::new(err)
                    .font(FontId::new(10.0, FontFamily::Monospace))
                    .color(ACCENT_WARN_TOR),
            );
        }

        ui.add_space(2.0);

        // Preload All -> VRAM + Clear VRAM buttons
        let half_w = ((ui.available_width() - 4.0) * 0.5).max(80.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let preload_btn = egui::Button::new(
                RichText::new("Preload -> VRAM")
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .strong()
                    .color(if t.cuda_available {
                        ACCENT_CUDA
                    } else {
                        TEXT_MUTED
                    }),
            )
            .fill(if t.cuda_available {
                Color32::from_rgb(0x13, 0x26, 0x0E)
            } else {
                BG_CANVAS
            })
            .stroke(Stroke::new(
                1.0,
                if t.cuda_available {
                    Color32::from_rgba_unmultiplied(0x76, 0xB9, 0x00, 120)
                } else {
                    BORDER_SUBTLE
                },
            ))
            .corner_radius(CONTROL_RADIUS)
            .min_size(vec2(half_w + 18.0, 20.0));

            if ui
                .add_enabled(t.cuda_available && cctx.frame_count > 0, preload_btn)
                .on_hover_text(
                    "Upload all frames in the RAM ring into GPU VRAM for zero-copy scrubbing",
                )
                .clicked()
            {
                commands.push(UiCommand::PreloadAllToVram);
            }

            let clear_btn = egui::Button::new(
                RichText::new("Clear VRAM")
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .color(TEXT_PRIMARY),
            )
            .fill(BG_CANVAS)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .corner_radius(CONTROL_RADIUS)
            .min_size(vec2((half_w - 18.0).max(62.0), 20.0));

            if ui
                .add_enabled(t.cuda_available, clear_btn)
                .on_hover_text("Evict all cached sweeps from the GPU VRAM ring")
                .clicked()
            {
                commands.push(UiCommand::ClearVramCache);
            }
        });
    });
}

fn draw_local_folder_section(ui: &mut Ui, state: &mut UiState, commands: &mut Vec<UiCommand>) {
    inspector_header(ui, "LOCAL FOLDER LOADER", |_| {});
    card_frame().show(ui, |ui| {
        let edit_resp = ui.add(
            TextEdit::singleline(&mut state.local_path_input)
                .desired_width(f32::INFINITY)
                .hint_text("Path to NEXRAD Level II folder...")
                .font(FontId::new(11.0, FontFamily::Monospace)),
        );

        let load_enabled = !state.local_path_input.trim().is_empty();
        let enter_pressed = edit_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

        let load_btn = egui::Button::new(
            RichText::new("Load Folder")
                .font(FontId::new(11.5, FontFamily::Proportional))
                .strong()
                .color(if load_enabled {
                    ACCENT_CYAN
                } else {
                    TEXT_MUTED
                }),
        )
        .fill(BG_CANVAS)
        .stroke(Stroke::new(
            1.0,
            if load_enabled {
                Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 120)
            } else {
                BORDER_SUBTLE
            },
        ))
        .corner_radius(CONTROL_RADIUS)
        .min_size(vec2(ui.available_width(), 20.0));

        if (ui.add_enabled(load_enabled, load_btn).clicked() || enter_pressed) && load_enabled {
            state.feed_mode = DataFeedMode::Local;
            commands.push(UiCommand::LoadLocalDir(
                state.local_path_input.trim().to_owned(),
            ));
        }
    });
}

// ── Shared styling & formatting helpers ───────────────────────────────────────────────────────

fn toolbar_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(4.0, 20.0), Sense::hover());
    ui.painter().line_segment(
        [
            egui::pos2(rect.center().x, rect.top() + 2.0),
            egui::pos2(rect.center().x, rect.bottom() - 2.0),
        ],
        Stroke::new(1.0, BORDER_SUBTLE),
    );
}

fn compact_button(label: &str, active: bool, accent: Color32) -> egui::Button<'_> {
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 36)
    } else {
        BG_SURFACE
    };
    let stroke = if active {
        Stroke::new(1.0, accent)
    } else {
        Stroke::new(1.0, BORDER_SUBTLE)
    };
    let fg = if active { accent } else { TEXT_PRIMARY };
    egui::Button::new(
        RichText::new(label)
            .font(FontId::new(11.5, FontFamily::Proportional))
            .strong()
            .color(fg),
    )
    .fill(fill)
    .stroke(stroke)
    .corner_radius(CONTROL_RADIUS)
    .min_size(vec2(0.0, 24.0))
}

fn transport_icon_btn(glyph: &str, active: bool) -> egui::Button<'_> {
    egui::Button::new(
        RichText::new(glyph)
            .font(FontId::new(12.0, FontFamily::Proportional))
            .color(if active { ACCENT_CYAN } else { TEXT_PRIMARY }),
    )
    .fill(if active { BG_ACTIVE } else { BG_SURFACE })
    .stroke(Stroke::new(
        1.0,
        if active { ACCENT_CYAN } else { BORDER_SUBTLE },
    ))
    .corner_radius(CONTROL_RADIUS)
    .min_size(vec2(24.0, 22.0))
}

fn format_site_pill(site_id: &str) -> String {
    if site_id.eq_ignore_ascii_case("KTLX") {
        "KTLX · Oklahoma City".into()
    } else if let Some(site) = find_site(site_id) {
        let short_name = truncate_badge(&site.name, 20);
        format!("{} · {}", site.code, short_name)
    } else {
        site_id.to_ascii_uppercase()
    }
}

fn product_brief_label(product: Product) -> &'static str {
    match product {
        Product::Reflectivity => "Reflect",
        Product::Velocity => "Velocity",
        Product::StormRelativeVelocity => "Storm-Rel",
        Product::CorrelationCoefficient => "Corr Coef",
        Product::DifferentialReflectivity => "Diff Refl",
        Product::DifferentialPhase => "Diff Phs",
        Product::SpectrumWidth => "Spec Wid",
        Product::AzimuthalShear => "Az Shear",
        Product::CompositeReflectivity => "Comp Refl",
        Product::EchoTops => "Echo Tops",
        Product::Vil => "Liquid",
        Product::Mesh => "Max Hail",
    }
}

fn basemap_short_label(style: BasemapStyle) -> &'static str {
    match style {
        BasemapStyle::OpenFreeMapVector => "OpenFreeMap Vector",
        BasemapStyle::EsriDarkGray => "Esri Dark Gray",
        BasemapStyle::EsriImagery => "Esri Satellite",
        BasemapStyle::OpenStreetMapDark => "OSM Dark",
        BasemapStyle::VectorOnly => "Offline Vector",
    }
}

fn compact_gpu_name(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .strip_prefix("NVIDIA GeForce ")
        .or_else(|| raw.trim().strip_prefix("NVIDIA "))
        .unwrap_or(raw.trim());
    truncate_badge(trimmed, 18)
}

fn source_badge_colors(source: &str, mode: DataFeedMode) -> (Color32, Color32) {
    let upper = source.to_ascii_uppercase();
    if upper == "SIM" || (mode == DataFeedMode::ArwenSim && upper != "OBS") {
        (BG_ACTIVE, ACCENT_AMBER)
    } else if upper.contains("LIVE") || mode == DataFeedMode::Live {
        (Color32::from_rgb(0x0B, 0x2D, 0x26), ACCENT_LIVE)
    } else if upper.contains("ARCHIVE") || upper.contains("AWS") || mode == DataFeedMode::Archive {
        (Color32::from_rgb(0x16, 0x34, 0x4D), ACCENT_CYAN)
    } else {
        (BG_HOVER, TEXT_MUTED)
    }
}

fn truncate_badge(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn format_thousands(n: u64) -> String {
    let s = n.to_string();
    let len = s.len();
    let mut out = String::with_capacity(len + len / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use rs_core::CompactSweep;

    fn lamp_count(output: &egui::FullOutput, color: Color32) -> usize {
        output
            .shapes
            .iter()
            .filter(|s| {
                matches!(&s.shape,
                    egui::Shape::Rect(r) if r.fill == color
                        && r.rect.size() == vec2(6.0, 6.0) && r.corner_radius == CornerRadius::ZERO
                )
            })
            .count()
    }

    #[test]
    fn flash_da_requires_a_timed_cycle_and_fits_the_drawer() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(260.0, 60.0));
        let render = |total_da_ms, active| {
            let da = rs_core::FlashDaTelemetry {
                active,
                total_da_ms,
                bg_refl_rms_dbz: 12.3,
                an_refl_rms_dbz: 6.7,
                bg_vel_rms_mps: 5.4,
                an_vel_rms_mps: 3.2,
                ..Default::default()
            };
            ctx.data_mut(|d| d.insert_temp(egui::Id::new("flash_da_telemetry"), da));
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                draw_flash_da,
            )
        };
        assert!(render(0.0, true).shapes.is_empty());
        assert_eq!(lamp_count(&render(4800.0, true), ACCENT_AMBER), 1);
        let output = render(4800.0, false);
        assert_eq!(lamp_count(&output, ACCENT_PHOSPHOR), 1);
        let mut labels = Vec::new();
        for shape in &output.shapes {
            if let egui::Shape::Text(text) = &shape.shape {
                assert!(screen.contains_rect(text.visual_bounding_rect()));
                labels.push(text.galley.text());
            }
        }
        assert_eq!(labels, ["FLASHDA", "DA 4.8s · dBZ 12.3→6.7 · VR 5.4→3.2"]);
    }

    #[test]
    fn helpers_format_cleanly() {
        assert_eq!(format_thousands(0), "0");
        assert_eq!(format_thousands(999), "999");
        assert_eq!(format_thousands(2000), "2,000");
        assert_eq!(format_thousands(1_234_567), "1,234,567");
        assert_eq!(compact_gpu_name("NVIDIA GeForce RTX 3080"), "RTX 3080");
        assert_eq!(format_site_pill("KTLX"), "KTLX · Oklahoma City");
    }

    #[test]
    fn comparison_controls_fit_and_dispatch_at_minimum_width() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(960.0, 620.0));
        let mut state = UiState {
            barnes_status: Some("BARNES SFC READY".into()),
            disk_reclaimed_mb: 128.4,
            status_banner: "Long status message ".repeat(30),
            ..Default::default()
        };
        let mping = rs_map::MpingManager::new();
        let mut style = BasemapStyle::VectorOnly;
        let mut commands = Vec::new();
        let mut click = |state: &mut UiState, label: &str| {
            let mut tick = |events| {
                ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        events,
                        ..Default::default()
                    },
                    |ui| {
                        let context = ChromeContext {
                            frame: None,
                            frame_count: 0,
                            ram_bytes: 0,
                            telemetry: &Default::default(),
                            basemap_style: &mut style,
                            alert_count: 0,
                            detection_count: 0,
                            alerts_updating: false,
                            arwen_running: true,
                            meso_ready: false,
                            mping: &mping,
                        };
                        draw_top_bar(ui, state, &context, &mut commands);
                        draw_bottom_transport(ui, state, &context, &mut commands);
                    },
                )
            };
            let output = tick(vec![]);
            let mut target = None;
            let mut barnes = false;
            for shape in output.shapes {
                if let egui::epaint::Shape::Text(text) = shape.shape {
                    let rect = text.visual_bounding_rect();
                    assert!(screen.contains_rect(rect), "clipped {}", text.galley.text());
                    if text.galley.text() == "BARNES SFC READY" {
                        let format = &text.galley.job.sections[0].format;
                        assert_eq!(format.color, ACCENT_PHOSPHOR);
                        assert_eq!(format.font_id.family, FontFamily::Monospace);
                        barnes = true;
                    }
                    if text.galley.text() == label {
                        target = Some(rect.center());
                    }
                }
            }
            assert!(barnes);
            let pos = target.unwrap_or_else(|| panic!("missing {label}"));
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            tick(vec![
                egui::Event::PointerMoved(pos),
                button(true),
                button(false),
            ]);
        };
        click(&mut state, "Compare");
        assert_eq!(state.compare_mode, CompareMode::SideBySide);
        click(&mut state, "Swipe");
        assert_eq!(state.compare_mode, CompareMode::Swipe);
        click(&mut state, "SFC OI");
        click(&mut state, "C: AUTO-PRUNED 128MB");
        click(&mut state, "Match NEXRAD");
        click(&mut state, "Split");
        assert_eq!(state.compare_mode, CompareMode::SideBySide);
        click(&mut state, "Compare");
        assert_eq!(state.compare_mode, CompareMode::Off);
        click(&mut state, "ARWEN");
        assert!(state.arwen_modal_open);
        state.feed_mode = DataFeedMode::ArwenSim;
        click(&mut state, "ARWEN SIM");
        assert!(egui::Popup::is_any_open(&ctx));
        assert_eq!(
            commands,
            [
                UiAction::RefreshBarnesSurface,
                UiAction::PurgeArwenDiskCache,
                UiCommand::FetchMatchingObsForSim,
            ]
        );
    }

    #[test]
    fn chrome_renders_empty_and_cuda_states_without_panicking() {
        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };

        // 1. Empty CPU-fallback state
        let cpu_tel = BackendTelemetry {
            cuda_available: false,
            last_render_us: 620.0,
            last_error: Some("nvcuda.dll not found".to_owned()),
            ..Default::default()
        };
        let mut style = BasemapStyle::VectorOnly;
        let mut state = UiState {
            layout: PaneLayout::Quad,
            loop_mode: LoopMode::Rock,
            ..Default::default()
        };
        let mut cmds = Vec::new();

        let out = ctx.run_ui(raw_input.clone(), |ui| {
            let mut cctx = ChromeContext {
                frame: None,
                frame_count: 0,
                ram_bytes: 0,
                telemetry: &cpu_tel,
                basemap_style: &mut style,
                alert_count: 0,
                detection_count: 0,
                alerts_updating: true,
                arwen_running: false,
                meso_ready: false,
                mping: &rs_map::MpingManager::new(),
            };
            let before = ui.available_height();
            draw_top_bar(ui, &mut state, &cctx, &mut cmds);
            assert_eq!(before - ui.available_height(), 36.0);
            draw_bottom_transport(ui, &mut state, &cctx, &mut cmds);
            draw_right_drawer(ui, &mut state, &mut cctx, &mut cmds);
        });
        assert!(!out.shapes.is_empty());

        // 2. Populated CUDA state with loading bar
        let sweep = CompactSweep::from_f32_grid(
            Product::Reflectivity,
            0.5,
            28.5,
            2125.0,
            250.0,
            &[0.0, 90.0, 180.0, 270.0],
            &[35.0; 16],
            None,
        );
        let frame = CompactFrame {
            id: 42,
            site_id: "KTLX".to_owned(),
            site_lat: 35.3331,
            site_lon: -97.2778,
            site_elev_m: 370.0,
            timestamp_utc: Utc::now(),
            source_label: "LIVE".to_owned(),
            vcp: Some(212),
            sweeps: vec![sweep],
        };
        let gpu_tel = BackendTelemetry {
            cuda_available: true,
            cuda_device_name: "NVIDIA GeForce RTX 3080".to_owned(),
            cuda_compute_cap: (8, 6),
            vram_total_mb: 10240,
            vram_free_mb: 8900,
            vram_ring_used_mb: 1126.4,
            vram_resident_sweeps: 2000,
            vram_max_sweeps_est: 6000,
            ptx_kernel_launches: 9_876,
            last_render_us: 140.0,
            last_detect_us: 90.0,
            last_error: None,
        };
        state.loading_progress = Some((120, 250, "Streaming KTLX".to_owned()));

        crate::theme::apply_radarscope_theme(&ctx);
        state.feed_mode = DataFeedMode::Live;
        let mut compact = raw_input.clone();
        compact.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            vec2(960.0, 620.0),
        ));
        let mut draw = |ui: &mut Ui| {
            let mut cctx = ChromeContext {
                frame: Some(&frame),
                frame_count: 2000,
                ram_bytes: 420 * 1024 * 1024,
                telemetry: &gpu_tel,
                basemap_style: &mut style,
                alert_count: 4,
                detection_count: 2,
                alerts_updating: false,
                arwen_running: true,
                meso_ready: true,
                mping: &rs_map::MpingManager::new(),
            };
            let before = ui.available_height();
            draw_top_bar(ui, &mut state, &cctx, &mut cmds);
            assert_eq!(before - ui.available_height(), 36.0);
            draw_bottom_transport(ui, &mut state, &cctx, &mut cmds);
            draw_right_drawer(ui, &mut state, &mut cctx, &mut cmds);
        };
        let out2 = ctx.run_ui(compact, &mut draw);
        assert_eq!(lamp_count(&out2, ACCENT_PHOSPHOR), 2);
        assert_eq!(lamp_count(&out2, ACCENT_AMBER), 1);
        let wide = ctx.run_ui(raw_input, draw);
        let time = frame.timestamp_utc.format("%H:%M:%SZ").to_string();
        assert!(wide.shapes.iter().any(|s| matches!(&s.shape,
            egui::Shape::Text(t) if t.pos.y < 36.0 && t.galley.text().starts_with(&time)
                && t.galley.text().contains("15 FPS  VRAM 8.7/10.0 GB FREE")
        )));
        let mut labels = Vec::new();
        for shape in &out2.shapes {
            if let egui::Shape::Text(t) = &shape.shape
                && t.pos.y < 36.0
            {
                assert!(
                    t.pos.x >= 0.0 && t.pos.x + t.galley.size().x <= 960.0,
                    "{}",
                    t.galley.text()
                );
                labels.push(t.galley.text().trim());
            }
        }
        for name in [
            "KTLX · Oklahoma City",
            "LIVE",
            "2D",
            "SPLIT",
            "3D",
            "RHI",
            "MESO",
            "SFC OI",
            "ARWEN",
            "1",
            "2",
            "4",
            "CUDA · 0.14 ms",
            "PANEL",
        ] {
            assert!(labels.contains(&name), "missing {name} in {labels:?}");
        }
    }
}
