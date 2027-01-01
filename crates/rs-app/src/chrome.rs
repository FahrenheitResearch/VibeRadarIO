//! RecastScope Pro obsidian chrome: top telemetry/control toolbar, bottom playback
//! transport bar, and collapsible right-hand product/rendering/CUDA inspector drawer.

use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, Panel, ProgressBar,
    RichText, ScrollArea, Sense, Slider, Stroke, TextEdit, Ui, vec2,
};
use rs_core::{BackendTelemetry, CompactFrame, Product, RenderMode};
use rs_ingest::find_site;
use rs_map::BasemapStyle;

use crate::state::{DataFeedMode, LoopMode, PaneLayout, UiCommand, UiState, ViewMode};
use crate::theme::{
    ACCENT_CUDA, ACCENT_CYAN, ACCENT_LIVE, ACCENT_WARN_SVR, ACCENT_WARN_TOR, BG_ACTIVE, BG_CANVAS,
    BG_HOVER, BG_PANEL, BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, card_frame, kv_row,
    pill_badge, section_header,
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
    pub mping: &'a rs_map::MpingManager,
}

const STRESS_PRESETS: &[usize] = &[500, 1000, 2000, 4000];
const FPS_PRESETS: &[f32] = &[10.0, 30.0, 60.0];

/// Render the RadarScope Pro obsidian top toolbar with brand mark, site selector pill,
/// feed controls, layout switcher, ruler toggle, hero CUDA PTX vs CPU Rayon toggle, and VRAM pill.
pub fn draw_top_bar(
    ui: &mut egui::Ui,
    state: &mut UiState,
    cctx: &mut ChromeContext<'_>,
    commands: &mut Vec<UiCommand>,
) {
    let panel_frame = Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(10, 5));

    Panel::top("recast_top_bar")
        .frame(panel_frame)
        .min_size(38.0)
        .show_inside(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // ── Left: Brand mark + Site Pill + VCP / Tilt badge ────────────────────
                let width = ui.available_width();
                if width >= 1080.0 {
                    draw_brand_mark(ui);
                    toolbar_divider(ui);
                }

                let site_display = if width >= 1360.0 {
                    format_site_pill(&state.current_site_id)
                } else {
                    format!("📡 {}", state.current_site_id)
                };
                let site_btn = egui::Button::new(
                    RichText::new(site_display)
                        .font(FontId::new(12.0, FontFamily::Proportional))
                        .strong()
                        .color(TEXT_PRIMARY),
                )
                .fill(BG_SURFACE)
                .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 90)))
                .corner_radius(CornerRadius::same(12))
                .min_size(vec2(0.0, 24.0));

                if ui
                    .add(site_btn)
                    .on_hover_text("Search 467 global NEXRAD, TDWR & International sites (Ctrl+K)")
                    .clicked()
                {
                    state.site_picker.open = true;
                }

                // Current VCP & active tilt badge
                if width >= 1240.0 {
                    let tilt_val = cctx
                        .frame
                        .and_then(|f| f.sweep_for(state.active_product(), state.target_tilt_deg))
                        .map(|s| s.elevation_deg)
                        .unwrap_or(state.target_tilt_deg);
                    let vcp_badge = match cctx.frame.and_then(|f| f.vcp) {
                        _ if state.active_product().is_multi_tilt_derived() => "All tilts".into(),
                        Some(vcp) => format!("VCP {vcp} · {tilt_val:.1}°"),
                        None => format!("{tilt_val:.1}°"),
                    };
                    pill_badge(
                        ui,
                        &vcp_badge,
                        Color32::from_rgba_unmultiplied(0x16, 0x34, 0x4D, 180),
                        ACCENT_CYAN,
                    );
                }
                toolbar_divider(ui);

                // ── Center-Left: Feed mode buttons ────────────────────────────────────
                let live_active = state.feed_mode == DataFeedMode::Live;
                let live_fill = if live_active {
                    Color32::from_rgb(0x33, 0x13, 0x18)
                } else {
                    BG_SURFACE
                };
                let live_stroke = if live_active {
                    Stroke::new(1.2, ACCENT_LIVE)
                } else {
                    Stroke::new(1.0, BORDER_SUBTLE)
                };
                let live_fg = if live_active { ACCENT_LIVE } else { TEXT_PRIMARY };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("● LIVE")
                                .font(FontId::new(11.5, FontFamily::Proportional))
                                .strong()
                                .color(live_fg),
                        )
                        .fill(live_fill)
                        .stroke(live_stroke)
                        .corner_radius(CornerRadius::same(6))
                        .min_size(vec2(0.0, 24.0)),
                    )
                    .on_hover_text("Stream latest live NEXRAD Level II volume")
                    .clicked()
                {
                    commands.push(UiCommand::FetchLiveNow);
                }

                if ui
                    .add(compact_button("⟳ Recent 12", false, ACCENT_CYAN))
                    .on_hover_text("Fetch the 12 most recent volumes for the active site")
                    .clicked()
                {
                    commands.push(UiCommand::FetchRecentLoop(12));
                }

                let archive_active =
                    state.feed_mode == DataFeedMode::Archive || state.archive_modal.open;
                if ui
                    .add(compact_button("⧗ Archive…", archive_active, ACCENT_CYAN))
                    .on_hover_text("Open historical AWS NEXRAD Level II archive & iconic severe storm presets")
                    .clicked()
                {
                    state.archive_modal.open = true;
                }

                let stress_active = state.feed_mode == DataFeedMode::StressDemo;
                let stress_label = format!("⚡ {}-Frame Demo", state.stress_frame_count);
                if width >= 1240.0 && ui
                    .add(compact_button(&stress_label, stress_active, ACCENT_CUDA))
                    .on_hover_text("Generate VRAM-resident synthetic supercell sequence to test 2,000+ frame scrubbing")
                    .clicked()
                {
                    state.feed_mode = DataFeedMode::StressDemo;
                    commands.push(UiCommand::LoadStressFrames(state.stress_frame_count));
                }

                toolbar_divider(ui);

                if ui.add(compact_button("🌋 ArWen Sim", cctx.arwen_running, crate::theme::ACCENT_WARN_FFW))
                    .on_hover_text("Open ArWen simulation studio")
                    .clicked()
                {
                    state.arwen_modal_open = true;
                }

                Frame::new()
                    .fill(BG_CANVAS)
                    .corner_radius(6)
                    .inner_margin(2)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 1.0;
                        for (mode, label) in [
                            (ViewMode::Map2D, "2D"),
                            (ViewMode::Volume3D, "3D"),
                            (ViewMode::Split2D3D, "2D+3D"),
                        ] {
                            if ui.add(compact_button(label, state.view_mode == mode, ACCENT_CYAN))
                                .on_hover_text("Cycle views (3)").clicked()
                            {
                                state.view_mode = mode;
                            }
                        }
                    });

                if ui.add(compact_button("✂ RHI", state.rhi_open, ACCENT_CYAN))
                    .on_hover_text("Vertical cross-section · Press X and drag on the map")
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

                // ── Center-Right: Pane layout switcher (1 | 2 | 4) + Ruler toggle ─────
                Frame::new()
                    .fill(BG_CANVAS)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(2))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for &layout in PaneLayout::ALL {
                            let selected = state.layout == layout;
                            let code = match layout {
                                PaneLayout::Single => "1",
                                PaneLayout::Dual => "2",
                                PaneLayout::Quad => "4",
                            };
                            let btn = egui::Button::new(
                                RichText::new(code)
                                    .font(FontId::new(11.5, FontFamily::Monospace))
                                    .strong()
                                    .color(if selected { ACCENT_CYAN } else { TEXT_MUTED }),
                            )
                            .fill(if selected { BG_ACTIVE } else { Color32::TRANSPARENT })
                            .stroke(if selected {
                                Stroke::new(1.0, ACCENT_CYAN)
                            } else {
                                Stroke::NONE
                            })
                            .corner_radius(CornerRadius::same(4))
                            .min_size(vec2(22.0, 20.0));

                            if ui
                                .add(btn)
                                .on_hover_text(format!("{} Pane View", layout.label()))
                                .clicked()
                            {
                                state.layout = layout;
                                state.active_pane =
                                    state.active_pane.min(layout.pane_count().saturating_sub(1));
                            }
                        }
                    });

                let ruler_btn = compact_button("📏", state.ruler.active, ACCENT_CYAN);
                if ui
                    .add(ruler_btn)
                    .on_hover_text("Great-circle distance & bearing measurement ruler")
                    .clicked()
                {
                    state.toggle_ruler();
                }

                // ── Right: Drawer Toggle + VRAM Pill + HERO CUDA PTX TOGGLE ───────────
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    // Rightmost: collapsible right drawer toggle
                    if ui
                        .add(compact_button("☰", state.show_right_drawer, ACCENT_CYAN))
                        .on_hover_text("Toggle Inspector & Controls Drawer")
                        .clicked()
                    {
                        state.show_right_drawer = !state.show_right_drawer;
                    }

                    // Compact VRAM ring pill when CUDA is available
                    if cctx.telemetry.cuda_available && ui.available_width() >= 365.0 {
                        let used_gb = cctx.telemetry.vram_ring_used_mb / 1024.0;
                        let total_gb = (cctx.telemetry.vram_total_mb as f64) / 1024.0;
                        let vram_label = format!(
                            "VRAM {used_gb:.1}/{total_gb:.0} GB · {} sw",
                            format_thousands(cctx.telemetry.vram_resident_sweeps as u64)
                        );
                        Frame::new()
                            .fill(Color32::from_rgb(0x10, 0x1E, 0x16))
                            .stroke(Stroke::new(
                                1.0,
                                Color32::from_rgba_unmultiplied(0x76, 0xB9, 0x00, 95),
                            ))
                            .corner_radius(CornerRadius::same(11))
                            .inner_margin(Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(vram_label)
                                        .font(FontId::new(11.0, FontFamily::Monospace))
                                        .color(Color32::from_rgb(0xB8, 0xE6, 0x7A)),
                                );
                            });
                    }

                    // HERO CUDA PTX vs CPU RAYON LIVE A/B TOGGLE PILL
                    draw_cuda_hero_toggle(ui, state, cctx.telemetry);
                });
            });
        });
}

fn draw_brand_mark(ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let (dot_rect, _) = ui.allocate_exact_size(vec2(10.0, 14.0), Sense::hover());
        let center = dot_rect.center();
        let painter = ui.painter();
        painter.circle_stroke(
            center,
            4.2,
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 140)),
        );
        painter.circle_filled(center, 2.0, ACCENT_CYAN);
        ui.add_space(4.0);
        ui.label(
            RichText::new("VIBE")
                .font(FontId::new(12.5, FontFamily::Proportional))
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.label(
            RichText::new("RADAR")
                .font(FontId::new(12.5, FontFamily::Proportional))
                .strong()
                .color(ACCENT_CYAN),
        );
        ui.label(
            RichText::new("IO")
                .font(FontId::new(12.5, FontFamily::Proportional))
                .strong()
                .color(ACCENT_CUDA),
        );
    });
}

fn draw_cuda_hero_toggle(ui: &mut Ui, state: &mut UiState, telemetry: &BackendTelemetry) {
    let ms = telemetry.last_render_us / 1000.0;
    let using_cuda = state.render_mode == RenderMode::CudaPtx && telemetry.cuda_available;

    let (label, fill, border, fg, tooltip) = if using_cuda {
        (
            format!("⚡ CUDA PTX · {ms:.2} ms"),
            Color32::from_rgb(0x14, 0x2B, 0x0C),
            Stroke::new(1.4, ACCENT_CUDA),
            ACCENT_CUDA,
            format!(
                "Active: {} (sm_{}{}) — Click to switch live to CPU Rayon for A/B comparison",
                telemetry.cuda_device_name,
                telemetry.cuda_compute_cap.0,
                telemetry.cuda_compute_cap.1
            ),
        )
    } else if telemetry.cuda_available {
        (
            format!("CPU Rayon · {ms:.2} ms"),
            BG_SURFACE,
            Stroke::new(1.2, ACCENT_CYAN),
            ACCENT_CYAN,
            format!(
                "Active: Multi-threaded CPU Rayon — Click to switch live to ⚡ CUDA PTX ({})",
                telemetry.cuda_device_name
            ),
        )
    } else {
        (
            format!("CPU Rayon · {ms:.2} ms"),
            BG_SURFACE,
            Stroke::new(1.0, BORDER_SUBTLE),
            TEXT_MUTED,
            "CUDA PTX unavailable on this system — running multi-threaded CPU Rayon".to_owned(),
        )
    };

    let btn = egui::Button::new(
        RichText::new(label)
            .font(FontId::new(11.5, FontFamily::Monospace))
            .strong()
            .color(fg),
    )
    .fill(fill)
    .stroke(border)
    .corner_radius(CornerRadius::same(12))
    .min_size(vec2(0.0, 25.0));

    let resp = ui.add(btn).on_hover_text(tooltip);
    if resp.clicked() && telemetry.cuda_available {
        state.render_mode = match state.render_mode {
            RenderMode::CudaPtx => RenderMode::CpuRayon,
            RenderMode::CpuRayon => RenderMode::CudaPtx,
        };
    }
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
        .inner_margin(Margin::symmetric(10, 5));

    Panel::bottom("recast_bottom_transport")
        .frame(panel_frame)
        .show_inside(ui, |ui| {
            if !state.status_banner.is_empty() {
                ui.add(
                    egui::Label::new(
                        RichText::new(&state.status_banner)
                            .small()
                            .color(TEXT_MUTED),
                    )
                    .truncate(),
                )
                .on_hover_text(&state.status_banner);
            }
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
                            .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xFF, 0x2E, 0x4C, 120)))
                            .corner_radius(CornerRadius::same(5))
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
                ui.spacing_mut().item_spacing.x = 5.0;
                let has_frames = cctx.frame_count > 0;
                let last_idx = cctx.frame_count.saturating_sub(1);

                // First frame
                if ui
                    .add_enabled(has_frames, transport_icon_btn("⏮", false))
                    .on_hover_text("Jump to First Frame")
                    .clicked()
                {
                    state.playing = false;
                    state.current_frame_idx = 0;
                    commands.push(UiCommand::JumpToFrame(0));
                }

                // Step previous
                if ui
                    .add_enabled(has_frames, transport_icon_btn("◀", false))
                    .on_hover_text("Previous Frame (Left Arrow)")
                    .clicked()
                {
                    state.playing = false;
                    state.step_prev(cctx.frame_count);
                    commands.push(UiCommand::JumpToFrame(state.current_frame_idx));
                }

                // Play / Pause
                let play_glyph = if state.playing { "⏸" } else { "▶" };
                let play_btn = egui::Button::new(
                    RichText::new(play_glyph)
                        .font(FontId::new(13.0, FontFamily::Proportional))
                        .strong()
                        .color(if state.playing { ACCENT_CYAN } else { TEXT_PRIMARY }),
                )
                .fill(if state.playing { BG_ACTIVE } else { BG_SURFACE })
                .stroke(Stroke::new(
                    1.1,
                    if state.playing { ACCENT_CYAN } else { BORDER_SUBTLE },
                ))
                .corner_radius(CornerRadius::same(6))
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
                    .add_enabled(has_frames, transport_icon_btn("▶", false))
                    .on_hover_text("Next Frame (Right Arrow)")
                    .clicked()
                {
                    state.playing = false;
                    state.step_next(cctx.frame_count);
                    commands.push(UiCommand::JumpToFrame(state.current_frame_idx));
                }

                // Last frame
                if ui
                    .add_enabled(has_frames, transport_icon_btn("⏭", false))
                    .on_hover_text("Jump to Latest Frame")
                    .clicked()
                {
                    state.playing = false;
                    state.current_frame_idx = last_idx;
                    commands.push(UiCommand::JumpToFrame(last_idx));
                }

                // Loop / Rock mode toggle
                let is_rock = state.loop_mode == LoopMode::Rock;
                let mode_text = if is_rock { "⇄ Rock" } else { "⟳ Loop" };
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

                // Format right-side metadata strings so we can reserve exact width for the slider
                let frame_idx_label = if has_frames {
                    format!(
                        "{} / {}",
                        format_thousands((state.current_frame_idx.min(last_idx) + 1) as u64),
                        format_thousands(cctx.frame_count as u64)
                    )
                } else {
                    "0 / 0".to_owned()
                };

                let utc_label = match cctx.frame {
                    Some(f) => f.timestamp_utc.format("%Y-%m-%d %H:%M:%S UTC").to_string(),
                    None => "---- -- -- --:--:-- UTC".to_owned(),
                };

                let source_badge = cctx
                    .frame
                    .map(|f| truncate_badge(&f.source_label, 12))
                    .unwrap_or_else(|| state.feed_mode.label().to_owned());

                // Reserve space for: index (~82) + utc (~168) + badge (~76) + FPS controls (~150) + gaps
                let right_reserved = 485.0;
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
                ui.label(
                    RichText::new(frame_idx_label)
                        .font(FontId::new(11.5, FontFamily::Monospace))
                        .strong()
                        .color(ACCENT_CYAN),
                );

                toolbar_divider(ui);

                // Exact UTC timestamp
                ui.label(
                    RichText::new(utc_label)
                        .font(FontId::new(11.5, FontFamily::Monospace))
                        .color(TEXT_PRIMARY),
                );

                // Compact source badge
                let (src_bg, src_fg) = source_badge_colors(&source_badge, state.feed_mode);
                pill_badge(ui, &source_badge, src_bg, src_fg);

                toolbar_divider(ui);

                // FPS drag value + quick presets (10 / 30 / 60)
                ui.add(
                    egui::DragValue::new(&mut state.playback_fps)
                        .range(1.0..=120.0)
                        .speed(0.5)
                        .fixed_decimals(0)
                        .suffix(" fps"),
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
                    .corner_radius(CornerRadius::same(4))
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
        .inner_margin(Margin::symmetric(8, 6));

    Panel::right("recast_right_drawer")
        .frame(panel_frame)
        .resizable(false)
        .exact_size(272.0)
        .show_inside(ui, |ui| {
            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 5.0;

                    if ui
                        .add_enabled(
                            cctx.frame.is_some(),
                            compact_button("💾 Export Scan (.nc)", false, ACCENT_CYAN),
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

                    ui.add_space(6.0);
                });
        });
}

fn draw_products_section(ui: &mut Ui, state: &mut UiState) {
    ui.horizontal(|ui| {
        section_header(ui, "PRODUCTS");
        let pane_count = state.layout.pane_count();
        if pane_count > 1 {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for idx in (0..pane_count).rev() {
                    let active = state.active_pane == idx;
                    let btn = egui::Button::new(
                        RichText::new(format!("P{}", idx + 1))
                            .font(FontId::new(10.0, FontFamily::Monospace))
                            .strong()
                            .color(if active { ACCENT_CYAN } else { TEXT_MUTED }),
                    )
                    .fill(if active { BG_ACTIVE } else { BG_SURFACE })
                    .stroke(Stroke::new(
                        1.0,
                        if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                    ))
                    .corner_radius(CornerRadius::same(4))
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
        let col_w = ((ui.available_width() - 6.0) * 0.5).max(80.0);

        egui::Grid::new("drawer_products_grid")
            .num_columns(2)
            .spacing(vec2(6.0, 5.0))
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
                        .color(if selected { ACCENT_CYAN } else { TEXT_PRIMARY }),
                    )
                    .fill(if selected { BG_ACTIVE } else { BG_CANVAS })
                    .stroke(Stroke::new(
                        if selected { 1.2 } else { 1.0 },
                        if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
                    ))
                    .corner_radius(CornerRadius::same(5))
                    .min_size(vec2(col_w, 24.0));

                    if ui
                        .add(btn)
                        .on_hover_text(product.display_name())
                        .clicked()
                    {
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
    section_header(ui, "ELEVATION TILT");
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
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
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
                .corner_radius(CornerRadius::same(10))
                .min_size(vec2(42.0, 21.0));

                if ui.add(btn).clicked() {
                    state.target_tilt_deg = tilt;
                }
            }
        });
    });
}

fn draw_rendering_section(ui: &mut Ui, state: &mut UiState) {
    section_header(ui, "RENDERING & PROCESSING");
    card_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 6.0;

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
                    .corner_radius(CornerRadius::same(5))
                    .min_size(vec2(half_w, 22.0)),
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
                    .corner_radius(CornerRadius::same(5))
                    .min_size(vec2(half_w, 22.0)),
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
    section_header(ui, "MAP & OVERLAYS");
    card_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 5.0;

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
            .spacing(vec2(8.0, 3.0))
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
                let label = if busy { "…" } else if error.is_some() { "⚠ ⟳" } else { "⟳" };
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
                let refresh_lbl = if cctx.alerts_updating { "…" } else { "⟳" };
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
                        .corner_radius(CornerRadius::same(4))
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
    section_header(ui, "CUDA PTX ENGINE & FRAME RING");
    card_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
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

        let render_str = format!("{:.0} µs ({:.2} ms)", t.last_render_us, t.last_render_us / 1000.0);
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
            .corner_radius(CornerRadius::same(5))
            .min_size(vec2(half_w + 18.0, 22.0));

            if ui
                .add_enabled(t.cuda_available && cctx.frame_count > 0, preload_btn)
                .on_hover_text("Upload all frames in the RAM ring into GPU VRAM for zero-copy scrubbing")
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
            .corner_radius(CornerRadius::same(5))
            .min_size(vec2((half_w - 18.0).max(62.0), 22.0));

            if ui
                .add_enabled(t.cuda_available, clear_btn)
                .on_hover_text("Evict all cached sweeps from the GPU VRAM ring")
                .clicked()
            {
                commands.push(UiCommand::ClearVramCache);
            }
        });

        ui.separator();

        // Stress Count selector (500 / 1000 / 2000 / 4000) + Generate button
        ui.label(
            RichText::new("Stress Frame Ring")
                .font(FontId::new(10.5, FontFamily::Proportional))
                .color(TEXT_MUTED),
        );
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for &count in STRESS_PRESETS {
                let selected = state.stress_frame_count == count;
                let btn = egui::Button::new(
                    RichText::new(count.to_string())
                        .font(FontId::new(10.5, FontFamily::Monospace))
                        .strong()
                        .color(if selected { ACCENT_CYAN } else { TEXT_MUTED }),
                )
                .fill(if selected { BG_ACTIVE } else { BG_CANVAS })
                .stroke(Stroke::new(
                    1.0,
                    if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
                ))
                .corner_radius(CornerRadius::same(4))
                .min_size(vec2(38.0, 21.0));
                if ui.add(btn).clicked() {
                    state.stress_frame_count = count;
                }
            }

            let gen_btn = egui::Button::new(
                RichText::new("Generate")
                    .font(FontId::new(10.5, FontFamily::Proportional))
                    .strong()
                    .color(ACCENT_CUDA),
            )
            .fill(Color32::from_rgb(0x13, 0x26, 0x0E))
            .stroke(Stroke::new(1.0, ACCENT_CUDA))
            .corner_radius(CornerRadius::same(5))
            .min_size(vec2(ui.available_width().max(56.0), 21.0));

            if ui
                .add(gen_btn)
                .on_hover_text("Generate synthetic supercell radar frames into the ring")
                .clicked()
            {
                state.feed_mode = DataFeedMode::StressDemo;
                commands.push(UiCommand::LoadStressFrames(state.stress_frame_count));
            }
        });
    });
}

fn draw_local_folder_section(ui: &mut Ui, state: &mut UiState, commands: &mut Vec<UiCommand>) {
    section_header(ui, "LOCAL FOLDER LOADER");
    card_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 5.0;
        let edit_resp = ui.add(
            TextEdit::singleline(&mut state.local_path_input)
                .desired_width(f32::INFINITY)
                .hint_text("Path to NEXRAD Level II folder...")
                .font(FontId::new(11.0, FontFamily::Monospace)),
        );

        let load_enabled = !state.local_path_input.trim().is_empty();
        let enter_pressed =
            edit_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

        let load_btn = egui::Button::new(
            RichText::new("Load Folder")
                .font(FontId::new(11.5, FontFamily::Proportional))
                .strong()
                .color(if load_enabled { ACCENT_CYAN } else { TEXT_MUTED }),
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
        .corner_radius(CornerRadius::same(5))
        .min_size(vec2(ui.available_width(), 23.0));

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
        Stroke::new(1.1, accent)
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
    .corner_radius(CornerRadius::same(6))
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
    .corner_radius(CornerRadius::same(5))
    .min_size(vec2(26.0, 24.0))
}

fn format_site_pill(site_id: &str) -> String {
    if let Some(site) = find_site(site_id) {
        let short_name = truncate_badge(&site.name, 20);
        format!("📡 {} · {}  (Ctrl+K)", site.code, short_name)
    } else {
        format!("📡 {}  (Ctrl+K)", site_id.to_ascii_uppercase())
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
    if mode == DataFeedMode::ArwenSim {
        (BG_ACTIVE, crate::theme::ACCENT_WARN_FFW)
    } else if upper.contains("LIVE") || mode == DataFeedMode::Live {
        (Color32::from_rgb(0x33, 0x13, 0x18), ACCENT_LIVE)
    } else if upper.contains("STRESS") || upper.contains("SYNTH") || mode == DataFeedMode::StressDemo
    {
        (Color32::from_rgb(0x13, 0x26, 0x0E), ACCENT_CUDA)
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
        if i > 0 && (len - i) % 3 == 0 {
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

    #[test]
    fn helpers_format_cleanly() {
        assert_eq!(format_thousands(0), "0");
        assert_eq!(format_thousands(999), "999");
        assert_eq!(format_thousands(2000), "2,000");
        assert_eq!(format_thousands(1_234_567), "1,234,567");
        assert_eq!(compact_gpu_name("NVIDIA GeForce RTX 3080"), "RTX 3080");
        assert!(format_site_pill("KTLX").contains("KTLX"));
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
        let mut state = UiState::default();
        state.layout = PaneLayout::Quad;
        state.loop_mode = LoopMode::Rock;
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
                mping: &rs_map::MpingManager::new(),
            };
            draw_top_bar(ui, &mut state, &mut cctx, &mut cmds);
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

        let out2 = ctx.run_ui(raw_input, |ui| {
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
                mping: &rs_map::MpingManager::new(),
            };
            draw_top_bar(ui, &mut state, &mut cctx, &mut cmds);
            draw_bottom_transport(ui, &mut state, &cctx, &mut cmds);
            draw_right_drawer(ui, &mut state, &mut cctx, &mut cmds);
        });
        assert!(!out2.shapes.is_empty());
    }
}
