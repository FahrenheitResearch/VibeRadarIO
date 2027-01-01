//! Radar workstation modals:
//! - About and keyboard shortcuts (`F1`)
//! - Global 467-site radar picker (`Ctrl+K`)
//! - Historical AWS NEXRAD Level II archive & iconic severe storm presets bulk loader
//! - NWS active warning bulletin viewer

use chrono::{NaiveDate, NaiveTime, Utc};
use egui::{
    Align, Align2, Area, Color32, CornerRadius, FontFamily, FontId, Frame, Id, Key, Layout, Margin,
    Order, Pos2, RichText, ScrollArea, Sense, Stroke, TextEdit, Ui, Window, vec2,
};
use rs_ingest::{HISTORIC_STORM_PRESETS, SiteInfo, SiteNetwork, all_radar_sites, search_sites};
use rs_map::{AlertKind, WeatherAlert};

use crate::state::{DataFeedMode, UiCommand, UiState};
use crate::theme::{
    ACCENT_CUDA, ACCENT_CYAN, ACCENT_WARN_FFW, ACCENT_WARN_SMW, ACCENT_WARN_SVR, ACCENT_WARN_TOR,
    BG_ACTIVE, BG_CANVAS, BG_FAINT, BG_HOVER, BG_PANEL, BG_SURFACE, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, card_frame, draw_bevel_rect, mono_readout, pill_badge, section_header,
};

// Share column anchors between the fixed header and the virtualized rows.
const SITE_PAD: f32 = 10.0;
const LOCATION_LEFT: f32 = 78.0;
const NETWORK_RIGHT: f32 = 186.0;

const MAX_FRAME_PRESETS: &[usize] = &[20, 60, 120, 240];

const SHORTCUTS: &[(&str, &str)] = &[
    ("F", "Launch 7s FlashDA + 4DEnVar Nowcast"),
    ("B", "Live Keyless Barnes Surface Mesoanalysis"),
    ("C", "OBS | SIM Split/Swipe Compare"),
    ("A", "ArWen / FlashDA Studio"),
    ("M", "SOTA Mesoanalysis"),
    ("S", "Point Sounding Inspector"),
    ("R", "RHI Cross-Section"),
    ("3", "3D Volumetric View"),
    ("Ctrl+K", "Select Radar Site"),
];

fn draw_about_modal(ctx: &egui::Context, state: &UiState) {
    let id = Id::new("viberadario_about");
    let was_open = ctx.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    let toggle = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::F1));
    if !was_open && !toggle {
        return;
    }
    // The global shortcut handler may already have consumed Escape this frame.
    let escape = ctx.input(|i| {
        i.raw.events.iter().any(|event| {
            matches!(
                event,
                egui::Event::Key {
                    key: Key::Escape,
                    pressed: true,
                    ..
                }
            )
        })
    });
    if (was_open && toggle)
        || escape
        || state.site_picker.open
        || state.archive_modal.open
        || state.arwen_modal_open
        || state.selected_alert_id.is_some()
    {
        ctx.data_mut(|d| d.remove::<bool>(id));
        return;
    }

    let modal = egui::Modal::new(id)
        .frame(modal_window_frame())
        .show(ctx, |ui| {
            ui.set_width(410.0);
            ui.horizontal(|ui| {
                ui.label(
                    mono_readout("ABOUT  VibeRadarIO", TEXT_PRIMARY)
                        .size(14.0)
                        .strong(),
                );
                ui.label(mono_readout(
                    concat!("v", env!("CARGO_PKG_VERSION")),
                    ACCENT_CYAN,
                ));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let close = ui.add(close_icon_button()).on_hover_text("Close (Esc)");
                    if !was_open {
                        close.request_focus();
                    }
                    if close.clicked() {
                        ui.close();
                    }
                    ui.label(mono_readout("F1 / Esc", TEXT_MUTED));
                });
            });
            ui.label(mono_readout(
                "Radar analysis and nowcasting workstation",
                TEXT_MUTED,
            ));
            ui.add_space(6.0);
            let (header, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 23.0), Sense::hover());
            draw_bevel_rect(ui.painter(), header, BG_SURFACE, false);
            ui.painter().text(
                header.left_center() + vec2(8.0, 0.0),
                Align2::LEFT_CENTER,
                "KEYBOARD SHORTCUTS",
                FontId::monospace(12.0),
                ACCENT_CYAN,
            );
            let table = Frame::new().fill(BG_CANVAS).inner_margin(4).show(ui, |ui| {
                for (i, &(key, action)) in SHORTCUTS.iter().enumerate() {
                    let (row, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 25.0), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(
                        row,
                        0,
                        if i.is_multiple_of(2) {
                            BG_FAINT
                        } else {
                            BG_PANEL
                        },
                    );
                    let (cap, description) = row.split_left_right_at_x(row.left() + 62.0);
                    draw_bevel_rect(p, cap, BG_ACTIVE, false);
                    p.text(
                        cap.center(),
                        Align2::CENTER_CENTER,
                        key,
                        FontId::monospace(13.0),
                        ACCENT_CYAN,
                    );
                    p.text(
                        description.left_center() + vec2(10.0, 0.0),
                        Align2::LEFT_CENTER,
                        action,
                        FontId::monospace(12.0),
                        TEXT_PRIMARY,
                    );
                }
            });
            draw_bevel_rect(
                ui.painter(),
                table.response.rect,
                Color32::TRANSPARENT,
                true,
            );
        });
    draw_bevel_rect(
        &ctx.layer_painter(modal.response.layer_id),
        modal.response.rect,
        Color32::TRANSPARENT,
        false,
    );
    let open = !modal.should_close();
    ctx.data_mut(|d| d.insert_temp(id, open));
}

/// Render the centered floating global radar site search modal (`Ctrl+K` to open, `Esc` to close).
/// Searches all 467 WSR-88D, TDWR, Research, and International sites with network filter tabs.
pub fn draw_site_picker_modal(
    ctx: &egui::Context,
    state: &mut UiState,
    commands: &mut Vec<UiCommand>,
) {
    // Allow Ctrl+K / Cmd+K globally to open the site picker
    if ctx.input(|i| i.modifiers.command && i.key_pressed(Key::K)) {
        state.site_picker.open = true;
    }

    // This is the global modal entry point, called even when the picker is closed.
    draw_about_modal(ctx, state);

    let focus_flag_id = Id::new("recast_site_picker_was_open");
    let was_open = ctx.data_mut(|d| d.get_temp::<bool>(focus_flag_id).unwrap_or(false));

    if !state.site_picker.open {
        if was_open {
            ctx.data_mut(|d| d.insert_temp(focus_flag_id, false));
        }
        return;
    }

    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        state.site_picker.open = false;
        ctx.data_mut(|d| d.insert_temp(focus_flag_id, false));
        return;
    }

    let just_opened = !was_open;
    if just_opened {
        ctx.data_mut(|d| d.insert_temp(focus_flag_id, true));
    }

    // Dimmed click-outside backdrop
    if draw_modal_backdrop(ctx, "site_picker_backdrop") {
        state.site_picker.open = false;
        ctx.data_mut(|d| d.insert_temp(focus_flag_id, false));
        return;
    }

    let all_sites = all_radar_sites();
    let total_count = all_sites.len();
    let wsr_count = all_sites
        .iter()
        .filter(|s| matches!(s.network, SiteNetwork::Wsr88d | SiteNetwork::Research))
        .count();
    let tdwr_count = all_sites
        .iter()
        .filter(|s| s.network == SiteNetwork::Tdwr)
        .count();
    let intl_count = all_sites
        .iter()
        .filter(|s| matches!(s.network, SiteNetwork::International { .. }))
        .count();

    let mut close_requested = false;
    let mut selected_site_id: Option<String> = None;

    Window::new("recast_site_picker_modal")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, vec2(0.0, -16.0))
        .fixed_size(vec2(640.0, 520.0))
        .frame(modal_window_frame())
        .show(ctx, |ui| {
            // Header
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Select Radar Site")
                        .font(FontId::monospace(14.0))
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                pill_badge(
                    ui,
                    &format!("{total_count} Global Sites"),
                    BG_ACTIVE,
                    ACCENT_CYAN,
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(close_icon_button())
                        .on_hover_text("Close (Esc)")
                        .clicked()
                    {
                        close_requested = true;
                    }
                    ui.label(
                        RichText::new("Esc")
                            .font(FontId::new(10.5, FontFamily::Monospace))
                            .color(TEXT_MUTED),
                    );
                });
            });

            ui.add_space(6.0);

            // Auto-focused search input
            let search_resp = ui.add(
                TextEdit::singleline(&mut state.site_picker.query)
                    .desired_width(f32::INFINITY)
                    .hint_text("Search code (KTLX, TOKC, DEPRO), city, or country…")
                    .font(FontId::monospace(13.0))
                    .margin(Margin::symmetric(10, 7)),
            );
            if just_opened {
                search_resp.request_focus();
            }

            ui.add_space(6.0);

            // Network filter tabs: All | US WSR-88D | TDWR | International
            let tabs: [(u8, String); 4] = [
                (0, format!("All ({total_count})")),
                (1, format!("US WSR-88D ({wsr_count})")),
                (2, format!("TDWR ({tdwr_count})")),
                (3, format!("International ({intl_count})")),
            ];
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for (tab_id, label) in &tabs {
                    let active = state.site_picker.filter_network == *tab_id;
                    let btn = egui::Button::new(
                        RichText::new(label)
                            .font(FontId::monospace(11.5))
                            .strong()
                            .color(if active { ACCENT_CYAN } else { TEXT_PRIMARY }),
                    )
                    .fill(if active { BG_ACTIVE } else { BG_SURFACE })
                    .stroke(Stroke::new(
                        1.0,
                        if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                    ))
                    .corner_radius(CornerRadius::same(1))
                    .min_size(vec2(0.0, 24.0));
                    if ui.add(btn).clicked() {
                        state.site_picker.filter_network = *tab_id;
                    }
                }
            });

            // Build ranked & filtered site list
            let ranked: Vec<&'static SiteInfo> = if state.site_picker.query.trim().is_empty() {
                all_sites.iter().collect()
            } else {
                search_sites(&state.site_picker.query, total_count)
            };

            let filtered: Vec<&'static SiteInfo> = ranked
                .into_iter()
                .filter(|site| matches_network_filter(site, state.site_picker.filter_network))
                .collect();

            // Press Enter to immediately select the top-ranked site
            if ui.input(|i| i.key_pressed(Key::Enter))
                && let Some(first) = filtered.first()
            {
                selected_site_id = Some(first.id.clone());
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Showing {} matching sites", filtered.len()))
                        .font(FontId::new(10.5, FontFamily::Proportional))
                        .color(TEXT_MUTED),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("Click a site or press Enter to switch")
                            .font(FontId::new(10.5, FontFamily::Proportional))
                            .color(TEXT_MUTED),
                    );
                });
            });
            ui.add_space(3.0);

            // The heading stays fixed while the site rows scroll.
            let row_h = 26.0;
            let table = Frame::new()
                .fill(BG_CANVAS)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(2))
                .inner_margin(Margin::same(4))
                .show(ui, |ui| {
                    if filtered.is_empty() {
                        ui.vertical_centered(|ui| {
                            ui.add_space(40.0);
                            ui.label(
                                RichText::new("No matching radar sites found")
                                    .font(FontId::new(12.5, FontFamily::Proportional))
                                    .color(TEXT_MUTED),
                            );
                            ui.add_space(40.0);
                        });
                        return;
                    }

                    let (head, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
                    let painter = ui.painter();
                    draw_bevel_rect(painter, head, BG_SURFACE, false);
                    for (x, align, label) in [
                        (head.left() + SITE_PAD, Align2::LEFT_CENTER, "SITE"),
                        (head.left() + LOCATION_LEFT, Align2::LEFT_CENTER, "LOCATION"),
                        (
                            head.right() - NETWORK_RIGHT,
                            Align2::CENTER_CENTER,
                            "NETWORK",
                        ),
                        (head.right() - SITE_PAD, Align2::RIGHT_CENTER, "LAT / LON"),
                    ] {
                        painter.text(
                            egui::pos2(x, head.center().y),
                            align,
                            label,
                            FontId::monospace(11.0),
                            ACCENT_CYAN,
                        );
                    }
                    ScrollArea::vertical()
                        .id_salt("site_picker_scroll")
                        .max_height(333.0)
                        .auto_shrink([false, false])
                        .show_rows(ui, row_h, filtered.len(), |ui, row_range| {
                            for idx in row_range {
                                let site = filtered[idx];
                                let is_current =
                                    site.id.eq_ignore_ascii_case(&state.current_site_id);
                                if draw_site_row(ui, site, idx, row_h, is_current) {
                                    selected_site_id = Some(site.id.clone());
                                }
                            }
                        });
                });
            draw_bevel_rect(
                ui.painter(),
                table.response.rect,
                Color32::TRANSPARENT,
                true,
            );
        });

    if let Some(id) = selected_site_id {
        state.current_site_id = id.clone();
        state.site_picker.open = false;
        ctx.data_mut(|d| d.insert_temp(focus_flag_id, false));
        commands.push(UiCommand::SelectSite(id));
    } else if close_requested {
        state.site_picker.open = false;
        ctx.data_mut(|d| d.insert_temp(focus_flag_id, false));
    }
}

fn draw_site_row(ui: &mut Ui, site: &SiteInfo, idx: usize, row_h: f32, is_current: bool) -> bool {
    let desired_size = vec2(ui.available_width(), row_h);
    let (rect, response) = ui.allocate_exact_size(desired_size, Sense::click());

    if ui.is_rect_visible(rect) {
        let bg = if is_current {
            BG_ACTIVE
        } else if response.hovered() {
            BG_HOVER
        } else if idx % 2 == 1 {
            BG_FAINT
        } else {
            Color32::TRANSPARENT
        };

        let stroke = if is_current {
            Stroke::new(1.0, ACCENT_CYAN)
        } else if response.hovered() {
            Stroke::new(1.0, BORDER_SUBTLE)
        } else {
            Stroke::NONE
        };

        let painter = ui.painter();
        painter.rect(
            rect.shrink(1.0),
            CornerRadius::same(1),
            bg,
            stroke,
            egui::StrokeKind::Inside,
        );

        let cy = rect.center().y;
        // Code column
        painter.text(
            egui::pos2(rect.left() + SITE_PAD, cy),
            Align2::LEFT_CENTER,
            &site.code,
            FontId::new(12.5, FontFamily::Monospace),
            if is_current {
                ACCENT_CYAN
            } else {
                TEXT_PRIMARY
            },
        );

        // Name + Country
        let name_text = if site.country.eq_ignore_ascii_case("United States") {
            site.name.clone()
        } else {
            format!("{} · {}", site.name, site.country)
        };
        painter.text(
            egui::pos2(rect.left() + LOCATION_LEFT, cy),
            Align2::LEFT_CENTER,
            truncate_str(&name_text, 34),
            FontId::monospace(12.0),
            TEXT_PRIMARY,
        );

        // Network badge
        let (nbg, nfg) = network_badge_colors(&site.network);
        let badge_label = truncate_str(site.network.label(), 12);
        let badge_rect = egui::Rect::from_center_size(
            egui::pos2(rect.right() - NETWORK_RIGHT, cy),
            vec2(92.0, 18.0),
        );
        painter.rect(
            badge_rect,
            CornerRadius::same(1),
            nbg,
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );
        painter.text(
            badge_rect.center(),
            Align2::CENTER_CENTER,
            badge_label,
            FontId::monospace(11.0),
            nfg,
        );

        // Right-aligned coordinates
        let coords = format_lat_lon(site.lat, site.lon);
        painter.text(
            egui::pos2(rect.right() - SITE_PAD, cy),
            Align2::RIGHT_CENTER,
            coords,
            FontId::monospace(11.5),
            TEXT_PRIMARY,
        );
    }

    response.clicked()
}

/// Render the Historical AWS NEXRAD Level II Archive bulk loader modal with 1-click
/// iconic severe storm presets and custom 32-stream parallel S3 archive downloader.
pub fn draw_archive_modal(ctx: &egui::Context, state: &mut UiState, commands: &mut Vec<UiCommand>) {
    if !state.archive_modal.open {
        return;
    }

    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        state.archive_modal.open = false;
        return;
    }

    if draw_modal_backdrop(ctx, "archive_modal_backdrop") {
        state.archive_modal.open = false;
        return;
    }

    let mut close_requested = false;
    let mut launch_command: Option<UiCommand> = None;

    Window::new("recast_archive_modal")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, vec2(0.0, -10.0))
        .fixed_size(vec2(740.0, 580.0))
        .frame(modal_window_frame())
        .show(ctx, |ui| {
            // Header
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("AWS NEXRAD Level II Historical Archive")
                        .font(FontId::monospace(14.0))
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                pill_badge(
                    ui,
                    "unidata-nexrad-level2 · 32 Parallel Streams",
                    BG_ACTIVE,
                    ACCENT_CYAN,
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(close_icon_button())
                        .on_hover_text("Close (Esc)")
                        .clicked()
                    {
                        close_requested = true;
                    }
                });
            });

            ui.add_space(4.0);

            // ── Iconic Historic Severe Storm Presets ──────────────────────────────────
            section_header(ui, "ICONIC HISTORIC SEVERE STORM PRESETS (1-CLICK LOAD)");

            ScrollArea::vertical()
                .id_salt("archive_presets_scroll")
                .max_height(310.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let card_w = ((ui.available_width() - 10.0) * 0.5).max(260.0);
                    egui::Grid::new("historic_presets_grid")
                        .num_columns(2)
                        .spacing(vec2(8.0, 8.0))
                        .show(ui, |ui| {
                            for (idx, preset) in HISTORIC_STORM_PRESETS.iter().enumerate() {
                                let selected = state.archive_modal.selected_preset == Some(idx);
                                let border_col = if selected { ACCENT_CYAN } else { BORDER_SUBTLE };
                                let fill_col = if selected { BG_ACTIVE } else { BG_SURFACE };

                                let card = Frame::new()
                                    .fill(fill_col)
                                    .stroke(Stroke::new(1.0, border_col))
                                    .corner_radius(CornerRadius::same(2))
                                    .inner_margin(Margin::same(8))
                                    .show(ui, |ui| {
                                        ui.set_width(card_w - 18.0);
                                        ui.spacing_mut().item_spacing.y = 4.0;

                                        ui.label(
                                            RichText::new(preset.name)
                                                .font(FontId::monospace(12.0))
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        );

                                        ui.horizontal(|ui| {
                                            pill_badge(ui, preset.site_id, BG_ACTIVE, ACCENT_CYAN);
                                            ui.label(mono_readout(
                                                format!(
                                                    "{}  {}–{} UTC",
                                                    preset.date_ymd,
                                                    preset.start_utc,
                                                    preset.end_utc
                                                ),
                                                TEXT_PRIMARY,
                                            ));
                                        });

                                        ui.label(
                                            RichText::new(preset.description)
                                                .font(FontId::new(10.5, FontFamily::Proportional))
                                                .color(TEXT_MUTED),
                                        );

                                        ui.horizontal(|ui| {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Fill Form")
                                                            .font(FontId::monospace(11.0))
                                                            .color(TEXT_PRIMARY),
                                                    )
                                                    .fill(BG_CANVAS)
                                                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                                    .corner_radius(CornerRadius::same(1))
                                                    .min_size(vec2(66.0, 21.0)),
                                                )
                                                .clicked()
                                            {
                                                apply_preset_to_modal(state, idx);
                                            }

                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("Load Case")
                                                                    .font(FontId::monospace(11.0))
                                                                    .strong()
                                                                    .color(ACCENT_CUDA),
                                                            )
                                                            .fill(Color32::from_rgb(
                                                                0x13, 0x26, 0x0E,
                                                            ))
                                                            .stroke(Stroke::new(1.0, ACCENT_CUDA))
                                                            .corner_radius(CornerRadius::same(1))
                                                            .min_size(vec2(84.0, 21.0)),
                                                        )
                                                        .clicked()
                                                    {
                                                        apply_preset_to_modal(state, idx);
                                                        launch_command =
                                                            Some(UiCommand::FetchArchiveWindow {
                                                                site_id: preset.site_id.to_owned(),
                                                                date_ymd: preset
                                                                    .date_ymd
                                                                    .to_owned(),
                                                                start_hhmm: preset
                                                                    .start_utc
                                                                    .to_owned(),
                                                                end_hhmm: preset.end_utc.to_owned(),
                                                                max_frames: state
                                                                    .archive_modal
                                                                    .max_frames,
                                                            });
                                                    }
                                                },
                                            );
                                        });
                                    });

                                if !selected {
                                    draw_bevel_rect(
                                        ui.painter(),
                                        card.response.rect,
                                        Color32::TRANSPARENT,
                                        false,
                                    );
                                }

                                if idx % 2 == 1 {
                                    ui.end_row();
                                }
                            }
                        });
                });

            ui.add_space(6.0);

            // ── Custom AWS S3 Archive Downloader ──────────────────────────────────────
            section_header(ui, "CUSTOM AWS S3 ARCHIVE DOWNLOADER");
            let form = card_frame().show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 7.0;

                // Row 1: Site ID, Date, Start UTC, End UTC
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    ui.label(
                        RichText::new("Site")
                            .font(FontId::monospace(11.5))
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        TextEdit::singleline(&mut state.archive_modal.site_input)
                            .desired_width(68.0)
                            .hint_text("KTLX")
                            .font(FontId::monospace(12.0)),
                    );

                    ui.label(
                        RichText::new("Date (UTC)")
                            .font(FontId::monospace(11.5))
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        TextEdit::singleline(&mut state.archive_modal.date_input)
                            .desired_width(102.0)
                            .hint_text("YYYY-MM-DD")
                            .font(FontId::monospace(12.0)),
                    );

                    ui.label(
                        RichText::new("Start")
                            .font(FontId::monospace(11.5))
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        TextEdit::singleline(&mut state.archive_modal.start_hhmm)
                            .desired_width(62.0)
                            .hint_text("HH:MM")
                            .font(FontId::monospace(12.0)),
                    );

                    ui.label(
                        RichText::new("End")
                            .font(FontId::monospace(11.5))
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        TextEdit::singleline(&mut state.archive_modal.end_hhmm)
                            .desired_width(62.0)
                            .hint_text("HH:MM")
                            .font(FontId::monospace(12.0)),
                    );

                    ui.label(mono_readout("UTC", ACCENT_CYAN));
                });

                // Row 2: Max Frames presets (20 / 60 / 120 / 240)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(
                        RichText::new("Max Frames")
                            .font(FontId::monospace(11.5))
                            .color(TEXT_MUTED),
                    );

                    for &preset_n in MAX_FRAME_PRESETS {
                        let selected = state.archive_modal.max_frames == preset_n;
                        let btn = egui::Button::new(
                            RichText::new(preset_n.to_string())
                                .font(FontId::new(11.0, FontFamily::Monospace))
                                .strong()
                                .color(if selected { ACCENT_CYAN } else { TEXT_PRIMARY }),
                        )
                        .fill(if selected { BG_ACTIVE } else { BG_CANVAS })
                        .stroke(Stroke::new(
                            1.0,
                            if selected { ACCENT_CYAN } else { BORDER_SUBTLE },
                        ))
                        .corner_radius(CornerRadius::same(1))
                        .min_size(vec2(46.0, 22.0));

                        if ui.add(btn).clicked() {
                            state.archive_modal.max_frames = preset_n;
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add(
                            egui::DragValue::new(&mut state.archive_modal.max_frames)
                                .range(1..=4000)
                                .speed(5.0)
                                .suffix(" fr"),
                        );
                    });
                });

                // Inline validation + Primary download CTA
                let validation = validate_archive_inputs(
                    &state.archive_modal.site_input,
                    &state.archive_modal.date_input,
                    &state.archive_modal.start_hhmm,
                    &state.archive_modal.end_hhmm,
                );

                ui.horizontal(|ui| {
                    if let Err(err_msg) = &validation {
                        ui.label(
                            RichText::new(*err_msg)
                                .font(FontId::new(11.0, FontFamily::Proportional))
                                .color(ACCENT_WARN_TOR),
                        );
                    } else {
                        ui.label(
                            RichText::new("Ready — streams directly into RAM & VRAM frame ring")
                                .font(FontId::new(11.0, FontFamily::Proportional))
                                .color(TEXT_MUTED),
                        );
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let valid = validation.is_ok();
                        let dl_btn = egui::Button::new(
                            RichText::new("Load archive")
                                .font(FontId::monospace(12.0))
                                .strong()
                                .color(if valid { ACCENT_CYAN } else { TEXT_MUTED }),
                        )
                        .fill(if valid { BG_ACTIVE } else { BG_CANVAS })
                        .stroke(Stroke::new(
                            1.0,
                            if valid { ACCENT_CYAN } else { BORDER_SUBTLE },
                        ))
                        .corner_radius(CornerRadius::same(1))
                        .min_size(vec2(230.0, 28.0));

                        if ui.add_enabled(valid, dl_btn).clicked() {
                            launch_command = Some(UiCommand::FetchArchiveWindow {
                                site_id: state.archive_modal.site_input.trim().to_ascii_uppercase(),
                                date_ymd: state.archive_modal.date_input.trim().to_owned(),
                                start_hhmm: state.archive_modal.start_hhmm.trim().to_owned(),
                                end_hhmm: state.archive_modal.end_hhmm.trim().to_owned(),
                                max_frames: state.archive_modal.max_frames.clamp(1, 4000),
                            });
                        }

                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Cancel")
                                        .font(FontId::monospace(11.5))
                                        .color(TEXT_MUTED),
                                )
                                .fill(BG_CANVAS)
                                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                .corner_radius(CornerRadius::same(1))
                                .min_size(vec2(68.0, 28.0)),
                            )
                            .clicked()
                        {
                            close_requested = true;
                        }
                    });
                });
            });
            draw_bevel_rect(
                ui.painter(),
                form.response.rect,
                Color32::TRANSPARENT,
                false,
            );
        });

    if let Some(cmd) = launch_command {
        if let UiCommand::FetchArchiveWindow { ref site_id, .. } = cmd {
            state.current_site_id = site_id.clone();
        }
        state.feed_mode = DataFeedMode::Archive;
        state.archive_modal.open = false;
        commands.push(cmd);
    } else if close_requested {
        state.archive_modal.open = false;
    }
}

fn apply_preset_to_modal(state: &mut UiState, idx: usize) {
    let Some(preset) = HISTORIC_STORM_PRESETS.get(idx) else {
        return;
    };
    state.archive_modal.selected_preset = Some(idx);
    state.archive_modal.site_input = preset.site_id.to_owned();
    state.archive_modal.date_input = preset.date_ymd.to_owned();
    state.archive_modal.start_hhmm = preset.start_utc.to_owned();
    state.archive_modal.end_hhmm = preset.end_utc.to_owned();
    if preset.start_utc == "00:00" && preset.end_utc == "23:59" {
        state.archive_modal.max_frames = state.archive_modal.max_frames.max(500);
    }
}

/// Render the RadarScope-style NWS active weather warning bulletin popup when an alert is selected.
pub fn draw_alert_inspector_modal(
    ctx: &egui::Context,
    state: &mut UiState,
    alerts: &[WeatherAlert],
) {
    let Some(selected_id) = state.selected_alert_id.as_deref() else {
        return;
    };

    let Some(alert) = alerts.iter().find(|a| a.id == selected_id) else {
        state.selected_alert_id = None;
        return;
    };

    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        state.selected_alert_id = None;
        return;
    }

    if draw_modal_backdrop(ctx, "alert_inspector_backdrop") {
        state.selected_alert_id = None;
        return;
    }

    let accent = alert_accent_color(alert.kind);
    let banner_bg = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 34);
    let expiry_text = format_expiration_countdown(alert.expires_utc);
    let mut close_requested = false;

    Window::new("recast_alert_inspector_modal")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, vec2(0.0, -12.0))
        .fixed_size(vec2(580.0, 460.0))
        .frame(modal_window_frame())
        .show(ctx, |ui| {
            // Event color banner
            Frame::new()
                .fill(banner_bg)
                .stroke(Stroke::new(1.0, accent))
                .corner_radius(CornerRadius::same(2))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let event_title = if alert.event.trim().is_empty() {
                            "WEATHER ALERT".to_owned()
                        } else {
                            alert.event.to_ascii_uppercase()
                        };
                        ui.label(
                            RichText::new(event_title)
                                .font(FontId::new(14.5, FontFamily::Proportional))
                                .strong()
                                .color(accent),
                        );

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(close_icon_button())
                                .on_hover_text("Close (Esc)")
                                .clicked()
                            {
                                close_requested = true;
                            }
                            if !expiry_text.is_empty() {
                                pill_badge(
                                    ui,
                                    &expiry_text,
                                    Color32::from_rgba_unmultiplied(
                                        BG_CANVAS.r(),
                                        BG_CANVAS.g(),
                                        BG_CANVAS.b(),
                                        210,
                                    ),
                                    accent,
                                );
                            }
                        });
                    });
                });

            ui.add_space(8.0);

            // Headline
            if !alert.headline.trim().is_empty() {
                ui.label(
                    RichText::new(&alert.headline)
                        .font(FontId::new(13.0, FontFamily::Proportional))
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(4.0);
            }

            // Area description
            if !alert.area_desc.trim().is_empty() {
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(2))
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Areas: ")
                                    .font(FontId::new(11.0, FontFamily::Proportional))
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            ui.label(
                                RichText::new(&alert.area_desc)
                                    .font(FontId::new(11.0, FontFamily::Proportional))
                                    .color(TEXT_PRIMARY),
                            );
                        });
                    });
                ui.add_space(6.0);
            }

            // Scrollable full NWS warning bulletin text
            section_header(ui, "NWS WARNING BULLETIN");
            let bulletin = Frame::new()
                .fill(BG_CANVAS)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(2))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ScrollArea::vertical()
                        .id_salt("alert_bulletin_scroll")
                        .max_height(245.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let body = if alert.description.trim().is_empty() {
                                "No additional bulletin text provided by NWS."
                            } else {
                                alert.description.trim()
                            };
                            ui.label(
                                RichText::new(body)
                                    .font(FontId::new(11.5, FontFamily::Monospace))
                                    .color(TEXT_PRIMARY),
                            );
                        });
                });

            draw_bevel_rect(
                ui.painter(),
                bulletin.response.rect,
                Color32::TRANSPARENT,
                true,
            );
            ui.add_space(8.0);

            // Footer
            ui.horizontal(|ui| {
                let poly_info = format!(
                    "{} polygon{} · ID: {}",
                    alert.polygons.len(),
                    if alert.polygons.len() == 1 { "" } else { "s" },
                    truncate_str(&alert.id, 36)
                );
                ui.label(
                    RichText::new(poly_info)
                        .font(FontId::new(10.0, FontFamily::Monospace))
                        .color(TEXT_MUTED),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Close")
                                    .font(FontId::monospace(12.0))
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            )
                            .fill(BG_SURFACE)
                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(1))
                            .min_size(vec2(76.0, 26.0)),
                        )
                        .clicked()
                    {
                        close_requested = true;
                    }
                });
            });
        });

    if close_requested {
        state.selected_alert_id = None;
    }
}

// ── Shared modal helpers ──────────────────────────────────────────────────────────────────────

fn modal_window_frame() -> Frame {
    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::same(12))
}

fn close_icon_button() -> egui::Button<'static> {
    egui::Button::new(
        RichText::new("×")
            .font(FontId::monospace(12.0))
            .strong()
            .color(TEXT_MUTED),
    )
    .fill(BG_SURFACE)
    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
    .corner_radius(CornerRadius::same(1))
    .min_size(vec2(24.0, 22.0))
}

/// Draw a subtle full-viewport dimmed obsidian backdrop behind a foreground modal.
/// Returns `true` if the user clicked the backdrop outside the modal window.
fn draw_modal_backdrop(ctx: &egui::Context, id: &str) -> bool {
    let screen = ctx.content_rect();
    let mut clicked = false;
    Area::new(Id::new(id))
        .order(Order::Middle)
        .fixed_pos(Pos2::ZERO)
        .show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
            ui.painter()
                .rect_filled(rect, 0.0, Color32::from_black_alpha(135));
            clicked = resp.clicked();
        });
    clicked
}

fn matches_network_filter(site: &SiteInfo, filter: u8) -> bool {
    match filter {
        1 => matches!(site.network, SiteNetwork::Wsr88d | SiteNetwork::Research),
        2 => site.network == SiteNetwork::Tdwr,
        3 => matches!(site.network, SiteNetwork::International { .. }),
        _ => true,
    }
}

fn network_badge_colors(network: &SiteNetwork) -> (Color32, Color32) {
    match network {
        SiteNetwork::Wsr88d => (Color32::from_rgb(0x13, 0x2A, 0x3C), ACCENT_CYAN),
        SiteNetwork::Tdwr => (Color32::from_rgb(0x36, 0x27, 0x0C), ACCENT_WARN_SVR),
        SiteNetwork::Research => (
            Color32::from_rgb(0x22, 0x1D, 0x3E),
            Color32::from_rgb(0xA7, 0x8B, 0xFA),
        ),
        SiteNetwork::International { .. } => (Color32::from_rgb(0x13, 0x28, 0x16), ACCENT_CUDA),
    }
}

fn alert_accent_color(kind: AlertKind) -> Color32 {
    match kind {
        AlertKind::TornadoWarning => ACCENT_WARN_TOR,
        AlertKind::SevereThunderstormWarning => ACCENT_WARN_SVR,
        AlertKind::FlashFloodWarning => ACCENT_WARN_FFW,
        AlertKind::SpecialMarineWarning => ACCENT_WARN_SMW,
        other => {
            let [r, g, b, _] = other.stroke_rgba();
            Color32::from_rgb(r, g, b)
        }
    }
}

fn format_expiration_countdown(expires: Option<chrono::DateTime<Utc>>) -> String {
    let Some(exp) = expires else {
        return String::new();
    };
    let now = Utc::now();
    let delta = exp.signed_duration_since(now);
    let secs = delta.num_seconds();
    let utc_str = exp.format("%H:%M UTC");
    if secs <= 0 {
        let ago = (-secs) / 60;
        if ago < 60 {
            format!("Expired {ago}m ago · {utc_str}")
        } else {
            format!("Expired · {utc_str}")
        }
    } else {
        let hours = secs / 3600;
        let mins = (secs % 3600) / 60;
        let rem_s = secs % 60;
        if hours > 0 {
            format!("Expires in {hours}h {mins:02}m · {utc_str}")
        } else {
            format!("Expires in {mins}m {rem_s:02}s · {utc_str}")
        }
    }
}

fn validate_archive_inputs(
    site_id: &str,
    date_ymd: &str,
    start_hhmm: &str,
    end_hhmm: &str,
) -> Result<(), &'static str> {
    let site = site_id.trim();
    if site.len() < 3 || site.len() > 8 || !site.chars().all(|c| c.is_ascii_alphanumeric()) {
        return Err("Enter a valid 4-letter NEXRAD site ID (e.g. KTLX)");
    }
    if NaiveDate::parse_from_str(date_ymd.trim(), "%Y-%m-%d").is_err() {
        return Err("Date must be YYYY-MM-DD (e.g. 2013-05-20)");
    }
    let Some(start) = parse_hhmm(start_hhmm.trim()) else {
        return Err("Start UTC must be HH:MM (e.g. 19:45)");
    };
    let Some(end) = parse_hhmm(end_hhmm.trim()) else {
        return Err("End UTC must be HH:MM (e.g. 21:00)");
    };
    if end <= start {
        return Err("End UTC must be later than Start UTC");
    }
    Ok(())
}

fn parse_hhmm(text: &str) -> Option<NaiveTime> {
    NaiveTime::parse_from_str(text, "%H:%M:%S")
        .or_else(|_| NaiveTime::parse_from_str(text, "%H:%M"))
        .ok()
}

fn format_lat_lon(lat: f64, lon: f64) -> String {
    let ns = if lat >= 0.0 { 'N' } else { 'S' };
    let ew = if lon >= 0.0 { 'E' } else { 'W' };
    format!("{:.2}°{ns}, {:.2}°{ew}", lat.abs(), lon.abs())
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_validation_and_helpers_handle_edge_cases() {
        assert!(validate_archive_inputs("KTLX", "2013-05-20", "19:45", "21:00").is_ok());
        assert!(validate_archive_inputs("", "2013-05-20", "19:45", "21:00").is_err());
        assert!(validate_archive_inputs("KTLX", "bad-date", "19:45", "21:00").is_err());
        assert!(validate_archive_inputs("KTLX", "2013-05-20", "21:00", "19:45").is_err());
        assert_eq!(format_lat_lon(35.3331, -97.2778), "35.33°N, 97.28°W");

        let expired = format_expiration_countdown(Some(Utc::now() - chrono::Duration::minutes(5)));
        assert!(expired.contains("Expired"));
        let active = format_expiration_countdown(Some(Utc::now() + chrono::Duration::minutes(12)));
        assert!(active.contains("Expires in"));
    }

    #[test]
    fn f1_shows_version_and_shortcuts_until_escape() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut state = UiState::default();
        let mut commands = Vec::new();
        let mut frame = |key: Option<Key>| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
                time: Some(ctx.input(|i| i.time) + 0.5),
                events: key
                    .into_iter()
                    .map(|key| egui::Event::Key {
                        key,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    })
                    .collect(),
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                // Mirror the global handler, which processes Escape before the modals.
                ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape));
                draw_site_picker_modal(ui.ctx(), &mut state, &mut commands);
            });
            output
                .shapes
                .into_iter()
                .filter_map(|s| match s.shape {
                    egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert!(frame(None).is_empty());
        frame(Some(Key::F1));
        let labels = frame(None);
        assert!(
            labels
                .iter()
                .any(|s| s == concat!("v", env!("CARGO_PKG_VERSION")))
        );
        for &(key, action) in SHORTCUTS {
            assert!(labels.iter().any(|s| s == key), "{key}");
            assert!(labels.iter().any(|s| s == action), "{action}");
        }
        assert!(frame(Some(Key::Escape)).is_empty());
        assert!(!state.site_picker.open);
        assert!(commands.is_empty());
    }

    #[test]
    fn modals_render_edge_cases_and_shortcuts_cleanly() {
        let ctx = egui::Context::default();
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, vec2(1440.0, 900.0))),
            ..Default::default()
        };

        let mut state = UiState::default();
        state.site_picker.open = true;
        state.site_picker.query = "ZZZZZZ_NO_MATCH".to_owned();
        state.site_picker.filter_network = 3;
        state.archive_modal.open = true;
        state.archive_modal.date_input = "not-a-date".to_owned();
        state.selected_alert_id = Some("missing-id".to_owned());

        let mut cmds = Vec::new();
        let out = ctx.run_ui(raw_input, |ui| {
            draw_site_picker_modal(ui.ctx(), &mut state, &mut cmds);
            draw_archive_modal(ui.ctx(), &mut state, &mut cmds);
            draw_alert_inspector_modal(ui.ctx(), &mut state, &[]);
        });
        assert!(!out.shapes.is_empty());
        // Missing alert ID should auto-clear cleanly without panicking.
        assert!(state.selected_alert_id.is_none());
    }
}
