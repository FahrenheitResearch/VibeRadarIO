//! Centered workstation sheets for help, site selection, archive playback and NWS alerts.

use chrono::{NaiveDate, NaiveTime, Utc};
use egui::{
    Align, Align2, Color32, FontId, Id, Key, Layout, Margin, Rect, RichText, ScrollArea, Sense,
    Stroke, TextEdit, Ui, pos2, vec2,
};
use rs_ingest::{HISTORIC_STORM_PRESETS, SiteInfo, SiteNetwork, all_radar_sites, search_sites};
use rs_map::{AlertKind, WeatherAlert};

use crate::state::{ArchiveModalState, DataFeedMode, UiCommand, UiState};
use crate::theme::{
    ACCENT_CYAN, ACCENT_EMERALD, ACCENT_VIOLET, ACCENT_WARN_SMW, ACCENT_WARN_SVR, ACCENT_WARN_TOR,
    BG_ACTIVE, BG_FAINT, BG_HOVER, GLASS_BASE, GLASS_RIM, GLASS_SPECULAR, RADIUS_CARD, RADIUS_CHIP,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, card_frame, glass_pill_frame, glass_window_frame,
    mono_readout, pill_badge,
};
use crate::ui_kit::{
    badge_pill, glass_frame, pill_button, section_eyebrow, segmented_control, telemetry_chip,
};

const SHORTCUTS: &[(&str, &str)] = &[
    ("Ctrl+K", "Universal Command Palette"),
    ("Ctrl+P", "Export a branded high-DPI PNG snapshot"),
    ("S", "SHARPpyRS Sounding & Hodograph (RAOB or WRF)"),
    ("B", "Barnes Surface Mesoanalysis (ASOS/METAR)"),
    ("F", "Launch 7s FlashDA + 4DEnVar Nowcast"),
    ("D", "Toggle FlashDA telemetry and 4DEnVar diagnostics"),
    ("A", "ArWen & FlashDA Mission Control"),
    ("M", "SOTA Mesoanalysis Floating Dock"),
    ("C", "OBS | SIM Split & Swipe Compare"),
    ("I", "Toggle Floating Cursor Telemetry Probe"),
    ("T", "Toggle Storm Forecast Cones & Mesoscale Boundaries"),
    ("3", "3D Volumetric Storm View"),
    ("X", "RHI Cross-Section"),
    ("R", "Distance Ruler"),
    ("Tab", "Inspector Sheet"),
    ("Space", "Play/Pause"),
];

const NAVIGATION: &[(&str, &str)] = &[
    ("Left / Right", "Previous / next frame"),
    ("Up / Down", "Higher / lower tilt"),
    ("1 / 2 / 4", "Single / Dual / Quad"),
    ("Shift+C", "Recenter on site"),
    ("Home", "Reset zoom"),
    ("G", "Switch CPU / CUDA"),
    ("F1", "Keyboard shortcuts"),
    ("Esc", "Dismiss or cancel"),
];

const MAP_GESTURES: &[(&str, &str)] = &[
    (
        "Hover pane",
        "Synced crosshairs in Dual, Quad and side-by-side Compare",
    ),
    ("Click", "Fly to a storm with its Active Threat pill"),
    ("Right-Click", "Open a 5-min meteogram at the cursor"),
];

/// Use a single modal layer for both the dim and the sheet so clicks cannot reach the map.
fn sheet(ctx: &egui::Context, id: Id, width: f32, contents: impl FnOnce(&mut Ui)) -> bool {
    let screen = ctx.content_rect();
    let frame = glass_window_frame()
        .corner_radius(14.0)
        .stroke(Stroke::new(1.0 / ctx.pixels_per_point(), GLASS_SPECULAR))
        .inner_margin(18);
    egui::Modal::new(id)
        .backdrop_color(Color32::from_black_alpha(105))
        .frame(frame)
        .show(ctx, |ui| {
            ui.set_width(width.min((screen.width() - 60.0).max(1.0)));
            ui.set_max_height((screen.height() - 60.0).max(1.0));
            // Long warning text and case summaries must reflow inside their columns.
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
            ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
            contents(ui);
        })
        .should_close()
}

fn sheet_header(ui: &mut Ui, title: &str, focus_close: bool, detail: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).size(19.0).strong().color(TEXT_PRIMARY));
        detail(ui);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let close = pill_button(ui, "Close", false, ACCENT_CYAN).on_hover_text("Close (Esc)");
            if focus_close {
                close.request_focus();
            }
            if close.clicked() {
                ui.close();
            }
        });
    });
}

fn shortcut_rows(ui: &mut Ui, title: &str, shortcuts: &[(&str, &str)]) {
    // Leave room for the last glyph to overhang its advance in Segoe UI Variable.
    ui.label(
        RichText::new(title.to_uppercase())
            .size(10.0)
            .extra_letter_spacing(1.4)
            .color(TEXT_MUTED),
    );
    ui.spacing_mut().item_spacing.y = 4.0;
    let font = FontId::monospace(11.5);
    let cap_size = shortcuts.iter().fold(vec2(90.0, 21.0), |size, &(key, _)| {
        let text = ui
            .painter()
            .layout_no_wrap(key.into(), font.clone(), ACCENT_CYAN);
        size.max(text.size() + vec2(12.0, 4.0))
    });
    for &(key, action) in shortcuts {
        // Stack the description when the remaining column would split words.
        let layout = if ui.available_width() < cap_size.x + 135.0 {
            Layout::top_down(Align::Min)
        } else {
            Layout::left_to_right(Align::Center)
        };
        ui.allocate_ui_with_layout(vec2(ui.available_width(), cap_size.y), layout, |ui| {
            let (cap, _) = ui.allocate_exact_size(cap_size, Sense::hover());
            ui.painter().rect(
                cap,
                RADIUS_CHIP,
                BG_ACTIVE,
                Stroke::new(1.0, GLASS_RIM),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                cap.center(),
                Align2::CENTER_CENTER,
                key,
                font.clone(),
                ACCENT_CYAN,
            );
            ui.add(egui::Label::new(RichText::new(action).size(13.0).color(TEXT_PRIMARY)).wrap());
        });
    }
}

fn navigation_rows(ui: &mut Ui) {
    shortcut_rows(ui, "Navigation & display", NAVIGATION);
    ui.add_space(10.0);
    shortcut_rows(ui, "Map gestures", MAP_GESTURES);
}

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
        || state.command_palette.open
        || state.site_picker.open
        || state.archive_modal.open
        || state.arwen_modal_open
        || state.selected_alert_id.is_some()
    {
        ctx.data_mut(|d| d.remove::<bool>(id));
        return;
    }

    let closed = sheet(ctx, id, 790.0, |ui| {
        let version = |ui: &mut Ui| {
            pill_badge(
                ui,
                concat!("v", env!("CARGO_PKG_VERSION")),
                BG_ACTIVE,
                ACCENT_CYAN,
            );
        };
        if ui.available_width() >= 250.0 {
            sheet_header(ui, "VibeRadarIO", !was_open, version);
        } else {
            sheet_header(ui, "VibeRadarIO", !was_open, |_| {});
            version(ui);
        }
        ui.label(RichText::new("Radar analysis and nowcasting workstation").color(TEXT_SECONDARY));
        ScrollArea::vertical()
            .max_height(ui.available_height())
            .show(ui, |ui| {
                let width = ui.available_width();
                if width >= 700.0 {
                    let card = card_frame().inner_margin(10);
                    let side_width = 288.0;
                    let main_width = width
                        - side_width
                        - card.total_margin().sum().x
                        - ui.spacing().item_spacing.x;
                    ui.horizontal_top(|ui| {
                        ui.vertical(|ui| {
                            ui.set_width(main_width);
                            shortcut_rows(ui, "Keyboard shortcuts", SHORTCUTS);
                        });
                        card.show(ui, |ui| {
                            ui.vertical(|ui| {
                                ui.set_width(side_width);
                                navigation_rows(ui);
                            });
                        });
                    });
                } else {
                    shortcut_rows(ui, "Keyboard shortcuts", SHORTCUTS);
                    ui.add_space(8.0);
                    navigation_rows(ui);
                }
            });
    });
    ctx.data_mut(|d| d.insert_temp(id, !closed));
}

/// The site button opens this picker. Ctrl+K is owned by the universal palette.
pub fn draw_site_picker_modal(
    ctx: &egui::Context,
    state: &mut UiState,
    commands: &mut Vec<UiCommand>,
) {
    draw_about_modal(ctx, state);
    let id = Id::new("recast_site_picker_modal");
    let focus_flag = id.with("was_open");
    if !state.site_picker.open || ctx.input(|i| i.key_pressed(Key::Escape)) {
        state.site_picker.open = false;
        ctx.data_mut(|d| d.remove::<bool>(focus_flag));
        return;
    }
    let was_open = ctx.data(|d| d.get_temp::<bool>(focus_flag).unwrap_or(false));
    let all_sites = all_radar_sites();
    let mut selected_site_id = None;
    let closed = sheet(ctx, id, 660.0, |ui| {
        sheet_header(ui, "Select radar site", false, |ui| {
            if ui.available_width() >= 195.0 {
                telemetry_chip(ui, "Sites", &all_sites.len().to_string(), ACCENT_CYAN);
            }
        });
        let picker = &mut state.site_picker;
        let search = ui.add(
            TextEdit::singleline(&mut picker.query)
                .desired_width(f32::INFINITY)
                .hint_text("Search by radar code, city or country")
                .font(FontId::proportional(14.0))
                .margin(Margin::symmetric(12, 9)),
        );
        if !was_open {
            search.request_focus();
        }

        let compact = ui.available_width() < 540.0;
        let names = if compact {
            ["All", "WSR-88D", "TDWR", "Intl"]
        } else {
            ["All", "WSR-88D", "TDWR", "International"]
        };
        let tabs = [0, 1, 2, 3].map(|network| {
            let name = names[network as usize];
            let count = all_sites
                .iter()
                .filter(|s| matches_network_filter(s, network))
                .count();
            (
                network,
                if compact {
                    name.to_owned()
                } else {
                    format!("{name} ({count})")
                },
            )
        });
        segmented_control(
            ui,
            "networks",
            &tabs.each_ref().map(|(id, label)| (*id, label.as_str())),
            &mut picker.filter_network,
            ACCENT_CYAN,
        );

        let ranked = if picker.query.trim().is_empty() {
            all_sites.iter().collect()
        } else {
            search_sites(&picker.query, all_sites.len())
        };
        let filtered: Vec<_> = ranked
            .into_iter()
            .filter(|site| matches_network_filter(site, picker.filter_network))
            .collect();
        if !state.command_palette.open
            && ui.input(|i| i.key_pressed(Key::Enter))
            && let Some(first) = filtered.first()
        {
            selected_site_id = Some(first.id.clone());
        }

        ui.horizontal(|ui| {
            ui.label(mono_readout(
                format!("{} matches", filtered.len()),
                TEXT_SECONDARY,
            ));
            if !filtered.is_empty() && ui.available_width() > 200.0 {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new("Enter selects the first match")
                            .small()
                            .color(TEXT_MUTED),
                    );
                });
            }
        });
        card_frame().fill(BG_FAINT).inner_margin(5).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let (head, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 26.0), Sense::hover());
            let columns = SiteColumns::new(head);
            for (x, align, label) in [
                (Some(head.left() + 10.0), Align2::LEFT_CENTER, "SITE"),
                (Some(columns.location), Align2::LEFT_CENTER, "LOCATION"),
                (columns.network, Align2::LEFT_CENTER, "NETWORK"),
                (columns.coords, Align2::RIGHT_CENTER, "LAT / LON"),
            ] {
                if let Some(x) = x {
                    ui.painter().text(
                        pos2(x, head.center().y),
                        align,
                        label,
                        FontId::proportional(10.5),
                        TEXT_MUTED,
                    );
                }
            }
            let height = (ctx.content_rect().height() - 245.0).clamp(32.0, 352.0);
            if filtered.is_empty() {
                ui.allocate_ui_with_layout(
                    vec2(head.width(), height),
                    Layout::centered_and_justified(egui::Direction::TopDown),
                    |ui| {
                        ui.label(
                            RichText::new("No matches. Try a different code or network.")
                                .color(TEXT_SECONDARY),
                        );
                    },
                );
                return;
            }
            ScrollArea::vertical()
                .id_salt("site_picker_scroll")
                .max_height(height)
                .min_scrolled_height(0.0)
                .auto_shrink([false, false])
                .show_rows(ui, 32.0, filtered.len(), |ui, range| {
                    for idx in range {
                        let site = filtered[idx];
                        if draw_site_row(
                            ui,
                            site,
                            &columns,
                            site.id.eq_ignore_ascii_case(&state.current_site_id),
                        ) {
                            selected_site_id = Some(site.id.clone());
                        }
                    }
                });
        });
    });
    state.site_picker.open = !closed && selected_site_id.is_none();
    ctx.data_mut(|d| d.insert_temp(focus_flag, state.site_picker.open));
    if let Some(id) = selected_site_id {
        state.current_site_id = id.clone();
        commands.push(UiCommand::SelectSite(id));
    }
}

// Keep the fixed header and virtualized rows aligned as optional columns collapse.
struct SiteColumns {
    location: f32,
    network: Option<f32>,
    coords: Option<f32>,
}

impl SiteColumns {
    fn new(row: Rect) -> Self {
        let coords = (row.width() >= 510.0).then_some(row.right() - 14.0);
        Self {
            location: row.left() + 80.0,
            network: (row.width() >= 335.0)
                .then_some(coords.map_or(row.right() - 112.0, |x| x - 246.0)),
            coords,
        }
    }
}

fn draw_site_row(ui: &mut Ui, site: &SiteInfo, columns: &SiteColumns, current: bool) -> bool {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 32.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if current || response.hovered() || response.has_focus() {
            let (fill, rim) = if current {
                (BG_ACTIVE, ACCENT_CYAN.gamma_multiply(0.6))
            } else {
                (BG_HOVER, GLASS_RIM)
            };
            p.rect(
                rect,
                RADIUS_CHIP,
                fill,
                Stroke::new(1.0, rim),
                egui::StrokeKind::Inside,
            );
        }
        let cy = rect.center().y;
        p.text(
            pos2(rect.left() + 10.0, cy),
            Align2::LEFT_CENTER,
            &site.code,
            FontId::monospace(13.0),
            if current { ACCENT_CYAN } else { TEXT_PRIMARY },
        );
        let name = if site.country.eq_ignore_ascii_case("United States") {
            site.name.clone()
        } else {
            format!("{} · {}", site.name, site.country)
        };
        let width = (columns.network.unwrap_or(rect.right()) - columns.location - 10.0).max(1.0);
        let mut job = egui::text::LayoutJob::simple_singleline(
            name,
            FontId::proportional(13.0),
            TEXT_PRIMARY,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(width);
        let galley = p.layout_job(job);
        p.galley(
            pos2(columns.location, cy - galley.size().y * 0.5),
            galley,
            TEXT_PRIMARY,
        );
        if let Some(x) = columns.network {
            let accent = match site.network {
                SiteNetwork::Wsr88d => ACCENT_CYAN,
                SiteNetwork::Tdwr => ACCENT_WARN_SVR,
                SiteNetwork::Research => ACCENT_VIOLET,
                SiteNetwork::International { .. } => ACCENT_EMERALD,
            };
            badge_pill(
                p,
                pos2(x, cy),
                &truncate_str(site.network.label(), 12),
                accent,
            );
        }
        if let Some(x) = columns.coords {
            p.text(
                pos2(x, cy),
                Align2::RIGHT_CENTER,
                format_lat_lon(site.lat, site.lon),
                FontId::monospace(11.5),
                TEXT_SECONDARY,
            );
        }
    }
    response
        .on_hover_ui(|ui| {
            ui.label(format!("{} · {}", site.name, site.country));
            ui.label(format_lat_lon(site.lat, site.lon));
        })
        .clicked()
}

/// Load a curated outbreak or a custom AWS Level II time window.
pub fn draw_archive_modal(ctx: &egui::Context, state: &mut UiState, commands: &mut Vec<UiCommand>) {
    if !state.archive_modal.open || ctx.input(|i| i.key_pressed(Key::Escape)) {
        state.archive_modal.open = false;
        return;
    }
    let mut launch = false;
    let closed = sheet(ctx, Id::new("recast_archive_modal"), 760.0, |ui| {
        sheet_header(ui, "Historical archive", false, |ui| {
            if ui.available_width() > 245.0 {
                pill_badge(ui, "AWS · NEXRAD Level II", BG_ACTIVE, ACCENT_CYAN);
            }
        });
        let height = ctx.content_rect().height();
        ScrollArea::vertical()
            .id_salt("archive_body")
            .max_height((height - 105.0).max(64.0))
            .show(ui, |ui| {
                section_eyebrow(ui, "Historical outbreaks");
                ScrollArea::vertical()
                    .id_salt("archive_presets_scroll")
                    .max_height((height - 360.0).clamp(160.0, 360.0))
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let count = if ui.available_width() >= 620.0 { 2 } else { 1 };
                        for (row, chunk) in HISTORIC_STORM_PRESETS.chunks(count).enumerate() {
                            ui.columns(count, |columns| {
                                for (column, ui) in columns.iter_mut().take(chunk.len()).enumerate()
                                {
                                    let idx = row * count + column;
                                    launch |= preset_card(ui, state, idx);
                                }
                            });
                        }
                    });
                section_eyebrow(ui, "Custom time window · UTC");
                launch |= archive_form(ui, &mut state.archive_modal);
            });
    });

    if launch {
        let form = &state.archive_modal;
        state.current_site_id = form.site_input.trim().to_ascii_uppercase();
        commands.push(UiCommand::FetchArchiveWindow {
            site_id: state.current_site_id.clone(),
            date_ymd: form.date_input.trim().to_owned(),
            start_hhmm: form.start_hhmm.trim().to_owned(),
            end_hhmm: form.end_hhmm.trim().to_owned(),
            max_frames: form.max_frames.clamp(1, 4000),
        });
        state.feed_mode = DataFeedMode::Archive;
    }
    state.archive_modal.open = !(launch || closed);
}

fn preset_card(ui: &mut Ui, state: &mut UiState, idx: usize) -> bool {
    // The background fills the form. Child buttons keep their own click targets.
    let card = egui::UiBuilder::new()
        .id_salt(("preset", idx))
        .sense(Sense::click());
    ui.scope_builder(card, |ui| preset_card_contents(ui, state, idx))
        .inner
}

fn preset_card_contents(ui: &mut Ui, state: &mut UiState, idx: usize) -> bool {
    let preset = &HISTORIC_STORM_PRESETS[idx];
    let response = ui
        .response()
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if response.clicked() {
        apply_preset_to_modal(state, idx);
    }
    let selected = state.archive_modal.selected_preset == Some(idx);
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            selected,
            preset.name,
        )
    });
    let highlighted = response.contains_pointer() || response.has_focus();
    let pixel = ui.painter().pixels_per_point().recip();
    let rim = if selected {
        ACCENT_CYAN
    } else if highlighted {
        ACCENT_CYAN.gamma_multiply(0.65)
    } else {
        GLASS_RIM
    };
    let mut card = glass_frame(RADIUS_CARD, false)
        .inner_margin(12)
        .stroke(Stroke::new(pixel, rim));
    if highlighted {
        card = card.fill(BG_HOVER);
    } else if selected {
        card = card.fill(BG_ACTIVE);
    }
    let result = card.show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.style_mut().interaction.selectable_labels = false;
        ui.spacing_mut().item_spacing.y = 6.0;
        // The metadata line already carries the date.
        let title = preset
            .name
            .rsplit_once(" (")
            .filter(|(_, suffix)| suffix.strip_suffix(')') == Some(preset.date_ymd))
            .map_or(preset.name, |(name, _)| name);
        ui.label(RichText::new(title).strong().size(14.0).color(TEXT_PRIMARY));
        ui.horizontal_wrapped(|ui| {
            pill_badge(ui, preset.site_id, BG_FAINT, ACCENT_CYAN);
            ui.label(mono_readout(
                format!(
                    "{}  {}–{} UTC",
                    preset.date_ymd, preset.start_utc, preset.end_utc
                ),
                TEXT_SECONDARY,
            ));
        });
        ui.label(
            RichText::new(preset.description)
                .size(12.5)
                .color(TEXT_SECONDARY),
        );
        ui.horizontal(|ui| {
            if pill_button(ui, "Fill form", selected, ACCENT_CYAN).clicked() {
                apply_preset_to_modal(state, idx);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let load = pill_button(ui, "Load case", true, ACCENT_CYAN).clicked();
                if load {
                    apply_preset_to_modal(state, idx);
                }
                load
            })
            .inner
        })
        .inner
    });
    let rect = result.response.rect;
    if rect.width() > 2.0 * RADIUS_CARD {
        ui.painter().hline(
            rect.left() + RADIUS_CARD..=rect.right() - RADIUS_CARD,
            rect.top() + 0.5 * pixel,
            Stroke::new(
                pixel,
                if highlighted || selected {
                    ACCENT_CYAN
                } else {
                    GLASS_SPECULAR
                },
            ),
        );
    }
    result.inner
}

fn archive_form(ui: &mut Ui, form: &mut ArchiveModalState) -> bool {
    card_frame()
        .inner_margin(12)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                for (name, text, hint, width) in [
                    ("Site", &mut form.site_input, "KTLX", 72.0),
                    ("Date", &mut form.date_input, "YYYY-MM-DD", 108.0),
                    ("Start", &mut form.start_hhmm, "HH:MM", 70.0),
                    ("End", &mut form.end_hhmm, "HH:MM", 70.0),
                ] {
                    ui.allocate_ui(vec2(width + 55.0, 26.0), |ui| {
                        ui.label(RichText::new(name).color(TEXT_SECONDARY));
                        ui.add(
                            TextEdit::singleline(text)
                                .desired_width(width)
                                .hint_text(hint)
                                .margin(Margin::symmetric(7, 5))
                                .font(FontId::monospace(12.5)),
                        );
                    });
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Max frames").color(TEXT_SECONDARY));
                ui.allocate_ui(vec2(178.0, 30.0), |ui| {
                    segmented_control(
                        ui,
                        "frames",
                        &[(20, "20"), (60, "60"), (120, "120"), (240, "240")],
                        &mut form.max_frames,
                        ACCENT_CYAN,
                    );
                });
                ui.add(
                    egui::DragValue::new(&mut form.max_frames)
                        .range(1..=4000)
                        .speed(5.0)
                        .suffix(" fr"),
                );
            });
            let validation = validate_archive_inputs(
                &form.site_input,
                &form.date_input,
                &form.start_hhmm,
                &form.end_hhmm,
            );
            match validation {
                Err(error) => ui.label(RichText::new(error).color(ACCENT_WARN_TOR)),
                Ok(()) => ui.label(
                    RichText::new(
                        "Ready to stream Level II scans from AWS using 32 parallel downloads.",
                    )
                    .size(12.0)
                    .color(TEXT_SECONDARY),
                ),
            };
            ui.allocate_ui_with_layout(
                vec2(ui.available_width(), 24.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    let valid = validation.is_ok();
                    let load = ui
                        .add_enabled_ui(valid, |ui| {
                            pill_button(ui, "Load archive", valid, ACCENT_CYAN)
                        })
                        .inner
                        .clicked();
                    if pill_button(ui, "Cancel", false, ACCENT_CYAN).clicked() {
                        ui.close();
                    }
                    load
                },
            )
            .inner
        })
        .inner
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

/// Show the selected NWS bulletin, keeping even long area descriptions scrollable.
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
    let accent = alert_accent_color(alert.kind);
    let closed = sheet(ctx, Id::new("recast_alert_inspector_modal"), 600.0, |ui| {
        sheet_header(ui, "Alert inspector", false, |_| {});
        alert_header(ui, alert, accent);
        ScrollArea::vertical()
            .id_salt(("alert_bulletin_scroll", selected_id))
            .max_height((ctx.content_rect().height() - 235.0).clamp(60.0, 435.0))
            .show(ui, |ui| {
                if !alert.headline.trim().is_empty() {
                    ui.label(
                        RichText::new(&alert.headline)
                            .size(14.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                }
                if !alert.area_desc.trim().is_empty() {
                    section_eyebrow(ui, "Affected areas");
                    ui.label(
                        RichText::new(&alert.area_desc)
                            .size(13.0)
                            .color(TEXT_SECONDARY),
                    );
                }
                section_eyebrow(ui, "NWS warning bulletin");
                card_frame().fill(BG_FAINT).inner_margin(12).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let body = if alert.description.trim().is_empty() {
                        "No additional bulletin text provided by NWS."
                    } else {
                        alert.description.trim()
                    };
                    ui.label(
                        RichText::new(body)
                            .font(FontId::monospace(12.5))
                            .color(TEXT_PRIMARY),
                    );
                });
            });
        ui.horizontal(|ui| {
            telemetry_chip(ui, "Polygons", &alert.polygons.len().to_string(), accent);
            ui.add(egui::Label::new(mono_readout(&alert.id, TEXT_MUTED).size(11.0)).truncate())
                .on_hover_text(&alert.id);
        });
    });
    if closed {
        state.selected_alert_id = None;
    }
}

fn alert_header(ui: &mut Ui, alert: &WeatherAlert, accent: Color32) {
    let pixel = ui.painter().pixels_per_point().recip();
    let header = glass_frame(RADIUS_CARD, true)
        .fill(GLASS_BASE.blend(accent.gamma_multiply_u8(36)))
        .stroke(Stroke::new(pixel, accent.gamma_multiply(0.55)))
        .shadow(egui::Shadow {
            offset: [0, 0],
            blur: 16,
            spread: 1,
            color: accent.gamma_multiply_u8(34),
        })
        .inner_margin(Margin::symmetric(16, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let title = match alert.event.trim() {
                "" => "Weather alert",
                event => event,
            };
            let title = RichText::new(title).size(16.0).strong().color(TEXT_PRIMARY);
            let Some(expires) = alert.expires_utc else {
                ui.label(title);
                return;
            };
            let now = Utc::now();
            if expires > now {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs(1));
            }
            let badge = |ui: &mut Ui| {
                glass_pill_frame()
                    .fill(BG_FAINT)
                    .stroke(Stroke::new(pixel, accent.gamma_multiply(0.45)))
                    .show(ui, |ui| {
                        ui.label(
                            mono_readout(format_expiration_countdown(expires, now), accent)
                                .strong(),
                        );
                    });
            };
            if ui.available_width() < 480.0 {
                ui.label(title);
                badge(ui);
            } else {
                // Reserve the badge first so long event names wrap independently.
                ui.allocate_ui_with_layout(
                    vec2(ui.available_width(), 24.0),
                    Layout::right_to_left(Align::Center),
                    |ui| {
                        badge(ui);
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.label(title);
                        });
                    },
                );
            }
        });
    let rect = header.response.rect;
    ui.painter().vline(
        rect.left() + 7.0,
        rect.top() + 12.0..=rect.bottom() - 12.0,
        Stroke::new(3.0, accent),
    );
}

fn matches_network_filter(site: &SiteInfo, filter: u8) -> bool {
    match filter {
        1 => matches!(site.network, SiteNetwork::Wsr88d | SiteNetwork::Research),
        2 => site.network == SiteNetwork::Tdwr,
        3 => matches!(site.network, SiteNetwork::International { .. }),
        _ => true,
    }
}

fn alert_accent_color(kind: AlertKind) -> Color32 {
    match kind {
        AlertKind::TornadoWarning => ACCENT_WARN_TOR,
        AlertKind::SevereThunderstormWarning => ACCENT_WARN_SVR,
        AlertKind::FlashFloodWarning => ACCENT_EMERALD,
        AlertKind::SpecialMarineWarning => ACCENT_WARN_SMW,
        other => {
            let [r, g, b, _] = other.stroke_rgba();
            Color32::from_rgb(r, g, b)
        }
    }
}

fn format_expiration_countdown(
    expires: chrono::DateTime<Utc>,
    now: chrono::DateTime<Utc>,
) -> String {
    let utc = expires.format("%H:%M UTC");
    if expires <= now {
        return format!("Expired · {utc}");
    }
    // Round up so a live warning never displays zero seconds remaining.
    let delta = expires - now;
    let secs = delta.num_seconds() + i64::from(delta.subsec_nanos() > 0);
    format!(
        "Expires in {:02}:{:02}:{:02} · {utc}",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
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
    use egui::Pos2;

    #[test]
    fn archive_validation_and_helpers_handle_edge_cases() {
        assert!(validate_archive_inputs("KTLX", "2013-05-20", "19:45", "21:00").is_ok());
        assert!(validate_archive_inputs("", "2013-05-20", "19:45", "21:00").is_err());
        assert!(validate_archive_inputs("KTLX", "bad-date", "19:45", "21:00").is_err());
        assert!(validate_archive_inputs("KTLX", "2013-05-20", "21:00", "19:45").is_err());
        assert_eq!(format_lat_lon(35.3331, -97.2778), "35.33°N, 97.28°W");
    }

    #[test]
    fn countdown_is_tabular_and_stays_live_until_expiration() {
        let expires = "2026-05-20T21:00:00Z"
            .parse::<chrono::DateTime<Utc>>()
            .unwrap();
        let remaining = |delta| format_expiration_countdown(expires, expires - delta);
        assert_eq!(
            remaining(chrono::Duration::seconds(3723)),
            "Expires in 01:02:03 · 21:00 UTC"
        );
        assert_eq!(
            remaining(chrono::Duration::milliseconds(1)),
            "Expires in 00:00:01 · 21:00 UTC"
        );
        assert_eq!(remaining(chrono::Duration::zero()), "Expired · 21:00 UTC");
    }

    #[test]
    fn alert_header_keeps_the_countdown_clear_of_the_title() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let alert = WeatherAlert {
            id: "test".into(),
            kind: AlertKind::SevereThunderstormWarning,
            event: "Severe Thunderstorm Warning".into(),
            headline: String::new(),
            area_desc: String::new(),
            description: String::new(),
            expires_utc: Some(Utc::now() + chrono::Duration::minutes(15)),
            polygons: vec![],
            bbox: (0.0, 0.0, 0.0, 0.0),
        };
        for width in [320.0, 600.0] {
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                ui.set_width(width);
                alert_header(ui, &alert, alert_accent_color(alert.kind));
                assert!(ui.min_rect().height() < 100.0);
            });
            let bounds = |prefix: &str| {
                output
                    .shapes
                    .iter()
                    .find_map(|shape| {
                        if let egui::Shape::Text(text) = &shape.shape
                            && text.galley.text().starts_with(prefix)
                        {
                            return Some(text.visual_bounding_rect());
                        }
                        None
                    })
                    .unwrap()
            };
            let title = bounds(&alert.event);
            let badge = bounds("Expires in");
            assert!(badge.right() <= width);
            assert!(!title.intersects(badge));
        }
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
        for &(key, action) in SHORTCUTS.iter().chain(NAVIGATION).chain(MAP_GESTURES) {
            assert!(labels.iter().any(|s| s == key), "{key}");
            assert!(labels.iter().any(|s| s == action), "{action}");
        }
        assert!(frame(Some(Key::Escape)).is_empty());
        assert!(!state.site_picker.open);
        assert!(commands.is_empty());
    }

    #[test]
    fn f1_text_fits_stacked_and_two_column_layouts() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let state = UiState::default();
        let id = Id::new("viberadario_about");
        ctx.data_mut(|d| d.insert_temp(id, true));
        // Use a tall viewport to inspect every row, including those normally below the fold.
        for width in [260.0, 320.0, 760.0, 860.0] {
            let screen = Rect::from_min_size(Pos2::ZERO, vec2(width, 2100.0));
            let frame = || {
                ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| draw_about_modal(ui.ctx(), &state),
                )
            };
            frame();
            frame();
            let output = frame();
            let sheet = ctx.memory(|m| m.area_rect(id)).unwrap();
            assert!(screen.contains_rect(sheet), "{width}: {sheet:?}");
            let mut labels = Vec::new();
            for shape in &output.shapes {
                let egui::Shape::Text(text) = &shape.shape else {
                    continue;
                };
                let label = text.galley.text();
                let rect = text.visual_bounding_rect();
                assert!(!text.galley.elided, "{width}: {label}");
                assert!(
                    shape.clip_rect.contains_rect(rect) && sheet.contains_rect(rect),
                    "{width}: {label} {rect:?} outside {:?} or {sheet:?}",
                    shape.clip_rect
                );
                for &(other, bounds) in &labels {
                    assert!(
                        !rect.intersects(bounds),
                        "{width}: {label} overlaps {other}"
                    );
                }
                labels.push((label, rect));
            }
            for &(key, action) in SHORTCUTS.iter().chain(NAVIGATION).chain(MAP_GESTURES) {
                for expected in [key, action] {
                    assert!(
                        labels.iter().any(|&(s, _)| s == expected),
                        "{width}: missing {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn archive_sheet_loads_the_selected_case_and_preserves_frame_limit() {
        let ctx = egui::Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut state = UiState::default();
        state.archive_modal.open = true;
        state.archive_modal.max_frames = 120;
        let mut commands = Vec::new();
        let mut frame = |events| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
                time: Some(ctx.input(|i| i.time) + 0.25),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| {
                draw_archive_modal(ui.ctx(), &mut state, &mut commands)
            })
        };
        frame(vec![]);
        let output = frame(vec![]);
        let button = |name: &str| {
            output.shapes.iter().find_map(|shape| {
                if let egui::Shape::Text(text) = &shape.shape
                    && text.galley.text() == name
                {
                    let rect = text.visual_bounding_rect();
                    if shape.clip_rect.contains_rect(rect) {
                        return Some(rect.center());
                    }
                }
                None
            })
        };
        assert!(button("Load archive").is_some());
        let click = |pos| {
            let mut events = vec![egui::Event::PointerMoved(pos)];
            for pressed in [true, false] {
                events.push(egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            events
        };
        let second = &HISTORIC_STORM_PRESETS[1];
        let pos = button(second.description).expect("visible second card");
        let hovered = frame(vec![egui::Event::PointerMoved(pos)]);
        assert_eq!(
            hovered.platform_output.cursor_icon,
            egui::CursorIcon::PointingHand
        );
        let filled = frame(click(pos));
        assert!(filled.shapes.iter().any(|shape| matches!(&shape.shape,
            egui::Shape::Text(t) if t.galley.text() == second.date_ymd)));
        frame(click(button("Load case").expect("visible preset")));
        let first = &HISTORIC_STORM_PRESETS[0];
        assert!(!state.archive_modal.open);
        assert_eq!(state.current_site_id, first.site_id);
        assert!(
            matches!(&commands[..], [UiCommand::FetchArchiveWindow { site_id, date_ymd, start_hhmm, end_hhmm, max_frames: 120 }]
            if site_id == first.site_id && date_ymd == first.date_ymd && start_hhmm == first.start_utc && end_hhmm == first.end_utc)
        );
    }

    #[test]
    fn site_picker_handles_empty_and_long_queries_across_minimize() {
        let ctx = egui::Context::default();
        let mut state = UiState::default();
        state.site_picker.open = true;
        let mut commands = Vec::new();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(900.0, 700.0));
        for query in [String::new(), "İ".repeat(4096)] {
            state.site_picker.query.clone_from(&query);
            for rect in [screen, Rect::ZERO, screen] {
                let input = egui::RawInput {
                    screen_rect: Some(rect),
                    ..Default::default()
                };
                let _ = ctx.run_ui(input, |ui| {
                    draw_site_picker_modal(ui.ctx(), &mut state, &mut commands);
                });
                assert!(state.site_picker.open);
                assert_eq!(state.site_picker.query, query);
                assert!(commands.is_empty());
            }
        }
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
