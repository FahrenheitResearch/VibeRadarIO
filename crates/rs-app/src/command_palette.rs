//! Ctrl+K navigation. The host dispatches the returned selection exactly once.

use std::sync::{Arc, OnceLock};

use egui::{
    Align, Align2, Color32, Context, FontId, Frame, Id, Key, Modal, Modifiers, Rect, RichText,
    ScrollArea, Sense, Stroke, TextEdit, Ui, pos2, vec2,
};
use rs_core::{MesoField, MesoPreset};
use rs_ingest::{SiteNetwork, all_radar_sites, sounding_obs::RAOB_STATIONS};

#[derive(Clone, Debug, Default)]
pub struct CommandPaletteState {
    pub open: bool,
    pub query: String,
    pub selected_idx: usize,
    pub focus_requested: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PaletteSelection {
    SelectSite(String),
    SelectMesoField(MesoField),
    ApplyMesoPreset(MesoPreset),
    FetchRaobStation(String),
    Action(PaletteQuickAction),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteQuickAction {
    LaunchFlashDa,
    OpenArwenStudio,
    RefreshBarnesSurface,
    ToggleCompare,
    OpenSharpPyRs,
    Toggle3D,
    StartRhi,
    SwitchLive,
    LoadMooreOutbreak,
    PurgeDiskCache,
    ToggleCursorProbe,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaletteEntry {
    pub title: &'static str,
    pub subtitle: String,
    pub shortcut: Option<&'static str>,
    pub selection: PaletteSelection,
}

impl PaletteEntry {
    pub fn category(&self) -> &'static str {
        match self.selection {
            PaletteSelection::Action(_) => "ACTION",
            PaletteSelection::SelectSite(_) => "RADAR",
            PaletteSelection::SelectMesoField(_) => "SOTA",
            PaletteSelection::ApplyMesoPreset(_) => "PRESET",
            PaletteSelection::FetchRaobStation(_) => "RAOB",
        }
    }
}

// SiteInfo contains country and city only. Index service areas as aliases, including
// both sides of the border for sites serving a city in another state.
// https://www.weather.gov/media/tg/wsr88d-radar-list.pdf
fn radar_region(id: &str) -> &'static str {
    match id {
        "AWPA2" | "HWPA2" | "OP5R" | "PABC" | "PACG" | "PAEC" | "PAHG" | "PAIH" | "PAKC"
        | "PAPD" | "TLKA2" => "AK Alaska",
        "KBMX" | "KEOX" | "KHTX" | "KMOB" | "KMXX" => "AL Alabama",
        "KLZK" | "KSRX" => "AR Arkansas",
        "KEMX" | "KFSX" | "KIWA" | "KYUX" | "TPHX" => "AZ Arizona",
        "KBBX" | "KBHX" | "KDAX" | "KEYX" | "KHNX" | "KMUX" | "KNKX" | "KSOX" | "KVBX" | "KVTX" => {
            "CA California"
        }
        "KFTG" | "KGJX" | "KPUX" | "TDEN" => "CO Colorado",
        "TDCA" => "DC District of Columbia",
        "KDOX" => "DE Delaware",
        "KAMX" | "KBYX" | "KEVX" | "KJAX" | "KMLB" | "KTBW" | "KTLH" | "TFLL" | "TMCO" | "TMIA"
        | "TPBI" | "TTPA" => "FL Florida",
        "GAWX" | "KFFC" | "KJGX" | "KVAX" | "TATL" => "GA Georgia",
        "PGUA" => "GU Guam",
        "PHKI" | "PHKM" | "PHMO" | "PHWA" => "HI Hawaii",
        "KDMX" | "KDVN" => "IA Iowa",
        "KCBX" | "KSFX" => "ID Idaho",
        "KILX" | "KLOT" | "TMDW" | "TORD" | "WILU" => "IL Illinois",
        "KIND" | "KIWX" | "KVWX" | "TIDS" => "IN Indiana",
        "KDDC" | "KGLD" | "KICT" | "KTWX" | "TICH" => "KS Kansas",
        "KHPX" | "KJKL" | "KLVX" | "KPAH" | "TCVG" | "TSDF" => "KY Kentucky",
        "KHDC" | "KLCH" | "KPOE" | "KSHV" | "KULM" | "TMSY" => "LA Louisiana",
        "KBOX" | "TBOS" => "MA Massachusetts",
        "FUSA" | "TADW" | "TBWI" => "MD Maryland",
        "KCBW" | "KGYX" => "ME Maine",
        "KAPX" | "KDTX" | "KGRR" | "KMQT" | "TDTW" => "MI Michigan",
        "KDLH" | "KMPX" | "TMSP" => "MN Minnesota",
        "KEAX" | "KLSX" | "KSGF" | "MZZU" | "TMCI" | "TSTL" => "MO Missouri",
        "KDGX" | "KGWX" => "MS Mississippi",
        "KBLX" | "KGGW" | "KMSX" | "KTFX" => "MT Montana",
        "KLTX" | "KMHX" | "KRAX" | "TCLT" | "TRDU" => "NC North Carolina",
        "K08D" | "KBIS" | "KBPP" | "KMBX" | "KMVX" | "KXWA" => "ND North Dakota",
        "KLNX" | "KOAX" | "KUEX" => "NE Nebraska",
        "TEWR" => "NJ New Jersey",
        "KABX" | "KFDX" | "KHDX" => "NM New Mexico",
        "KESX" | "KLRX" | "KRGX" | "TLAS" => "NV Nevada",
        "KBGM" | "KBUF" | "KENX" | "KOKX" | "KTYX" | "TJFK" => "NY New York",
        "KCLE" | "KILN" | "TCMH" | "TDAY" | "TLVE" => "OH Ohio",
        "DAN1" | "DOP1" | "FOP1" | "KCRI" | "KFDR" | "KINX" | "KTLX" | "KVNX" | "NOP3" | "NOP4"
        | "ROCO2" | "ROP3" | "ROP4" | "TOKC" | "TTUL" => "OK Oklahoma",
        "KMAX" | "KPDT" | "KRTX" => "OR Oregon",
        "KCCX" | "KPBZ" | "TPHL" | "TPIT" => "PA Pennsylvania",
        "TJUA" | "TSJU" => "PR Puerto Rico",
        "KCAE" | "KCLX" | "KGSP" => "SC South Carolina",
        "KABR" | "KFSD" | "KUDX" => "SD South Dakota",
        "FWLX" | "KMRX" | "KNQA" | "KOHX" | "TBNA" | "TMEM" => "TN Tennessee",
        "KAMA" | "KBRO" | "KCRP" | "KDFX" | "KDYX" | "KEWX" | "KFWS" | "KGRK" | "KHGX" | "KLBB"
        | "KMAF" | "KSJT" | "LARE" | "TDAL" | "TDFW" | "THOU" | "TIAH" => "TX Texas",
        "KICX" | "KMTX" | "TSLC" => "UT Utah",
        "KAKQ" | "KFCX" | "KLWX" | "TIAD" => "VA Virginia",
        "KCXX" => "VT Vermont",
        "KATX" | "KLGX" | "KOTX" => "WA Washington",
        "KARX" | "KGRB" | "KMKX" | "TMKE" => "WI Wisconsin",
        "KRLX" => "WV West Virginia",
        "KCYS" | "KRIW" => "WY Wyoming",
        "KDIX" => "NJ New Jersey PA Pennsylvania",
        "KEPZ" => "NM New Mexico TX Texas",
        "RKJK" | "RKSG" => "South Korea",
        "RODN" => "Okinawa Japan",
        _ => "",
    }
}

struct IndexedEntry {
    entry: PaletteEntry,
    title: String,
    terms: String,
}

impl IndexedEntry {
    fn new(
        selection: PaletteSelection,
        title: &'static str,
        subtitle: impl Into<String>,
        shortcut: Option<&'static str>,
        aliases: &str,
    ) -> Self {
        let entry = PaletteEntry {
            title,
            subtitle: subtitle.into(),
            shortcut,
            selection,
        };
        let terms =
            format!("{} {title} {} {aliases}", entry.category(), entry.subtitle).to_lowercase();
        Self {
            entry,
            title: title.to_lowercase(),
            terms,
        }
    }

    fn score(&self, token: &str) -> Option<usize> {
        if self
            .entry
            .shortcut
            .is_some_and(|key| key.eq_ignore_ascii_case(token))
        {
            // A bare "3" should offer the volume shortcut. "radar 3" still
            // resolves the numeric site because all tokens must match.
            return Some(130);
        }
        if self.title == token {
            return Some(120);
        }
        if self.title.starts_with(token) {
            return Some(85);
        }

        // Restrict non-contiguous matches to a single word. Otherwise, long
        // station descriptions accidentally match most short identifiers.
        let mut best = 0;
        for word in self.terms.split_whitespace() {
            if word == token {
                return Some(90);
            }
            if word.starts_with(token) {
                best = 75;
            } else if best < 60 && word.contains(token) {
                best = 60;
            } else if best < 40 && token.len() >= 3 && word.len() > token.len() {
                let mut chars = word.chars();
                if token.chars().all(|c| chars.any(|w| w == c)) {
                    best = best.max(40 - (word.len() - token.len()).min(39));
                }
            }
        }
        (best > 0).then_some(best)
    }
}

fn catalog() -> &'static [IndexedEntry] {
    static INDEX: OnceLock<Vec<IndexedEntry>> = OnceLock::new();
    INDEX.get_or_init(build_catalog)
}

fn build_catalog() -> Vec<IndexedEntry> {
    use PaletteQuickAction::*;
    #[rustfmt::skip]
    let actions = [
        (LaunchFlashDa, "Launch FlashDA", Some("F"), "nowcast 4denvar"),
        (OpenArwenStudio, "Open ArWen Studio", Some("A"), "forecast simulation"),
        (RefreshBarnesSurface, "Refresh Barnes surface", Some("B"), "observations metar mesoanalysis"),
        (ToggleCompare, "Toggle OBS / SIM comparison", Some("C"), "compare swipe split"),
        (OpenSharpPyRs, "Open SHARPpyRS", None, "sounding profile skew-t"),
        (Toggle3D, "Toggle 3D volume", Some("3"), "volumetric view"),
        (StartRhi, "Start RHI cross-section", Some("X"), "vertical slice"),
        (SwitchLive, "Switch to live radar", None, "realtime feed"),
        (LoadMooreOutbreak, "Load Moore outbreak", None, "archive tornado 2013"),
        (ToggleCursorProbe, "Toggle cursor probe", None, "inspect value"),
        (PurgeDiskCache, "Purge disk cache", None, "clear storage"),
    ];
    let mut rows = Vec::new();
    for (action, label, hint, aliases) in actions {
        rows.push(IndexedEntry::new(
            PaletteSelection::Action(action),
            label,
            "",
            hint,
            aliases,
        ));
    }
    for site in all_radar_sites() {
        let network = match site.network {
            SiteNetwork::Wsr88d => "nexrad wsr88d",
            SiteNetwork::International { .. } => "international",
            _ => "",
        };
        let region = radar_region(&site.id);
        let place = match region.split_whitespace().next() {
            Some(code) if code.len() == 2 => code,
            Some(_) => region,
            None => &site.country,
        };
        rows.push(IndexedEntry::new(
            PaletteSelection::SelectSite(site.id.clone()),
            &site.code,
            format!("{}  /  {}  /  {place}", site.name, site.network.label()),
            None,
            &format!("{} {} {network} {region}", site.id, site.country),
        ));
    }
    for &field in MesoField::ALL {
        rows.push(IndexedEntry::new(
            PaletteSelection::SelectMesoField(field),
            field.code(),
            field.label(),
            Some("M"),
            &format!("field mesoanalysis {field:?}"),
        ));
    }
    for &preset in MesoPreset::ALL {
        let aliases = match preset {
            MesoPreset::BoundaryInitiation => "dryline boundary initiation frontogenesis",
            MesoPreset::DynamicSuction => "dynamic suction",
            MesoPreset::TornadoLowLevel => "tornado low level srh500",
            MesoPreset::EntrainingCape => "entraining cape",
            _ => "",
        };
        rows.push(IndexedEntry::new(
            PaletteSelection::ApplyMesoPreset(preset),
            preset.label(),
            "",
            None,
            &format!("mesoanalysis {preset:?} {aliases}"),
        ));
    }
    for station in RAOB_STATIONS {
        rows.push(IndexedEntry::new(
            PaletteSelection::FetchRaobStation(station.id.to_owned()),
            station.id,
            station.name,
            None,
            &format!(
                "NWS sounding upper air upper-air sharppyrs K{} {}",
                station.id, station.wmo_id
            ),
        ));
    }
    rows
}

/// All tokens must match. Equal scores retain the catalog's category and network order.
pub fn search_palette(query: &str, max_results: usize) -> Vec<PaletteEntry> {
    if max_results == 0 {
        return Vec::new();
    }
    let rows = catalog();
    let query = query.trim().to_lowercase();
    if query.is_empty() {
        return rows
            .iter()
            .take(max_results)
            .map(|row| row.entry.clone())
            .collect();
    }
    let tokens: Vec<_> = query.split_whitespace().collect();
    let mut ranked: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(idx, row)| {
            let score = tokens
                .iter()
                .try_fold(0, |sum, token| Some(sum + row.score(token)?))?;
            Some((std::cmp::Reverse(score), idx))
        })
        .collect();
    if max_results < ranked.len() {
        ranked.select_nth_unstable(max_results);
        ranked.truncate(max_results);
    }
    ranked.sort_unstable();
    ranked
        .into_iter()
        .map(|(_, idx)| rows[idx].entry.clone())
        .collect()
}

const SKY: Color32 = Color32::from_rgb(105, 201, 255);
const TEXT: Color32 = Color32::from_rgb(235, 243, 254);
const MUTED: Color32 = Color32::from_rgb(155, 174, 198);
const ROW: f32 = 40.0;
const HINT: &str = "Jump to radar site, SOTA field, RAOB station, or command...";

fn badge(ui: &Ui, rect: Rect, label: &str, color: Color32) {
    let painter = ui.painter();
    painter.rect(
        rect,
        6,
        color.gamma_multiply(0.10),
        Stroke::new(1.0, color.gamma_multiply(0.23)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::monospace(11.0),
        color,
    );
}

fn draw_row(ui: &mut Ui, row: &PaletteEntry, selected: bool) -> bool {
    let (slot, response) = ui.allocate_exact_size(vec2(ui.available_width(), ROW), Sense::click());
    let rect = slot.shrink2(vec2(2.0, 1.0));
    let painter = ui.painter();
    let y = rect.center().y;
    if selected {
        painter.rect(
            rect,
            8,
            Color32::from_rgb(26, 52, 76),
            Stroke::new(1.0, Color32::from_rgb(43, 81, 111)),
            egui::StrokeKind::Inside,
        );
        let bar = Rect::from_center_size(pos2(rect.left() + 2.0, y), vec2(3.0, 21.0));
        painter.rect_filled(bar.expand(3.0), 5, SKY.gamma_multiply(0.12));
        painter.rect_filled(bar, 2, SKY);
    } else if response.hovered() {
        painter.rect_filled(rect, 8, Color32::from_white_alpha(12));
    }

    let color = match row.selection {
        PaletteSelection::Action(_) => Color32::from_rgb(196, 176, 255),
        PaletteSelection::SelectSite(_) => SKY,
        PaletteSelection::SelectMesoField(_) => Color32::from_rgb(114, 227, 196),
        PaletteSelection::ApplyMesoPreset(_) => Color32::from_rgb(255, 202, 129),
        PaletteSelection::FetchRaobStation(_) => Color32::from_rgb(255, 162, 188),
    };
    let pill = Rect::from_center_size(pos2(rect.left() + 43.0, y), vec2(58.0, 21.0));
    badge(ui, pill, row.category(), color);
    let mut right = rect.right() - 12.0;
    if let Some(key) = row.shortcut {
        badge(
            ui,
            Rect::from_center_size(pos2(right - 11.0, y), vec2(22.0, 21.0)),
            key,
            MUTED,
        );
        right -= 32.0;
    }
    let left = pill.right() + 12.0;
    let mut job = egui::text::LayoutJob {
        wrap: egui::text::TextWrapping::truncate_at_width((right - left).max(1.0)),
        ..Default::default()
    };
    let font = if row.subtitle.is_empty() {
        FontId::proportional(14.5)
    } else {
        FontId::monospace(14.0)
    };
    job.append(row.title, 0.0, egui::TextFormat::simple(font, TEXT));
    if !row.subtitle.is_empty() {
        job.append(
            &row.subtitle,
            12.0,
            egui::TextFormat::simple(FontId::proportional(13.5), MUTED),
        );
    }
    let galley = painter.layout_job(job);
    painter.galley(pos2(left, y - galley.size().y * 0.5), galley, TEXT);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            ui.is_enabled(),
            format!("{} {} {}", row.category(), row.title, row.subtitle),
        )
    });
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if row.shortcut == Some("M") {
        response
            .on_hover_text("M toggles the mesoanalysis overlay")
            .clicked()
    } else {
        response.clicked()
    }
}

// Keep only the last query in egui memory. Repaints and key repeats do not
// rescore the catalog or copy hundreds of owned site identifiers.
fn results(ctx: &Context, id: Id, query: &str) -> Arc<[PaletteEntry]> {
    type Cached = (String, Arc<[PaletteEntry]>);
    if let Some((previous, rows)) = ctx.data(|data| data.get_temp::<Cached>(id))
        && previous == query
    {
        return rows;
    }
    let mut rows = search_palette(query, usize::MAX);
    // Best match determines group order. Preserve relevance within each group.
    let mut groups = Vec::with_capacity(5);
    for row in &rows {
        if !groups.contains(&row.category()) {
            groups.push(row.category());
        }
    }
    rows.sort_by_key(|row| groups.iter().position(|&group| group == row.category()));
    let rows = Arc::from(rows);
    ctx.data_mut(|data| data.insert_temp(id, (query.to_owned(), Arc::clone(&rows))));
    rows
}

fn draw_results(
    ui: &mut Ui,
    rows: &[PaletteEntry],
    selected: usize,
    reveal: bool,
    height: f32,
) -> Option<PaletteSelection> {
    if rows.is_empty() {
        let (rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), height.min(96.0)), Sense::hover());
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            "No matches found",
            FontId::proportional(14.0),
            MUTED,
        );
        return None;
    }
    let salt = Id::new("matches");
    let mut scroll = ScrollArea::vertical()
        .id_salt(salt)
        .max_height(height)
        .auto_shrink([false, true]);
    if reveal {
        // Resolve the offset before virtualization, including wraparound to an offscreen row.
        let scroll_id = ui.make_persistent_id(salt);
        let offset = egui::scroll_area::State::load(ui.ctx(), scroll_id)
            .unwrap_or_default()
            .offset
            .y;
        let y = ROW * selected as f32;
        scroll = scroll.vertical_scroll_offset(offset.clamp(y + ROW - height, y));
    }
    scroll
        .show_rows(ui, ROW, rows.len(), |ui, visible| {
            let mut clicked = None;
            for idx in visible {
                if draw_row(ui, &rows[idx], selected == idx) {
                    clicked = Some(rows[idx].selection.clone());
                }
            }
            clicked
        })
        .inner
}

fn palette_content(
    ui: &mut Ui,
    state: &mut CommandPaletteState,
    edit: Id,
) -> Option<PaletteSelection> {
    let bounds = ui.ctx().content_rect();
    // The frame adds 10 points of padding and one point of rim on each side.
    ui.set_width((bounds.width() - 46.0).clamp(120.0, 558.0));
    ui.spacing_mut().item_spacing.y = 0.0;
    let (down, up, enter) = if state.open {
        ui.input_mut(|input| {
            (
                input.count_and_consume_key(Modifiers::NONE, Key::ArrowDown),
                input.count_and_consume_key(Modifiers::NONE, Key::ArrowUp),
                input.consume_key(Modifiers::NONE, Key::Enter),
            )
        })
    } else {
        (0, 0, false)
    };
    let navigating = down + up > 0;
    let focus = state.focus_requested || !ui.memory(|m| m.has_focus(edit));
    if state.open && (focus || navigating) {
        ui.memory_mut(|m| {
            m.move_focus(egui::FocusDirection::None);
            m.request_focus(edit);
        });
        state.focus_requested = false;
    }
    let (header, _) = ui.allocate_exact_size(vec2(ui.available_width(), 48.0), Sense::hover());
    // The tint follows the frame's inner corners and ends at the input divider.
    let mut cap = header.expand(10.0);
    cap.max.y = header.bottom();
    ui.painter().rect_filled(
        cap,
        egui::CornerRadius {
            nw: 13,
            ne: 13,
            sw: 0,
            se: 0,
        },
        Color32::from_white_alpha(7),
    );
    ui.painter().hline(
        cap.left() + 13.0..=cap.right() - 13.0,
        cap.top() - 0.5,
        Stroke::new(1.0, Color32::from_white_alpha(48)),
    );
    let cmd = Rect::from_center_size(
        pos2(header.left() + 28.0, header.center().y),
        vec2(42.0, 23.0),
    );
    badge(ui, cmd, "CMD", SKY);
    let input_rect = Rect::from_min_max(
        pos2(cmd.right() + 12.0, header.top()),
        header.right_bottom() - vec2(6.0, 0.0),
    );
    let changed = ui
        .place(
            input_rect,
            TextEdit::singleline(&mut state.query)
                .id(edit)
                .frame(Frame::NONE)
                .interactive(state.open)
                .font(FontId::proportional(16.0))
                .text_color(TEXT)
                .hint_text(RichText::new(HINT).size(14.0).color(MUTED))
                .vertical_align(Align::Center)
                .desired_width(input_rect.width()),
        )
        .changed();
    let line = Stroke::new(1.0, Color32::from_white_alpha(22));
    ui.painter().hline(header.x_range(), header.bottom(), line);
    ui.add_space(8.0);

    let rows = results(ui.ctx(), edit.with("results"), &state.query);
    if changed || state.selected_idx >= rows.len() {
        state.selected_idx = 0;
    }
    if !rows.is_empty() {
        state.selected_idx =
            (state.selected_idx + down + rows.len() - up % rows.len()) % rows.len();
    }
    let height = (bounds.height() - 144.0).clamp(ROW, ROW * 9.0);
    let clicked = draw_results(
        ui,
        &rows,
        state.selected_idx,
        changed || focus || navigating,
        height,
    );

    ui.add_space(8.0);
    let (footer, _) = ui.allocate_exact_size(vec2(ui.available_width(), 28.0), Sense::hover());
    ui.painter().hline(footer.x_range(), footer.top(), line);
    if footer.width() > 400.0 {
        ui.painter().text(
            footer.left_center() + vec2(8.0, 3.0),
            Align2::LEFT_CENTER,
            format!(
                "{} / {}",
                (state.selected_idx + 1).min(rows.len()),
                rows.len()
            ),
            FontId::monospace(11.0),
            MUTED,
        );
    }
    let mut right = footer.right_center() + vec2(-8.0, 3.0);
    for (key, label, width) in [
        ("Esc", "Close", 31.0),
        ("Enter", "Select", 45.0),
        ("Up / Down", "Navigate", 72.0),
    ] {
        if right.x - footer.left() < width + 60.0 {
            break;
        }
        let text = ui.painter().text(
            right,
            Align2::RIGHT_CENTER,
            label,
            FontId::proportional(11.5),
            MUTED,
        );
        right.x = text.left() - 6.0 - width * 0.5;
        badge(
            ui,
            Rect::from_center_size(right, vec2(width, 19.0)),
            key,
            MUTED,
        );
        right.x -= width * 0.5 + 16.0;
    }

    if enter {
        rows.get(state.selected_idx)
            .map(|row| row.selection.clone())
    } else {
        clicked
    }
}

/// Call every frame. The host can also open the palette by setting `open` and
/// `focus_requested` directly, for example from the radar toolbar.
pub fn draw_command_palette(
    ctx: &Context,
    state: &mut CommandPaletteState,
) -> Option<PaletteSelection> {
    let id = Id::new("command_palette");
    let edit = id.with("query");
    let toggle = ctx.input_mut(|input| {
        let mut toggle = false;
        input.events.retain(|event| {
            if let egui::Event::Key {
                key: Key::K,
                pressed: true,
                repeat,
                modifiers,
                ..
            } = event
                && (modifiers.command || modifiers.ctrl)
                && !modifiers.shift
                && !modifiers.alt
            {
                toggle |= !repeat;
                return false;
            }
            true
        });
        toggle
    });
    if toggle {
        *state = CommandPaletteState {
            open: !state.open,
            focus_requested: !state.open,
            ..Default::default()
        };
    }
    if state.open && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
        state.open = false;
    }
    let opacity = ctx.animate_bool_with_time(id.with("visible"), state.open, 0.10);
    if !state.open {
        ctx.memory_mut(|m| m.surrender_focus(edit));
        state.focus_requested = false;
        if opacity <= 0.0 {
            return None;
        }
    }
    let frame = Frame::NONE
        .inner_margin(10)
        .corner_radius(14)
        .fill(Color32::from_rgba_unmultiplied(14, 20, 34, 238))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(171, 211, 246, 64),
        ))
        .shadow(egui::epaint::Shadow {
            offset: [0, 16],
            blur: 52,
            spread: 6,
            color: Color32::from_black_alpha(155),
        });
    let scrim = Color32::from_rgba_unmultiplied(3, 6, 11, 145);
    let area = Modal::default_area(id).fade_in(false);
    if !state.open {
        // Fade the surface without maintaining a modal input grab.
        area.interactable(false).enabled(false).show(ctx, |ui| {
            ui.set_opacity(opacity);
            ui.painter().rect_filled(ctx.content_rect(), 0, scrim);
            frame.show(ui, |ui| palette_content(ui, state, edit));
        });
        return None;
    }
    let response = Modal::new(id)
        .area(area)
        .frame(Frame::NONE)
        .backdrop_color(scrim.gamma_multiply(opacity))
        .show(ctx, |ui| {
            ui.multiply_opacity(opacity);
            frame.show(ui, |ui| palette_content(ui, state, edit)).inner
        });
    if response.backdrop_response.clicked() || response.inner.is_some() {
        state.open = false;
        ctx.memory_mut(|m| m.surrender_focus(edit));
        ctx.request_repaint();
    }
    response.inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use PaletteQuickAction::*;
    use PaletteSelection::*;
    use egui::{Event, Pos2, RawInput, Shape};

    fn top(query: &str) -> PaletteSelection {
        search_palette(query, 1)
            .pop()
            .unwrap_or_else(|| panic!("No match for {query}"))
            .selection
    }

    #[test]
    fn identifiers_names_and_subsequences_rank_first() {
        for (query, expected) in [
            (" ktLx ", SelectSite("KTLX".into())),
            ("ecape", SelectMesoField(MesoField::Ecape)),
            ("vppgf", SelectMesoField(MesoField::Vppgf)),
            ("srh500", SelectMesoField(MesoField::Srh05)),
            ("dewpoint", SelectMesoField(MesoField::Dewpoint2m)),
            ("frontogenesis", SelectMesoField(MesoField::Frontogenesis)),
            ("dryline", ApplyMesoPreset(MesoPreset::BoundaryInitiation)),
            ("barnes", Action(RefreshBarnesSurface)),
            ("brns", Action(RefreshBarnesSurface)),
            ("oun", FetchRaobStation("OUN".into())),
            ("72357", FetchRaobStation("OUN".into())),
            ("raob nrmn", FetchRaobStation("OUN".into())),
            ("ok   norman nexrad", SelectSite("KTLX".into())),
            ("tdwr oklahoma city", SelectSite("TOKC".into())),
            ("radar 3", SelectSite("intl:australia-nci:3".into())),
        ] {
            assert_eq!(top(query), expected, "{query}");
        }
        assert!(
            search_palette("OK", 10)
                .iter()
                .any(|r| r.selection == SelectSite("KTLX".into()))
        );
        assert!(search_palette("ktlx", 0).is_empty());
        assert!(search_palette("radar no-such-place", 8).is_empty());
        assert_eq!(search_palette("k", 5), search_palette("K", 10)[..5]);
    }

    #[test]
    fn catalog_includes_every_source_and_keeps_provider_ids() {
        let all = search_palette("", usize::MAX);
        assert_eq!(
            all.len(),
            11 + all_radar_sites().len()
                + MesoField::ALL.len()
                + MesoPreset::ALL.len()
                + RAOB_STATIONS.len()
        );
        for site in all_radar_sites() {
            assert!(
                all.iter()
                    .any(|row| matches!(&row.selection, SelectSite(id) if id == &site.id))
            );
        }
        let intl = all_radar_sites()
            .iter()
            .find(|s| s.id.starts_with("intl:"))
            .unwrap();
        assert_eq!(top(&intl.id), SelectSite(intl.id.clone()));
        for &field in MesoField::ALL {
            assert_eq!(top(field.code()), SelectMesoField(field));
        }
        for &preset in MesoPreset::ALL {
            assert!(all.iter().any(|r| r.selection == ApplyMesoPreset(preset)));
            assert_eq!(top(preset.label()), ApplyMesoPreset(preset));
        }
        for station in RAOB_STATIONS {
            assert_eq!(top(station.id), FetchRaobStation(station.id.into()));
        }
    }

    #[test]
    fn empty_query_starts_with_every_quick_action() {
        let rows = search_palette("  ", 12);
        assert_eq!(rows[0].selection, Action(LaunchFlashDa));
        assert!(rows[..11].iter().all(|row| row.category() == "ACTION"));
        assert_eq!(rows[11].category(), "RADAR");
        for row in &rows[..11] {
            assert_eq!(
                rows.iter().filter(|r| r.selection == row.selection).count(),
                1
            );
            if let Some(key) = row.shortcut {
                assert_eq!(top(key), row.selection);
            }
        }
    }

    fn key(key: Key) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }

    #[derive(Default)]
    struct Harness {
        ctx: Context,
        state: CommandPaletteState,
        labels: Vec<(String, Pos2)>,
    }

    impl Harness {
        fn frame(&mut self, events: Vec<Event>) -> Option<PaletteSelection> {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 700.0))),
                time: Some(self.ctx.input(|i| i.time) + 0.2),
                events,
                ..Default::default()
            };
            let mut result = None;
            let output = self.ctx.run_ui(input, |ui| {
                if let Some(selection) = draw_command_palette(ui.ctx(), &mut self.state) {
                    assert!(result.replace(selection).is_none());
                }
            });
            self.labels = output
                .shapes
                .into_iter()
                .filter_map(|s| match s.shape {
                    Shape::Text(t) => Some((
                        t.galley.text().to_owned(),
                        t.visual_bounding_rect().center(),
                    )),
                    _ => None,
                })
                .collect();
            result
        }

        fn open() -> Self {
            let mut app = Self::default();
            app.frame(vec![]);
            let mut shortcut = key(Key::K);
            if let Event::Key { modifiers, .. } = &mut shortcut {
                *modifiers = Modifiers::CTRL;
            }
            app.frame(vec![shortcut]);
            app.frame(vec![]);
            app.frame(vec![]);
            assert!(app.state.open);
            assert!(!app.state.focus_requested);
            assert!(app.labels.iter().any(|(s, _)| s == "CMD"));
            assert!(app.labels.iter().any(|(s, _)| s == HINT));
            app
        }

        fn click(&mut self, pos: Pos2) -> Option<PaletteSelection> {
            let button = |pressed| Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            self.frame(vec![Event::PointerMoved(pos), button(true)]);
            self.frame(vec![button(false)])
        }
    }

    #[test]
    fn modal_is_centered_and_only_paints_visible_results() {
        let mut app = Harness::open();
        app.frame(vec![]);
        let rect = app
            .ctx
            .memory(|m| m.area_rect(Id::new("command_palette")))
            .unwrap();
        assert!((rect.width() - 580.0).abs() < 1.0, "{rect:?}");
        assert!(rect.center().distance(pos2(450.0, 350.0)) < 1.0, "{rect:?}");
        let painted = app
            .labels
            .iter()
            .filter(|(label, _)| label == "ACTION")
            .count();
        assert!((9..=10).contains(&painted), "{painted}");
    }

    #[test]
    fn holding_the_shortcut_does_not_reopen_or_clear_the_query() {
        let mut app = Harness::open();
        app.frame(vec![Event::Text("ktlx".into())]);
        app.frame(vec![Event::Key {
            key: Key::K,
            physical_key: None,
            pressed: true,
            repeat: true,
            modifiers: Modifiers::CTRL,
        }]);
        assert!(app.state.open);
        assert_eq!(app.state.query, "ktlx");
        assert_eq!(
            app.frame(vec![key(Key::Enter)]),
            Some(SelectSite("KTLX".into()))
        );
    }

    #[test]
    fn down_then_enter_selects_once_and_releases_focus() {
        let mut app = Harness::open();
        assert_eq!(app.frame(vec![key(Key::ArrowDown)]), None);
        assert_eq!(app.state.selected_idx, 1);
        assert_eq!(
            app.frame(vec![key(Key::Enter)]),
            Some(Action(OpenArwenStudio))
        );
        assert!(!app.state.open);
        assert!(!app.ctx.egui_wants_keyboard_input());
        assert_eq!(app.frame(vec![]), None);
    }

    #[test]
    fn wrap_then_filter_resets_scroll_and_selection() {
        let mut app = Harness::open();
        app.frame(vec![key(Key::ArrowUp)]);
        assert_eq!(app.state.selected_idx, catalog().len() - 1);
        assert!(
            app.labels
                .iter()
                .any(|(s, _)| s.starts_with(catalog().last().unwrap().entry.title))
        );
        app.frame(vec![Event::Text("ecape".into())]);
        assert_eq!(app.state.query, "ecape");
        assert_eq!(app.state.selected_idx, 0);
        assert!(app.labels.iter().any(|(s, _)| s.starts_with("ECAPE")));
        assert_eq!(
            app.frame(vec![key(Key::Enter)]),
            Some(SelectMesoField(MesoField::Ecape))
        );
    }

    #[test]
    fn text_and_enter_in_one_frame_use_the_new_query() {
        let mut app = Harness::open();
        assert_eq!(
            app.frame(vec![Event::Text("oun".into()), key(Key::Enter)]),
            Some(FetchRaobStation("OUN".into()))
        );
    }

    #[test]
    fn no_match_enter_is_inert_and_escape_dismisses() {
        let mut app = Harness::open();
        app.frame(vec![
            Event::Text("not-a-command".into()),
            key(Key::ArrowDown),
        ]);
        assert_eq!(app.state.selected_idx, 0);
        assert!(app.labels.iter().any(|(s, _)| s == "No matches found"));
        assert_eq!(app.frame(vec![key(Key::Enter)]), None);
        assert!(app.state.open);
        assert_eq!(app.frame(vec![key(Key::Escape)]), None);
        assert!(!app.state.open);
        assert!(!app.ctx.egui_wants_keyboard_input());
    }

    #[test]
    fn click_selects_a_row_or_dismisses_on_the_backdrop() {
        let mut app = Harness::open();
        let pos = app
            .labels
            .iter()
            .find(|(label, _)| label.contains("Barnes"))
            .unwrap()
            .1;
        assert_eq!(app.click(pos), Some(Action(RefreshBarnesSurface)));
        assert!(!app.state.open);

        let mut app = Harness::open();
        assert_eq!(app.click(pos2(5.0, 5.0)), None);
        assert!(!app.state.open);
    }
}
