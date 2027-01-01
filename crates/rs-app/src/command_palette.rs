//! Ctrl+K navigation. The host dispatches the returned selection exactly once.

use std::sync::{Arc, OnceLock};

use egui::text::{LayoutJob, TextFormat, TextWrapping};
use egui::{
    Align, Align2, Color32, Context, FontId, Frame, Id, Key, Modal, Modifiers, Rect, RichText,
    ScrollArea, Sense, Stroke, TextEdit, Ui, pos2, vec2,
};
use rs_arwen::TacticalRasterLayer;
use rs_core::{MesoField, MesoPreset};
use rs_ingest::{SiteNetwork, all_radar_sites, sounding_obs::RAOB_STATIONS};

#[derive(Clone, Debug, Default)]
pub struct CommandPaletteState {
    pub open: bool,
    pub query: String,
    pub selected_idx: usize,
    pub focus_requested: bool,
    pub category: PaletteCategory,
    pub recent: Vec<PaletteSelection>,
}

const RECENT_LIMIT: usize = 5;

impl CommandPaletteState {
    fn remember(&mut self, selection: &PaletteSelection) {
        self.recent.retain(|previous| previous != selection);
        self.recent.insert(0, selection.clone());
        self.recent.truncate(RECENT_LIMIT);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaletteCategory {
    #[default]
    All,
    Radars,
    Sota,
    Tactical,
    Presets,
    Raob,
    Actions,
}

impl PaletteCategory {
    const TABS: [(Self, &'static str); 7] = [
        (Self::All, "All"),
        (Self::Radars, "Radars"),
        (Self::Sota, "SOTA"),
        (Self::Tactical, "Tactical / Meso"),
        (Self::Presets, "Presets"),
        (Self::Raob, "RAOB"),
        (Self::Actions, "Actions"),
    ];

    fn cycle(self, forward: usize, backward: usize) -> Self {
        let count = Self::TABS.len();
        let current = Self::TABS.iter().position(|&(tab, _)| tab == self).unwrap();
        Self::TABS[(current + forward + count - backward % count) % count].0
    }

    fn includes(self, entry: &PaletteEntry) -> bool {
        self == Self::All || self == entry.group()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PaletteSelection {
    SelectSite(String),
    SelectMesoField(MesoField),
    ApplyMesoPreset(MesoPreset),
    FetchRaobStation(String),
    Action(PaletteAction),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteAction {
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
    ExportSnapshotPng,
    ExportNowcastLoopApng,
    ToggleDaHud,
    TriggerRapidDaCycle,
    ToggleDualPolBadges,
    SelectTacticalLayer(Option<TacticalRasterLayer>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PaletteEntry {
    pub title: &'static str,
    pub subtitle: String,
    pub shortcut: Option<&'static str>,
    pub selection: PaletteSelection,
}

impl PaletteEntry {
    fn group(&self) -> PaletteCategory {
        match self.selection {
            PaletteSelection::Action(PaletteAction::SelectTacticalLayer(_)) => {
                PaletteCategory::Tactical
            }
            PaletteSelection::Action(_) => PaletteCategory::Actions,
            PaletteSelection::SelectSite(_) => PaletteCategory::Radars,
            PaletteSelection::SelectMesoField(_) => PaletteCategory::Sota,
            PaletteSelection::ApplyMesoPreset(_) => PaletteCategory::Presets,
            PaletteSelection::FetchRaobStation(_) => PaletteCategory::Raob,
        }
    }

    pub fn category(&self) -> &'static str {
        match self.group() {
            PaletteCategory::All => unreachable!(),
            PaletteCategory::Tactical => "TACTICAL",
            PaletteCategory::Actions => "ACTION",
            PaletteCategory::Radars => "RADAR",
            PaletteCategory::Sota => "SOTA",
            PaletteCategory::Presets => "PRESET",
            PaletteCategory::Raob => "RAOB",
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
            } else if best < 40 && fuzzy_match(word, token, |_| {}) {
                best = best.max(40 - (word.len() - token.len()).min(39));
            }
        }
        (best > 0).then_some(best)
    }
}

// Report offsets as we scan so ranking need not allocate a match list.
fn fuzzy_match(word: &str, token: &str, mut record: impl FnMut(usize)) -> bool {
    if token.len() < 3 || word.len() <= token.len() {
        return false;
    }
    let mut chars = word.char_indices();
    for c in token.chars() {
        let Some((offset, _)) = chars.find(|&(_, w)| w == c) else {
            return false;
        };
        record(offset);
    }
    true
}

fn catalog() -> &'static [IndexedEntry] {
    static INDEX: OnceLock<Vec<IndexedEntry>> = OnceLock::new();
    INDEX.get_or_init(build_catalog)
}

fn build_catalog() -> Vec<IndexedEntry> {
    use PaletteAction::*;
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
        (ExportSnapshotPng, "Export High-DPI Snapshot PNG", Some("Ctrl+P"), "png screenshot save capture export"),
        (ExportNowcastLoopApng, "Export 5-Min Nowcast APNG Loop", None, "apng video animation loop export"),
        (ToggleDaHud, "Toggle FlashDA & 4DEnVar Telemetry Card", Some("D"), "da telemetry rms sparkline"),
        (TriggerRapidDaCycle, "Trigger Rapid-Refresh FlashDA Cycle", None, "da cycle assimilate rapid refresh"),
        (ToggleDualPolBadges, "Toggle Dual-Pol ZDR/TDS Map Badges", None, "zdr tds debris tornado column dualpol"),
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
    use TacticalRasterLayer::*;
    for (layer, aliases) in [
        (FlashDaDeltaDbz, "da delta dbz reflectivity"),
        (FlashDaDeltaUpdraft, "da delta w vertical velocity"),
        (FlashDaSpreadDbz, "flashda da ensemble spread dbz"),
        (ProbRefl45, "ensemble probability reflectivity 45dbz"),
        (ProbUh75, "ensemble probability updraft helicity"),
        (VortTilting, "vort tilt rotation"),
        (VortStretching, "vort stretch rotation"),
        (TornadogenesisIndex, "tornado potential index rotation"),
    ] {
        rows.push(IndexedEntry::new(
            PaletteSelection::Action(SelectTacticalLayer(Some(layer))),
            layer.code(),
            layer.label(),
            None,
            &format!("meso mesoanalysis raster overlay {layer:?} {aliases}"),
        ));
    }
    rows.push(IndexedEntry::new(
        PaletteSelection::Action(SelectTacticalLayer(None)),
        "Clear Tactical Raster Overlay",
        "",
        None,
        "meso mesoanalysis off hide remove",
    ));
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

const SKY: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
const TEXT: Color32 = Color32::from_rgb(235, 243, 254);
const MUTED: Color32 = Color32::from_rgb(155, 174, 198);
const ROW: f32 = 40.0;
const HINT: &str = "Find a radar, SOTA field, tactical layer, station, or command...";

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

fn category_pills(ui: &mut Ui, active: &mut PaletteCategory, edit: Id) -> f32 {
    // Reserve extra space for the longer Tactical / Meso label.
    let extra = 44.0;
    let columns =
        (((ui.available_width() - extra) / 65.0) as usize).clamp(1, PaletteCategory::TABS.len());
    let gap = 5.0;
    let height = 30.0 * PaletteCategory::TABS.len().div_ceil(columns) as f32 - gap;
    let (strip, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let mut x = strip.left();
    let buttons = std::array::from_fn::<_, { PaletteCategory::TABS.len() }, _>(|i| {
        let (tab, label) = PaletteCategory::TABS[i];
        let start = i / columns * columns;
        if i == start {
            x = strip.left();
        }
        let row = &PaletteCategory::TABS[start..(start + columns).min(PaletteCategory::TABS.len())];
        let reserved = if row.iter().any(|&(tab, _)| tab == PaletteCategory::Tactical) {
            extra
        } else {
            0.0
        };
        let step = (strip.width() + gap - reserved) / row.len() as f32
            + if tab == PaletteCategory::Tactical {
                extra
            } else {
                0.0
            };
        let origin = pos2(x, strip.top() + (i / columns) as f32 * 30.0);
        let rect = Rect::from_min_size(origin, vec2(step - gap, 25.0));
        x += step;
        let response = ui
            .interact(rect, ui.id().with(("category", i)), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        if response.clicked() {
            *active = tab;
            ui.memory_mut(|memory| memory.request_focus(edit));
        }
        (tab, label, response)
    });
    for (tab, label, response) in buttons {
        let rect = response.rect;
        let selected = *active == tab;
        response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::SelectableLabel,
                ui.is_enabled(),
                selected,
                label,
            )
        });
        let (ink, fill, rim) = if selected {
            (SKY, SKY.gamma_multiply(0.16), SKY.gamma_multiply(0.54))
        } else if response.hovered() {
            (
                TEXT,
                Color32::from_white_alpha(18),
                Color32::from_white_alpha(38),
            )
        } else {
            (
                MUTED,
                Color32::from_white_alpha(6),
                Color32::from_white_alpha(16),
            )
        };
        ui.painter().rect(
            rect,
            13,
            fill,
            Stroke::new(1.0, rim),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.5),
            ink,
        );
    }
    height
}

fn append_title(job: &mut LayoutJob, title: &str, query: &str, font: FontId) {
    let normal = TextFormat::simple(font, TEXT);
    if query.is_empty() {
        job.append(title, 0.0, normal);
        return;
    }
    let lower = title.to_lowercase();
    let mut hits = vec![false; lower.len()];
    let mut offsets = Vec::new();
    for token in query.split_whitespace() {
        if let Some(start) = lower.find(token) {
            hits[start..start + token.len()].fill(true);
            continue;
        }
        let mut base = 0;
        for part in lower.split_inclusive(char::is_whitespace) {
            offsets.clear();
            if fuzzy_match(part.trim_end(), token, |offset| offsets.push(offset)) {
                for &offset in &offsets {
                    hits[base + offset] = true;
                }
                break;
            }
            base += part.len();
        }
    }
    let mut bold = normal.clone();
    bold.color = SKY;
    bold.coords.push("wght", 700.0);
    // Lowercasing can change byte lengths. Group consecutive hits on the
    // original character boundaries, preserving case and punctuation.
    let mut folded = 0;
    let mut start = 0;
    let mut matched = false;
    for (index, ch) in title.char_indices() {
        let end = folded + ch.to_lowercase().map(char::len_utf8).sum::<usize>();
        let hit = hits[folded..end].contains(&true);
        folded = end;
        if hit != matched {
            if start < index {
                let format = if matched { &bold } else { &normal };
                job.append(&title[start..index], 0.0, format.clone());
            }
            start = index;
            matched = hit;
        }
    }
    job.append(&title[start..], 0.0, if matched { bold } else { normal });
}

fn draw_row(ui: &mut Ui, row: &PaletteEntry, selected: bool, query: &str, recent: bool) -> bool {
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
        PaletteSelection::Action(PaletteAction::SelectTacticalLayer(_)) => {
            Color32::from_rgb(114, 227, 196)
        }
        PaletteSelection::Action(_) => Color32::from_rgb(196, 176, 255),
        PaletteSelection::SelectSite(_) => SKY,
        PaletteSelection::SelectMesoField(_) => Color32::from_rgb(114, 227, 196),
        PaletteSelection::ApplyMesoPreset(_) => Color32::from_rgb(255, 202, 129),
        PaletteSelection::FetchRaobStation(_) => Color32::from_rgb(255, 162, 188),
    };
    // Keep the command readable when the two badges would crowd out its title.
    let mut left = rect.left() + 12.0;
    if rect.width() >= 190.0 {
        let pill = Rect::from_center_size(pos2(rect.left() + 43.0, y), vec2(58.0, 21.0));
        badge(ui, pill, row.category(), color);
        left = pill.right() + 12.0;
    }
    let mut right = rect.right() - 12.0;
    if let Some(key) = row.shortcut
        && right - left >= 150.0
    {
        let width = (key.len() as f32 * 7.0 + 10.0).max(22.0);
        badge(
            ui,
            Rect::from_center_size(pos2(right - width * 0.5, y), vec2(width, 21.0)),
            key,
            MUTED,
        );
        right -= width + 10.0;
    }
    if recent && rect.width() >= 320.0 {
        ui.painter().text(
            pos2(right, y),
            Align2::RIGHT_CENTER,
            "RECENT",
            FontId::monospace(10.5),
            MUTED,
        );
        right -= 54.0;
    }
    let mut job = LayoutJob {
        wrap: TextWrapping::truncate_at_width((right - left).max(1.0)),
        ..Default::default()
    };
    let font = if row.subtitle.is_empty() {
        FontId::proportional(14.5)
    } else {
        FontId::monospace(14.0)
    };
    append_title(&mut job, row.title, query, font);
    if !row.subtitle.is_empty() {
        job.append(
            &row.subtitle,
            12.0,
            TextFormat::simple(FontId::proportional(13.5), MUTED),
        );
    }
    // egui's bundled faces have fixed weight. Overprint only the matched
    // glyphs one physical pixel to the right for a synthetic bold face.
    if job
        .sections
        .iter()
        .any(|section| section.format.color == SKY)
    {
        let mut emphasis = job.clone();
        for section in &mut emphasis.sections {
            section.format.color = if section.format.color == SKY {
                SKY.gamma_multiply(0.65)
            } else {
                Color32::TRANSPARENT
            };
        }
        let overlay = painter.layout_job(emphasis);
        let origin = pos2(
            left + 1.0 / ui.ctx().pixels_per_point(),
            y - overlay.size().y * 0.5,
        );
        painter.galley(origin, overlay, TEXT);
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

struct Results {
    query: String,
    category: PaletteCategory,
    recent: Vec<PaletteSelection>,
    rows: Vec<PaletteEntry>,
}

// Keep only the last query in egui memory. Repaints and key repeats do not
// rescore the catalog or copy hundreds of owned site identifiers.
fn results(ctx: &Context, id: Id, state: &CommandPaletteState) -> Arc<Results> {
    let query = state.query.trim().to_lowercase();
    let recent = if query.is_empty() {
        state.recent.as_slice()
    } else {
        &[]
    };
    if let Some(previous) = ctx.data(|data| data.get_temp::<Arc<Results>>(id))
        && previous.query == query
        && previous.category == state.category
        && previous.recent == recent
    {
        return previous;
    }
    let mut rows = if query.is_empty() {
        // Empty searches already follow catalog order. Filter before cloning
        // so cycling past Radars doesn't copy every site for each tab.
        catalog()
            .iter()
            .filter(|row| state.category.includes(&row.entry))
            .map(|row| row.entry.clone())
            .collect::<Vec<_>>()
    } else {
        let mut rows = search_palette(&query, usize::MAX);
        if state.category == PaletteCategory::All {
            // Best match determines group order. Preserve relevance within each group.
            let mut groups = Vec::with_capacity(PaletteCategory::TABS.len() - 1);
            for row in &rows {
                if !groups.contains(&row.category()) {
                    groups.push(row.category());
                }
            }
            rows.sort_by_key(|row| groups.iter().position(|&group| group == row.category()));
        } else {
            rows.retain(|row| state.category.includes(row));
        }
        rows
    };
    // Move recent entries instead of adding duplicate rows or extra scroll slots.
    if !recent.is_empty() {
        rows.sort_by_key(|row| {
            recent
                .iter()
                .position(|item| item == &row.selection)
                .unwrap_or(recent.len())
        });
    }
    let results = Arc::new(Results {
        query,
        category: state.category,
        recent: recent.to_vec(),
        rows,
    });
    ctx.data_mut(|data| data.insert_temp(id, Arc::clone(&results)));
    results
}

fn draw_results(
    ui: &mut Ui,
    results: &Results,
    selected: usize,
    reveal: bool,
    height: f32,
) -> Option<PaletteSelection> {
    let rows = &results.rows;
    // Hold the filters in place even when switching to a short or empty list.
    if rows.is_empty() {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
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
        .min_scrolled_height(ROW)
        .max_height(height)
        .auto_shrink([false, false]);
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
                let recent = results.recent.contains(&rows[idx].selection);
                if draw_row(ui, &rows[idx], selected == idx, &results.query, recent) {
                    clicked = Some(rows[idx].selection.clone());
                }
            }
            clicked
        })
        .inner
}

const NAV_HINTS: [(&str, &str); 4] = [
    ("Up/Down", "Navigate"),
    ("Tab", "Category"),
    ("Enter", "Run"),
    ("Esc", "Close"),
];

fn results_with_footer(
    ui: &mut Ui,
    results: &Results,
    selected: usize,
    reveal: bool,
    available_height: f32,
) -> Option<PaletteSelection> {
    const GAP: f32 = 18.0;
    const CAP_HEIGHT: f32 = 21.0;
    let width = ui.available_width();
    let measure = |text: &str, font| {
        ui.painter()
            .layout_no_wrap(text.into(), font, TEXT)
            .size()
            .x
            .ceil()
    };
    // Reserve the widest possible index so moving through the list never
    // changes the number of lines or shifts the selected row.
    let max = catalog().len();
    let count_width = measure(&format!("{max} / {max}"), FontId::monospace(11.0)) + 18.0;
    let mut x = 0.0;
    let mut y = 9.0;
    let hints = NAV_HINTS.map(|(key, label)| {
        let cap_width = measure(key, FontId::monospace(11.0)) + 12.0;
        let group_width = cap_width + 6.0 + measure(label, FontId::proportional(11.5));
        // Keep Close beside the counter when both fit on a fresh line.
        let with_count = group_width + GAP + count_width;
        let required = if key == "Esc" && with_count <= width {
            with_count
        } else {
            group_width
        };
        if x > 0.0 && x + required > width {
            x = 0.0;
            y += CAP_HEIGHT + 5.0;
        }
        let cap = Rect::from_min_size(pos2(x, y), vec2(cap_width, CAP_HEIGHT));
        x += group_width + GAP;
        (cap, key, label)
    });
    if x + count_width > width {
        y += CAP_HEIGHT + 5.0;
    }
    let footer_height = y + CAP_HEIGHT;
    let height = (available_height - footer_height - 8.0).clamp(ROW, ROW * 9.0);
    let clicked = draw_results(ui, results, selected, reveal, height);
    ui.add_space(8.0);
    let (footer, _) = ui.allocate_exact_size(vec2(width, footer_height), Sense::hover());
    let mut base = footer.expand(10.0);
    base.min.y = footer.top();
    let painter = ui.painter();
    painter.rect_filled(
        base,
        egui::CornerRadius {
            nw: 0,
            ne: 0,
            sw: 13,
            se: 13,
        },
        Color32::from_rgba_unmultiplied(5, 9, 17, 196),
    );
    painter.hline(
        base.x_range(),
        base.top(),
        Stroke::new(1.0, Color32::from_white_alpha(24)),
    );
    for (cap, key, label) in hints {
        let cap = cap.translate(footer.min.to_vec2());
        if cap.left() > footer.left() {
            painter.circle_filled(cap.left_center() - vec2(GAP * 0.5, 0.0), 1.25, MUTED);
        }
        badge(ui, cap, key, TEXT);
        painter.text(
            cap.right_center() + vec2(6.0, 0.0),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.5),
            MUTED,
        );
    }
    let count = Rect::from_min_size(
        footer.right_top() + vec2(-count_width, y),
        vec2(count_width, CAP_HEIGHT),
    );
    painter.rect(
        count,
        11,
        SKY.gamma_multiply(0.12),
        Stroke::new(1.0, SKY.gamma_multiply(0.32)),
        egui::StrokeKind::Inside,
    );
    let total = results.rows.len();
    painter.text(
        count.center(),
        Align2::CENTER_CENTER,
        format!("{} / {total}", (selected + 1).min(total)),
        FontId::monospace(11.0),
        SKY,
    );
    clicked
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
    let initial_category = state.category;
    let (down, up, enter, tabbed) = if state.open {
        ui.input_mut(|input| {
            let backward = input.count_and_consume_key(Modifiers::SHIFT, Key::Tab);
            let forward = input.count_and_consume_key(Modifiers::NONE, Key::Tab);
            state.category = state.category.cycle(forward, backward);
            (
                input.count_and_consume_key(Modifiers::NONE, Key::ArrowDown),
                input.count_and_consume_key(Modifiers::NONE, Key::ArrowUp),
                input.consume_key(Modifiers::NONE, Key::Enter),
                forward + backward > 0,
            )
        })
    } else {
        (0, 0, false, false)
    };
    let navigating = down + up > 0;
    let focus = state.focus_requested || !ui.memory(|m| m.has_focus(edit));
    if state.open && (focus || navigating || tabbed) {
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
    let hint = match input_rect.width() {
        w if w >= 420.0 => HINT,
        w if w >= 150.0 => "Search commands...",
        _ => "Search",
    };
    let changed = ui
        .place(
            input_rect,
            TextEdit::singleline(&mut state.query)
                .id(edit)
                .frame(Frame::NONE)
                .interactive(state.open)
                .font(FontId::proportional(16.0))
                .text_color(TEXT)
                .hint_text(RichText::new(hint).size(14.0).color(MUTED))
                .vertical_align(Align::Center)
                .desired_width(input_rect.width()),
        )
        .changed();
    let line = Stroke::new(1.0, Color32::from_white_alpha(22));
    ui.painter().hline(header.x_range(), header.bottom(), line);
    ui.add_space(8.0);

    let pills_height = category_pills(ui, &mut state.category, edit);
    ui.add_space(8.0);
    let changed = changed || initial_category != state.category;
    let results = results(ui.ctx(), edit.with("results"), state);
    let rows = &results.rows;
    if changed || state.selected_idx >= rows.len() {
        state.selected_idx = 0;
    }
    if !rows.is_empty() {
        state.selected_idx =
            (state.selected_idx + down + rows.len() - up % rows.len()) % rows.len();
    }
    // Leave room for the frame, outer clearance, search header and filter gaps.
    let clicked = results_with_footer(
        ui,
        &results,
        state.selected_idx,
        changed || focus || navigating,
        bounds.height() - 46.0 - header.height() - 16.0 - pills_height,
    );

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
            recent: std::mem::take(&mut state.recent),
            ..Default::default()
        };
    }
    // The host also handles Ctrl+K by constructing a fresh default state.
    // Retain the session's history across that reset, scoped to this context.
    let history = id.with("recent");
    if state.open && state.focus_requested && state.recent.is_empty() {
        state.recent = ctx.data(|data| data.get_temp(history)).unwrap_or_default();
    }
    if state.open && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
        state.open = false;
    }
    let progress = ctx.animate_bool_with_time(Id::new("palette_open_anim"), state.open, 0.14);
    let opacity = egui::emath::easing::quadratic_out(progress);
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
    let area = Modal::default_area(id)
        // Give the scroll area its full height on the initial sizing pass.
        .default_height(ctx.content_rect().height())
        .anchor(Align2::CENTER_CENTER, vec2(0.0, 8.0 * (1.0 - opacity)))
        .fade_in(false);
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
    if let Some(selection) = &response.inner {
        state.remember(selection);
        ctx.data_mut(|data| data.insert_temp(history, state.recent.clone()));
    }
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
    use PaletteAction::*;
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
    fn export_telemetry_and_tactical_queries_rank_first() {
        for (query, action) in [
            ("apng", ExportNowcastLoopApng),
            (
                "tpi",
                SelectTacticalLayer(Some(TacticalRasterLayer::TornadogenesisIndex)),
            ),
            ("zdr", ToggleDualPolBadges),
            ("snapshot", ExportSnapshotPng),
            ("Ctrl+P", ExportSnapshotPng),
            ("flashda cycle", TriggerRapidDaCycle),
            ("telemetry", ToggleDaHud),
            ("D", ToggleDaHud),
            ("clear tactical", SelectTacticalLayer(None)),
        ] {
            assert_eq!(top(query), Action(action), "{query}");
        }
    }

    #[test]
    fn tactical_filter_includes_every_layer_and_clear_only() {
        use TacticalRasterLayer::*;
        let layers = [
            FlashDaDeltaDbz,
            FlashDaDeltaUpdraft,
            FlashDaSpreadDbz,
            ProbRefl45,
            ProbUh75,
            VortTilting,
            VortStretching,
            TornadogenesisIndex,
        ];
        let state = CommandPaletteState {
            category: PaletteCategory::Tactical,
            ..Default::default()
        };
        let filtered = results(&Context::default(), Id::new("tactical"), &state);
        assert_eq!(filtered.rows.len(), layers.len() + 1);
        assert!(
            filtered
                .rows
                .iter()
                .all(|row| !PaletteCategory::Actions.includes(row))
        );
        assert!(
            filtered
                .rows
                .iter()
                .any(|row| row.selection == Action(SelectTacticalLayer(None)))
        );
        for layer in layers {
            let expected = Action(SelectTacticalLayer(Some(layer)));
            assert!(filtered.rows.iter().any(|row| row.selection == expected));
            for query in [layer.code(), layer.label(), &format!("{layer:?}")] {
                assert_eq!(top(query), expected, "{query}");
            }
        }
        assert_eq!(
            top("updraft helicity probability"),
            Action(SelectTacticalLayer(Some(ProbUh75)))
        );
    }

    #[test]
    fn catalog_includes_every_source_and_keeps_provider_ids() {
        let all = search_palette("", usize::MAX);
        assert_eq!(
            all.len(),
            16 + 9
                + all_radar_sites().len()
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
        let rows = search_palette("  ", 17);
        assert_eq!(rows[0].selection, Action(LaunchFlashDa));
        assert!(rows[..16].iter().all(|row| row.category() == "ACTION"));
        assert_eq!(rows[16].category(), "RADAR");
        for row in &rows[..16] {
            assert_eq!(
                rows.iter().filter(|r| r.selection == row.selection).count(),
                1
            );
            if let Some(key) = row.shortcut {
                assert_eq!(top(key), row.selection);
            }
        }
    }

    #[test]
    fn empty_and_long_queries_respect_result_limits() {
        assert_eq!(search_palette("", usize::MAX).len(), catalog().len());
        assert!(search_palette("KTLX", 0).is_empty());
        assert!(search_palette(&"İ".repeat(65_536), usize::MAX).is_empty());
        assert_eq!(top(&"KTLX ".repeat(4096)), SelectSite("KTLX".into()));
    }

    #[test]
    fn highlighted_runs_preserve_case_and_only_mark_complete_title_matches() {
        for (title, query, expected) in [
            ("Refresh Barnes surface", "brns surf", "Brnssurf"),
            ("KTLX", "ktx", "KTX"),
            ("KTLX", "kt tlx", "KTLX"),
            ("KTLX", "norman", ""),
            ("KTLX", "kty", ""),
            ("KTLX", "kx", ""),
            ("KTLX", "", ""),
            ("İzmir / Québec", "zmi qué", "zmiQué"),
        ] {
            let mut job = LayoutJob::default();
            append_title(&mut job, title, query, FontId::monospace(14.0));
            assert_eq!(job.text, title);
            let mut highlighted = String::new();
            for section in job.sections {
                if section.format.color == Color32::from_rgb(0x38, 0xbd, 0xf8) {
                    assert_eq!(section.format.coords.as_ref()[0].1, 700.0);
                    highlighted.push_str(&title[section.byte_range]);
                } else {
                    assert_eq!(section.format.color, TEXT);
                }
            }
            assert_eq!(highlighted, expected, "{query}");
        }
    }

    #[test]
    fn recent_selections_are_unique_capped_and_scoped_to_the_filter() {
        let mut state = CommandPaletteState::default();
        let radar = SelectSite("KTLX".into());
        for selection in [
            Action(LaunchFlashDa),
            radar.clone(),
            Action(StartRhi),
            Action(Toggle3D),
            FetchRaobStation("OUN".into()),
            Action(OpenArwenStudio),
            radar.clone(),
        ] {
            state.remember(&selection);
        }
        assert_eq!(
            state.recent,
            [
                radar.clone(),
                Action(OpenArwenStudio),
                FetchRaobStation("OUN".into()),
                Action(Toggle3D),
                Action(StartRhi),
            ]
        );
        let ctx = Context::default();
        let id = Id::new("results");
        let all = results(&ctx, id, &state);
        assert_eq!(all.rows.len(), catalog().len());
        assert_eq!(all.rows[0].selection, radar);
        assert_eq!(all.rows.iter().filter(|r| r.selection == radar).count(), 1);
        state.category = PaletteCategory::Actions;
        let actions = results(&ctx, id, &state);
        assert_eq!(actions.rows[0].selection, Action(OpenArwenStudio));
        assert!(actions.rows.iter().all(|row| row.category() == "ACTION"));
        state.query = "brns".into();
        let filtered = results(&ctx, id, &state);
        assert!(filtered.recent.is_empty());
        assert_eq!(filtered.rows[0].selection, Action(RefreshBarnesSurface));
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
            self.frame_after(0.2, events)
        }

        fn frame_after(&mut self, seconds: f64, events: Vec<Event>) -> Option<PaletteSelection> {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 700.0))),
                time: Some(self.ctx.input(|i| i.time) + seconds),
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
    fn footer_keeps_every_hint_and_the_count_visible_at_narrow_widths() {
        let ctx = Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        let mut state = CommandPaletteState {
            open: true,
            selected_idx: 13,
            ..Default::default()
        };
        let count = format!("14 / {}", catalog().len());
        for width in [166.0, 260.0, 320.0, 480.0, 604.0] {
            let screen = Rect::from_min_size(Pos2::ZERO, vec2(width, 560.0));
            let mut frame = || {
                ctx.run_ui(
                    RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| {
                        draw_command_palette(ui.ctx(), &mut state);
                    },
                )
            };
            frame();
            frame();
            let output = frame();
            let palette = ctx
                .memory(|m| m.area_rect(Id::new("command_palette")))
                .unwrap();
            assert!(screen.contains_rect(palette), "{width}: {palette:?}");
            let mut bounds = Vec::new();
            for label in NAV_HINTS
                .into_iter()
                .flat_map(|(k, a)| [k, a])
                .chain([count.as_str()])
            {
                let rect = output
                    .shapes
                    .iter()
                    .find_map(|s| {
                        if let Shape::Text(t) = &s.shape
                            && t.galley.text() == label
                        {
                            let rect = t.visual_bounding_rect();
                            assert!(s.clip_rect.contains_rect(rect), "{width}: {label}");
                            return Some(rect);
                        }
                        None
                    })
                    .unwrap_or_else(|| panic!("{width}: missing {label}"));
                assert!(palette.contains_rect(rect), "{width}: {label} {rect:?}");
                assert!(
                    bounds.iter().all(|&other| !rect.intersects(other)),
                    "{width}: {label}"
                );
                bounds.push(rect);
            }
            if width >= 604.0 {
                assert!(
                    bounds
                        .iter()
                        .all(|rect| (rect.center().y - bounds[0].center().y).abs() < 4.0)
                );
            }
        }
    }

    #[test]
    fn tab_cycles_with_wraparound_and_keeps_search_focused() {
        let mut app = Harness::open();
        app.frame(vec![key(Key::ArrowUp)]);
        for category in [
            "RADAR", "SOTA", "TACTICAL", "PRESET", "RAOB", "ACTION", "ACTION",
        ] {
            assert_eq!(app.frame(vec![key(Key::Tab)]), None);
            assert_eq!(app.state.selected_idx, 0);
            assert!(app.ctx.text_edit_focused());
            assert!(app.labels.iter().any(|(label, _)| label == category));
        }
        assert_eq!(app.state.category, PaletteCategory::All);
        let mut previous = key(Key::Tab);
        if let Event::Key { modifiers, .. } = &mut previous {
            *modifiers = Modifiers::SHIFT;
        }
        app.frame(vec![previous, Event::Text("ktlx".into())]);
        assert_eq!(app.state.category, PaletteCategory::Actions);
        assert!(
            app.labels
                .iter()
                .any(|(label, _)| label == "No matches found")
        );
        app.frame(vec![key(Key::Tab)]);
        assert_eq!(app.state.query, "ktlx");
        assert_eq!(
            app.frame(vec![key(Key::Enter)]),
            Some(SelectSite("KTLX".into()))
        );
    }

    #[test]
    fn click_filter_then_select_and_reopen_with_host_default_state() {
        let mut app = Harness::open();
        let pos = app
            .labels
            .iter()
            .find(|(label, _)| label == "Radars")
            .unwrap()
            .1;
        assert_eq!(app.click(pos), None);
        assert_eq!(app.state.category, PaletteCategory::Radars);
        assert!(app.ctx.text_edit_focused());
        app.frame(vec![Event::Text("ktlx".into())]);
        app.frame(vec![]);
        assert!(app.labels.iter().any(|(s, _)| s == "1 / 1"));
        let pos = app
            .labels
            .iter()
            .find(|(label, _)| label.starts_with("KTLX"))
            .unwrap()
            .1;
        let radar = SelectSite("KTLX".into());
        assert_eq!(app.click(pos), Some(radar.clone()));
        assert_eq!(app.state.recent, std::slice::from_ref(&radar));
        app.state = CommandPaletteState {
            open: true,
            focus_requested: true,
            ..Default::default()
        };
        app.frame(vec![]);
        app.frame(vec![]);
        assert!(app.labels.iter().any(|(label, _)| label == "RECENT"));
        assert_eq!(app.frame(vec![key(Key::Enter)]), Some(radar.clone()));
        assert_eq!(app.state.recent, [radar]);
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
        let count = format!("2 / {}", catalog().len());
        assert!(app.labels.iter().any(|(s, _)| s == &count));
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
    fn opening_glide_accepts_input_before_it_finishes() {
        let mut app = Harness::default();
        app.frame(vec![]);
        app.state.open = true;
        app.state.focus_requested = true;
        app.frame_after(0.016, vec![]);
        app.frame_after(0.016, vec![]);
        let rect = app
            .ctx
            .memory(|m| m.area_rect(Id::new("command_palette")))
            .unwrap();
        let offset = rect.center().y - 350.0;
        assert!(offset > 0.0 && offset <= 8.0, "{rect:?}");
        assert_eq!(
            app.frame_after(0.016, vec![Event::Text("apng".into()), key(Key::Enter)]),
            Some(Action(ExportNowcastLoopApng))
        );
        assert!(!app.state.open);
        assert!(!app.ctx.egui_wants_keyboard_input());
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
        assert!(app.labels.iter().any(|(s, _)| s == "0 / 0"));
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
