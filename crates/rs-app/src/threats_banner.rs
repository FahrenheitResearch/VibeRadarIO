//! Compact map overlay for the highest-priority radar and sounding diagnostics.

use crate::{theme, ui_kit};
use egui::text::{LayoutJob, TextWrapping};
use egui::{Color32, FontId, Id, Rect, Sense, Stroke, StrokeKind, WidgetInfo, WidgetType, vec2};
use rs_core::{SharpHazardType, SharpSoundingAnalysis};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThreatSeverity {
    #[allow(dead_code, reason = "Current detection thresholds start at High")]
    Elevated,
    High,
    Extreme,
}

impl ThreatSeverity {
    fn accent(self) -> Color32 {
        match self {
            Self::Extreme => theme::ACCENT_CRIMSON,
            Self::High => theme::ACCENT_AMBER,
            Self::Elevated => theme::ACCENT_CYAN,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThreatItem {
    pub severity: ThreatSeverity,
    pub tag: String,
    pub detail: String,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ThreatBannerAction {
    FocusLatLon { lat: f64, lon: f64, label: String },
    OpenSharpPyRs,
}

/// Return up to five detections in descending severity and tag order.
pub fn collect_active_threats(
    dualpol: &rs_arwen::DualPolNowcastReport,
    cells: &[rs_arwen::TrackedStormCell],
    sharp: Option<&SharpSoundingAnalysis>,
) -> Vec<ThreatItem> {
    use ThreatSeverity::{Extreme, High};

    let mut threats = Vec::new();
    for t in &dualpol.tds_3d {
        threats.push(ThreatItem {
            severity: Extreme,
            tag: format!("TDS {:.1}km", t.debris_top_km_agl),
            detail: format!(
                "Debris signature candidate on {} tilts, minimum CC {:.2}",
                t.tilts_detected, t.min_cc
            ),
            lat: Some(t.lat),
            lon: Some(t.lon),
        });
    }
    if let Some(s) = sharp {
        let hazard = match s.hazard {
            SharpHazardType::PdsTor => Some((Extreme, "PDS TOR")),
            SharpHazardType::Tor => Some((High, "TOR ENV")),
            _ => None,
        };
        if let Some((severity, tag)) = hazard {
            threats.push(ThreatItem {
                severity,
                tag: tag.into(),
                detail: if s.hazard_reason.is_empty() {
                    "Open the SHARPpyRS sounding".into()
                } else {
                    s.hazard_reason.clone()
                },
                lat: None,
                lon: None,
            });
        }
    }
    for z in dualpol.zdr_columns.iter().filter(|z| z.peak_zdr_db >= 2.0) {
        threats.push(ThreatItem {
            severity: High,
            tag: format!("ZDR +{:.1}dB", z.peak_zdr_db),
            detail: format!(
                "ZDR column extends {:.1} km above the freezing level",
                z.max_height_above_0c_km
            ),
            lat: Some(z.lat),
            lon: Some(z.lon),
        });
    }
    for cell in cells.iter().filter(|cell| cell.max_dbz >= 58.0) {
        threats.push(ThreatItem {
            severity: if cell.max_dbz >= 65.0 { Extreme } else { High },
            tag: format!("{} {:.0}dBZ", cell.id, cell.max_dbz),
            detail: format!(
                "Cell {} moving {} at {:.0} kt",
                cell.id,
                cell.compass_8(),
                cell.motion_speed_kt
            ),
            lat: Some(cell.lat),
            lon: Some(cell.lon),
        });
    }
    threats.sort_by(|a, b| (b.severity, &b.tag).cmp(&(a.severity, &a.tag)));
    threats.truncate(5);
    threats
}

const BANNER_ID: &str = "active_storm_threats";
const HEIGHT: f32 = 32.0;
const GAP: f32 = 4.0;
const TOGGLE_WIDTH: f32 = 102.0;

fn pill(ui: &egui::Ui, rect: Rect, id: Id, label: &str, accent: Color32) -> egui::Response {
    let response = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), label));
    let highlight = response.hovered() || response.has_focus();
    ui.painter().rect(
        rect,
        theme::RADIUS_PILL,
        accent.gamma_multiply(if highlight { 0.26 } else { 0.12 }),
        Stroke::new(
            1.0,
            accent.gamma_multiply(if highlight { 0.9 } else { 0.45 }),
        ),
        StrokeKind::Inside,
    );
    response
}

fn draw_toggle(
    ui: &egui::Ui,
    slot: Rect,
    toggle_id: Id,
    collapsed: bool,
    count: usize,
    severity: ThreatSeverity,
) {
    let ctx = ui.ctx();
    let painter = ui.painter();
    let title = format!("THREATS ({})", count);
    let toggle = pill(ui, slot, toggle_id, &title, theme::TEXT_MUTED);
    if toggle
        .on_hover_text(if collapsed {
            "Show threats"
        } else {
            "Collapse threats"
        })
        .clicked()
    {
        ctx.data_mut(|d| d.insert_temp(toggle_id, !collapsed));
        ctx.request_repaint();
    }
    ui_kit::paint_pulse_dot(
        painter,
        slot.left_center() + vec2(11.0, 0.0),
        3.0,
        severity.accent(),
        ctx.input(|i| i.time),
    );
    painter.text(
        slot.center(),
        egui::Align2::CENTER_CENTER,
        title,
        FontId::proportional(11.0),
        theme::TEXT_PRIMARY,
    );
    let c = slot.right_center() - vec2(11.0, 0.0);
    let dy = if collapsed { 1.5 } else { -1.5 };
    painter.add(egui::Shape::line(
        vec![c + vec2(-3.0, -dy), c + vec2(0.0, dy), c + vec2(3.0, -dy)],
        Stroke::new(1.4, theme::TEXT_SECONDARY),
    ));
}

/// Show the leading threats in priority order. Collapse state belongs to this egui context.
pub fn draw_active_threats_banner(
    ctx: &egui::Context,
    threats: &[ThreatItem],
    anchor_top_left: egui::Pos2,
    max_width: f32,
) -> Option<ThreatBannerAction> {
    let first = threats.first()?;
    let screen = ctx.content_rect();
    let limit = max_width.min(screen.width());
    if limit < 180.0
        || max_width.is_nan()
        || screen.height() < HEIGHT
        || !anchor_top_left.is_finite()
    {
        return None;
    }

    let id = Id::new(BANNER_ID);
    let toggle_id = id.with("collapsed");
    let collapsed = ctx.data(|d| d.get_temp::<bool>(toggle_id).unwrap_or_default());
    let mut width = TOGGLE_WIDTH + 2.0 * GAP;
    let mut pills = Vec::new();
    // Keep the leading action available even when only a shortened label fits.
    // Additional pills are shown only if the entire tag fits.
    if !collapsed {
        for item in threats.iter().take(3) {
            let room = limit - width - GAP;
            if room < 32.0 {
                break;
            }
            let mut job = LayoutJob::simple_singleline(
                item.tag.clone(),
                FontId::monospace(11.5),
                Color32::PLACEHOLDER,
            );
            job.wrap = TextWrapping::truncate_at_width(room - 16.0);
            let galley = ctx.fonts_mut(|fonts| fonts.layout_job(job));
            if galley.elided && !pills.is_empty() {
                break;
            }
            let w = (galley.size().x + 16.0).ceil().min(room);
            width += GAP + w;
            pills.push((item, galley, w));
        }
    }

    let size = vec2(width, HEIGHT);
    let pos = Rect::from_min_max(screen.min, screen.max - size).clamp(anchor_top_left);
    let rect = Rect::from_min_size(pos, size);
    egui::Area::new(id)
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .default_size(size)
        .constrain(false)
        .fade_in(false)
        .sense(Sense::hover())
        .show(ctx, |ui| {
            ui.set_min_size(size);
            let painter = ui.painter();
            ui_kit::paint_glass_panel(painter, rect, theme::RADIUS_CARD, true);
            let mut slot = rect.shrink(GAP);
            slot.set_width(TOGGLE_WIDTH);
            draw_toggle(
                ui,
                slot,
                toggle_id,
                collapsed,
                threats.len(),
                first.severity,
            );

            let mut action = None;
            for (index, (item, galley, w)) in pills.into_iter().enumerate() {
                slot =
                    Rect::from_min_size(slot.right_top() + vec2(GAP, 0.0), vec2(w, slot.height()));
                let accent = item.severity.accent();
                // A new scan can replace an item between pointer press and release.
                let key = id.with((
                    index,
                    &item.tag,
                    item.lat.map(f64::to_bits),
                    item.lon.map(f64::to_bits),
                ));
                let response = pill(ui, slot, key, &item.tag, accent);
                painter.with_clip_rect(slot).galley(
                    slot.center() - galley.size() * 0.5,
                    galley,
                    theme::TEXT_PRIMARY.lerp_to_gamma(accent, 0.44),
                );
                if response
                    .on_hover_ui(|ui| {
                        ui.strong(&item.tag);
                        ui.label(&item.detail);
                    })
                    .clicked()
                {
                    action = match (item.lat, item.lon) {
                        (Some(lat), Some(lon)) if lat.is_finite() && lon.is_finite() => {
                            Some(ThreatBannerAction::FocusLatLon {
                                lat,
                                lon,
                                label: item.tag.clone(),
                            })
                        }
                        (None, None) => Some(ThreatBannerAction::OpenSharpPyRs),
                        _ => None,
                    };
                }
            }
            action
        })
        .inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, Pos2, RawInput, Shape, pos2};
    use rs_arwen::{
        CellTrend, DualPolNowcastReport, Tds3DSignature, TrackedStormCell, ZdrColumnSignature,
    };

    fn cell(id: &str, max_dbz: f32) -> TrackedStormCell {
        TrackedStormCell {
            id: id.into(),
            lat: 35.41,
            lon: -97.52,
            max_dbz,
            area_km2: 12.0,
            motion_dir_deg: 90.0,
            motion_speed_kt: 25.0,
            dbz_trend_per_10m: 0.0,
            trend: CellTrend::Steady,
            history_lat_lon: vec![],
            forecast_rings: vec![],
            cone_polygon_lat_lon: vec![],
        }
    }

    fn sounding(hazard: SharpHazardType) -> SharpSoundingAnalysis {
        SharpSoundingAnalysis {
            hazard,
            ..Default::default()
        }
    }

    #[test]
    fn sorts_by_severity_then_tag_descending_before_capping() {
        let debris = Tds3DSignature {
            lat: 35.2,
            lon: -97.4,
            debris_top_km_agl: 4.8,
            min_cc: 0.65,
            peak_ref_dbz: 56.0,
            max_delta_vr_mps: 31.0,
            tilts_detected: 4,
        };
        let report = DualPolNowcastReport {
            tds_3d: vec![
                debris.clone(),
                Tds3DSignature {
                    debris_top_km_agl: 5.3,
                    ..debris
                },
            ],
            ..Default::default()
        };
        let cells = [
            cell("Z9", 58.0),
            cell("B2", 64.9),
            cell("A1", 65.0),
            cell("C3", 61.0),
        ];
        let threats =
            collect_active_threats(&report, &cells, Some(&sounding(SharpHazardType::PdsTor)));
        use ThreatSeverity::{Extreme, High};
        assert_eq!(
            threats
                .iter()
                .map(|t| (t.severity, t.tag.as_str()))
                .collect::<Vec<_>>(),
            [
                (Extreme, "TDS 5.3km"),
                (Extreme, "TDS 4.8km"),
                (Extreme, "PDS TOR"),
                (Extreme, "A1 65dBZ"),
                (High, "Z9 58dBZ")
            ]
        );
        assert_eq!((threats[1].lat, threats[1].lon), (Some(35.2), Some(-97.4)));
        assert_eq!((threats[2].lat, threats[2].lon), (None, None));
        assert!(threats.iter().all(|item| !item.detail.is_empty()));
    }

    #[test]
    fn thresholds_use_unrounded_values_and_only_tornado_soundings_qualify() {
        let mut report = DualPolNowcastReport::default();
        for peak_zdr_db in [1.99, 2.0, 3.6] {
            report.zdr_columns.push(ZdrColumnSignature {
                lat: 35.1,
                lon: -97.2,
                peak_zdr_db,
                max_height_above_0c_km: 1.5,
                area_km2: 4.0,
                tilts_detected: 2,
            });
        }
        let cells = [cell("A1", 57.99), cell("B2", 58.0), cell("C3", 64.99)];
        let threats =
            collect_active_threats(&report, &cells, Some(&sounding(SharpHazardType::Tor)));
        assert!(threats.iter().all(|t| t.severity == ThreatSeverity::High));
        assert_eq!(
            threats.iter().map(|t| t.tag.as_str()).collect::<Vec<_>>(),
            [
                "ZDR +3.6dB",
                "ZDR +2.0dB",
                "TOR ENV",
                "C3 65dBZ",
                "B2 58dBZ"
            ]
        );
        assert_eq!((threats[0].lat, threats[0].lon), (Some(35.1), Some(-97.2)));
        assert_eq!((threats[2].lat, threats[2].lon), (None, None));
        let quiet = collect_active_threats(
            &Default::default(),
            &cells[..1],
            Some(&sounding(SharpHazardType::MrglTor)),
        );
        assert!(quiet.is_empty());
    }

    struct Banner {
        ctx: Context,
        items: Vec<ThreatItem>,
        anchor: Pos2,
        width: f32,
        screen: Rect,
    }

    impl Banner {
        fn new() -> Self {
            let ctx = Context::default();
            theme::apply_radarscope_theme(&ctx);
            Self {
                ctx,
                items: collect_active_threats(
                    &Default::default(),
                    &[cell("A1", 66.0), cell("B2", 60.0), cell("C3", 59.0)],
                    Some(&sounding(SharpHazardType::Tor)),
                ),
                anchor: pos2(24.0, 30.0),
                width: 560.0,
                screen: Rect::from_min_size(Pos2::ZERO, vec2(640.0, 320.0)),
            }
        }

        fn frame(&self, events: Vec<Event>) -> (FullOutput, Option<ThreatBannerAction>) {
            let mut action = None;
            let input = RawInput {
                screen_rect: Some(self.screen),
                events,
                ..Default::default()
            };
            let out = self.ctx.run_ui(input, |ui| {
                action = draw_active_threats_banner(ui.ctx(), &self.items, self.anchor, self.width);
            });
            (out, action)
        }

        fn render(&self) -> FullOutput {
            // Allow egui's floating area to complete its sizing pass.
            self.frame(vec![]);
            self.frame(vec![]).0
        }

        fn click(&self, label: &str) -> Option<ThreatBannerAction> {
            let pos = locate(&self.render(), label).expect("visible pill");
            let button = |pressed| Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            assert_eq!(
                self.frame(vec![Event::PointerMoved(pos), button(true)]).1,
                None
            );
            self.frame(vec![button(false)]).1
        }

        fn bounds(&self) -> Option<Rect> {
            self.ctx.memory(|m| m.area_rect(Id::new(BANNER_ID)))
        }
    }

    fn locate(output: &FullOutput, label: &str) -> Option<Pos2> {
        output.shapes.iter().find_map(|s| match &s.shape {
            Shape::Text(text) if text.galley.text() == label => {
                Some(text.visual_bounding_rect().center())
            }
            _ => None,
        })
    }

    #[test]
    fn empty_or_too_narrow_creates_no_area() {
        let mut banner = Banner::new();
        banner.width = 179.9;
        assert_eq!(banner.frame(vec![]).1, None);
        assert_eq!(banner.bounds(), None);
        banner.width = 500.0;
        banner.items = collect_active_threats(&Default::default(), &[], None);
        assert!(banner.items.is_empty());
        assert_eq!(banner.frame(vec![]).1, None);
        assert_eq!(banner.bounds(), None);
    }

    #[test]
    fn hundred_threats_are_ranked_before_capping_and_render_only_three_pills() {
        let cells: Vec<_> = (0..100).map(|i| cell(&format!("C{i:02}"), 66.0)).collect();
        let report = DualPolNowcastReport::default();
        let ranked = collect_active_threats(&report, &cells, None);
        assert_eq!(ranked.len(), 5);
        assert_eq!(ranked[0].tag, "C99 66dBZ");
        assert_eq!(ranked[4].tag, "C95 66dBZ");

        // The public renderer can also receive an uncapped slice.
        let mut banner = Banner::new();
        banner.items = cells
            .iter()
            .rev()
            .flat_map(|cell| collect_active_threats(&report, std::slice::from_ref(cell), None))
            .collect();
        let out = banner.render();
        assert!(locate(&out, "THREATS (100)").is_some());
        for (index, item) in banner.items.iter().enumerate() {
            assert_eq!(locate(&out, &item.tag).is_some(), index < 3);
        }
        banner.screen = Rect::ZERO;
        assert_eq!(banner.frame(vec![]).1, None);
    }

    #[test]
    fn toggle_keeps_count_and_restores_only_three_pills() {
        let banner = Banner::new();
        let title = "THREATS (4)";
        let out = banner.render();
        for tag in [title, "A1 66dBZ", "TOR ENV", "C3 59dBZ"] {
            assert!(locate(&out, tag).is_some());
        }
        assert!(locate(&out, "B2 60dBZ").is_none());
        let expanded = banner.bounds().unwrap();
        assert_eq!(expanded.min, banner.anchor);
        assert_eq!(banner.click(title), None);
        let out = banner.render();
        assert!(locate(&out, title).is_some());
        assert!(
            banner
                .items
                .iter()
                .all(|item| locate(&out, &item.tag).is_none())
        );
        assert!(banner.bounds().unwrap().width() < expanded.width());
        assert_eq!(banner.click(title), None);
        assert!(locate(&banner.render(), "A1 66dBZ").is_some());
        assert_eq!(banner.bounds(), Some(expanded));
    }

    #[test]
    fn clicks_focus_the_cell_or_open_the_sounding_once() {
        let banner = Banner::new();
        assert_eq!(
            banner.click("A1 66dBZ"),
            Some(ThreatBannerAction::FocusLatLon {
                lat: 35.41,
                lon: -97.52,
                label: "A1 66dBZ".into(),
            })
        );
        assert_eq!(banner.frame(vec![]).1, None);
        assert_eq!(
            banner.click("TOR ENV"),
            Some(ThreatBannerAction::OpenSharpPyRs)
        );
        assert_eq!(banner.frame(vec![]).1, None);
    }

    #[test]
    fn labels_stay_legible_across_widths_and_at_the_screen_edge() {
        let mut banner = Banner::new();
        banner.anchor = banner.screen.max;
        for width in [180.0, 201.0, 252.0, 310.0, 490.0] {
            banner.width = width;
            let out = banner.render();
            let audit = crate::visual_qa::audit_egui_output(&out, banner.screen);
            assert!(audit.text_shapes_checked >= 2);
            assert!(audit.clipped_or_offscreen_texts.is_empty(), "{audit:?}");
            assert_eq!(audit.non_finite_geometry_count, 0);
            assert_eq!(audit.negative_size_count, 0);
            assert!(audit.min_glass_text_contrast >= 4.5, "{audit:?}");
            assert!(banner.bounds().unwrap().width() <= width);
        }
    }

    #[test]
    fn narrow_strip_clamps_to_screen_and_keeps_top_action() {
        let mut banner = Banner::new();
        banner.width = 180.0;
        banner.anchor = pos2(900.0, 500.0);
        let out = banner.render();
        let bounds = banner.bounds().unwrap();
        assert!(banner.screen.contains_rect(bounds));
        assert_eq!(bounds.max, banner.screen.max);
        assert!(bounds.width() <= banner.width);
        assert!(locate(&out, "TOR ENV").is_none());
        assert!(matches!(
            banner.click("A1 66dBZ"),
            Some(ThreatBannerAction::FocusLatLon { .. })
        ));

        banner.width = 500.0;
        banner.screen.set_width(190.0);
        banner.anchor = pos2(-200.0, -5.0);
        banner.render();
        let bounds = banner.bounds().unwrap();
        assert!(banner.screen.contains_rect(bounds));
        assert_eq!(bounds.min, banner.screen.min);
    }
}
