//! First-launch shortcuts and inline actions for panels waiting on data.

use std::sync::Arc;

use egui::emath::GuiRounding;
use egui::{
    Area, Button, Color32, Context, CursorIcon, FontId, Galley, Id, Label, Margin, Rect, RichText,
    Sense, Shape, Stroke, StrokeKind, Ui, WidgetInfo, WidgetType, epaint::RectShape, pos2, vec2,
};

use crate::theme::{
    ACCENT_PRIMARY as SKY, BG_CANVAS, GLASS_PILL, GLASS_RIM, GLASS_SPECULAR, RADIUS_CARD,
    RADIUS_CHIP, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_kit::{glass_frame, paint_glass_panel};

/// Keep this with the host's UI state. The host can persist the flag across launches.
#[derive(Clone, Debug, Default)]
pub struct OnboardingState {
    pub hint_dismissed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintShortcutAction {
    OpenPalette,
    OpenSharpPyRs,
    RefreshBarnes,
    LaunchFlashDa,
    ToggleCompare,
    Dismiss,
}

const SHORTCUTS: [(&str, &str, HintShortcutAction); 6] = [
    ("Ctrl+K", "Jump Anywhere", HintShortcutAction::OpenPalette),
    ("S", "SHARPpyRS", HintShortcutAction::OpenSharpPyRs),
    ("B", "Live Barnes SFC", HintShortcutAction::RefreshBarnes),
    ("F", "7s FlashDA", HintShortcutAction::LaunchFlashDa),
    ("C", "Compare", HintShortcutAction::ToggleCompare),
    ("x", "Dismiss shortcuts", HintShortcutAction::Dismiss),
];

const HEIGHT: f32 = 28.0;
const GAP: f32 = 8.0;
const EDGE: f32 = 3.0;
const LABEL_GAP: f32 = 5.0;

struct Pill {
    key: Arc<Galley>,
    label: &'static str,
    text: Option<Arc<Galley>>,
    action: HintShortcutAction,
}

impl Pill {
    fn key_width(&self) -> f32 {
        (self.key.size().x + 10.0).max(20.0)
    }

    fn width(&self, spacing: f32) -> f32 {
        self.key_width() + spacing + self.text.as_ref().map_or(0.0, |t| LABEL_GAP + t.size().x)
    }

    fn paint(self, ui: &Ui, cap: Rect, hot: bool) {
        let painter = ui.painter();
        let fill = if hot { SKY } else { SKY.gamma_multiply(0.12) };
        let rim = if hot { SKY } else { GLASS_SPECULAR };
        let stroke = Stroke::new(painter.pixels_per_point().recip(), rim);
        painter.rect(cap, 5.0, fill, stroke, StrokeKind::Inside);
        painter.galley(
            cap.center() - self.key.size() * 0.5,
            self.key,
            if hot { BG_CANVAS } else { SKY },
        );
        if let Some(text) = self.text {
            let origin = cap.right_center() + vec2(LABEL_GAP, -text.size().y * 0.5);
            painter.galley(
                origin,
                text,
                if hot { TEXT_PRIMARY } else { TEXT_SECONDARY },
            );
        }
    }
}

/// Draw after `chrome::draw_bottom_transport` so loading and stacked rows are accounted for.
/// Keyboard handling stays with the host. Dismissal updates the flag before returning.
pub fn draw_hint_ribbon(ctx: &Context, state: &mut OnboardingState) -> Option<HintShortcutAction> {
    if state.hint_dismissed {
        return None;
    }

    let bounds = ctx.content_rect().shrink(GAP);
    let bottom = ctx.memory(|memory| {
        memory
            .area_rect(Id::new("hud_transport"))
            .map_or(bounds.bottom() - 64.0, |r| r.top() - GAP)
    });
    if bottom - HEIGHT < bounds.top() {
        return None;
    }

    // Measure with the active workstation fonts. Reuse the same galleys for painting.
    let mut pills = ctx.fonts_mut(|fonts| {
        SHORTCUTS.map(|(key, label, action)| {
            let key =
                fonts.layout_no_wrap(key.into(), FontId::monospace(11.5), Color32::PLACEHOLDER);
            let text = (action != HintShortcutAction::Dismiss).then(|| {
                fonts.layout_no_wrap(
                    label.into(),
                    FontId::proportional(12.0),
                    Color32::PLACEHOLDER,
                )
            });
            Pill {
                key,
                text,
                label,
                action,
            }
        })
    });
    let mut spacing = 12.0;
    let mut width = 2.0 * EDGE + pills.iter().map(|p| p.width(spacing)).sum::<f32>();
    if width > bounds.width() {
        let keys = 2.0 * EDGE + pills.iter().map(Pill::key_width).sum::<f32>();
        spacing = ((bounds.width() - keys) / pills.len() as f32).min(10.0);
        if spacing < 2.0 {
            return None;
        }
        width = keys + spacing * pills.len() as f32;
        for pill in &mut pills {
            pill.text = None;
        }
    }
    let rect = Rect::from_center_size(
        pos2(bounds.center().x, bottom - HEIGHT * 0.5),
        vec2(width, HEIGHT),
    );

    Area::new(Id::new("onboarding_hint_ribbon"))
        .fixed_pos(rect.min)
        .default_size(rect.size())
        .constrain(false)
        .fade_in(false)
        .sense(Sense::hover())
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            let mut left = rect.left() + EDGE;
            let mut clicked = None;
            // Resolve clicks before painting so even the dismissal frame is clear.
            let controls = pills.map(|pill| {
                let width = pill.width(spacing);
                let target = Rect::from_min_size(pos2(left, rect.top()), vec2(width, HEIGHT));
                left += width;
                let response = ui
                    .interact(target, ui.id().with(pill.label), Sense::click())
                    .on_hover_cursor(CursorIcon::PointingHand);
                response.widget_info(|| {
                    WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), pill.label)
                });
                let hot = response.hovered() || response.has_focus();
                if response.clicked() {
                    clicked = Some(pill.action);
                } else if pill.text.is_none() {
                    response.on_hover_text(pill.label);
                }
                let cap = Rect::from_min_size(
                    target.min + vec2(spacing * 0.5, 5.0),
                    vec2(pill.key_width(), 18.0),
                );
                (pill, cap, hot)
            });

            if clicked == Some(HintShortcutAction::Dismiss) {
                state.hint_dismissed = true;
                return clicked;
            }
            paint_glass_panel(ui.painter(), rect, HEIGHT * 0.5, false);
            for (pill, cap, hot) in controls {
                pill.paint(ui, cap, hot);
            }
            clicked
        })
        .inner
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmptyStateAction {
    Primary,
    Secondary,
}

fn card_actions(ui: &mut Ui, primary: &str, secondary: Option<&str>) -> Option<EmptyStateAction> {
    let px = ui.painter().pixels_per_point().recip();
    ui.spacing_mut().button_padding = vec2(11.0, 6.0);
    let button = |label: &str, ink| {
        Button::new(RichText::new(label).size(13.0).color(ink))
            .min_size(vec2(0.0, 32.0))
            .corner_radius(RADIUS_CHIP)
            .wrap()
    };
    // Reserve a layer behind the native button so the glow follows wrapped text.
    let glow = ui.painter().add(Shape::Noop);
    let primary = ui
        .add(button(primary, BG_CANVAS).fill(SKY).stroke(Stroke::NONE))
        .on_hover_cursor(CursorIcon::PointingHand);
    let hot = primary.hovered() || primary.has_focus();
    let color = SKY.gamma_multiply(if hot { 0.48 } else { 0.22 });
    ui.painter().set(
        glow,
        RectShape::filled(primary.rect.expand(px), RADIUS_CHIP + px, color).with_blur_width(8.0),
    );
    let secondary_clicked = secondary.is_some_and(|label| {
        ui.add(
            button(label, TEXT_SECONDARY)
                .fill(GLASS_PILL)
                .stroke(Stroke::new(px, GLASS_SPECULAR)),
        )
        .on_hover_cursor(CursorIcon::PointingHand)
        .clicked()
    });
    if primary.clicked() {
        Some(EmptyStateAction::Primary)
    } else if secondary_clicked {
        Some(EmptyStateAction::Secondary)
    } else {
        None
    }
}

/// An inline card for Compare, SHARPpyRS or Meteogram. The caller handles the chosen action.
pub fn draw_empty_state_card(
    ui: &mut Ui,
    title: &str,
    subtitle: &str,
    primary_cta: &str,
    secondary_cta: Option<&str>,
) -> Option<EmptyStateAction> {
    let ppp = ui.painter().pixels_per_point();
    let px = ppp.recip();
    let card = glass_frame(RADIUS_CARD, true)
        .stroke(Stroke::new(px, GLASS_RIM))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_width(ui.available_width().min(380.0));
                ui.spacing_mut().item_spacing = vec2(10.0, 8.0);
                ui.add(
                    Label::new(RichText::new(title).size(17.0).strong().color(TEXT_PRIMARY)).wrap(),
                );
                ui.add(Label::new(RichText::new(subtitle).size(13.0).color(TEXT_SECONDARY)).wrap());
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| card_actions(ui, primary_cta, secondary_cta))
                    .inner
            })
            .inner
        });
    let rect = card.response.rect.round_to_pixels(ppp);
    if rect.width() > 2.0 * RADIUS_CARD {
        ui.painter().hline(
            rect.left() + RADIUS_CARD..=rect.right() - RADIUS_CARD,
            rect.top() + 0.5 * px,
            Stroke::new(px, GLASS_SPECULAR),
        );
    }
    card.inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput};

    fn frame<T>(
        ctx: &Context,
        width: f32,
        events: Vec<Event>,
        mut draw: impl FnMut(&mut Ui) -> T,
    ) -> (FullOutput, T) {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, 480.0))),
            events,
            ..Default::default()
        };
        let mut result = None;
        let output = ctx.run_ui(input, |ui| result = Some(draw(ui)));
        (output, result.unwrap())
    }

    fn pointer(pos: Pos2, pressed: bool) -> Vec<Event> {
        vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                pressed,
                button: PointerButton::Primary,
                modifiers: Modifiers::NONE,
            },
        ]
    }

    fn text(output: &FullOutput) -> impl Iterator<Item = (&str, Rect)> {
        output.shapes.iter().filter_map(|s| match &s.shape {
            Shape::Text(t) => Some((t.galley.text(), t.visual_bounding_rect())),
            _ => None,
        })
    }

    fn center(output: &FullOutput, label: &str) -> Pos2 {
        text(output)
            .find(|(s, _)| *s == label)
            .unwrap_or_else(|| panic!("missing {label:?}"))
            .1
            .center()
    }

    #[test]
    fn every_key_and_caption_dispatches_once_without_dismissing() {
        use HintShortcutAction::*;
        let ctx = Context::default();
        let mut state = OnboardingState::default();
        assert!(!state.hint_dismissed);
        let mut draw = |ui: &mut Ui| draw_hint_ribbon(ui.ctx(), &mut state);
        frame(&ctx, 960.0, vec![], &mut draw);
        let (out, idle) = frame(&ctx, 960.0, vec![], &mut draw);
        assert_eq!(idle, None);
        for (key, label, expected) in [
            ("Ctrl+K", "Jump Anywhere", OpenPalette),
            ("S", "SHARPpyRS", OpenSharpPyRs),
            ("B", "Live Barnes SFC", RefreshBarnes),
            ("F", "7s FlashDA", LaunchFlashDa),
            ("C", "Compare", ToggleCompare),
        ] {
            for caption in [key, label] {
                let pos = center(&out, caption);
                assert_eq!(frame(&ctx, 960.0, pointer(pos, true), &mut draw).1, None);
                assert_eq!(
                    frame(&ctx, 960.0, pointer(pos, false), &mut draw).1,
                    Some(expected)
                );
                assert_eq!(frame(&ctx, 960.0, vec![], &mut draw).1, None);
            }
        }
        assert!(!state.hint_dismissed);
    }

    #[test]
    fn dismissal_clears_the_ribbon_and_returns_pointer_input_to_the_map() {
        let ctx = Context::default();
        let mut state = OnboardingState::default();
        let mut draw = |ui: &mut Ui| {
            let map = ui.interact(ui.max_rect(), Id::new("map"), Sense::click_and_drag());
            (draw_hint_ribbon(ui.ctx(), &mut state), map.clicked())
        };
        frame(&ctx, 800.0, vec![], &mut draw);
        let pos = center(&frame(&ctx, 800.0, vec![], &mut draw).0, "x");
        frame(&ctx, 800.0, pointer(pos, true), &mut draw);
        let (out, result) = frame(&ctx, 800.0, pointer(pos, false), &mut draw);
        assert_eq!(result, (Some(HintShortcutAction::Dismiss), false));
        assert_eq!(text(&out).count(), 0);
        let (out, result) = frame(&ctx, 800.0, vec![], &mut draw);
        assert_eq!(result, (None, false));
        assert!(
            !out.shapes
                .iter()
                .any(|s| matches!(s.shape, Shape::Text(_) | Shape::Rect(_)))
        );
        frame(&ctx, 800.0, pointer(pos, true), &mut draw);
        assert_eq!(
            frame(&ctx, 800.0, pointer(pos, false), &mut draw).1,
            (None, true)
        );
        assert!(state.hint_dismissed);
    }

    #[test]
    fn ribbon_tracks_the_top_of_the_transport() {
        let ctx = Context::default();
        let mut state = OnboardingState::default();
        for y in [420.0, 368.0] {
            let mut draw = |ui: &mut Ui| {
                Area::new(Id::new("hud_transport"))
                    .fixed_pos(pos2(180.0, y))
                    .constrain(false)
                    .show(ui.ctx(), |ui| ui.set_min_size(vec2(600.0, 44.0)));
                draw_hint_ribbon(ui.ctx(), &mut state);
            };
            frame(&ctx, 960.0, vec![], &mut draw);
            let out = frame(&ctx, 960.0, vec![], &mut draw).0;
            let ribbon = ctx
                .memory(|m| m.area_rect(Id::new("onboarding_hint_ribbon")))
                .unwrap();
            assert!((ribbon.center().x - 480.0).abs() <= 1.0);
            assert_eq!(ribbon.height(), 28.0);
            assert_eq!(ribbon.bottom(), y - 8.0);
            assert_eq!(text(&out).count(), 11);
            assert!(text(&out).all(|(_, r)| ribbon.contains_rect(r)));
        }
    }

    #[test]
    fn resizing_keeps_all_compact_keys_in_one_row_and_clickable() {
        let ctx = Context::default();
        crate::theme::apply_radarscope_theme(&ctx);
        ctx.set_pixels_per_point(1.25);
        let mut state = OnboardingState::default();
        let mut draw = |ui: &mut Ui| draw_hint_ribbon(ui.ctx(), &mut state);
        frame(&ctx, 960.0, vec![], &mut draw);
        assert_eq!(text(&frame(&ctx, 960.0, vec![], &mut draw).0).count(), 11);
        for width in [320.0, 200.0] {
            let out = frame(&ctx, width, vec![], &mut draw).0;
            let keys: Vec<_> = text(&out).map(|(key, _)| key).collect();
            assert_eq!(keys, ["Ctrl+K", "S", "B", "F", "C", "x"]);
            let mut right = 0.0;
            for (_, r) in text(&out) {
                assert!(r.left() > right && r.right() < width);
                assert!((r.center().y - center(&out, "S").y).abs() < 4.0);
                right = r.right();
            }
            for (key, _, action) in &SHORTCUTS[..5] {
                let pos = center(&out, key);
                frame(&ctx, width, pointer(pos, true), &mut draw);
                assert_eq!(
                    frame(&ctx, width, pointer(pos, false), &mut draw).1,
                    Some(*action)
                );
            }
        }
        assert_eq!(text(&frame(&ctx, 96.0, vec![], &mut draw).0).count(), 0);
        assert_eq!(text(&frame(&ctx, 960.0, vec![], &mut draw).0).count(), 11);
    }

    #[test]
    fn card_highlight_stays_one_physical_pixel_across_display_scales() {
        for ppp in [1.0, 1.25, 1.5, 1.75, 2.0] {
            let ctx = Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            ctx.set_pixels_per_point(ppp);
            let (out, _) = frame(&ctx, 414.0, vec![], |ui| {
                ui.add_space(3.25);
                draw_empty_state_card(
                    ui,
                    "Compare",
                    "Select a run.",
                    "Launch FlashDA Nowcast",
                    Some("Open ArWen Studio"),
                )
            });
            let (points, stroke) = out
                .shapes
                .iter()
                .find_map(|shape| match &shape.shape {
                    Shape::LineSegment { points, stroke } if stroke.color == GLASS_SPECULAR => {
                        Some((points, stroke))
                    }
                    _ => None,
                })
                .expect("top reflection");
            assert_eq!(points[0].y, points[1].y);
            assert!((stroke.width * ppp - 1.0).abs() < 0.001);
            assert!(((points[0].y * ppp).fract() - 0.5).abs() < 0.001);
            assert!(text(&out).all(|(_, rect)| rect.left() >= 0.0 && rect.right() <= 414.0));
        }
    }

    #[test]
    fn card_dispatches_both_actions_and_omits_the_optional_button() {
        for (width, secondary) in [
            (500.0, Some("Back to map")),
            (200.0, Some("Back to map")),
            (300.0, None),
        ] {
            let ctx = Context::default();
            crate::theme::apply_radarscope_theme(&ctx);
            let subtitle = "Run a simulation to compare the forecast with the latest radar scan.";
            let draw = |ui: &mut Ui| {
                draw_empty_state_card(ui, "Compare", subtitle, "Run simulation", secondary)
            };
            let (out, idle) = frame(&ctx, width, vec![], draw);
            assert_eq!(idle, None);
            assert!(text(&out).any(|(s, _)| s == subtitle));
            assert!(text(&out).all(|(_, rect)| rect.left() >= 0.0 && rect.right() <= width));
            assert_eq!(
                text(&out).any(|(s, _)| s == "Back to map"),
                secondary.is_some()
            );
            if let Some(label) = secondary {
                let primary = center(&out, "Run simulation");
                let alternate = center(&out, label);
                if width == 200.0 {
                    assert!(alternate.y > primary.y + 28.0);
                } else {
                    assert!((alternate.y - primary.y).abs() < 4.0);
                }
            }
            for (label, expected) in [
                ("Compare", None),
                ("Run simulation", Some(EmptyStateAction::Primary)),
                ("Back to map", Some(EmptyStateAction::Secondary)),
            ] {
                if secondary.is_none() && label == "Back to map" {
                    continue;
                }
                let pos = center(&out, label);
                assert_eq!(frame(&ctx, width, pointer(pos, true), draw).1, None);
                assert_eq!(frame(&ctx, width, pointer(pos, false), draw).1, expected);
            }
        }
    }
}
