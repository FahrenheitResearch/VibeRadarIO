//! Transient system notifications. Draw once per frame with the lower-right
//! corner of the usable map as the anchor, above any transport controls.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use egui::epaint::Shadow;
use egui::text::{LayoutJob, TextWrapping};
use egui::{
    Area, Color32, Context, CursorIcon, FontId, Id, Order, Painter, Pos2, Rect, Sense, Stroke,
    StrokeKind, pos2, vec2,
};

const CAPACITY: usize = 4;
const DEDUP_WINDOW: Duration = Duration::from_secs(2);
const FADE_IN: Duration = Duration::from_millis(180);
const FADE_OUT: Duration = Duration::from_millis(250);
const SLIDE: f32 = 8.0;
const WIDTH: f32 = 312.0;
const HEIGHT: f32 = 40.0;
const DETAIL_HEIGHT: f32 = 18.0;
const GAP: f32 = 8.0;
const RADIUS: u8 = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    #[allow(dead_code)]
    Info,
    Success,
    Warn,
    Error,
}

impl ToastKind {
    fn label(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Success => "OK",
            Self::Warn => "WARN",
            Self::Error => "ERR",
        }
    }

    fn color(self) -> Color32 {
        match self {
            Self::Info => Color32::from_rgb(0x38, 0xBD, 0xF8),
            Self::Success => Color32::from_rgb(0x10, 0xB9, 0x81),
            Self::Warn => Color32::from_rgb(0xF5, 0x9E, 0x0B),
            Self::Error => Color32::from_rgb(0xF4, 0x3F, 0x5E),
        }
    }

    fn ttl(self) -> Duration {
        match self {
            Self::Info | Self::Success => Duration::from_millis(4500),
            Self::Warn | Self::Error => Duration::from_secs(7),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToastItem {
    pub id: u64,
    pub kind: ToastKind,
    pub title: String,
    pub detail: Option<String>,
    pub created_at: Instant,
    pub ttl: Duration,
    paused_at: Option<Instant>,
    paused_for: Duration,
}

impl ToastItem {
    fn remaining(&self, now: Instant) -> Duration {
        let age = self
            .paused_at
            .unwrap_or(now)
            .saturating_duration_since(self.created_at);
        self.ttl.saturating_sub(age.saturating_sub(self.paused_for))
    }

    fn set_hovered(&mut self, now: Instant, hovered: bool) {
        if hovered {
            self.paused_at.get_or_insert(now);
        } else if let Some(start) = self.paused_at.take() {
            self.paused_for = self
                .paused_for
                .saturating_add(now.saturating_duration_since(start));
        }
    }

    // The entrance must finish even if the card appears under the cursor.
    fn entrance(&self, now: Instant) -> f32 {
        smoothstep(now.saturating_duration_since(self.created_at), FADE_IN)
    }

    fn opacity(&self, now: Instant) -> f32 {
        self.entrance(now)
            .min(smoothstep(self.remaining(now), FADE_OUT))
    }
}

fn smoothstep(elapsed: Duration, duration: Duration) -> f32 {
    let t = (elapsed.as_secs_f32() / duration.as_secs_f32()).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Default)]
pub struct ToastManager {
    items: VecDeque<ToastItem>,
    // Keep the two-second filter effective even after eviction or dismissal.
    recent: VecDeque<(Instant, String)>,
    next_id: u64,
}

impl ToastManager {
    /// Suppress repeated titles without restarting the original timer.
    pub fn push(&mut self, kind: ToastKind, title: impl Into<String>, detail: Option<String>) {
        self.push_at(Instant::now(), kind, title.into(), detail);
    }

    fn push_at(&mut self, now: Instant, kind: ToastKind, title: String, detail: Option<String>) {
        self.prune(now);
        if self.recent.iter().any(|(_, previous)| previous == &title) {
            return;
        }
        self.recent.push_back((now, title.clone()));
        if self.len() == CAPACITY {
            self.items.pop_front();
        }
        self.items.push_back(ToastItem {
            id: self.next_id,
            kind,
            title,
            detail: detail.filter(|s| !s.trim().is_empty()),
            created_at: now,
            ttl: kind.ttl(),
            paused_at: None,
            paused_for: Duration::ZERO,
        });
        self.next_id = self.next_id.wrapping_add(1);
    }

    #[allow(dead_code)]
    pub fn push_info(&mut self, title: impl Into<String>) {
        self.push(ToastKind::Info, title, None);
    }

    #[allow(dead_code)]
    pub fn push_success(&mut self, title: impl Into<String>) {
        self.push(ToastKind::Success, title, None);
    }

    pub fn push_warn(&mut self, title: impl Into<String>) {
        self.push(ToastKind::Warn, title, None);
    }

    #[allow(dead_code)]
    pub fn push_error(&mut self, title: impl Into<String>) {
        self.push(ToastKind::Error, title, None);
    }

    pub fn prune(&mut self, now: Instant) {
        self.items.retain(|item| !item.remaining(now).is_zero());
        while self
            .recent
            .front()
            .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= DEDUP_WINDOW)
        {
            self.recent.pop_front();
        }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}

/// The newest toast sits at the anchor. Each pill has its own hit target so
/// the radar still receives pointer input through the gaps.
pub fn draw_toasts(ctx: &Context, manager: &mut ToastManager, anchor_bottom_right: Pos2) {
    draw_at(ctx, manager, anchor_bottom_right, Instant::now());
}

fn draw_at(ctx: &Context, manager: &mut ToastManager, anchor: Pos2, now: Instant) {
    manager.prune(now);
    if manager.is_empty() {
        return;
    }

    let bounds = ctx.content_rect().shrink(8.0);
    if !bounds.is_finite() || bounds.width() < 48.0 || bounds.height() < HEIGHT {
        // No readable pill fits. A resize will also trigger layout.
        for item in &mut manager.items {
            item.set_hovered(now, false);
            ctx.request_repaint_after(item.remaining(now));
        }
        return;
    }
    let width = WIDTH.min(bounds.width());
    // A layout pass can supply a missing anchor. Fall back to the usable corner.
    // min/max also tolerate a one-ulp inversion on exact-fit fractional viewports.
    let anchor = if anchor.is_finite() {
        anchor
    } else {
        bounds.max
    };
    let right = anchor.x.max(bounds.left() + width).min(bounds.right());
    let mut bottom = anchor.y.max(bounds.top() + HEIGHT).min(bounds.bottom());
    let mut dismissed = None;
    let mut animating = false;
    for (slot, item) in manager.items.iter_mut().rev().enumerate() {
        let available = bottom - bounds.top();
        if available < HEIGHT {
            // Even a previously hovered card can leave the stack on resize.
            item.set_hovered(now, false);
            ctx.request_repaint_after(item.remaining(now));
            continue;
        }
        let show_detail = item.detail.is_some() && available >= HEIGHT + DETAIL_HEIGHT;
        let height = if show_detail {
            HEIGHT + DETAIL_HEIGHT
        } else {
            HEIGHT
        };
        let entrance = item.entrance(now);
        let slide = SLIDE * (1.0 - entrance);
        let rect = Rect::from_min_size(
            pos2(right - width + slide, bottom - height),
            vec2(width, height),
        );

        // Reuse just four area states, but bind clicks to the event, so a new
        // arrival between press and release cannot dismiss the wrong toast.
        Area::new(Id::new(("system_toast", slot)))
            .order(Order::Foreground)
            .fixed_pos(rect.min)
            .default_size(rect.size())
            .constrain(false)
            .fade_in(false)
            .sense(Sense::hover())
            .show(ctx, |ui| {
                ui.set_min_size(rect.size());
                let response = ui
                    .interact(rect, ui.id().with(item.id), Sense::click())
                    .on_hover_cursor(CursorIcon::PointingHand);
                if response.clicked() {
                    dismissed = Some(item.id);
                    return;
                }
                // Response hit testing uses last frame's widget bounds. Follow
                // the moving card and clear the pause immediately on pointer exit.
                let hovered = ctx.pointer_hover_pos().is_some_and(|pos| {
                    rect.contains(pos) && ctx.layer_id_at(pos) == Some(ui.layer_id())
                });
                item.set_hovered(now, hovered);
                animating |= !hovered || entrance < 1.0;
                if entrance == 0.0 || !ui.is_rect_visible(rect) {
                    return;
                }
                let mut painter = ui.painter().clone();
                painter.multiply_opacity(item.opacity(now));
                let remaining = item.remaining(now).as_secs_f32() / item.ttl.as_secs_f32();
                let shortened = paint_pill(&painter, rect, item, remaining, show_detail, hovered);
                if shortened && hovered {
                    show_preview(&response, item, bounds);
                }
            });
        bottom = rect.top() - GAP;
    }

    if let Some(id) = dismissed {
        manager.items.retain(|item| item.id != id);
    }
    if animating || dismissed.is_some() {
        ctx.request_repaint();
    }
}

fn show_preview(response: &egui::Response, item: &ToastItem, bounds: Rect) {
    // Leave the card clickable even on short displays. Only paint whole rows
    // in the larger of the two spaces above and below the card.
    let card = response.rect;
    let space = (card.top() - bounds.top()).max(bounds.bottom() - card.bottom());
    let margin = egui::Frame::popup(&response.ctx.global_style()).total_margin();
    let rows = ((space - margin.sum().y - GAP) / DETAIL_HEIGHT) as usize;
    if rows == 0 {
        return;
    }
    egui::Tooltip::for_widget(response)
        .width(card.width())
        .show(|ui| {
            let message = match &item.detail {
                Some(detail) => format!("{}\n{detail}", item.title),
                None => item.title.clone(),
            };
            let mut job = LayoutJob::simple(
                message,
                FontId::proportional(13.0),
                ui.visuals().text_color(),
                ui.available_width(),
            );
            for section in &mut job.sections {
                section.format.line_height = Some(DETAIL_HEIGHT);
            }
            job.wrap.max_rows = rows;
            ui.add(egui::Label::new(job).wrap().show_tooltip_when_elided(false));
        });
}

/// Returns whether the complete message needs a hover preview.
fn paint_pill(
    painter: &Painter,
    rect: Rect,
    item: &ToastItem,
    remaining: f32,
    show_detail: bool,
    hovered: bool,
) -> bool {
    let accent = item.kind.color();
    for (drop, blur, alpha) in [(6, 20, 92), (2, 5, 68)] {
        let shadow = Shadow {
            offset: [0, drop],
            blur,
            spread: 0,
            color: Color32::from_black_alpha(alpha),
        };
        painter.add(shadow.as_shape(rect, RADIUS));
    }
    let rim = Color32::from_rgba_unmultiplied(180, 210, 244, if hovered { 94 } else { 54 });
    painter.rect(
        rect,
        RADIUS,
        Color32::from_rgba_unmultiplied(13, 20, 32, 236),
        Stroke::new(1.0, rim),
        StrokeKind::Inside,
    );
    painter.hline(
        rect.left() + 11.0..=rect.right() - 11.0,
        rect.top() + 0.5,
        Stroke::new(1.0, Color32::from_white_alpha(42)),
    );

    let bar = Rect::from_min_size(rect.min + vec2(8.0, 10.0), vec2(3.0, rect.height() - 20.0));
    painter.rect_filled(bar, 2, accent);

    let left = rect.left() + 12.0;
    let end = left + (rect.width() - 24.0) * remaining;
    for (width, intensity) in [(5.0, 0.10), (3.0, 0.22), (1.5, 1.0)] {
        painter.hline(
            left..=end,
            rect.bottom() - 2.5,
            Stroke::new(width, accent.gamma_multiply(intensity)),
        );
    }

    let title_y = rect.top() + HEIGHT * 0.5;
    let mut text_left = rect.left() + 21.0;
    // Keep the title readable on narrow viewports, where the accent alone fits.
    if rect.width() >= 200.0 {
        let ink = Color32::from_white_alpha(if hovered { 230 } else { 192 });
        let dot = pos2(text_left + 3.0, title_y);
        painter.circle_filled(dot, 5.0, Color32::from_white_alpha(16));
        painter.circle_filled(dot, 2.5, ink);
        painter.text(
            dot + vec2(9.0, 0.0),
            egui::Align2::LEFT_CENTER,
            item.kind.label(),
            FontId::monospace(10.5),
            ink,
        );
        text_left += 48.0;
    }
    let text_rect = Rect::from_min_max(
        pos2(text_left, rect.top() + 3.0),
        rect.max - vec2(12.0, 3.0),
    );
    // Leave room for side bearings and fractional-DPI pixel snapping.
    let text = painter.with_clip_rect(text_rect.expand(2.0));
    let line = |value: &str, y: f32, size: f32, color: Color32| {
        if value.is_empty() {
            return false;
        }
        // Bound the per-frame copy and layout hash for long worker diagnostics.
        // The hover preview still receives the original UTF-8 message.
        let end = value.floor_char_boundary(1024);
        let mut job = LayoutJob::simple_singleline(
            value[..end].to_owned(),
            FontId::proportional(size),
            color,
        );
        job.wrap = TextWrapping::truncate_at_width(text_rect.width());
        let galley = text.layout_job(job);
        let pos = pos2(text_rect.left(), y - galley.size().y * 0.5);
        let elided = end < value.len() || galley.elided;
        text.galley(pos, galley, color);
        elided
    };
    let mut shortened = line(&item.title, title_y, 14.0, Color32::from_rgb(237, 243, 252));
    if show_detail && let Some(detail) = &item.detail {
        shortened |= line(
            detail,
            title_y + DETAIL_HEIGHT,
            12.0,
            Color32::from_rgb(158, 176, 198),
        );
    }
    shortened || (!show_detail && item.detail.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, FullOutput, Modifiers, PointerButton, RawInput, Shape, ViewportId};

    fn button(pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }

    struct Harness {
        ctx: Context,
        manager: ToastManager,
        now: Instant,
        screen: Rect,
        scale: f32,
        anchor: Pos2,
        map_clicked: bool,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                ctx: Context::default(),
                manager: ToastManager::default(),
                now: Instant::now(),
                screen: Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0)),
                scale: 1.0,
                anchor: pos2(764.0, 548.0),
                map_clicked: false,
            }
        }

        fn frame(&mut self, events: Vec<Event>) -> FullOutput {
            let mut input = RawInput {
                screen_rect: Some(self.screen),
                events,
                ..Default::default()
            };
            input
                .viewports
                .get_mut(&ViewportId::ROOT)
                .unwrap()
                .native_pixels_per_point = Some(self.scale);
            self.ctx.run_ui(input, |ui| {
                self.map_clicked = ui
                    .interact(self.screen, Id::new("map"), Sense::click_and_drag())
                    .clicked();
                draw_at(ui.ctx(), &mut self.manager, self.anchor, self.now);
            })
        }

        fn settled(&mut self) -> FullOutput {
            self.now = self.manager.items.back().unwrap().created_at + Duration::from_secs(1);
            self.frame(vec![]); // egui sizes new areas on their first pass.
            self.frame(vec![])
        }

        fn click(&mut self, pos: Pos2) {
            self.frame(vec![Event::PointerMoved(pos), button(pos, true)]);
            self.frame(vec![button(pos, false)]);
        }
    }

    fn pills(output: &FullOutput) -> Vec<Rect> {
        let mut rects: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Rect(r)
                    if r.corner_radius == egui::CornerRadius::same(10) && r.stroke.width == 1.0 =>
                {
                    Some(r.rect)
                }
                _ => None,
            })
            .collect();
        rects.sort_by(|a, b| a.top().total_cmp(&b.top()));
        rects
    }

    #[test]
    fn fifth_event_evicts_oldest_and_stacks_newest_at_anchor() {
        let mut h = Harness::new();
        h.manager.push_info("evicted");
        h.manager.push_info("Barnes SFC");
        h.manager.push_success("OUN 00Z RAOB loaded");
        h.manager.push_warn("Stale observations");
        h.manager
            .push(ToastKind::Error, "Retrying", Some("Network timeout".into()));
        let output = h.settled();
        assert_eq!(h.manager.len(), 4);
        let rects = pills(&output);
        assert_eq!(rects.len(), 4);
        assert_eq!(rects[3].max, h.anchor);
        assert!(rects.windows(2).all(|r| r[0].bottom() + GAP == r[1].top()));
        for ((item, rect), label) in h
            .manager
            .items
            .iter()
            .zip(&rects)
            .zip(["INFO", "OK", "WARN", "ERR"])
        {
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                Shape::Text(t) if t.galley.text() == label && rect.contains(t.pos))));
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                Shape::Circle(dot) if dot.radius == 2.5 && rect.contains(dot.center)
                    && dot.fill == Color32::from_white_alpha(192))));
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                Shape::Text(t) if t.galley.text() == item.title && rect.contains(t.pos))));
            assert!(output.shapes.iter().any(|s| matches!(&s.shape,
                Shape::Rect(r) if r.fill == item.kind.color() && r.rect.width() == 3.0 && rect.contains_rect(r.rect))));
        }
        assert!(!output.shapes.iter().any(|s| matches!(&s.shape,
            Shape::Text(t) if t.galley.text() == "evicted")));
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            Shape::Text(t) if t.galley.text() == "Network timeout" && rects[3].contains(t.pos))));
    }

    #[test]
    fn duplicate_window_uses_title_and_does_not_extend_lifetime() {
        let mut manager = ToastManager::default();
        let start = Instant::now();
        manager.push_at(start, ToastKind::Info, "Connected".into(), None);
        manager.push_at(start, ToastKind::Info, "Other".into(), None);
        manager.push_at(
            start + Duration::from_millis(1999),
            ToastKind::Error,
            "Connected".into(),
            Some("different".into()),
        );
        assert_eq!(manager.len(), 2);
        assert_eq!(manager.items[0].created_at, start);
        assert_eq!(manager.items[0].kind, ToastKind::Info);
        manager.push_at(
            start + Duration::from_secs(2),
            ToastKind::Success,
            "Connected".into(),
            None,
        );
        assert_eq!(manager.len(), 3);
        assert_ne!(manager.items[0].id, manager.items[2].id);
    }

    #[test]
    fn recent_titles_stay_suppressed_after_eviction_and_dismissal() {
        let mut h = Harness::new();
        for title in ["evicted", "a", "b", "c", "dismissed"] {
            h.manager
                .push_at(h.now, ToastKind::Info, title.into(), None);
        }
        let rects = pills(&h.settled());
        h.click(rects.last().unwrap().center());
        assert_eq!(h.manager.len(), 3);
        for title in ["evicted", "dismissed"] {
            h.manager
                .push_at(h.now, ToastKind::Warn, title.into(), None);
        }
        assert_eq!(h.manager.len(), 3);
        h.manager.prune(h.now + Duration::from_secs(1));
        assert!(h.manager.recent.is_empty());
    }

    #[test]
    fn mixed_lifetimes_expire_independently_and_repaints_stop() {
        let mut h = Harness::new();
        let start = h.now;
        for kind in [
            ToastKind::Warn,
            ToastKind::Info,
            ToastKind::Error,
            ToastKind::Success,
        ] {
            h.manager.push_at(start, kind, format!("{kind:?}"), None);
        }
        h.settled();
        h.now = start + Duration::from_millis(4499);
        assert_eq!(
            h.frame(vec![]).viewport_output[&ViewportId::ROOT].repaint_delay,
            Duration::ZERO
        );
        assert_eq!(h.manager.len(), 4);
        h.now = start + Duration::from_millis(4500);
        assert_eq!(pills(&h.frame(vec![])).len(), 2);
        assert_eq!(h.manager.items[0].kind, ToastKind::Warn);
        assert_eq!(h.manager.items[1].kind, ToastKind::Error);
        h.now = start + Duration::from_secs(7);
        assert!(pills(&h.frame(vec![])).is_empty());
        assert!(h.manager.is_empty());
        // Let egui finish outstanding repaints from the previous frame.
        h.frame(vec![]);
        assert_eq!(
            h.frame(vec![]).viewport_output[&ViewportId::ROOT].repaint_delay,
            Duration::MAX
        );
    }

    #[test]
    fn fade_envelope_and_remaining_hairline_follow_the_event_clock() {
        let mut h = Harness::new();
        h.manager.push_info("FlashDA Cycle #1 complete");
        let item = h.manager.items[0].clone();
        for (ms, expected) in [
            (0, 0.0),
            (90, 0.5),
            (180, 1.0),
            (4250, 1.0),
            (4375, 0.5),
            (4500, 0.0),
        ] {
            assert!(
                (item.opacity(item.created_at + Duration::from_millis(ms)) - expected).abs() < 1e-5
            );
        }
        h.settled();
        h.now = item.created_at + Duration::from_millis(2250);
        let output = h.frame(vec![]);
        let pill = pills(&output)[0];
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            Shape::LineSegment { points, stroke } if stroke.width == 1.5
                && points[1].x == pill.center().x && points[1].y == pill.bottom() - 2.5)));
    }

    #[test]
    fn hovering_freezes_only_this_countdown_and_resumes_without_a_jump() {
        let mut h = Harness::new();
        let start = h.now;
        for title in ["older", "paused"] {
            h.manager
                .push_at(start, ToastKind::Info, title.into(), None);
        }
        let card = pills(&h.settled())[1];
        let progress = |output: &FullOutput| {
            output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::LineSegment { points, stroke }
                        if stroke.width == 1.5 && card.contains(points[0]) =>
                    {
                        Some(points[1].x - points[0].x)
                    }
                    _ => None,
                })
                .unwrap()
        };
        let frozen = progress(&h.frame(vec![Event::PointerMoved(card.center())]));
        h.now += Duration::from_secs(12);
        h.manager.prune(h.now);
        assert_eq!(h.manager.len(), 1);
        assert_eq!(h.manager.items[0].title, "paused");
        assert_eq!(progress(&h.frame(vec![])), frozen);
        assert_eq!(progress(&h.frame(vec![Event::PointerGone])), frozen);
        h.now += Duration::from_millis(1750);
        assert!((progress(&h.frame(vec![])) - frozen * 0.5).abs() < 0.001);
        h.now += Duration::from_millis(1750);
        h.frame(vec![]);
        assert!(h.manager.is_empty());
    }

    #[test]
    fn hover_during_entrance_allows_the_slide_and_fade_in_to_finish() {
        let mut h = Harness::new();
        h.manager
            .push_at(h.now, ToastKind::Info, "arrival".into(), None);
        h.frame(vec![]);
        h.now += FADE_IN / 2;
        let midway = pills(&h.frame(vec![Event::PointerMoved(h.anchor - vec2(30.0, 20.0))]))[0];
        assert_eq!(midway.right(), h.anchor.x + SLIDE * 0.5);
        h.now += FADE_IN;
        assert_eq!(pills(&h.frame(vec![]))[0].max, h.anchor);
        let item = &h.manager.items[0];
        assert_eq!(item.opacity(h.now), 1.0);
        assert_eq!(item.remaining(h.now), item.ttl - FADE_IN / 2);
    }

    #[test]
    fn toast_ink_stays_inside_card_and_clip_at_fractional_scales() {
        for scale in [1.0, 1.25, 1.5, 1.75, 2.0] {
            for width in [64.0, 138.0, 216.0, 800.0] {
                let mut h = Harness::new();
                h.scale = scale;
                h.screen = Rect::from_min_size(pos2(10.0, 12.0), vec2(width, 600.0));
                let title = "Updated radar observations at station KTLX, waiting for new volume";
                let detail = "The forecast will refresh when the next scan is available.";
                h.manager.push(ToastKind::Warn, title, Some(detail.into()));
                let output = h.settled();
                let pill = pills(&output)[0];
                assert_eq!(output.pixels_per_point, scale);
                let report = crate::visual_qa::audit_egui_output(&output, h.screen);
                assert!(
                    report.clipped_or_offscreen_texts.is_empty(),
                    "{scale} {width} {report:?}"
                );
                assert!(
                    report.local_clip_overhangs.is_empty(),
                    "{scale} {width} {report:?}"
                );
                assert_eq!(report.negative_size_count, 0);
                assert_eq!(report.non_finite_geometry_count, 0);
                for shape in &output.shapes {
                    if let Shape::Text(text) = &shape.shape {
                        assert!(pill.contains_rect(text.visual_bounding_rect()));
                    }
                }
                h.frame(vec![Event::PointerMoved(pill.center())]);
                let preview = h.frame(vec![]);
                let report = crate::visual_qa::audit_egui_output(&preview, h.screen);
                assert!(
                    report.clipped_or_offscreen_texts.is_empty(),
                    "{scale} {width} {report:?}"
                );
                assert!(
                    report.local_clip_overhangs.is_empty(),
                    "{scale} {width} {report:?}"
                );
                if width >= 138.0 {
                    let full = format!("{title}\n{detail}");
                    assert!(preview.shapes.iter().any(|s| matches!(&s.shape,
                        Shape::Text(t) if t.galley.text() == full && !t.galley.elided)));
                }
                h.click(pill.center());
                assert!(h.manager.is_empty());
            }
        }
    }

    #[test]
    fn click_dismisses_only_target_and_gaps_pass_through_to_map() {
        let mut h = Harness::new();
        h.manager.push_info("first");
        h.manager.push_error("middle");
        h.manager.push_success("last");
        let rects = pills(&h.settled());
        h.click(rects[0].center_bottom() + vec2(0.0, GAP / 2.0));
        assert!(h.map_clicked);
        assert_eq!(h.manager.len(), 3);
        h.click(rects[1].center());
        assert!(!h.map_clicked);
        assert_eq!(h.manager.len(), 2);
        assert_eq!(h.manager.items[0].title, "first");
        assert_eq!(h.manager.items[1].title, "last");
        let rects = pills(&h.frame(vec![]));
        assert_eq!(rects.len(), 2);
        assert_eq!(rects[1].max, h.anchor);
        assert_eq!(rects[0].bottom() + GAP, rects[1].top());
    }

    #[test]
    fn incoming_event_during_press_cannot_be_dismissed_by_release() {
        let mut h = Harness::new();
        h.manager.push_success("loaded");
        let pos = pills(&h.settled())[0].center();
        h.frame(vec![Event::PointerMoved(pos), button(pos, true)]);
        h.manager
            .push_at(h.now, ToastKind::Warn, "retry".into(), None);
        h.frame(vec![]);
        h.frame(vec![button(pos, false)]);
        assert_eq!(h.manager.items.back().unwrap().title, "retry");
        assert!(!h.map_clicked);
    }

    #[test]
    fn public_renderer_prunes_before_registering_hit_targets() {
        let ctx = Context::default();
        let mut manager = ToastManager::default();
        manager.push_error("Recovered");
        manager.items[0].ttl = Duration::ZERO;
        let output = ctx.run_ui(RawInput::default(), |ui| {
            draw_toasts(ui.ctx(), &mut manager, pos2(500.0, 400.0));
        });
        assert!(manager.is_empty());
        assert!(pills(&output).is_empty());
        assert!(ctx.memory(|m| m.area_rect(Id::new(("system_toast", 0usize))).is_none()));
    }

    #[test]
    fn invalid_anchor_and_long_utf8_title_keep_a_finite_click_target() {
        let mut h = Harness::new();
        h.anchor = pos2(f32::NAN, f32::INFINITY);
        let title = "界".repeat(2000);
        h.manager.push_info(&title);
        let output = h.settled();
        let pill = pills(&output)[0];
        assert_eq!(pill.max, h.screen.shrink(8.0).max);
        assert!(output.shapes.iter().any(|s| matches!(&s.shape,
            Shape::Text(t) if t.galley.elided && t.galley.text().len() <= 1024
                && title.starts_with(t.galley.text()))));
        assert_eq!(h.manager.items[0].title, title);
        h.click(pill.center());
        assert!(h.manager.is_empty());
    }

    #[test]
    fn narrow_offset_viewport_clamps_anchor_and_truncates_both_lines() {
        let mut h = Harness::new();
        h.screen = Rect::from_min_size(pos2(32.0, 22.0), vec2(138.0, 86.0));
        h.manager.push_info("older");
        h.manager.push(
            ToastKind::Warn,
            "Long title ".repeat(20),
            Some("detail".repeat(50)),
        );
        let output = h.settled();
        let rects = pills(&output);
        assert_eq!(rects.len(), 1);
        let pill = rects[0];
        assert!(h.screen.contains_rect(pill));
        assert_eq!(pill.max, h.screen.max - vec2(8.0, 8.0));
        let mut lines = 0;
        for shape in output.shapes {
            if let Shape::Text(text) = shape.shape {
                assert!(pill.contains_rect(shape.clip_rect));
                assert!(text.galley.elided);
                assert_eq!(text.galley.rows.len(), 1);
                lines += 1;
            }
        }
        assert_eq!(lines, 2);
        h.anchor = Pos2::ZERO;
        let clamped = pills(&h.frame(vec![]))[0];
        assert!(h.screen.contains_rect(clamped));
        h.screen = Rect::from_min_size(Pos2::ZERO, vec2(15.0, 12.0));
        assert!(pills(&h.frame(vec![])).is_empty());
        assert_eq!(h.manager.len(), 2);
    }
}
