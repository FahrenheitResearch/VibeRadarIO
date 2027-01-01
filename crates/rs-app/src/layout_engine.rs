//! Stateless HUD geometry in egui points. Pass the full content rect and the
//! measured RHI height in the same coordinate system, without rescaling for DPI.
//! Renderers should reflow or scroll within their slots on small viewports.

use egui::{Pos2, Rect, pos2, vec2};

#[derive(Clone, Copy, Debug)]
pub struct HudLayoutInput {
    pub screen: Rect,
    pub sim_island_active: bool,
    pub meso_dock_open: bool,
    pub right_inspector_open: bool,
    pub compare_verify_active: bool,
    pub rhi_dock_height: f32,
    pub toasts_count: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct HudSlotRects {
    pub top_left_command: Rect,
    pub top_center_sim: Option<Rect>,
    pub top_right_dock: Rect,
    pub product_rail: Rect,
    pub meso_dock: Option<Rect>,
    pub verify_strip: Option<Rect>,
    pub right_inspector: Option<Rect>,
    pub bottom_timeline: Rect,
    /// Bottom left of the ruler.
    pub scale_bar_anchor: Pos2,
    /// Bottom left of the three zoom buttons.
    pub zoom_pill_anchor: Pos2,
    /// Bottom right of the newest toast. Older entries grow upward.
    pub toast_anchor: Pos2,
    #[cfg(test)]
    pub compact_mode: bool,
}

const GAP: f32 = 10.0;
const HEADER: f32 = 44.0;
const SIM: f32 = 116.0;
const VERIFY: f32 = 44.0;
const BODY: f32 = 90.0;
const SCALE: f32 = 154.0;
const ZOOM: f32 = 96.0;
const MIN_TIMELINE: f32 = 280.0;
const MAX_TIMELINE: f32 = 740.0;
const CENTER_GAP: f32 = 380.0;

// Mirror toasts::draw_at in logical points. The 1.5-point countdown and its
// 5-point glow are centered 2.5 points above the bottom, inside the card.
const TOAST_CAPACITY: usize = 4;
const TOAST_WIDTH: f32 = 312.0;
const TOAST_HEIGHT: f32 = 40.0;
const TOAST_DETAIL_HEIGHT: f32 = 18.0;
const TOAST_GAP: f32 = 8.0;

// The solver receives only a count, so allow a detail line on every card.
fn toast_height(count: usize) -> f32 {
    let n = count.min(TOAST_CAPACITY);
    n as f32 * (TOAST_HEIGHT + TOAST_DETAIL_HEIGHT) + n.saturating_sub(1) as f32 * TOAST_GAP
}

/// Shared dimensions let the renderer and the invariant checker recover the
/// actual footprints of point-anchored controls without extra layout state.
struct Metrics {
    gap: f32,
    side: f32,
    nav_height: f32,
    nav_scale: f32,
}

impl Metrics {
    fn new(area: Rect) -> Self {
        // Preserve the gutters until even the gutters would starve the rows.
        let gap = GAP.min(area.height() / 10.0).min(area.width() / 10.0);
        // The toast renderer doesn't shrink to preserve the timeline's preferred
        // width. Keep its full lane down to a 480-point logical viewport.
        let side = 316.0_f32.min(area.width() * 0.8 - 2.0 * gap);
        Self {
            gap,
            side,
            nav_height: 32.0_f32.min(area.height() * 0.1),
            nav_scale: ((area.width() - side - 2.0 * gap) / (SCALE + ZOOM)).min(1.0),
        }
    }
}

impl HudSlotRects {
    fn bounds(&self) -> Rect {
        Rect::from_min_max(
            self.top_left_command.min,
            pos2(self.top_right_dock.right(), self.bottom_timeline.bottom()),
        )
    }

    fn navigation_rect(&self, anchor: Pos2, width: f32) -> Rect {
        let m = Metrics::new(self.bounds());
        Rect::from_min_max(
            anchor - vec2(0.0, m.nav_height),
            anchor + vec2(width * m.nav_scale, 0.0),
        )
    }

    pub fn scale_bar_rect(&self) -> Rect {
        self.navigation_rect(self.scale_bar_anchor, SCALE)
    }

    pub fn zoom_pill_rect(&self) -> Rect {
        self.navigation_rect(self.zoom_pill_anchor, ZOOM)
    }

    /// Maximum space available to the toast stack. In a short window, show
    /// only the newest notifications that fit within this region.
    pub fn toast_region(&self) -> Rect {
        let m = Metrics::new(self.bounds());
        let above = self.right_inspector.unwrap_or(self.top_right_dock);
        let top = (above.bottom() + m.gap).max(self.toast_anchor.y - toast_height(TOAST_CAPACITY));
        Rect::from_min_max(
            pos2(self.toast_anchor.x - m.side.min(TOAST_WIDTH), top),
            self.toast_anchor,
        )
    }
}

/// Solve the horizontal constraints first, then fit the resulting rows to the
/// height above the RHI.
///
/// Slots collapse to a point when the window is minimized, the RHI fills
/// the viewport, or the available space is non-finite.
pub fn solve_hud_layout(input: HudLayoutInput) -> HudSlotRects {
    let mut area = input.screen;
    area.max.y -= input.rhi_dock_height.max(0.0);
    if !area.is_finite() || !area.size().is_finite() || !area.is_positive() {
        let origin = if area.min.is_finite() {
            area.min
        } else {
            Pos2::ZERO
        };
        area = Rect::from_min_max(origin, origin);
    }
    area = area.shrink2(vec2(
        14.0_f32.min(area.width() / 8.0),
        12.0_f32.min(area.height() / 4.0),
    ));
    let m = Metrics::new(area);
    let gap = m.gap;
    let compact_mode = input.screen.width() < 1200.0;
    let (command, tools) = if compact_mode {
        (390.0, 530.0)
    } else {
        (490.0, 570.0)
    };
    let header_scale = ((area.width() - gap) / (command + tools)).min(1.0);
    let command_end = area.left() + command * header_scale;
    let tools_start = area.right() - tools * header_scale;
    let inline = tools_start - command_end >= CENTER_GAP;

    // Height and internal gaps of the center stack at its preferred size.
    let sim = input.sim_island_active;
    let verify = input.compare_verify_active;
    let has_stack = sim || verify;
    let stack_height = if sim { SIM } else { 0.0 } + if verify { VERIFY } else { 0.0 };
    let stack_gap = if sim && verify { gap } else { 0.0 };

    // Reserve the notification lane even when idle to keep the timeline still.
    // A second row can extend over this lane if even four toasts fit below it.
    let rail_width = 58.0_f32.min(area.width() * 0.15);
    let body_left = area.left() + rail_width + gap;
    let body_right = area.right() - m.side - gap;
    let meso_end = (body_left + 430.0).min(body_right);
    let above_toasts = HEADER + gap + stack_height + stack_gap + gap + toast_height(TOAST_CAPACITY);
    let (mut left, right) = if inline {
        (command_end + gap, tools_start - gap)
    } else if !input.right_inspector_open && area.height() >= above_toasts {
        (body_left, area.right())
    } else {
        (body_left, body_right)
    };
    // Prefer side by side placement if the center can keep its useful width.
    if input.meso_dock_open && right - meso_end - gap >= CENTER_GAP {
        left = left.max(meso_end + gap);
    }
    let width = (right - left).min(520.0);
    let x = (area.center().x - width * 0.5).max(left).min(right - width);
    let meso_below = input.meso_dock_open && has_stack && x < meso_end + gap;

    // Chrome centers a transport up to 740 points wide when no toast is
    // visible. Clear that footprint as well as the narrower active lane.
    let nav_width = SCALE + ZOOM + 2.0 * gap;
    let raised = body_right - area.left() < nav_width + MIN_TIMELINE
        || area.center().x - MAX_TIMELINE * 0.5 < area.left() + nav_width;
    let timeline_left = if raised {
        area.left()
    } else {
        area.left() + nav_width
    };
    let timeline_width = (body_right - timeline_left).min(MAX_TIMELINE);
    let timeline_height = if timeline_width < 460.0 { 94.0 } else { 68.0 };

    // Keep gaps fixed and compress preferred heights proportionally only if
    // the longest vertical path cannot fit. The first inline row shares the
    // header's height. A non-intersecting meso dock can use the whole body.
    let nav_row = if raised { m.nav_height + gap } else { 0.0 };
    let available = area.height() - nav_row - 2.0 * gap;
    let body_scale = available / (HEADER + BODY + timeline_height);
    let header_above = if inline { 0.0 } else { HEADER };
    let header_gap = if inline { 0.0 } else { gap };
    let stack_body = if meso_below { BODY } else { 0.0 };
    let stack_scale = (available - header_gap - stack_gap)
        / (header_above + stack_height + stack_body + timeline_height);
    let scale = body_scale.min(stack_scale).min(1.0);

    // On short high-DPI screens, compress the header and inspector before
    // letting either intrude into the stack. Keep the timeline independent of
    // the notification count, even when an RHI leaves only a sliver of HUD.
    let toast_limit = area.bottom() - toast_height(input.toasts_count) - gap;
    let inspector_space = if input.right_inspector_open {
        2.0 * gap
    } else {
        0.0
    };
    let header_height = (HEADER * scale).min((toast_limit - area.top() - inspector_space).max(gap));
    let header_bottom = area.top() + header_height;
    let top_left_command = Rect::from_min_max(area.min, pos2(command_end, header_bottom));
    let top_right_dock = Rect::from_min_max(
        pos2(tools_start, area.top()),
        pos2(area.right(), header_bottom),
    );
    let body_top = header_bottom + gap;
    let mut y = if inline { area.top() } else { body_top };
    let mut next_strip = |height| {
        let rect = Rect::from_min_size(pos2(x, y), vec2(width, height * scale));
        y = rect.bottom() + gap;
        rect
    };
    let top_center_sim = sim.then(|| next_strip(SIM));
    let verify_strip = verify.then(|| next_strip(VERIFY));

    let timeline_x = (area.center().x - timeline_width * 0.5)
        .max(timeline_left)
        .min(body_right - timeline_width);
    let timeline_top = area.bottom() - timeline_height * scale;
    let bottom_timeline = Rect::from_min_max(
        pos2(timeline_x, timeline_top),
        pos2(timeline_x + timeline_width, area.bottom()),
    );
    let nav_bottom = if raised {
        timeline_top - gap
    } else {
        area.bottom()
    };
    let body_bottom = timeline_top - nav_row - gap;
    let rail_height = (body_bottom - body_top).min(300.0);
    let product_rail = Rect::from_min_size(
        pos2(area.left(), (body_top + body_bottom - rail_height) * 0.5),
        vec2(rail_width, rail_height),
    );
    let meso_dock = input.meso_dock_open.then(|| {
        let top = if meso_below { y } else { body_top };
        Rect::from_min_max(
            pos2(body_left, top),
            pos2(meso_end, (top + 320.0).min(body_bottom)),
        )
    });
    let right_inspector = input.right_inspector_open.then(|| {
        let bottom = toast_limit
            .max(body_top + gap.min(BODY * scale))
            .min(timeline_top - gap);
        Rect::from_min_max(
            pos2(area.right() - m.side, body_top),
            pos2(area.right(), bottom),
        )
    });

    HudSlotRects {
        top_left_command,
        top_center_sim,
        top_right_dock,
        product_rail,
        meso_dock,
        verify_strip,
        right_inspector,
        bottom_timeline,
        scale_bar_anchor: pos2(area.left(), nav_bottom),
        zoom_pill_anchor: pos2(area.left() + SCALE * m.nav_scale + gap, nav_bottom),
        toast_anchor: area.max,
        #[cfg(test)]
        compact_mode,
    }
}

/// Check all occupied rectangles, including the full anchor footprints.
/// Outer edges are inferred from the command, tools and timeline. The caller
/// can independently check those edges against its screen and RHI bounds.
#[cfg(test)]
pub fn assert_zero_hud_overlaps(slots: &HudSlotRects) -> Result<(), String> {
    let bounds = slots.bounds();
    let gap = Metrics::new(bounds).gap;
    let controls = [
        ("top_left_command", Some(slots.top_left_command)),
        ("top_center_sim", slots.top_center_sim),
        ("top_right_dock", Some(slots.top_right_dock)),
        ("product_rail", Some(slots.product_rail)),
        ("meso_dock", slots.meso_dock),
        ("verify_strip", slots.verify_strip),
        ("right_inspector", slots.right_inspector),
        ("bottom_timeline", Some(slots.bottom_timeline)),
        ("scale_bar", Some(slots.scale_bar_rect())),
        ("zoom_pill", Some(slots.zoom_pill_rect())),
        ("toasts", Some(slots.toast_region())),
    ];
    // Account for rounding when a fractional DPI origin is added to a width.
    let tolerance = 4.0
        * f32::EPSILON
        * bounds
            .min
            .to_vec2()
            .abs()
            .max(bounds.max.to_vec2().abs())
            .max_elem();
    for (i, &(name, rect)) in controls.iter().enumerate() {
        let Some(rect) = rect else { continue };
        if !rect.is_finite() || !rect.is_positive() || !bounds.expand(tolerance).contains_rect(rect)
        {
            return Err(format!(
                "Invalid or out-of-bounds HUD slot {name} {rect:?} in {bounds:?}"
            ));
        }
        for &(other_name, other) in &controls[..i] {
            let Some(other) = other else { continue };
            let separation = (rect.left() - other.right())
                .max(other.left() - rect.right())
                .max(rect.top() - other.bottom())
                .max(other.top() - rect.bottom());
            if separation <= 0.0 || separation + tolerance < gap {
                return Err(format!(
                    "HUD clearance between {other_name} {other:?} and {name} {rect:?} is {separation}, expected at least {gap}"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(width: f32, height: f32, flags: u8) -> HudLayoutInput {
        HudLayoutInput {
            screen: Rect::from_min_size(pos2(-37.25, 19.75), vec2(width, height)),
            sim_island_active: flags & 1 != 0,
            meso_dock_open: flags & 2 != 0,
            right_inspector_open: flags & 4 != 0,
            compare_verify_active: flags & 8 != 0,
            rhi_dock_height: 0.0,
            toasts_count: 0,
        }
    }

    fn check(input: HudLayoutInput) -> HudSlotRects {
        let slots = solve_hud_layout(input);
        assert_zero_hud_overlaps(&slots).unwrap_or_else(|e| panic!("{e} for {input:?}"));
        assert_eq!(slots.compact_mode, input.screen.width() < 1200.0);
        assert_eq!(slots.top_center_sim.is_some(), input.sim_island_active);
        assert_eq!(slots.verify_strip.is_some(), input.compare_verify_active);
        assert_eq!(slots.meso_dock.is_some(), input.meso_dock_open);
        assert_eq!(slots.right_inspector.is_some(), input.right_inspector_open);
        let mut expected = input.screen.shrink2(vec2(14.0, 12.0));
        expected.max.y -= input.rhi_dock_height;
        assert!(slots.bounds().min.distance(expected.min) < 0.001);
        assert!(slots.bounds().max.distance(expected.max) < 0.001);
        assert_eq!(slots.toast_anchor, slots.bounds().max);
        let gap = Metrics::new(expected).gap;
        if let Some(sim) = slots.top_center_sim {
            let room = slots.top_right_dock.left() - slots.top_left_command.right();
            if room < 380.0 {
                assert!(sim.top() >= slots.top_left_command.bottom() + gap - 0.001);
            } else {
                assert_eq!(sim.top(), slots.top_left_command.top());
            }
            if let Some(strip) = slots.verify_strip {
                assert_eq!(sim.x_range(), strip.x_range());
                assert!((strip.top() - sim.bottom() - gap).abs() < 0.001);
            }
        }
        slots
    }

    #[test]
    fn minimized_or_fully_docked_viewports_collapse_all_slots() {
        for (width, height, dock) in [
            (0.0, 0.0, 0.0),
            (0.0, 600.0, 0.0),
            (1280.0, 0.0, 0.0),
            (1280.0, 600.0, 600.0),
            (1280.0, 600.0, 800.0),
        ] {
            let mut case = input(width, height, 15);
            case.rhi_dock_height = dock;
            case.toasts_count = usize::MAX;
            let slots = solve_hud_layout(case);
            let point = Rect::from_min_max(case.screen.min, case.screen.min);
            for rect in [
                slots.top_left_command,
                slots.top_center_sim.unwrap(),
                slots.top_right_dock,
                slots.product_rail,
                slots.meso_dock.unwrap(),
                slots.verify_strip.unwrap(),
                slots.right_inspector.unwrap(),
                slots.bottom_timeline,
                slots.scale_bar_rect(),
                slots.zoom_pill_rect(),
                slots.toast_region(),
            ] {
                assert_eq!(rect, point, "{case:?}");
            }
        }
    }

    #[test]
    fn all_panel_combinations_across_resolutions_and_dpi() {
        for (width, height) in [
            (960.0, 620.0),
            (960.0, 640.0),
            (1280.0, 720.0),
            (1600.0, 960.0),
            (1920.0, 1080.0),
            (2560.0, 1440.0),
            (3840.0, 2160.0),
        ] {
            for dpi in [1.0, 1.25, 1.5, 1.75, 2.0] {
                for flags in 0..16 {
                    let mut case = input(width / dpi, height / dpi, flags);
                    for rhi in [0.0_f32, 160.0, 250.0, 460.0] {
                        case.rhi_dock_height = rhi.min(case.screen.height() - 60.0);
                        case.toasts_count = 0;
                        let idle = check(case);
                        for count in 1..=TOAST_CAPACITY {
                            case.toasts_count = count;
                            let slots = check(case);
                            assert_eq!(slots.bottom_timeline, idle.bottom_timeline);
                            let region = slots.toast_region();
                            assert!((region.width() - 312.0).abs() < 0.001);
                            if case.screen.height() - case.rhi_dock_height >= 320.0 {
                                assert!(region.height() + 0.001 >= toast_height(count), "{case:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compact_second_row_centers_above_the_notification_stack() {
        let mut case = input(960.0, 620.0, 9);
        case.toasts_count = 4;
        let slots = solve_hud_layout(case);
        let sim = slots.top_center_sim.unwrap();
        assert_eq!(sim.top(), slots.top_left_command.bottom() + GAP);
        assert_eq!(sim.center().x, case.screen.center().x);
        assert!(slots.verify_strip.unwrap().bottom() + GAP <= slots.toast_region().top());
        assert_zero_hud_overlaps(&slots).unwrap();
    }

    #[test]
    fn fractional_resize_near_wrap_points() {
        for width in [480.0, 634.0, 904.0, 958.0, 1200.0, 1468.0, 1608.0] {
            for delta in [-0.25, 0.0, 0.25] {
                let mut case = input(width + delta, 620.0, 15);
                case.rhi_dock_height = 250.0;
                case.toasts_count = usize::MAX;
                check(case);
            }
        }
    }

    #[test]
    fn toast_stack_reserves_detail_lines_and_preserves_timeline() {
        assert_eq!(
            [0, 1, 2, 3, 4, usize::MAX].map(toast_height),
            [0.0, 58.0, 124.0, 190.0, 256.0, 256.0]
        );
        let mut case = input(1920.0, 1080.0, 15);
        let idle = solve_hud_layout(case);
        case.toasts_count = 4;
        let busy = solve_hud_layout(case);
        assert_eq!(idle.bottom_timeline, busy.bottom_timeline);
        assert_eq!(busy.toast_region().size(), vec2(312.0, 256.0));
        assert_eq!(
            busy.right_inspector.unwrap().bottom() + GAP,
            busy.toast_region().top()
        );
        assert_eq!(busy.scale_bar_rect().size(), vec2(154.0, 32.0));
        assert_eq!(busy.zoom_pill_rect().size(), vec2(96.0, 32.0));
    }

    #[test]
    fn detects_collisions_insufficient_clearance_and_bad_geometry() {
        let original = solve_hud_layout(input(1920.0, 1080.0, 15));
        let mut slots = original;
        slots.verify_strip = slots.top_center_sim;
        let error = assert_zero_hud_overlaps(&slots).unwrap_err();
        assert!(error.contains("verify_strip") && error.contains("top_center_sim"));
        slots = original;
        slots.zoom_pill_anchor.x -= 1.0;
        assert!(assert_zero_hud_overlaps(&slots).is_err());
        slots = original;
        slots.toast_anchor = slots.bottom_timeline.max;
        assert!(assert_zero_hud_overlaps(&slots).is_err());
        slots = original;
        slots.product_rail.min.x = f32::NAN;
        assert!(assert_zero_hud_overlaps(&slots).is_err());
    }
}
