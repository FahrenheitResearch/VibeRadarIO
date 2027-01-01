//! Live ArWen progress from runner events, terminal output and published scans.

use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub enum SimPhase {
    #[default]
    Idle,
    Domain,
    Fetch,
    Prep,
    FlashDa,
    Integrate,
    Hunt,
    Done,
    Error,
}

impl SimPhase {
    pub fn step_index(self) -> u8 {
        match self {
            Self::Idle | Self::Error => 0,
            Self::Domain => 1,
            Self::Fetch => 2,
            Self::Prep => 3,
            Self::FlashDa => 4,
            Self::Integrate | Self::Hunt => 5,
            Self::Done => 6,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Domain => "DOMAIN",
            Self::Fetch => "FETCH",
            Self::Prep => "PREP",
            Self::FlashDa => "FLASHDA",
            Self::Integrate => "WRF SIM",
            Self::Hunt => "HUNT 300M",
            Self::Done => "DONE",
            Self::Error => "ERROR",
        }
    }

    fn bounds(self) -> (f32, f32) {
        match self {
            Self::Idle | Self::Error => (0.0, 0.0),
            Self::Domain => (0.0, 0.05),
            Self::Fetch => (0.05, 0.20),
            Self::Prep => (0.20, 0.35),
            Self::FlashDa => (0.35, 0.42),
            Self::Integrate | Self::Hunt => (0.42, 1.0),
            Self::Done => (1.0, 1.0),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ParsedProgress {
    pub phase: Option<SimPhase>,
    pub sub_fraction: Option<f32>,
    pub lead_minutes: Option<f32>,
    pub valid_utc: Option<String>,
    pub detail: String,
}

fn clean_line(input: &str) -> String {
    let mut chars = input.chars().peekable();
    let mut line = String::with_capacity(input.len());
    let mut space = false;
    while let Some(ch) = chars.next() {
        if ch == '\x1b' || ch == '\u{9b}' {
            // CSI (colors, cursor motion) and OSC (titles, hyperlinks).
            let kind = if ch == '\x1b' {
                chars.next()
            } else {
                Some('[')
            };
            match kind {
                Some('[') => {
                    chars.find(|c| ('@'..='~').contains(c));
                }
                Some(']') => {
                    while let Some(c) = chars.next() {
                        if c == '\x07'
                            || c == '\u{9c}'
                            || (c == '\x1b' && chars.next_if_eq(&'\\').is_some())
                        {
                            break;
                        }
                    }
                }
                _ => {}
            }
        } else if ch.is_whitespace() {
            space = !line.is_empty();
        } else if !ch.is_control() {
            if space {
                line.push(' ');
                space = false;
            }
            line.push(ch);
        }
    }
    line
}

// Match both WRF filename conventions and ISO / Zarr timestamps. Work on
// bytes so that non-ASCII paths cannot cause invalid UTF-8 slicing.
fn valid_time(line: &str) -> Option<String> {
    for w in line.as_bytes().windows(19) {
        if w[4] != b'-'
            || w[7] != b'-'
            || !matches!(w[10], b'_' | b't' | b' ')
            || !matches!(w[13], b'_' | b':')
            || w[16] != w[13]
            || !w[..4].iter().all(u8::is_ascii_digit)
        {
            continue;
        }
        let pair = |i: usize| match (w[i], w[i + 1]) {
            (a @ b'0'..=b'9', b @ b'0'..=b'9') => (a - b'0') * 10 + (b - b'0'),
            _ => u8::MAX,
        };
        let (h, m) = (pair(11), pair(14));
        if (1..=12).contains(&pair(5))
            && (1..=31).contains(&pair(8))
            && h < 24
            && m < 60
            && pair(17) < 60
        {
            return Some(format!("{h:02}:{m:02}Z"));
        }
    }
    None
}

fn number(text: &str) -> Option<(f32, &str)> {
    let mut tail = text.trim_start_matches(|c: char| c.is_ascii_digit());
    if let Some(decimal) = tail.strip_prefix('.') {
        tail = decimal.trim_start_matches(|c: char| c.is_ascii_digit());
    }
    let value = text[..text.len() - tail.len()].parse::<f32>().ok()?;
    value.is_finite().then_some((value, tail.trim_start()))
}

fn time_unit(text: &str) -> (Option<f32>, &str) {
    let end = text
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(text.len());
    let minutes = match &text[..end] {
        "s" | "sec" | "seconds" => 1.0 / 60.0,
        "m" | "min" | "minutes" => 1.0,
        _ => return (None, text),
    };
    (Some(minutes), text[end..].trim_start())
}

fn measurements(line: &str) -> (Option<f32>, Option<f32>) {
    let mut percent = None;
    let mut lead = None;
    for (i, _) in line.match_indices(|c: char| c.is_ascii_digit()) {
        let prefix = &line[..i];
        let prefix = prefix.strip_suffix('f').unwrap_or(prefix);
        if prefix.ends_with(|c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '/')) {
            continue;
        }
        let Some((n, tail)) = number(&line[i..]) else {
            continue;
        };
        if tail.starts_with('%') {
            percent = Some((n / 100.0).min(1.0));
            continue;
        }
        let (unit, tail) = time_unit(tail);
        let key = prefix.trim_end_matches(['+', ' ']);
        if let Some(scale) = unit
            && (key.ends_with("t=") || key.ends_with("lead="))
        {
            lead = Some(n * scale);
        }
        let Some(rhs) = tail.strip_prefix('/').map(str::trim_start) else {
            continue;
        };
        let Some((total, rest)) = number(rhs.strip_prefix('f').unwrap_or(rhs)) else {
            continue;
        };
        let (end_unit, rest) = time_unit(rest);
        if total <= 0.0 || rest.starts_with('/') {
            continue;
        }
        // The bridge's spin-up denominator describes warmup only.
        if line.contains("spin-up") || line.contains("spinup") {
            continue;
        }
        let mut fraction = n / total;
        if let Some(scale) = unit.or(end_unit) {
            lead = Some(n * scale);
            fraction *= scale / end_unit.unwrap_or(scale);
        }
        return (Some(fraction.min(1.0)), lead);
    }
    (percent, lead)
}

fn phase_for(stage: &str, line: &str, timed: bool) -> Option<SimPhase> {
    use SimPhase::*;
    let explicit = match stage {
        "done" | "completed" => return Some(Done),
        "error" => return Some(Error),
        "resolve" | "domain" => return Some(Domain),
        "fetch" => return Some(Fetch),
        "prep" => Some(Prep),
        "flash_da" | "flashda" | "da" => return Some(FlashDa),
        "run" | "sim" | "step" | "spinup" => Some(Integrate),
        "hunt" => Some(Hunt),
        _ => None,
    };
    // The native runner relays several operations under a single command.
    let has = |words: &[&str]| words.iter().any(|s| line.contains(s));
    if has(&["zarr", "fetch:", "fetching", "downloading"]) {
        Some(Fetch)
    } else if explicit == Some(Prep)
        || has(&[
            "geogrid",
            "metgrid",
            "boundary",
            "boundaries",
            "prepar",
            "prep:",
        ])
    {
        Some(Prep)
    } else if has(&["flashda", "flash_da", "flash da"]) {
        Some(FlashDa)
    } else if explicit == Some(Hunt) || line.starts_with("hunt:") {
        Some(Hunt)
    } else if timed
        || has(&[
            "integrat",
            "wrfout",
            "history write",
            "writing history",
            "write history",
            "writing wrf",
            "timing for main",
            "step ",
            "frame ",
        ])
    {
        Some(Integrate)
    } else {
        explicit
    }
}

/// Parse a single message without changing any run state. An empty stage
/// selects raw stdout parsing.
pub fn parse_progress(stage: &str, message: &str) -> ParsedProgress {
    let detail = clean_line(message);
    let line = detail.to_ascii_lowercase();
    let (sub_fraction, lead_minutes) = measurements(&line);
    ParsedProgress {
        phase: phase_for(
            &stage.trim().to_ascii_lowercase(),
            &line,
            lead_minutes.is_some(),
        ),
        sub_fraction,
        lead_minutes,
        valid_utc: valid_time(&line),
        detail,
    }
}

/// One run per `start`. Late output may add diagnostic lines but cannot
/// regress progress or reopen a finished run.
#[derive(Clone, Debug, Default)]
pub struct SimProgressTracker {
    started_at: Option<Instant>,
    finished_at: Option<Instant>,
    phase: SimPhase,
    phase_started_at: Option<Instant>,
    expected_frames: usize,
    frames_done: usize,
    duration_minutes: f32,
    scan_interval_min: f32,
    last_sub_fraction: Option<f32>,
    ema_rate_frac_per_sec: Option<f32>,
    rate_sample: Option<(Instant, f32)>,
    fraction: f32,
    valid_utc: Option<String>,
    lead_minutes: Option<f32>,
    recent_log: Vec<String>,
}

impl SimProgressTracker {
    pub fn start(&mut self, duration_hours: f32, scan_interval_min: f32) {
        let now = Instant::now();
        let minutes = duration_hours * 60.0;
        let duration_minutes = if minutes.is_finite() {
            minutes.max(0.0)
        } else {
            0.0
        };
        // WRF normally writes the initial state at lead zero as well.
        let expected_frames =
            if duration_minutes > 0.0 && scan_interval_min.is_finite() && scan_interval_min > 0.0 {
                ((duration_minutes / scan_interval_min).floor() as usize).saturating_add(1)
            } else {
                0
            };
        *self = Self {
            started_at: Some(now),
            phase: SimPhase::Domain,
            phase_started_at: Some(now),
            expected_frames,
            duration_minutes,
            scan_interval_min,
            // Acknowledge launch immediately, without using it as a rate sample.
            fraction: 0.005,
            ..Self::default()
        };
    }

    pub fn phase(&self) -> SimPhase {
        self.phase
    }

    pub fn frames_done(&self) -> usize {
        self.frames_done
    }

    pub fn expected_frames(&self) -> usize {
        self.expected_frames
    }

    pub fn duration_minutes(&self) -> f32 {
        self.duration_minutes
    }

    pub fn recent_log(&self) -> &[String] {
        &self.recent_log
    }

    pub fn valid_utc(&self) -> Option<&str> {
        self.valid_utc.as_deref()
    }

    pub fn lead_minutes(&self) -> Option<f32> {
        self.lead_minutes
    }

    pub fn ingest_event(&mut self, stage: &str, message: &str) {
        // A redirected terminal can deliver a whole burst of carriage-return
        // updates. Preserve their order, including the final counter.
        let mut lines = message.split(['\r', '\n']).filter(|s| !s.trim().is_empty());
        self.ingest_line(stage, lines.next().unwrap_or_default());
        for line in lines {
            self.ingest_line(stage, line);
        }
    }

    fn ingest_line(&mut self, stage: &str, message: &str) {
        let parsed = parse_progress(stage, message);
        // hrrr_runner announces the outer command before its native fetch
        // and preparation subprocesses have even started.
        let launch = self.phase == SimPhase::Domain
            && matches!(
                (stage, parsed.detail.as_str()),
                ("run", "Running forecast") | ("hunt", "Tracking rotating storms")
            );
        if !parsed.detail.is_empty() && self.recent_log.last() != Some(&parsed.detail) {
            if self.recent_log.len() == 12 {
                self.recent_log.remove(0);
            }
            self.recent_log.push(parsed.detail);
        }
        if launch {
            return;
        }
        self.advance(
            parsed.phase.unwrap_or(self.phase),
            parsed.sub_fraction,
            parsed.lead_minutes,
            parsed.valid_utc,
            Instant::now(),
        );
    }

    pub fn record_frame(&mut self, valid_utc: Option<&str>, lead_minutes: f32) {
        if self.finished_at.is_some() {
            return;
        }
        self.frames_done = self.frames_done.saturating_add(1);
        // Count completed intervals from the initial scan. Weight by actual
        // cadence so a partial final interval still leaves work to do.
        let fraction = (self.expected_frames > 1).then(|| {
            (self.frames_done - 1) as f32 * self.scan_interval_min / self.duration_minutes
        });
        self.advance(
            SimPhase::Integrate,
            fraction,
            Some(lead_minutes),
            valid_utc.map(str::to_owned),
            Instant::now(),
        );
    }

    fn advance(
        &mut self,
        phase: SimPhase,
        sub: Option<f32>,
        lead: Option<f32>,
        valid: Option<String>,
        now: Instant,
    ) {
        if self.finished_at.is_some() || phase == SimPhase::Idle {
            return;
        }
        self.started_at.get_or_insert(now);
        if matches!(phase, SimPhase::Done | SimPhase::Error) {
            self.phase = phase;
            self.finished_at = Some(now);
            if phase == SimPhase::Done {
                self.fraction = 1.0;
            }
            return;
        }
        if phase.step_index() < self.phase.step_index() {
            return;
        }
        let (base, end) = phase.bounds();
        let changed = phase.step_index() > self.phase.step_index();
        if changed {
            self.phase = phase;
            self.phase_started_at = Some(now);
            self.last_sub_fraction = None;
            self.rate_sample = None;
            self.ema_rate_frac_per_sec = None;
            self.fraction = base;
        } else if phase == SimPhase::Hunt {
            // Hunt continues to receive parent simulation events and scans.
            self.phase = phase;
        }

        let mut progress = sub.unwrap_or(0.0);
        if let Some(lead) = lead.filter(|v| v.is_finite() && *v >= 0.0) {
            self.lead_minutes = Some(self.lead_minutes.unwrap_or(0.0).max(lead));
            if matches!(phase, SimPhase::Integrate | SimPhase::Hunt) && self.duration_minutes > 0.0
            {
                progress = progress.max(lead / self.duration_minutes);
            }
        }
        if let Some(valid) = valid {
            self.valid_utc = Some(valid);
        }
        if (sub.is_none() && lead.is_none()) || progress <= self.last_sub_fraction.unwrap_or(0.0) {
            return;
        }
        let progress = progress.min(1.0);
        self.last_sub_fraction = Some(progress);
        let measured = base + (end - base) * progress;
        self.fraction = self.fraction.max(measured);
        if changed {
            // Joined a phase already in progress. Its earlier work has no
            // known start time, so estimate from the next difference.
            self.rate_sample = Some((now, measured));
            return;
        }

        // Sample actual work within this phase. Skipped phases and repeated
        // messages carry no timing information. Batch rapid stdout bursts.
        let (at, from) = self
            .rate_sample
            .unwrap_or((self.phase_started_at.unwrap_or(now), base));
        let dt = now.duration_since(at).as_secs_f32();
        if measured > from && dt >= 0.1 {
            let rate = (measured - from) / dt;
            let smoothed = self
                .ema_rate_frac_per_sec
                .map_or(rate, |prev| prev + 0.25 * (rate - prev));
            self.ema_rate_frac_per_sec = Some(smoothed);
            self.rate_sample = Some((now, measured));
        }
    }

    pub fn overall_fraction(&self) -> Option<f32> {
        self.started_at.map(|_| self.fraction)
    }

    pub fn elapsed_secs(&self) -> f32 {
        self.started_at.map_or(0.0, |start| {
            self.finished_at
                .unwrap_or_else(Instant::now)
                .duration_since(start)
                .as_secs_f32()
        })
    }

    pub fn eta_secs(&self) -> Option<f32> {
        if self.phase == SimPhase::Error {
            return None;
        }
        let remaining = 1.0 - self.overall_fraction()?;
        if remaining <= 0.0 {
            return Some(0.0);
        }
        let eta = remaining / self.ema_rate_frac_per_sec?;
        eta.is_finite().then_some(eta)
    }

    pub fn format_mm_ss(secs: f32) -> String {
        format_mm_ss(secs)
    }
}

pub fn format_mm_ss(secs: f32) -> String {
    if !secs.is_finite() {
        return "--:--".into();
    }
    let secs = secs.round() as u64;
    if secs >= 3600 {
        format!("{}h {:02}m", secs / 3600, secs / 60 % 60)
    } else {
        format!("{:02}:{:02}", secs / 60, secs % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::SimPhase::*;
    use super::*;
    use std::time::Duration;

    fn close(actual: Option<f32>, expected: f32) {
        assert!(
            (actual.unwrap() - expected).abs() < 0.0001,
            "{actual:?} vs {expected}"
        );
    }

    #[test]
    fn terminal_controls_and_whitespace() {
        let raw = "\r\x1b[2K  \x1b[1;32m測試\x1b[0m\t \x1b]8;;https://example.test\x1b\\42.5%\x1b]8;;\x07\n";
        let p = parse_progress("fetch", raw);
        assert_eq!(p.detail, "測試 42.5%");
        close(p.sub_fraction, 0.425);
        assert_eq!(clean_line("a\n\rb\x1b[31"), "a b");
        assert_eq!(clean_line("\u{9b}2K   "), "");
    }

    #[test]
    fn stage_mapping_labels_and_steps() {
        for (stage, phase, step, label) in [
            ("resolve", Domain, 1, "DOMAIN"),
            ("domain", Domain, 1, "DOMAIN"),
            ("fetch", Fetch, 2, "FETCH"),
            ("prep", Prep, 3, "PREP"),
            ("flash_da", FlashDa, 4, "FLASHDA"),
            ("DA", FlashDa, 4, "FLASHDA"),
            ("run", Integrate, 5, "WRF SIM"),
            ("sim", Integrate, 5, "WRF SIM"),
            ("hunt", Hunt, 5, "HUNT 300M"),
            ("done", Done, 6, "DONE"),
            ("error", Error, 0, "ERROR"),
        ] {
            assert_eq!(parse_progress(stage, "").phase, Some(phase));
            assert_eq!((phase.step_index(), phase.label()), (step, label));
        }
        assert_eq!((Idle.step_index(), Idle.label()), (0, "IDLE"));
    }

    #[test]
    fn zarr_and_native_runner_stages() {
        let line = "fetch: Zarr: 2013-05-20 18:00:00 1/2 temperature";
        let p = parse_progress("", line);
        assert_eq!(p.phase, Some(Fetch));
        assert_eq!(p.valid_utc.as_deref(), Some("18:00Z"));
        close(p.sub_fraction, 0.5);
        let mut t = SimProgressTracker::default();
        t.start(3.0, 5.0);
        t.ingest_event("run", "Running forecast");
        t.ingest_event("run", line);
        assert_eq!(t.phase(), Fetch);
        close(t.overall_fraction(), 0.125);
        for line in [
            "Preparation",
            "Preparing boundaries",
            "boundary conditions",
            "geogrid.exe",
            "metgrid",
        ] {
            assert_eq!(parse_progress("run", line).phase, Some(Prep));
        }
        for line in [
            "Integration",
            "Timing for main:",
            "history write",
            "Writing history",
        ] {
            assert_eq!(parse_progress("", line).phase, Some(Integrate));
        }
        assert_eq!(parse_progress("error", "geogrid failed").phase, Some(Error));
    }

    #[test]
    fn counters_percentages_and_invalid_data() {
        for (line, fraction) in [
            ("42%", 0.42),
            ("42.5 %", 0.425),
            ("12/62", 12.0 / 62.0),
            ("f003/f006", 0.5),
            ("step 180/720", 0.25),
            ("frame 8/36", 8.0 / 36.0),
            ("120%", 1.0),
            ("0/8", 0.0),
            ("33% | 1/3", 1.0 / 3.0),
        ] {
            close(parse_progress("", line).sub_fraction, fraction);
        }
        for line in [
            "0/0",
            "NaN%",
            "-2%",
            "2013/05/20",
            "18:30:00",
            "10 m/s",
            "1.2.3%",
        ] {
            assert_eq!(parse_progress("", line).sub_fraction, None, "{line}");
        }
    }

    #[test]
    fn wrf_seconds_and_cuda_minutes() {
        for line in ["t=3600.0s / 10800.0s", "3600 / 10800 s", "t=60m/10800s"] {
            let p = parse_progress("", line);
            assert_eq!(p.phase, Some(Integrate));
            close(p.lead_minutes, 60.0);
            close(p.sub_fraction, 1.0 / 3.0);
        }
        let p = parse_progress("spinup", "WRF spin-up t=+10.5m/20m · w_max=14.3 m/s");
        close(p.lead_minutes, 10.5);
        assert_eq!(p.sub_fraction, None);
        close(
            parse_progress("", "WRF t=+19m · 5 ms/step").lead_minutes,
            19.0,
        );
    }

    #[test]
    fn wrfout_and_iso_times() {
        for line in [
            "📂/wrfout_d01_2013-05-20_19_30_00.nc",
            "2013-05-20T19:30:00Z",
            "2013-05-20_19:30:00",
        ] {
            let p = parse_progress("", line);
            assert_eq!(p.valid_utc.as_deref(), Some("19:30Z"));
            assert_eq!(p.sub_fraction, None);
        }
        assert_eq!(
            parse_progress("", "wrfout_d01_2013-05-20_24_61_00").valid_utc,
            None
        );
    }

    #[test]
    fn five_weighted_stages_and_late_messages() {
        let mut t = SimProgressTracker::default();
        assert_eq!(t.overall_fraction(), None);
        t.start(3.0, 5.0);
        let mut prev = t.overall_fraction().unwrap();
        assert!(prev > 0.0);
        for (stage, msg, expected) in [
            ("domain", "50%", 0.025),
            ("fetch", "", 0.05),
            ("fetch", "1/2", 0.125),
            ("prep", "", 0.2),
            ("prep", "50%", 0.275),
            ("flash_da", "", 0.35),
            ("da", "6/12", 0.385),
            ("sim", "", 0.42),
            ("", "step 360/720", 0.71),
            ("sim", "step 1/720", 0.71),
            ("prep", "100%", 0.71),
            ("hunt", "75%", 0.855),
            ("done", "Forecast complete", 1.0),
            ("sim", "delayed stdout", 1.0),
        ] {
            t.ingest_event(stage, msg);
            close(t.overall_fraction(), expected);
            assert!(t.overall_fraction().unwrap() >= prev);
            prev = t.overall_fraction().unwrap();
        }
        assert_eq!(t.phase(), Done);
        assert_eq!(t.eta_secs(), Some(0.0));
    }

    #[test]
    fn frames_lead_and_hunt_share_one_fraction() {
        let mut t = SimProgressTracker::default();
        t.start(1.0, 5.0);
        assert_eq!(t.expected_frames(), 13);
        t.ingest_event("hunt", "Starting nest");
        t.record_frame(Some("19:00Z"), 0.0);
        t.record_frame(None, f32::NAN);
        close(t.overall_fraction(), 0.42 + 0.58 / 12.0);
        t.record_frame(Some("19:30Z"), 30.0);
        assert_eq!(t.phase(), Hunt);
        assert_eq!(t.frames_done(), 3);
        assert_eq!(t.valid_utc(), Some("19:30Z"));
        close(t.lead_minutes(), 30.0);
        close(t.overall_fraction(), 0.71);
        t.ingest_event("sim", "t=2700s / 3600s");
        close(t.overall_fraction(), 0.855);
        t.record_frame(None, 65.0);
        close(t.overall_fraction(), 1.0);
    }

    #[test]
    fn eta_uses_measured_deltas_and_smooths_rate_changes() {
        let mut t = SimProgressTracker::default();
        t.start(1.0, 5.0);
        let start = t.started_at.unwrap();
        let at = |s| start + Duration::from_secs(s);
        assert_eq!(t.eta_secs(), None);
        t.advance(Integrate, None, None, None, at(5));
        assert_eq!(t.eta_secs(), None);
        t.advance(Integrate, Some(0.25), None, None, at(15));
        close(t.eta_secs(), 30.0);
        t.advance(Integrate, Some(0.25), None, None, at(19));
        close(t.eta_secs(), 30.0);
        t.advance(Integrate, Some(0.50), None, None, at(35));
        close(t.eta_secs(), 0.50 / (0.75 * 0.025 + 0.25 * 0.0125));
        t.advance(Error, None, None, None, at(36));
        assert_eq!(t.eta_secs(), None);
        close(t.overall_fraction(), 0.71);
        assert_eq!(t.elapsed_secs(), 36.0);
    }

    #[test]
    fn frame_eta_and_partial_final_interval() {
        let mut t = SimProgressTracker::default();
        t.start(1.0, 7.0);
        t.record_frame(None, 0.0);
        t.phase_started_at = Some(Instant::now() - Duration::from_secs(7));
        t.record_frame(None, 7.0);
        assert!((t.eta_secs().unwrap() - 53.0).abs() < 0.5);
        for i in 2..=8 {
            t.record_frame(None, (i * 7) as f32);
        }
        assert_eq!(t.frames_done(), t.expected_frames());
        close(t.overall_fraction(), 0.42 + 0.58 * 56.0 / 60.0);
        t.ingest_event("done", "");
        close(t.overall_fraction(), 1.0);
    }

    #[test]
    fn batched_terminal_updates() {
        let mut t = SimProgressTracker::default();
        t.start(1.0, 5.0);
        t.ingest_event("fetch", "1/4\r2/4\r\n\x1b[2K3/4\r");
        assert_eq!(t.recent_log(), ["1/4", "2/4", "3/4"]);
        close(t.overall_fraction(), 0.05 + 0.15 * 0.75);
    }

    #[test]
    fn bounded_log_and_restart() {
        let mut t = SimProgressTracker::default();
        t.start(1.0, 5.0);
        for n in 0..15 {
            t.ingest_event("sim", &format!("\x1b[32mline {n}\x1b[0m"));
        }
        t.ingest_event("", "line 14");
        t.ingest_event("", " \r\n");
        assert_eq!(t.recent_log().len(), 12);
        assert_eq!(t.recent_log()[0], "line 3");
        t.record_frame(Some("04:55Z"), 12.0);
        t.ingest_event("error", "failed");
        t.start(f32::NAN, 0.0);
        assert!(t.recent_log().is_empty());
        assert_eq!(t.frames_done(), 0);
        assert_eq!(t.valid_utc(), None);
        assert_eq!(t.eta_secs(), None);
        t.record_frame(None, f32::INFINITY);
        close(t.overall_fraction(), 0.42);
    }

    #[test]
    fn display_durations() {
        assert_eq!(format_mm_ss(102.0), "01:42");
        assert_eq!(format_mm_ss(725.0), "12:05");
        assert_eq!(SimProgressTracker::format_mm_ss(3840.0), "1h 04m");
        assert_eq!(format_mm_ss(-0.1), "00:00");
        assert_eq!(format_mm_ss(f32::NAN), "--:--");
    }
}
