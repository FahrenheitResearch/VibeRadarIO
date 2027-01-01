//! Iconic historic severe weather archive presets ready for instant parallel AWS S3 download.

use chrono::{DateTime, NaiveDate, NaiveTime, Utc};

/// A curated historical severe weather archive case on AWS NEXRAD Level II (`unidata-nexrad-level2`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StormPreset {
    pub name: &'static str,
    pub site_id: &'static str,
    pub date_ymd: &'static str,
    pub start_utc: &'static str,
    pub end_utc: &'static str,
    pub description: &'static str,
}

impl StormPreset {
    /// Parse `(date_ymd, start_utc, end_utc)` into a UTC `(start, end)` window.
    pub fn utc_window(&self) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
        let date = NaiveDate::parse_from_str(self.date_ymd, "%Y-%m-%d").ok()?;
        let start_t = parse_hhmm(self.start_utc)?;
        let end_t = parse_hhmm(self.end_utc)?;
        let start = DateTime::<Utc>::from_naive_utc_and_offset(date.and_time(start_t), Utc);
        let end = DateTime::<Utc>::from_naive_utc_and_offset(date.and_time(end_t), Utc);
        Some((start, end))
    }
}

fn parse_hhmm(text: &str) -> Option<NaiveTime> {
    NaiveTime::parse_from_str(text, "%H:%M:%S")
        .or_else(|_| NaiveTime::parse_from_str(text, "%H:%M"))
        .ok()
}

/// Curated list of iconic historic NEXRAD Level II severe weather events on AWS S3.
pub const HISTORIC_STORM_PRESETS: &[StormPreset] = &[
    StormPreset {
        name: "Moore, OK EF5 Tornado (2013-05-20)",
        site_id: "KTLX",
        date_ymd: "2013-05-20",
        start_utc: "19:45",
        end_utc: "21:00",
        description: "Classic violent EF5 supercell directly across Moore, OK with a textbook TDS and 100+ kt gate-to-gate couplet right past KTLX.",
    },
    StormPreset {
        name: "El Reno, OK 2.6-mi EF3/EF5 (2013-05-31)",
        site_id: "KTLX",
        date_ymd: "2013-05-31",
        start_utc: "22:45",
        end_utc: "23:59",
        description: "Widest tornado ever recorded (2.6 miles) with violent multi-vortex evolution and intense velocity aliasing west of Oklahoma City.",
    },
    StormPreset {
        name: "Mayfield, KY Quad-State EF4 (2021-12-11)",
        site_id: "KPAH",
        date_ymd: "2021-12-11",
        start_utc: "02:30",
        end_utc: "04:15",
        description: "Long-track nocturnal December supercell producing a massive 30,000+ ft debris ball through Mayfield, KY.",
    },
    StormPreset {
        name: "Rolling Fork, MS EF4 (2023-03-25)",
        site_id: "KDGX",
        date_ymd: "2023-03-25",
        start_utc: "00:30",
        end_utc: "02:00",
        description: "Violent nocturnal EF4 tornado with extreme low-level rotation and deep tornadic debris signature across Rolling Fork, MS.",
    },
    StormPreset {
        name: "Greenfield, IA EF4 (2024-05-21)",
        site_id: "KDMX",
        date_ymd: "2024-05-21",
        start_utc: "20:00",
        end_utc: "21:30",
        description: "High-end EF4 tornado embedded in a fast-moving supercell across southwestern Iowa with razor-sharp TDS and ZDR arc.",
    },
    StormPreset {
        name: "Bridge Creek-Moore F5 (1999-05-03)",
        site_id: "KTLX",
        date_ymd: "1999-05-03",
        start_utc: "23:00",
        end_utc: "23:59",
        description: "Historic May 3rd 1999 F5 supercell through Bridge Creek and Moore, OK — legacy Archive II WSR-88D benchmark.",
    },
    StormPreset {
        name: "Joplin, MO EF5 (2011-05-22)",
        site_id: "KSGF",
        date_ymd: "2011-05-22",
        start_utc: "22:15",
        end_utc: "23:15",
        description: "Rapidly intensifying HP supercell producing a catastrophic rain-wrapped EF5 tornado through Joplin, MO.",
    },
    StormPreset {
        name: "24-Hour Marathon (KTLX 2024-04-28 — 250+ Frames)",
        site_id: "KTLX",
        date_ymd: "2024-04-28",
        start_utc: "00:00",
        end_utc: "23:59",
        description: "Full 24-hour Oklahoma tornado outbreak marathon (Sulphur/Marietta/Holdenville) stressing 250+ frames in parallel download and VRAM ring scrubbing.",
    },
];

/// Return all curated historic severe storm archive presets.
pub fn historic_storm_presets() -> &'static [StormPreset] {
    HISTORIC_STORM_PRESETS
}
