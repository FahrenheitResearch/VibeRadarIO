//! Global radar site catalog built from `recast-radar-data` (US WSR-88D, TDWR,
//! community research feeds, and international radar networks).

use std::cmp::Ordering;
use std::sync::OnceLock;

use recast_radar_data::sites::{SiteKind, SiteRecord, SiteRef, all_sites};
use rs_core::geo::haversine_bearing_km;
use serde::{Deserialize, Serialize};

/// Operating radar network classification for a site.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum SiteNetwork {
    Wsr88d,
    Tdwr,
    Research,
    International { provider: String },
}

impl SiteNetwork {
    /// Human-readable short badge label for UI pickers.
    pub fn label(&self) -> &str {
        match self {
            SiteNetwork::Wsr88d => "WSR-88D",
            SiteNetwork::Tdwr => "TDWR",
            SiteNetwork::Research => "Research",
            SiteNetwork::International { provider } => provider.as_str(),
        }
    }

    /// Sort priority: US WSR-88D first, then TDWR, Research, then International.
    const fn sort_rank(&self) -> u8 {
        match self {
            SiteNetwork::Wsr88d => 0,
            SiteNetwork::Tdwr => 1,
            SiteNetwork::Research => 2,
            SiteNetwork::International { .. } => 3,
        }
    }
}

/// Resolved metadata for a single weather radar site anywhere in the world.
#[derive(Clone, Debug)]
pub struct SiteInfo {
    /// Stable unique identifier (e.g. `"KTLX"`, `"TOKC"`, `"intl:dwd:pro"`).
    pub id: String,
    /// Short uppercase display code (e.g. `"KTLX"`, `"TOKC"`, `"DEPRO"`).
    pub code: String,
    /// Human-readable station name (e.g. `"Norman"`, `"Oklahoma City"`).
    pub name: String,
    /// Operating network country (e.g. `"United States"`, `"Germany"`).
    pub country: String,
    /// Radar network classification.
    pub network: SiteNetwork,
    /// Station latitude in WGS84 degrees north.
    pub lat: f64,
    /// Station longitude in WGS84 degrees east.
    pub lon: f64,
    /// Station antenna elevation in meters MSL (0.0 when not in static catalog).
    pub elev_m: f32,
    /// Underlying `recast-radar-data` reference for live/archive routing.
    pub site_ref: SiteRef,
}

static ALL_SITES: OnceLock<Vec<SiteInfo>> = OnceLock::new();

/// Every radar site worldwide with valid coordinates, memoized for the life of the process.
///
/// Ordered with US WSR-88D first, then US TDWR, US Research feeds, and finally International sites
/// grouped by country.
pub fn all_radar_sites() -> &'static [SiteInfo] {
    ALL_SITES.get_or_init(build_site_catalog).as_slice()
}

fn build_site_catalog() -> Vec<SiteInfo> {
    let mut sites: Vec<SiteInfo> = all_sites().filter_map(record_to_site_info).collect();

    sites.sort_by(|a, b| {
        a.network
            .sort_rank()
            .cmp(&b.network.sort_rank())
            .then_with(|| match (&a.network, &b.network) {
                (SiteNetwork::International { .. }, SiteNetwork::International { .. }) => {
                    a.country
                        .cmp(&b.country)
                        .then_with(|| a.code.cmp(&b.code))
                        .then_with(|| a.id.cmp(&b.id))
                }
                _ => a.code.cmp(&b.code).then_with(|| a.id.cmp(&b.id)),
            })
    });
    sites
}

fn record_to_site_info(record: SiteRecord) -> Option<SiteInfo> {
    let (lat_f32, lon_f32) = record.lat_lon?;
    let lat = f64::from(lat_f32);
    let lon = f64::from(lon_f32);
    if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return None;
    }

    let id = record.site.settings_key();
    let network = match record.kind {
        SiteKind::Wsr88d => SiteNetwork::Wsr88d,
        SiteKind::Tdwr => SiteNetwork::Tdwr,
        SiteKind::Research => SiteNetwork::Research,
        SiteKind::Intl { provider_id } => SiteNetwork::International {
            provider: record.origin.unwrap_or(provider_id),
        },
    };

    let (code, name) = match &record.site {
        SiteRef::Us { level2_id } => {
            let code = level2_id.to_ascii_uppercase();
            let trimmed = record
                .label
                .strip_prefix(level2_id.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(record.label.as_str());
            (code, trimmed.to_owned())
        }
        SiteRef::Intl {
            provider_id,
            site_id,
        } => {
            let code = if provider_id == "dwd" && site_id.len() <= 4 {
                format!("DE{}", site_id.to_ascii_uppercase())
            } else {
                site_id.to_ascii_uppercase()
            };
            (code, record.label.trim().to_owned())
        }
        _ => (id.to_ascii_uppercase(), record.label.trim().to_owned()),
    };

    Some(SiteInfo {
        id,
        code,
        name,
        country: record.country,
        network,
        lat,
        lon,
        elev_m: 0.0,
        site_ref: record.site,
    })
}

/// Case-insensitive exact lookup by `id` (e.g. `"KTLX"`, `"intl:dwd:pro"`) or `code` (e.g. `"DEPRO"`).
pub fn find_site(query: &str) -> Option<&'static SiteInfo> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    let sites = all_radar_sites();
    sites
        .iter()
        .find(|s| s.id.eq_ignore_ascii_case(q))
        .or_else(|| sites.iter().find(|s| s.code.eq_ignore_ascii_case(q)))
}

/// Smart prefix and substring search across site `code`, `id`, `name`, and `country`.
///
/// Results are ranked by match quality (exact code/id -> code/id prefix -> name word prefix ->
/// country prefix -> substring/multi-token match), preserving catalog network order within each tier.
pub fn search_sites(query: &str, limit: usize) -> Vec<&'static SiteInfo> {
    if limit == 0 {
        return Vec::new();
    }
    let sites = all_radar_sites();
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return sites.iter().take(limit).collect();
    }

    let q_lower = trimmed.to_lowercase();
    let tokens: Vec<&str> = q_lower.split_whitespace().collect();

    let mut scored: Vec<(u8, usize, &'static SiteInfo)> = Vec::new();
    for (idx, site) in sites.iter().enumerate() {
        let code_l = site.code.to_lowercase();
        let id_l = site.id.to_lowercase();
        let name_l = site.name.to_lowercase();
        let country_l = site.country.to_lowercase();

        let tier = if code_l == q_lower || id_l == q_lower {
            Some(0u8)
        } else if code_l.starts_with(&q_lower) || id_l.starts_with(&q_lower) {
            Some(1u8)
        } else if name_l.starts_with(&q_lower)
            || name_l
                .split(|c: char| !c.is_alphanumeric())
                .any(|word| word.starts_with(&q_lower))
        {
            Some(2u8)
        } else if country_l.starts_with(&q_lower) {
            Some(3u8)
        } else if code_l.contains(&q_lower)
            || id_l.contains(&q_lower)
            || name_l.contains(&q_lower)
            || country_l.contains(&q_lower)
        {
            Some(4u8)
        } else if tokens.len() > 1
            && tokens.iter().all(|tok| {
                code_l.contains(tok)
                    || id_l.contains(tok)
                    || name_l.contains(tok)
                    || country_l.contains(tok)
            })
        {
            Some(5u8)
        } else {
            None
        };

        if let Some(rank) = tier {
            scored.push((rank, idx, site));
        }
    }

    scored.sort_by(|a, b| match a.0.cmp(&b.0) {
        Ordering::Equal => a.1.cmp(&b.1),
        other => other,
    });
    scored.into_iter().take(limit).map(|(_, _, s)| s).collect()
}

/// Find the geographically nearest radar site to `(lat, lon)`, returning `(site, distance_km)`.
pub fn nearest_site(lat: f64, lon: f64) -> Option<(&'static SiteInfo, f64)> {
    if !lat.is_finite() || !lon.is_finite() {
        return None;
    }
    all_radar_sites()
        .iter()
        .map(|site| {
            let (dist_km, _) = haversine_bearing_km(lat, lon, site.lat, site.lon);
            (site, dist_km)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}
