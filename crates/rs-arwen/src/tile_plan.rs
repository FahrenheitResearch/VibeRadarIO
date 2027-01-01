//! Single-domain estimates. The actual free-device and pinned-memory gates
//! belong to gpuwm, which can also account for physics-specific transients.
use chrono::{Timelike, Utc};
use rs_core::{ArwenRunConfig, ArwenTileMode, ArwenTileStore, ArwenTileWriteMode};

const GIB: f64 = 1073741824.0;
const LEVELS: f64 = 49.0;
const GIB_PER_COLUMN: f64 = LEVELS * 580.0 / GIB;
// WRF time_step_sound = 4. Never override the dependency radius in TOML.
const HALO: u32 = 10 + 3 * 4 / 2;

// RTX 3080, gpuwm 3.1.5, 49 levels. Interpolate between the two resident
// measurements. Outside that narrow band, retain the small-grid process
// floor and the original per-cell scaling for larger grids. Extrapolating
// the slope between the two samples would imply negative fixed overhead.
fn resident_gib(columns: f64) -> f64 {
    const SMALL: f64 = 240.0 * 240.0;
    const LARGE: f64 = 290.0 * 232.0;
    if columns <= SMALL {
        2.6 + (4.5 - 2.6) * columns / SMALL
    } else if columns < LARGE {
        4.5 + (5.7 - 4.5) * (columns - SMALL) / (LARGE - SMALL)
    } else {
        5.7 + (columns - LARGE) * GIB_PER_COLUMN
    }
}

// 600x600, host ring, one 128x128 interior including its halo in the
// allocation. Scale only the buffer footprint, not the process overhead.
const STREAM_LOW: f64 = 4.3;
const STREAM_PEAK: f64 = 5.9;
const REFERENCE_SIDE: f64 = (128 + 2 * HALO) as f64;

#[derive(Debug, Clone)]
pub struct TilePlanReport {
    pub will_stream: bool,
    pub resident_vram_gb: f32,
    /// Estimated peak GiB for the selected windows (including device store).
    pub tile_vram_gb: f32,
    /// Full-domain pinned stores only. Ring scratch is reported separately.
    pub host_store_gb: f32,
    pub recommended_tile_nx: u32,
    pub recommended_tile_ny: u32,
    pub halo_cells: u32,
    pub summary: String,
}

/// Fraction of one axis retained across sweep boundaries. The last, short
/// tile uses a full compute window, so its overhang must be saved too.
fn saved_edge(n: u32, tile: u32) -> f64 {
    let count = u64::from(n.div_ceil(tile));
    let saved = count * (u64::from(tile) + u64::from(HALO)) - u64::from(n);
    (saved as f64 / f64::from(n)).min(1.0)
}

// Pinning dimensions bypasses gpuwm's resident check even under "auto".
// Keep the preview and the emitted table in agreement on manual overrides.
fn pinned_window(cfg: &ArwenRunConfig) -> Option<(u32, u32, u8)> {
    let t = cfg.tiles;
    (t.mode == ArwenTileMode::On && t.tile_nx != 0 && t.tile_ny != 0).then_some((
        t.tile_nx,
        t.tile_ny,
        t.nbuffers.max(1),
    ))
}

pub fn plan_arwen_tiles(cfg: &ArwenRunConfig, gpu_vram_gb: f32) -> TilePlanReport {
    let t = cfg.tiles;
    let (nx, ny) = (cfg.domain_nx, cfg.domain_ny);
    let columns = f64::from(nx) * f64::from(ny);
    let resident = resident_gib(columns);
    let budget = f64::from(gpu_vram_gb.max(0.0));
    let stream = match t.mode {
        ArwenTileMode::Off => false,
        ArwenTileMode::Auto => resident > budget,
        ArwenTileMode::On => true,
    };
    let host = t.store == ArwenTileStore::Host;
    let shadow = t.write_mode == ArwenTileWriteMode::Shadow;
    let single = columns * LEVELS * 279.5 / GIB;
    let store = if shadow { 2.0 * single } else { single };
    let manual = pinned_window(cfg);
    // Auto is an estimate for a single buffer. gpuwm chooses at run time.
    let buffers = manual.map_or(1, |(_, _, count)| count);
    let fits_domain = |x, y| x <= nx.saturating_sub(2 * HALO) && y <= ny.saturating_sub(2 * HALO);
    let price = |x: u32, y: u32| {
        let window =
            (f64::from(x) + 2.0 * f64::from(HALO)) * (f64::from(y) + 2.0 * f64::from(HALO));
        let extra =
            (window * f64::from(buffers) - REFERENCE_SIDE * REFERENCE_SIDE) * GIB_PER_COLUMN;
        let scratch = if shadow || nx == 0 || ny == 0 {
            0.0
        } else {
            single * 1.05 * (1.0 - (1.0 - saved_edge(nx, x)) * (1.0 - saved_edge(ny, y)))
        };
        let device = if host { 0.0 } else { store + scratch };
        (STREAM_PEAK + extra + device, scratch, window)
    };

    // Minimise total cells swept, including repeated halos and short final
    // rows. Rectangular windows can save a whole sweep on narrow domains.
    let mut best = None;
    for x in [128, 256, 512] {
        for y in [128, 256, 512] {
            if !fits_domain(x, y) {
                continue;
            }
            let (cost, _, window) = price(x, y);
            let work = window * f64::from(nx.div_ceil(x)) * f64::from(ny.div_ceil(y));
            if cost <= budget && best.is_none_or(|(score, _, _)| work < score) {
                best = Some((work, x, y));
            }
        }
    }
    let (x, y) = if let Some((x, y, _)) = manual {
        (x, y)
    } else {
        best.map_or((128, 128), |(_, x, y)| (x, y))
    };
    let (tile, scratch, _) = price(x, y);
    let pinned = if stream && host { store } else { 0.0 };
    let mut summary = format!("Estimated resident {resident:.2} GiB, GPU budget {budget:.2} GiB. ");
    if stream {
        if manual.is_some() && (tile > budget || !fits_domain(x, y)) {
            summary.push_str("Pinned tile exceeds the domain or VRAM budget. ");
        } else if manual.is_none() && best.is_none() {
            summary.push_str("No supported tile fits the domain and VRAM budget. ");
        }
        summary.push_str(&format!(
            "Streaming {x}x{y}, halo {HALO}, buffers {buffers}, estimated GPU peak {tile:.2} GiB. "
        ));
        if (nx, ny, x, y) == (600, 600, 128, 128) && host && !shadow && buffers == 1 {
            summary.push_str(&format!(
                "RTX 3080 measured {STREAM_LOW:.1}-{STREAM_PEAK:.1} GiB. "
            ));
        }
        if host {
            summary.push_str(&format!(
                "Pinned store {store:.2} GiB + scratch ~{scratch:.2} GiB."
            ));
        } else {
            summary.push_str("Device store uses VRAM.");
        }
    } else if resident > budget {
        summary.push_str("Streaming disabled, resident domain exceeds VRAM.");
    } else {
        summary.push_str("Fits resident, no streaming.");
    }
    TilePlanReport {
        will_stream: stream,
        resident_vram_gb: resident as f32,
        tile_vram_gb: tile as f32,
        host_store_gb: pinned as f32,
        recommended_tile_nx: x,
        recommended_tile_ny: y,
        halo_cells: HALO,
        summary,
    }
}

/// Render a tiled experiment. Off is the standalone, empty control table
/// so callers can disable tiling on an existing experiment.
pub fn render_arwen_tiles_toml(cfg: &ArwenRunConfig) -> String {
    if cfg.tiles.mode == ArwenTileMode::Off {
        tiles_table(cfg)
    } else {
        render_experiment(cfg)
    }
}

fn tiles_table(cfg: &ArwenRunConfig) -> String {
    let t = cfg.tiles;
    let mut text = format!("[tiles]\nmode = \"{}\"\n", t.mode.as_toml_str());
    if t.mode == ArwenTileMode::Off {
        return text;
    }
    if let Some((x, y, buffers)) = pinned_window(cfg) {
        text.push_str(&format!(
            "tile_nx = {x}\ntile_ny = {y}\nnbuffers = {buffers}\n"
        ));
    }
    text.push_str(&format!(
        "store = \"{}\"\nwrite_mode = \"{}\"\n",
        t.store.as_toml_str(),
        t.write_mode.as_toml_str()
    ));
    text
}

pub(crate) fn standard_parallels(lat: f64) -> (f64, f64) {
    ((lat - 10.).max(-89.), (lat + 10.).min(89.))
}

/// The shared config has no initial time or input archive. Use a six-hourly
/// GFS cycle at least six hours old and one hour of forcing. The 49-level
/// eta grid follows ArWen's GFS quickstart.
pub(crate) fn render_experiment(cfg: &ArwenRunConfig) -> String {
    let now = Utc::now() - chrono::Duration::hours(6);
    let cycle = format!("{}T{:02}", now.format("%Y-%m-%d"), now.hour() / 6 * 6);
    let (lat, lon) = (cfg.center_lat, cfg.center_lon);
    let (nx, ny, dx) = (cfg.domain_nx, cfg.domain_ny, cfg.dx_m);
    let (lat1, lat2) = standard_parallels(lat);
    let history = (cfg.scan_interval_min * 60.).round().clamp(1., 3600.) as u32;
    let dt = (1..=(dx / 250).clamp(1, 60))
        .rev()
        .find(|s| history.is_multiple_of(*s) && 3600u32.is_multiple_of(*s))
        .unwrap_or(1);
    let physics = match cfg.physics.physics_suite_toml() {
        Some(suite) => format!("physics_suite = \"{suite}\"\nenable_severe_diagnostics = true"),
        None => format!("mp_physics = {}", cfg.physics.mp_physics_id()),
    };
    // Include a lateral forcing margin around the Lambert domain.
    let pad = 8.0 + f64::from(nx.max(ny)) * f64::from(dx) / 160_000.;
    let west_east = (pad / (lat.abs() + pad).min(85.).to_radians().cos()).min(89.);
    let south = (lat - pad).max(-89.);
    let north = (lat + pad).min(89.);
    let wrap = |l: f64| (l + 180.).rem_euclid(360.) - 180.;
    let (west, east) = (wrap(lon - west_east), wrap(lon + west_east));
    let tiles = tiles_table(cfg);
    format!(
        r#"[experiment]
name = "arwen_viberadar"
start_time = {cycle}:00:00
run_seconds = 3600
restart_interval_s = 0

[projection]
map_proj = "lambert"
ref_lat = {lat}
ref_lon = {lon}
truelat1 = {lat1}
truelat2 = {lat2}
stand_lon = {lon}

[shared]
nz = 49
ztop = 20000.0
p_top = 10000.0
eta_levels = [
  1.0, 0.9978, 0.99519, 0.99212, 0.98849, 0.98422, 0.97918, 0.97325, 0.96627, 0.95808,
  0.94846, 0.93719, 0.92402, 0.90866, 0.89079, 0.87006, 0.84612, 0.81857, 0.78706, 0.75124,
  0.7108, 0.66556, 0.61547, 0.56067, 0.50519, 0.45474, 0.40886, 0.36713, 0.32918, 0.29466,
  0.26328, 0.23473, 0.20877, 0.18516, 0.16369, 0.14417, 0.12641, 0.11026, 0.09557, 0.08222,
  0.07007, 0.05902, 0.04898, 0.03984, 0.03153, 0.02398, 0.0171, 0.01085, 0.00517, 0.0,
]
hybrid_opt = 2
etac = 0.2
time_step_sound = 4
map_proj = 1
terrain_opt = 1
moist = true
moist_cq = true
nwp_diagnostics = 1
{physics}
ra_lw_physics = 4
ra_sw_physics = 4
wrf_rrtmg_compatibility = "wrf-rrtmg-4-4-to-rte-rrtmgp-v2"
ra_rrtmg_variant = "rte-rrtmgp"
sf_sfclay_physics = 91
sf_surface_physics = 2
bl_pbl_physics = 1
num_soil_layers = 4
km_opt = 4
w_damping = 1
damp_opt = 3
zdamp = 5000.0
dampcoef = 0.2

[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = {nx}
ny = {ny}
time_step = {dt}
dx = {dx}
specified = true
nested = false
history_interval_s = {history}
radt = 12.0
cu_physics = 0

[fetch]
source = "gfs"
cycle = "{cycle}"
hours = 1
cadence = 1
area = "{south:.3},{west:.3},{north:.3},{east:.3}"
out = "data/gfs"

[output]
# ArWen computes WRF do_radar_ref=1 on history steps with active microphysics.
history_vars = ["REFL_10CM", "U", "V", "W", "PH", "PHB", "XLAT", "XLONG"]

{tiles}"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_and_schema() {
        let mut cfg = ArwenRunConfig::default();
        assert!(plan_arwen_tiles(&cfg, 8.0).will_stream);
        assert!(!plan_arwen_tiles(&cfg, 24.0).will_stream);
        assert!(!render_arwen_tiles_toml(&cfg).contains("tile_nx"));
        cfg.tiles.mode = ArwenTileMode::On;
        assert!(plan_arwen_tiles(&cfg, 24.0).will_stream);
        let toml = render_arwen_tiles_toml(&cfg);
        assert!(toml.contains("tile_nx = 128\ntile_ny = 128\nnbuffers = 1"));
        assert!(!toml.contains("halo"));
        assert!(toml.contains("[experiment]") && toml.contains("[[domain]]"));
        cfg.tiles.mode = ArwenTileMode::Off;
        assert_eq!(
            render_arwen_tiles_toml(&cfg).trim(),
            "[tiles]\nmode = \"off\""
        );
        let off = plan_arwen_tiles(&cfg, 8.0);
        assert!(!off.will_stream && off.summary.contains("exceeds VRAM"));
    }

    #[test]
    fn consumer_gpu_estimates() {
        for budget in [8.0, 10.0] {
            for (domain_nx, domain_ny, gib) in [(240, 240, 4.5), (290, 232, 5.7)] {
                let cfg = ArwenRunConfig {
                    domain_nx,
                    domain_ny,
                    ..Default::default()
                };
                let plan = plan_arwen_tiles(&cfg, budget);
                assert!(!plan.will_stream);
                assert!((plan.resident_vram_gb - gib).abs() < 0.1);
                assert_eq!(plan.host_store_gb, 0.0);
            }
            let plan = plan_arwen_tiles(&ArwenRunConfig::default(), budget);
            assert!(plan.will_stream && plan.resident_vram_gb > budget);
            assert_eq!(
                (plan.recommended_tile_nx, plan.recommended_tile_ny),
                (128, 128)
            );
            assert!((plan.tile_vram_gb - 5.9).abs() < 0.1);
            assert!(plan.summary.contains("4.3-5.9 GiB"));
            assert!((4.5..4.7).contains(&plan.host_store_gb));
        }
        let intermediate = ArwenRunConfig {
            domain_nx: 420,
            domain_ny: 420,
            ..Default::default()
        };
        assert!(plan_arwen_tiles(&intermediate, 8.0).will_stream);
        assert!(!plan_arwen_tiles(&intermediate, 10.0).will_stream);
    }

    #[test]
    fn pinned_windows_are_priced_as_requested() {
        let mut cfg = ArwenRunConfig::default();
        cfg.tiles.mode = ArwenTileMode::On;
        cfg.tiles.tile_nx = 256;
        cfg.tiles.tile_ny = 256;
        let single = plan_arwen_tiles(&cfg, 8.0);
        assert!((5.9..8.0).contains(&single.tile_vram_gb));
        cfg.tiles.nbuffers = 2;
        let double = plan_arwen_tiles(&cfg, 8.0);
        assert!(double.tile_vram_gb > 8.0 && double.summary.contains("Pinned tile exceeds"));
        assert_eq!(double.host_store_gb, single.host_store_gb);
        cfg.tiles.mode = ArwenTileMode::Auto;
        let auto = plan_arwen_tiles(&cfg, 8.0);
        assert_eq!(
            auto.tile_vram_gb,
            plan_arwen_tiles(&ArwenRunConfig::default(), 8.0).tile_vram_gb
        );
        assert!(!tiles_table(&cfg).contains("nbuffers"));
    }

    #[test]
    fn large_domain_costs() {
        let mut cfg = ArwenRunConfig {
            domain_nx: 2048,
            domain_ny: 2048,
            dx_m: 500,
            ..Default::default()
        };
        let tight = plan_arwen_tiles(&cfg, 5.);
        assert!(tight.tile_vram_gb > 5. && tight.summary.contains("No supported tile"));
        for (budget, edge) in [(6., 128), (8., 256), (24., 512)] {
            let plan = plan_arwen_tiles(&cfg, budget);
            assert!(plan.will_stream && plan.tile_vram_gb <= budget);
            assert_eq!(
                (plan.recommended_tile_nx, plan.recommended_tile_ny),
                (edge, edge)
            );
            assert_eq!(plan.halo_cells, 16);
            assert!((114.0..116.0).contains(&plan.resident_vram_gb));
            assert_eq!(plan.host_store_gb, 279.5 * 49. / 256.);
        }
        cfg.tiles.write_mode = ArwenTileWriteMode::Shadow;
        assert_eq!(plan_arwen_tiles(&cfg, 8.).host_store_gb, 559. * 49. / 256.);
        cfg.tiles.store = ArwenTileStore::Device;
        let p = plan_arwen_tiles(&cfg, 8.);
        assert_eq!(p.host_store_gb, 0.);
        assert!(p.tile_vram_gb > 8. && p.summary.contains("No supported tile"));
    }
}
