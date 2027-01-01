//! North-up, straight-alpha RGBA8 textures for south-to-north model grids.
//! Values use the native units of the DA, ensemble and vorticity products.

use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TacticalRasterLayer {
    FlashDaDeltaDbz,
    FlashDaDeltaUpdraft,
    FlashDaSpreadDbz,
    ProbRefl45,
    ProbUh75,
    VortTilting,
    VortStretching,
    TornadogenesisIndex,
}

impl TacticalRasterLayer {
    pub const fn code(&self) -> &'static str {
        match self {
            Self::FlashDaDeltaDbz => "DDBZ",
            Self::FlashDaDeltaUpdraft => "DW",
            Self::FlashDaSpreadDbz => "SPDBZ",
            Self::ProbRefl45 => "PREF45",
            Self::ProbUh75 => "PUH75",
            Self::VortTilting => "TILT",
            Self::VortStretching => "STRETCH",
            Self::TornadogenesisIndex => "TPI",
        }
    }

    pub const fn label(&self) -> &'static str {
        match self {
            Self::FlashDaDeltaDbz => "FlashDA Reflectivity Increment",
            Self::FlashDaDeltaUpdraft => "FlashDA Updraft Increment",
            Self::FlashDaSpreadDbz => "4DEnVar Reflectivity Spread",
            Self::ProbRefl45 => "4DEnVar NMEP Refl ≥ 45 dBZ",
            Self::ProbUh75 => "4DEnVar NMEP UH ≥ 75 m²/s²",
            Self::VortTilting => "0–2 km Vorticity Tilting",
            Self::VortStretching => "0–2 km Vorticity Stretching",
            Self::TornadogenesisIndex => "0–2 km Tornadogenesis Index",
        }
    }

    pub const fn unit(&self) -> &'static str {
        match self {
            Self::FlashDaDeltaDbz | Self::FlashDaSpreadDbz => "dBZ",
            Self::FlashDaDeltaUpdraft => "m/s",
            Self::ProbRefl45 | Self::ProbUh75 => "%",
            Self::VortTilting | Self::VortStretching => "10⁻⁵ s⁻²",
            Self::TornadogenesisIndex => "",
        }
    }

    pub const fn range(&self) -> (f32, f32) {
        match self {
            Self::FlashDaDeltaDbz => (-25.0, 25.0),
            Self::FlashDaDeltaUpdraft => (-8.0, 8.0),
            Self::FlashDaSpreadDbz | Self::VortTilting => (0.0, 20.0),
            Self::ProbRefl45 | Self::ProbUh75 => (0.0, 100.0),
            Self::VortStretching => (0.0, 25.0),
            Self::TornadogenesisIndex => (0.0, 5.0),
        }
    }
}

// The first stop is the inclusive noise floor. Increments use a fraction
// of full scale so that the same two ramps work in dBZ and m/s.
type Stop = (f32, [u8; 4]);

const CLEARING: &[Stop] = &[
    (0.02, [29, 45, 154, 44]),
    (0.25, [24, 81, 246, 115]),
    (0.60, [0, 173, 255, 183]),
    (1.00, [73, 248, 255, 235]),
];
const INCREASE: &[Stop] = &[
    (0.02, [0, 161, 107, 44]),
    (0.25, [19, 243, 151, 115]),
    (0.50, [255, 185, 23, 161]),
    (0.75, [255, 62, 78, 205]),
    (1.00, [255, 23, 210, 235]),
];
const SPREAD: &[Stop] = &[
    (0.5, [44, 55, 83, 42]),
    (4.0, [91, 66, 174, 103]),
    (9.0, [155, 53, 255, 153]),
    (14.0, [62, 129, 255, 192]),
    (20.0, [44, 249, 255, 228]),
];
const TILTING: &[Stop] = &[
    (0.5, [31, 104, 158, 48]),
    (3.0, [10, 212, 217, 109]),
    (8.0, [58, 248, 130, 162]),
    (14.0, [221, 255, 65, 204]),
    (20.0, [255, 176, 32, 231]),
];
const STRETCHING: &[Stop] = &[
    (0.5, [99, 62, 183, 48]),
    (4.0, [192, 66, 255, 109]),
    (10.0, [255, 62, 139, 162]),
    (17.0, [255, 98, 48, 204]),
    (25.0, [255, 232, 86, 231]),
];
const TPI: &[Stop] = &[
    (0.1, [255, 184, 32, 56]),
    (1.0, [255, 123, 12, 128]),
    (2.0, [224, 15, 61, 175]),
    (3.5, [255, 10, 123, 211]),
    (5.0, [255, 36, 240, 242]),
];

#[inline]
fn gradient(value: f32, stops: &[Stop]) -> [u8; 4] {
    let mut low = stops[0];
    if value < low.0 {
        return [0; 4];
    }
    for &high in &stops[1..] {
        if value < high.0 {
            let t = (value - low.0) / (high.0 - low.0);
            return std::array::from_fn(|i| {
                let a = f32::from(low.1[i]);
                let b = f32::from(high.1[i]);
                (a + t * (b - a) + 0.5) as u8
            });
        }
        low = high;
    }
    low.1
}

// SPC Day 1 fill colors and inclusive lower bounds, adapted for model NMEP.
// Wind (7) for reflectivity, tornado (3) for UH. Only alpha varies within a band.
// https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/SPC_wx_outlks/MapServer
const REFL_BANDS: &[(f32, [u8; 3])] = &[
    (5.0, [197, 163, 146]),
    (15.0, [255, 235, 127]),
    (30.0, [255, 127, 127]),
    (45.0, [255, 127, 255]),
    (60.0, [200, 149, 246]),
    (75.0, [92, 133, 214]),
    (90.0, [26, 255, 255]),
];
const UH_BANDS: &[(f32, [u8; 3])] = &[
    (2.0, [121, 186, 122]),
    (5.0, [189, 153, 138]),
    (10.0, [255, 228, 129]),
    (15.0, [255, 128, 128]),
    (30.0, [255, 128, 255]),
    (45.0, [200, 150, 247]),
    (60.0, [16, 78, 139]),
];

#[inline]
fn probability(value: f32, bands: &[(f32, [u8; 3])]) -> [u8; 4] {
    let end = bands.partition_point(|&(floor, _)| floor <= value);
    if end == 0 {
        return [0; 4];
    }
    let [r, g, b] = bands[end - 1].1;
    [r, g, b, (80.0 + 1.6 * value.min(100.0)) as u8]
}

/// Sample an unpremultiplied pixel. Non-finite inputs and sub-threshold
/// signals are clear. Opacity is clamped to 0..=1 and scales only alpha.
#[inline]
pub fn sample_tactical_layer_rgba(layer: TacticalRasterLayer, value: f32, opacity: f32) -> [u8; 4] {
    use TacticalRasterLayer::*;
    if !value.is_finite() || !opacity.is_finite() || opacity <= 0.0 {
        return [0; 4];
    }
    let mut rgba = match layer {
        FlashDaDeltaDbz | FlashDaDeltaUpdraft => {
            let stops = if value < 0.0 { CLEARING } else { INCREASE };
            gradient(value.abs() / layer.range().1, stops)
        }
        FlashDaSpreadDbz => gradient(value, SPREAD),
        ProbRefl45 => probability(value, REFL_BANDS),
        ProbUh75 => probability(value, UH_BANDS),
        VortTilting => gradient(value, TILTING),
        VortStretching => gradient(value, STRETCHING),
        TornadogenesisIndex => gradient(value, TPI),
    };
    rgba[3] = (f32::from(rgba[3]) * opacity.min(1.0) + 0.5) as u8;
    if rgba[3] == 0 { [0; 4] } else { rgba }
}

/// Convert a row-major grid (west to east, south to north) to tightly packed
/// north-up RGBA8. Empty, mismatched or overflowing shapes return an empty buffer.
pub fn rasterize_tactical_layer_rgba(
    layer: TacticalRasterLayer,
    values: &[f32],
    nx: usize,
    ny: usize,
    opacity: f32,
) -> Vec<u8> {
    if values.is_empty() || nx.checked_mul(ny) != Some(values.len()) {
        return Vec::new();
    }
    let mut pixels = vec![0; values.len() * 4];
    if !opacity.is_finite() || opacity <= 0.0 {
        return pixels;
    }
    // Keep each task large enough to amortize scheduling on small model grids.
    pixels
        .par_chunks_exact_mut(nx * 4)
        .zip(values.par_chunks_exact(nx).rev())
        .with_min_len((4096 / nx).max(1))
        .for_each(|(row, src)| {
            for (pixel, &value) in row.chunks_exact_mut(4).zip(src) {
                pixel.copy_from_slice(&sample_tactical_layer_rgba(layer, value, opacity));
            }
        });
    pixels
}

/// Signed statistics over finite cells, including zeros. Activity counts
/// nonzero values of either sign independently of the display noise floor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TacticalLayerStats {
    pub min: f32,
    pub max: f32,
    pub p95: f32,
    pub active_cells: usize,
    pub active_fraction: f32,
}

/// Compute the nearest-rank 95th percentile without sorting the entire grid.
/// Missing cells are excluded from the fraction. No finite data gives all zeros.
pub fn summarize_layer_stats(values: &[f32]) -> TacticalLayerStats {
    let mut finite = Vec::with_capacity(values.len());
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut active_cells = 0;
    for &value in values {
        if value.is_finite() {
            min = min.min(value);
            max = max.max(value);
            active_cells += usize::from(value != 0.0);
            finite.push(value);
        }
    }
    let n = finite.len();
    if n == 0 {
        return TacticalLayerStats::default();
    }
    // ceil(0.95 * n) - 1, exact even for large grids.
    let index = n - n / 20 - 1;
    let p95 = *finite.select_nth_unstable_by(index, f32::total_cmp).1;
    TacticalLayerStats {
        min,
        max,
        p95,
        active_cells,
        active_fraction: active_cells as f32 / n as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::TacticalRasterLayer::*;
    use super::*;

    const LAYERS: [TacticalRasterLayer; 8] = [
        FlashDaDeltaDbz,
        FlashDaDeltaUpdraft,
        FlashDaSpreadDbz,
        ProbRefl45,
        ProbUh75,
        VortTilting,
        VortStretching,
        TornadogenesisIndex,
    ];

    #[test]
    fn legend_and_noise_floors() {
        let mut codes = std::collections::HashSet::new();
        for (layer, (lo, hi, floor, unit)) in LAYERS.into_iter().zip([
            (-25.0, 25.0, 0.5, "dBZ"),
            (-8.0, 8.0, 0.16, "m/s"),
            (0.0, 20.0, 0.5, "dBZ"),
            (0.0, 100.0, 5.0, "%"),
            (0.0, 100.0, 2.0, "%"),
            (0.0, 20.0, 0.5, "10⁻⁵ s⁻²"),
            (0.0, 25.0, 0.5, "10⁻⁵ s⁻²"),
            (0.0, 5.0, 0.1, ""),
        ]) {
            assert!(!layer.code().is_empty() && codes.insert(layer.code()));
            assert!(!layer.label().is_empty());
            assert_eq!(layer.unit(), unit);
            assert_eq!(layer.range(), (lo, hi));
            let sample = |v| sample_tactical_layer_rgba(layer, v, 1.0);
            assert_eq!(sample(0.0), [0; 4]);
            assert_eq!(sample(floor * 0.99), [0; 4]);
            assert_eq!(sample(-floor * 0.99), [0; 4]);
            assert!(sample(floor)[3] > 0);
            assert_eq!(sample(-floor)[3] > 0, lo < 0.0);
            assert_eq!(sample(f32::MAX), sample(hi));
            assert_eq!(sample(f32::MIN), sample(lo));
        }
    }

    #[test]
    fn increments_separate_removal_from_injection() {
        for layer in [FlashDaDeltaDbz, FlashDaDeltaUpdraft] {
            let sample = |t: f32| sample_tactical_layer_rgba(layer, t * layer.range().1, 1.0);
            for step in 2..=100 {
                let t = step as f32 / 100.0;
                let [r, _, b, a] = sample(-t);
                assert!(b > r && a > 0);
                assert_ne!(sample(-t), sample(t));
            }
            assert_eq!(sample(0.25), [19, 243, 151, 115]);
            assert_eq!(sample(0.5), [255, 185, 23, 161]);
            assert_eq!(sample(1.0), [255, 23, 210, 235]);
        }
    }

    #[test]
    fn probability_boundaries_are_discrete() {
        for (layer, bands) in [(ProbRefl45, REFL_BANDS), (ProbUh75, UH_BANDS)] {
            let mut previous = [0; 3];
            for &(threshold, color) in bands {
                let before = sample_tactical_layer_rgba(layer, threshold.next_down(), 1.0);
                let at = sample_tactical_layer_rgba(layer, threshold, 1.0);
                assert_eq!(before[..3], previous);
                assert_eq!(at[..3], color);
                previous = color;
            }
        }
    }

    #[test]
    fn monotone_alpha_and_straight_rgb() {
        for layer in LAYERS {
            let (lo, hi) = layer.range();
            for limit in [lo, hi] {
                let mut last = 0;
                for i in 0..=1024 {
                    let value = limit * i as f32 / 1024.0;
                    let full = sample_tactical_layer_rgba(layer, value, 1.0);
                    let half = sample_tactical_layer_rgba(layer, value, 0.5);
                    assert!(full[3] >= last, "{layer:?} at {value}");
                    assert_eq!(half[..3], full[..3]);
                    assert_eq!(half[3], full[3].div_ceil(2));
                    last = full[3];
                }
            }
            let full = sample_tactical_layer_rgba(layer, hi, 1.0);
            assert!(full[3] > 200);
            assert_eq!(sample_tactical_layer_rgba(layer, hi, 2.0), full);
            for opacity in [-1.0, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(sample_tactical_layer_rgba(layer, hi, opacity), [0; 4]);
                assert_eq!(
                    rasterize_tactical_layer_rgba(layer, &[hi], 1, 1, opacity),
                    [0; 4]
                );
            }
            for missing in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(sample_tactical_layer_rgba(layer, missing, 1.0), [0; 4]);
            }
        }
    }

    #[test]
    fn north_up_raster_matches_scalar_samples() {
        for layer in LAYERS {
            let hi = layer.range().1;
            let values = [-hi, 0.0, hi, f32::NAN, hi * 0.5, hi * 0.25];
            let expected: Vec<_> = [3, 4, 5, 0, 1, 2]
                .into_iter()
                .flat_map(|i| sample_tactical_layer_rgba(layer, values[i], 0.7))
                .collect();
            assert_eq!(
                rasterize_tactical_layer_rgba(layer, &values, 3, 2, 0.7),
                expected
            );
        }
    }

    #[test]
    fn invalid_shapes_are_empty() {
        for (nx, ny) in [(0, 1), (1, 0), (1, 1), (2, 2), (usize::MAX, 2)] {
            assert!(rasterize_tactical_layer_rgba(ProbUh75, &[5.0, 10.0], nx, ny, 1.0).is_empty());
        }
        assert!(rasterize_tactical_layer_rgba(ProbUh75, &[], 0, 0, 1.0).is_empty());
    }

    #[test]
    fn stats_exclude_missing_and_keep_signed_activity() {
        for values in [
            &[][..],
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            &[0.0],
        ] {
            assert_eq!(summarize_layer_stats(values), TacticalLayerStats::default());
        }
        let stats = summarize_layer_stats(&[0.0, -3.0, -0.0, f32::NAN, 1.0, f32::INFINITY]);
        assert_eq!(stats.min, -3.0);
        assert_eq!(stats.max, 1.0);
        assert_eq!(stats.p95, 1.0);
        assert_eq!(stats.active_cells, 2);
        assert_eq!(stats.active_fraction, 0.5);
        let values: Vec<_> = (1..=100).rev().map(|i| -(i as f32)).collect();
        assert_eq!(summarize_layer_stats(&values).p95, -6.0);
        assert_eq!(summarize_layer_stats(&values[..20]).p95, -82.0);
        assert_eq!(summarize_layer_stats(&values[..19]).p95, -82.0);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn release_240_square() {
        use std::hint::black_box;
        use std::time::Instant;

        for layer in LAYERS {
            let (lo, hi) = layer.range();
            let values: Vec<_> = (0..240 * 240)
                .map(|i| lo + (hi - lo) * ((i * 7919) % 65536) as f32 / 65536.0)
                .collect();
            let render = || rasterize_tactical_layer_rgba(layer, black_box(&values), 240, 240, 0.8);
            let warm = render();
            assert_eq!(warm.len(), 240 * 240 * 4);
            for (row, src) in warm.chunks_exact(960).zip(values.chunks_exact(240).rev()) {
                for (pixel, &value) in row.chunks_exact(4).zip(src) {
                    assert_eq!(pixel, sample_tactical_layer_rgba(layer, value, 0.8));
                }
            }
            black_box(summarize_layer_stats(&values));
            let mut raster = [0.0; 21];
            let mut total = [0.0; 21];
            for i in 0..raster.len() {
                let start = Instant::now();
                let pixels = black_box(render());
                raster[i] = start.elapsed().as_secs_f64() * 1000.0;
                black_box(summarize_layer_stats(black_box(&values)));
                total[i] = start.elapsed().as_secs_f64() * 1000.0;
                drop(pixels);
            }
            raster.sort_by(f64::total_cmp);
            total.sort_by(f64::total_cmp);
            eprintln!(
                "{layer:?} median ms, raster {:.3}, with stats {:.3}",
                raster[10], total[10]
            );
            assert!(
                raster[10] < 1.0,
                "{layer:?} raster took {:.3} ms",
                raster[10]
            );
            assert!(
                total[10] < 1.5,
                "{layer:?} with stats took {:.3} ms",
                total[10]
            );
        }
    }
}
