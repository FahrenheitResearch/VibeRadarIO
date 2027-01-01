use crate::Product;

/// Standard purple RGBA used for NEXRAD range-folded ("purple haze") velocity/SW gates.
pub const fn range_folded_color() -> [u8; 4] {
    [138, 43, 226, 215]
}

struct ColorStop {
    value: f32,
    rgba: [u8; 4],
}

const fn stop(value: f32, r: u8, g: u8, b: u8, a: u8) -> ColorStop {
    ColorStop {
        value,
        rgba: [r, g, b, a],
    }
}

/// Authentic RadarScope / NWS Super-Res Reflectivity ramp (-20 to +80 dBZ)
/// used for actual radar observations (NEXRAD / TDWR / live & archive scans).
const REF_STOPS: &[ColorStop] = &[
    stop(-20.0, 20, 20, 30, 0),
    stop(-5.0, 50, 70, 95, 0),
    stop(0.0, 72, 106, 130, 90),
    stop(5.0, 64, 156, 210, 175),
    stop(10.0, 40, 195, 230, 215),
    stop(15.0, 18, 220, 180, 230),
    stop(20.0, 22, 220, 42, 240),
    stop(25.0, 14, 175, 20, 245),
    stop(30.0, 8, 128, 12, 250),
    stop(35.0, 245, 245, 20, 255),
    stop(40.0, 240, 190, 10, 255),
    stop(45.0, 245, 118, 0, 255),
    stop(50.0, 235, 22, 12, 255),
    stop(55.0, 185, 0, 0, 255),
    stop(60.0, 145, 0, 25, 255),
    stop(65.0, 255, 0, 245, 255),
    stop(70.0, 180, 80, 255, 255),
    stop(75.0, 250, 250, 255, 255),
    stop(80.0, 175, 235, 255, 255),
];

/// Official ArWen / WOOF ("PW Style" Solarpower07 / rustwx-render) 27-color
/// reflectivity ladder across 5.0..=72.5 dBZ in discrete 2.5 dBZ bins,
/// used for ArWen / WOOF model reflectivity outputs. Clear air (< 5.0 dBZ) transparent.
const ARWEN_REF_COLORS: [[u8; 4]; 27] = [
    [255, 255, 255, 255], //  5.0 dBZ #ffffff
    [242, 246, 252, 255], //  7.5 dBZ #f2f6fc
    [217, 227, 244, 255], // 10.0 dBZ #d9e3f4
    [176, 198, 230, 255], // 12.5 dBZ #b0c6e6
    [138, 167, 218, 255], // 15.0 dBZ #8aa7da
    [100, 139, 203, 255], // 17.5 dBZ #648bcb
    [57, 109, 193, 255],  // 20.0 dBZ #396dc1
    [19, 80, 180, 255],   // 22.5 dBZ #1350b4
    [13, 79, 93, 255],    // 25.0 dBZ #0d4f5d
    [67, 115, 111, 255],  // 27.5 dBZ #43736f
    [119, 152, 123, 255], // 30.0 dBZ #77987b
    [168, 191, 139, 255], // 32.5 dBZ #a8bf8b
    [253, 242, 115, 255], // 35.0 dBZ #fdf273
    [242, 212, 90, 255],  // 37.5 dBZ #f2d45a
    [238, 178, 71, 255],  // 40.0 dBZ #eeb247
    [225, 147, 45, 255],  // 42.5 dBZ #e1932d
    [217, 117, 23, 255],  // 45.0 dBZ #d97517
    [205, 84, 3, 255],    // 47.5 dBZ #cd5403
    [205, 0, 2, 255],     // 50.0 dBZ #cd0002
    [161, 2, 6, 255],     // 52.5 dBZ #a10206
    [117, 3, 11, 255],    // 55.0 dBZ #75030b
    [158, 55, 171, 255],  // 57.5 dBZ #9e37ab
    [131, 37, 157, 255],  // 60.0 dBZ #83259d
    [96, 20, 144, 255],   // 62.5 dBZ #601490
    [129, 129, 129, 255], // 65.0 dBZ #818181
    [179, 179, 179, 255], // 67.5 dBZ #b3b3b3
    [232, 232, 232, 255], // 70.0+ dBZ #e8e8e8
];

fn sample_arwen_reflectivity(dbz: f32) -> [u8; 4] {
    if !dbz.is_finite() || dbz < 5.0 {
        return [0, 0, 0, 0];
    }
    let idx = (((dbz - 5.0) / 2.5).floor() as usize).min(ARWEN_REF_COLORS.len() - 1);
    ARWEN_REF_COLORS[idx]
}

/// Classic RadarScope Base / Storm-Relative Velocity ramp (-64 to +64 m/s).
const VEL_STOPS: &[ColorStop] = &[
    stop(-64.0, 190, 245, 255, 255),
    stop(-50.0, 0, 210, 255, 255),
    stop(-36.0, 0, 255, 170, 255),
    stop(-26.0, 0, 245, 45, 255),
    stop(-16.0, 0, 190, 25, 255),
    stop(-8.0, 15, 125, 25, 245),
    stop(-2.0, 48, 80, 56, 235),
    stop(0.0, 74, 78, 84, 225),
    stop(2.0, 96, 56, 58, 235),
    stop(8.0, 150, 25, 25, 245),
    stop(16.0, 220, 20, 20, 255),
    stop(26.0, 255, 55, 70, 255),
    stop(36.0, 255, 120, 190, 255),
    stop(50.0, 255, 200, 245, 255),
    stop(64.0, 255, 250, 255, 255),
];

/// RadarScope Correlation Coefficient (CC / RhoHV) ramp tuned for TDS debris balls (0.20 to 1.05).
const CC_STOPS: &[ColorStop] = &[
    stop(0.20, 16, 16, 28, 220),
    stop(0.45, 24, 48, 120, 240),
    stop(0.60, 20, 110, 235, 250),
    stop(0.75, 45, 215, 255, 255),
    stop(0.84, 245, 240, 60, 255),
    stop(0.90, 255, 145, 15, 255),
    stop(0.94, 235, 40, 25, 255),
    stop(0.97, 175, 12, 35, 255),
    stop(0.99, 215, 100, 175, 255),
    stop(1.01, 255, 195, 235, 255),
    stop(1.05, 255, 250, 255, 255),
];

/// Differential Reflectivity (ZDR, -4 to +8 dB).
const ZDR_STOPS: &[ColorStop] = &[
    stop(-4.0, 45, 20, 115, 240),
    stop(-2.0, 30, 85, 210, 245),
    stop(-0.5, 70, 155, 215, 235),
    stop(0.0, 105, 115, 125, 225),
    stop(0.5, 35, 165, 55, 240),
    stop(1.5, 190, 230, 25, 255),
    stop(2.5, 250, 160, 10, 255),
    stop(4.0, 235, 30, 25, 255),
    stop(6.0, 230, 20, 210, 255),
    stop(8.0, 255, 240, 255, 255),
];

/// Differential Phase (PHI, 0 to 360 deg).
const PHI_STOPS: &[ColorStop] = &[
    stop(0.0, 30, 35, 65, 220),
    stop(45.0, 20, 110, 215, 245),
    stop(90.0, 25, 210, 180, 250),
    stop(150.0, 180, 235, 35, 255),
    stop(210.0, 250, 130, 15, 255),
    stop(270.0, 230, 30, 40, 255),
    stop(320.0, 210, 50, 220, 255),
    stop(360.0, 255, 230, 255, 255),
];

/// Spectrum Width (SW, 0 to 30 m/s).
const SW_STOPS: &[ColorStop] = &[
    stop(0.0, 35, 42, 52, 160),
    stop(3.0, 55, 105, 130, 220),
    stop(6.0, 40, 185, 90, 245),
    stop(10.0, 240, 225, 35, 255),
    stop(15.0, 250, 120, 15, 255),
    stop(20.0, 235, 25, 30, 255),
    stop(25.0, 225, 45, 235, 255),
    stop(30.0, 255, 245, 255, 255),
];

/// Azimuthal Shear (-15 to +15 10^-3 s^-1) for rotation tracks & mesocyclones.
const AZS_STOPS: &[ColorStop] = &[
    stop(-15.0, 0, 235, 255, 255),
    stop(-8.0, 25, 120, 255, 240),
    stop(-3.0, 30, 55, 120, 150),
    stop(-1.2, 20, 25, 40, 0),
    stop(0.0, 20, 25, 40, 0),
    stop(1.2, 40, 20, 25, 0),
    stop(3.0, 220, 165, 15, 190),
    stop(6.0, 250, 80, 10, 240),
    stop(10.0, 245, 20, 65, 255),
    stop(15.0, 255, 190, 255, 255),
];

/// Echo Tops (0 to 65 kft) — classic RadarScope storm-top color curve.
const ET_STOPS: &[ColorStop] = &[
    stop(0.0, 20, 25, 40, 0),
    stop(5.0, 35, 65, 115, 140),
    stop(15.0, 40, 145, 220, 210),
    stop(25.0, 25, 205, 130, 235),
    stop(35.0, 235, 235, 35, 250),
    stop(45.0, 248, 125, 15, 255),
    stop(52.0, 235, 25, 25, 255),
    stop(58.0, 245, 45, 235, 255),
    stop(65.0, 255, 250, 255, 255),
];

/// Vertically Integrated Liquid (VIL, 0 to 80 kg/m²).
const VIL_STOPS: &[ColorStop] = &[
    stop(0.0, 20, 25, 35, 0),
    stop(2.0, 45, 110, 175, 150),
    stop(10.0, 35, 195, 225, 220),
    stop(20.0, 30, 210, 65, 240),
    stop(35.0, 245, 240, 25, 255),
    stop(50.0, 250, 120, 10, 255),
    stop(65.0, 235, 20, 25, 255),
    stop(75.0, 245, 30, 235, 255),
    stop(80.0, 255, 250, 255, 255),
];

/// Maximum Expected Size of Hail (MESH, 0 to 4.5 inches).
const MESH_STOPS: &[ColorStop] = &[
    stop(0.0, 20, 25, 35, 0),
    stop(0.4, 30, 60, 95, 0),
    stop(0.6, 55, 195, 240, 190),
    stop(1.0, 50, 220, 95, 235),
    stop(1.5, 245, 240, 35, 250),
    stop(2.0, 250, 130, 15, 255),
    stop(2.75, 235, 25, 25, 255),
    stop(3.5, 245, 35, 240, 255),
    stop(4.5, 255, 250, 255, 255),
];

fn stops_for(product: Product) -> &'static [ColorStop] {
    match product {
        Product::Reflectivity | Product::CompositeReflectivity => REF_STOPS,
        Product::Velocity | Product::StormRelativeVelocity => VEL_STOPS,
        Product::CorrelationCoefficient => CC_STOPS,
        Product::DifferentialReflectivity => ZDR_STOPS,
        Product::DifferentialPhase => PHI_STOPS,
        Product::SpectrumWidth => SW_STOPS,
        Product::AzimuthalShear => AZS_STOPS,
        Product::EchoTops => ET_STOPS,
        Product::Vil => VIL_STOPS,
        Product::Mesh => MESH_STOPS,
    }
}

/// Visible colorbar range `(min, max)` for HUD legends.
/// Actual radar uses `product.value_range()` (`-20..80 dBZ` for reflectivity);
/// ArWen / WOOF model reflectivity uses the `5..=75 dBZ` ladder.
pub const fn colorbar_range_with_palette(product: Product, arwen_palette: bool) -> (f32, f32) {
    if arwen_palette
        && matches!(
            product,
            Product::Reflectivity | Product::CompositeReflectivity
        )
    {
        (5.0, 75.0)
    } else {
        product.value_range()
    }
}

/// Visible colorbar range `(min, max)` for standard radar HUD legends.
pub const fn colorbar_range(product: Product) -> (f32, f32) {
    colorbar_range_with_palette(product, false)
}

/// Evaluate the RGBA color table at physical `value`, selecting normal RadarScope/NWS
/// reflectivity for real radar (`arwen_palette = false`) or the official ArWen / WOOF
/// 27-color discrete 2.5 dBZ ladder for ArWen model output (`arwen_palette = true`).
pub fn sample_stops_with_palette(product: Product, value: f32, arwen_palette: bool) -> [u8; 4] {
    if arwen_palette
        && matches!(
            product,
            Product::Reflectivity | Product::CompositeReflectivity
        )
    {
        return sample_arwen_reflectivity(value);
    }
    let stops = stops_for(product);
    if value <= stops[0].value {
        return stops[0].rgba;
    }
    let last = stops.len() - 1;
    if value >= stops[last].value {
        return stops[last].rgba;
    }
    for w in stops.windows(2) {
        let a = &w[0];
        let b = &w[1];
        if value <= b.value {
            let span = (b.value - a.value).max(1e-6);
            let t = ((value - a.value) / span).clamp(0.0, 1.0);
            let lerp = |c0: u8, c1: u8| -> u8 {
                (c0 as f32 + (c1 as f32 - c0 as f32) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            return [
                lerp(a.rgba[0], b.rgba[0]),
                lerp(a.rgba[1], b.rgba[1]),
                lerp(a.rgba[2], b.rgba[2]),
                lerp(a.rgba[3], b.rgba[3]),
            ];
        }
    }
    stops[last].rgba
}

/// Evaluate the standard radar piecewise-linear RGBA color table at physical `value`.
pub fn sample_stops(product: Product, value: f32) -> [u8; 4] {
    sample_stops_with_palette(product, value, false)
}

/// Pre-bake a 256-entry RGBA lookup table indexed directly by raw quantized `u8` gate code.
/// Code `0` is always transparent nodata; code `1` is `range_folded_color()`.
pub fn lut_for_product_with_palette(
    product: Product,
    scale: f32,
    offset: f32,
    arwen_palette: bool,
) -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    lut[0] = [0, 0, 0, 0];
    lut[1] = range_folded_color();
    for code in 2..=255u8 {
        let phys = (code as f32) * scale + offset;
        lut[code as usize] = sample_stops_with_palette(product, phys, arwen_palette);
    }
    lut
}

/// Pre-bake a 256-entry standard radar RGBA lookup table indexed by raw quantized `u8` gate code.
pub fn lut_for_product(product: Product, scale: f32, offset: f32) -> [[u8; 4]; 256] {
    lut_for_product_with_palette(product, scale, offset, false)
}

/// Smooth 256-step colorbar ramp spanning `colorbar_range_with_palette(product, arwen_palette)`.
pub fn display_ramp_256_with_palette(product: Product, arwen_palette: bool) -> [[u8; 4]; 256] {
    let (lo, hi) = colorbar_range_with_palette(product, arwen_palette);
    let mut ramp = [[0u8; 4]; 256];
    for (i, slot) in ramp.iter_mut().enumerate() {
        let t = i as f32 / 255.0;
        let v = lo + (hi - lo) * t;
        let mut c = sample_stops_with_palette(product, v, arwen_palette);
        c[3] = 255;
        *slot = c;
    }
    ramp
}

/// Smooth 256-step standard radar colorbar ramp spanning `product.value_range()`.
pub fn display_ramp_256(product: Product) -> [[u8; 4]; 256] {
    display_ramp_256_with_palette(product, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_radar_uses_standard_refl_and_arwen_uses_rustwx_ladder() {
        // Real radar uses classic RadarScope / NWS reflectivity (-20..80 dBZ)
        assert_eq!(
            sample_stops(Product::Reflectivity, 20.0),
            [22, 220, 42, 240]
        );
        assert_eq!(
            sample_stops(Product::Reflectivity, 50.0),
            [235, 22, 12, 255]
        );
        assert_eq!(colorbar_range(Product::Reflectivity), (-20.0, 80.0));

        // ArWen / WOOF model reflectivity uses the 27-color discrete 2.5 dBZ ladder (5..75 dBZ)
        assert_eq!(
            sample_stops_with_palette(Product::Reflectivity, 4.9, true),
            [0, 0, 0, 0]
        );
        assert_eq!(
            sample_stops_with_palette(Product::Reflectivity, 5.0, true),
            [255, 255, 255, 255]
        );
        assert_eq!(
            sample_stops_with_palette(Product::Reflectivity, 35.0, true),
            [253, 242, 115, 255]
        );
        assert_eq!(
            sample_stops_with_palette(Product::Reflectivity, 50.0, true),
            [205, 0, 2, 255]
        );
        assert_eq!(
            sample_stops_with_palette(Product::CompositeReflectivity, 57.5, true),
            [158, 55, 171, 255]
        );
        assert_eq!(
            sample_stops_with_palette(Product::Reflectivity, 72.5, true),
            [232, 232, 232, 255]
        );
        assert_eq!(
            colorbar_range_with_palette(Product::Reflectivity, true),
            (5.0, 75.0)
        );
        let ramp = display_ramp_256_with_palette(Product::Reflectivity, true);
        assert_eq!(ramp[0], [255, 255, 255, 255]);
        assert_eq!(ramp[255], [232, 232, 232, 255]);
    }
}
