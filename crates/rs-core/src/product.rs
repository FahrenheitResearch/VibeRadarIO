use serde::{Deserialize, Serialize};

/// Primary weather radar products displayed in RecastScope (RadarScope-style product set).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum Product {
    Reflectivity,
    Velocity,
    StormRelativeVelocity,
    CorrelationCoefficient,
    DifferentialReflectivity,
    DifferentialPhase,
    SpectrumWidth,
    AzimuthalShear,
    CompositeReflectivity,
    EchoTops,
    Vil,
    Mesh,
}

impl Product {
    /// All standard products selectable in the RadarScope product selector.
    pub const ALL: &'static [Product] = &[
        Product::Reflectivity,
        Product::Velocity,
        Product::StormRelativeVelocity,
        Product::CorrelationCoefficient,
        Product::DifferentialReflectivity,
        Product::DifferentialPhase,
        Product::SpectrumWidth,
        Product::AzimuthalShear,
        Product::CompositeReflectivity,
        Product::EchoTops,
        Product::Vil,
        Product::Mesh,
    ];

    /// Compact 4-pane default layout (RadarScope Pro Quad View).
    pub const QUAD_DEFAULTS: [Product; 4] = [
        Product::Reflectivity,
        Product::Velocity,
        Product::CorrelationCoefficient,
        Product::DifferentialReflectivity,
    ];

    /// Compact 2-pane default layout (RadarScope Dual View).
    pub const DUAL_DEFAULTS: [Product; 2] = [Product::Reflectivity, Product::Velocity];

    /// Short RadarScope-style product code.
    pub const fn short_code(self) -> &'static str {
        match self {
            Product::Reflectivity => "REF",
            Product::Velocity => "VEL",
            Product::StormRelativeVelocity => "SRV",
            Product::CorrelationCoefficient => "CC",
            Product::DifferentialReflectivity => "ZDR",
            Product::DifferentialPhase => "PHI",
            Product::SpectrumWidth => "SW",
            Product::AzimuthalShear => "AZS",
            Product::CompositeReflectivity => "CREF",
            Product::EchoTops => "ET",
            Product::Vil => "VIL",
            Product::Mesh => "MESH",
        }
    }

    /// Full human-readable product title.
    pub const fn display_name(self) -> &'static str {
        match self {
            Product::Reflectivity => "Super-Res Reflectivity",
            Product::Velocity => "Base Velocity",
            Product::StormRelativeVelocity => "Storm-Relative Velocity",
            Product::CorrelationCoefficient => "Correlation Coefficient",
            Product::DifferentialReflectivity => "Differential Reflectivity",
            Product::DifferentialPhase => "Differential Phase",
            Product::SpectrumWidth => "Spectrum Width",
            Product::AzimuthalShear => "Azimuthal Shear",
            Product::CompositeReflectivity => "Composite Reflectivity",
            Product::EchoTops => "Echo Tops (18 dBZ)",
            Product::Vil => "Vertically Integrated Liquid",
            Product::Mesh => "Max Expected Size of Hail",
        }
    }

    /// Physical unit label.
    pub const fn unit(self) -> &'static str {
        match self {
            Product::Reflectivity | Product::CompositeReflectivity => "dBZ",
            Product::Velocity | Product::StormRelativeVelocity => "m/s",
            Product::CorrelationCoefficient => "",
            Product::DifferentialReflectivity => "dB",
            Product::DifferentialPhase => "deg",
            Product::SpectrumWidth => "m/s",
            Product::AzimuthalShear => "1e-3/s",
            Product::EchoTops => "kft",
            Product::Vil => "kg/m²",
            Product::Mesh => "in",
        }
    }

    /// Underlying sweep product stored in a `CompactFrame`.
    /// `StormRelativeVelocity` and `AzimuthalShear` derive from `Velocity`;
    /// `CREF`, `ET`, `VIL`, and `MESH` derive across all `Reflectivity` tilts.
    pub const fn source_product(self) -> Product {
        match self {
            Product::StormRelativeVelocity | Product::AzimuthalShear => Product::Velocity,
            Product::CompositeReflectivity
            | Product::EchoTops
            | Product::Vil
            | Product::Mesh => Product::Reflectivity,
            other => other,
        }
    }

    /// Whether this product requires integrating across all available elevation tilts.
    pub const fn is_multi_tilt_derived(self) -> bool {
        matches!(
            self,
            Product::CompositeReflectivity | Product::EchoTops | Product::Vil | Product::Mesh
        )
    }

    /// Nominal display value range `(min, max)` used for colorbar legend and quantization.
    pub const fn value_range(self) -> (f32, f32) {
        match self {
            Product::Reflectivity | Product::CompositeReflectivity => (-20.0, 80.0),
            Product::Velocity | Product::StormRelativeVelocity => (-64.0, 64.0),
            Product::CorrelationCoefficient => (0.20, 1.05),
            Product::DifferentialReflectivity => (-4.0, 8.0),
            Product::DifferentialPhase => (0.0, 360.0),
            Product::SpectrumWidth => (0.0, 30.0),
            Product::AzimuthalShear => (-15.0, 15.0),
            Product::EchoTops => (0.0, 65.0),
            Product::Vil => (0.0, 80.0),
            Product::Mesh => (0.0, 4.5),
        }
    }

    /// Quantization `(scale, offset)` mapping `u8` code in `2..=255` to physical value:
    /// `physical = (code as f32) * scale + offset`.
    pub const fn quantization(self) -> (f32, f32) {
        let (lo, hi) = self.value_range();
        let scale = (hi - lo) / 253.0;
        let offset = lo - 2.0 * scale;
        (scale, offset)
    }

    /// Whether this product represents radial Doppler velocity.
    pub const fn is_velocity(self) -> bool {
        matches!(self, Product::Velocity | Product::StormRelativeVelocity)
    }
}
