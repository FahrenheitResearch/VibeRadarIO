//! Core radar data model, compact VRAM-ready polar frame ring, authentic RadarScope color tables,
//! Web Mercator camera projection, and 4/3-Earth beam geometry shared across RecastScope.

pub mod colortable;
pub mod frame;
pub mod geo;
pub mod meso;
pub mod product;
pub mod sharppyrs;
pub mod vol3d;

pub use colortable::{
    colorbar_range, colorbar_range_with_palette, display_ramp_256, display_ramp_256_with_palette,
    lut_for_product, lut_for_product_with_palette, range_folded_color, sample_stops_with_palette,
};
pub use frame::{
    BackendTelemetry, CompactFrame, CompactSweep, CursorProbe, DetectionKind, DetectionMarker,
    FrameRing, GateSample, RenderMode, RenderParams, StormMotion,
};
pub use geo::{
    MercatorCamera, ViewportBounds, beam_height_m_43, destination_lat_lon, haversine_bearing_km,
    lat_lon_to_merc_norm, merc_norm_to_lat_lon,
};
pub use meso::{
    MesoField, MesoGrid2D, MesoOverlaySettings, MesoPreset, SoundingLevel, SoundingProfile,
    sample_meso_color, spc_lut_256,
};
pub use product::Product;
pub use sharppyrs::{
    SharpHazardType, SharpHodographMetrics, SharpLevel, SharpParcelKind, SharpParcelTrace,
    SharpSoundingAnalysis,
};
pub use vol3d::{
    ArwenBootstrapStatus, ArwenInitSource, ArwenLaunchMode, ArwenPhysicsSuite, ArwenRunConfig,
    ArwenSimBackend, ArwenStatus, ArwenTileConfig, ArwenTileMode, ArwenTileStore,
    ArwenTileWriteMode, Camera3D, CrossSectionLine, CrossSectionParams, FlashDaConfig,
    FlashDaTelemetry, MpingCategory, MpingReport, RotationTrackPoint, VOL3D_HEIGHT_KM,
    VOL3D_RANGE_KM, VOL3D_XY, VOL3D_Z, Volume3DParams,
};
