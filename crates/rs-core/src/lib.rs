//! Core radar data model, compact VRAM-ready polar frame ring, authentic RadarScope color tables,
//! Web Mercator camera projection, and 4/3-Earth beam geometry shared across RecastScope.

pub mod colortable;
pub mod frame;
pub mod geo;
pub mod product;

pub use colortable::{display_ramp_256, lut_for_product, range_folded_color};
pub use frame::{
    BackendTelemetry, CompactFrame, CompactSweep, CursorProbe, DetectionKind, DetectionMarker,
    FrameRing, GateSample, RenderMode, RenderParams, StormMotion,
};
pub use geo::{
    MercatorCamera, ViewportBounds, beam_height_m_43, destination_lat_lon, haversine_bearing_km,
    lat_lon_to_merc_norm, merc_norm_to_lat_lon,
};
pub use product::Product;
