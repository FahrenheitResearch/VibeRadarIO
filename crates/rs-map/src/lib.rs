//! RadarScope basemap tile cache, embedded US state vectors, live NWS alerts and mPING reports.

pub mod alerts;
pub mod boundaries;
pub mod mping;
pub mod tiles;
pub mod vector_tiles;

pub use alerts::{
    AlertError, AlertKind, AlertManager, WeatherAlert, hit_test_alerts, parse_alerts_geojson,
    point_in_polygon,
};
pub use boundaries::{
    CityLabel, MercSegment, major_cities, us_state_segments, visible_cities, visible_us_segments,
};
pub use mping::{MpingManager, parse_mping_json};
pub use tiles::{BasemapStyle, DecodedTile, TileKey, TileManager};
pub use vector_tiles::{
    DecodedVectorTile, LabelKind, PolylineKind, VectorLabel, VectorPolygon, VectorPolyline,
    VectorTileKey, VectorTileManager, decode_mvt_tile,
};
