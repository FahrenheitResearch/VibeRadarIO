//! Embedded high-resolution US Census state boundaries (51,437 segments) preprojected
//! into normalized Web Mercator coordinates, plus curated US & World city labels.

use std::sync::OnceLock;

use rs_core::{ViewportBounds, lat_lon_to_merc_norm};

static US_STATES_RAW: &[u8] = include_bytes!("../assets/us_states.bin");
static US_STATE_SEGMENTS: OnceLock<Vec<MercSegment>> = OnceLock::new();

/// A line segment in normalized Web Mercator `[0, 1]` world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MercSegment {
    pub mx1: f32,
    pub my1: f32,
    pub mx2: f32,
    pub my2: f32,
}

/// Curated city label for crisp offline and RadarScope-style map overlays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityLabel {
    pub name: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub min_zoom: f64,
}

/// Returns all 51,437 embedded US Census state boundary segments preprojected to
/// normalized Web Mercator coordinates. Computed once on first access.
pub fn us_state_segments() -> &'static [MercSegment] {
    US_STATE_SEGMENTS
        .get_or_init(|| {
            let mut segments = Vec::with_capacity(US_STATES_RAW.len() / 16);
            for chunk in US_STATES_RAW.chunks_exact(16) {
                let lat1 = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                let lon1 = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as f64;
                let lat2 = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]) as f64;
                let lon2 = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]) as f64;

                let (mx1, my1) = lat_lon_to_merc_norm(lat1, lon1);
                let (mx2, my2) = lat_lon_to_merc_norm(lat2, lon2);
                segments.push(MercSegment {
                    mx1: mx1 as f32,
                    my1: my1 as f32,
                    mx2: mx2 as f32,
                    my2: my2 as f32,
                });
            }
            segments
        })
        .as_slice()
}

/// Fast AABB viewport-culled iterator over US state boundary segments intersecting `bounds`.
pub fn visible_us_segments(
    bounds: &ViewportBounds,
) -> impl Iterator<Item = &'static MercSegment> + use<> {
    let mx_min = bounds.mx_min as f32;
    let mx_max = bounds.mx_max as f32;
    let my_min = bounds.my_min as f32;
    let my_max = bounds.my_max as f32;

    us_state_segments().iter().filter(move |s| {
        let seg_x_min = s.mx1.min(s.mx2);
        let seg_x_max = s.mx1.max(s.mx2);
        if seg_x_max < mx_min || seg_x_min > mx_max {
            return false;
        }
        let seg_y_min = s.my1.min(s.my2);
        let seg_y_max = s.my1.max(s.my2);
        seg_y_max >= my_min && seg_y_min <= my_max
    })
}

/// Curated list of ~120 major US and international cities for offline-ready radar basemaps.
pub fn major_cities() -> &'static [CityLabel] {
    MAJOR_CITIES
}

/// Iterator over curated cities visible within `bounds` at the given slippy-map `zoom`.
pub fn visible_cities(
    bounds: &ViewportBounds,
    zoom: f64,
) -> impl Iterator<Item = &'static CityLabel> + use<> {
    let mx_min = bounds.mx_min;
    let mx_max = bounds.mx_max;
    let my_min = bounds.my_min;
    let my_max = bounds.my_max;

    MAJOR_CITIES.iter().filter(move |c| {
        if zoom < c.min_zoom {
            return false;
        }
        let (mx, my) = lat_lon_to_merc_norm(c.lat, c.lon);
        mx >= mx_min && mx <= mx_max && my >= my_min && my <= my_max
    })
}

static MAJOR_CITIES: &[CityLabel] = &[
    // Tier 1 US Megacities & National Hubs (visible zoomed way out)
    CityLabel {
        name: "New York",
        lat: 40.7128,
        lon: -74.0060,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Los Angeles",
        lat: 34.0522,
        lon: -118.2437,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Chicago",
        lat: 41.8781,
        lon: -87.6298,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Houston",
        lat: 29.7604,
        lon: -95.3698,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Dallas",
        lat: 32.7767,
        lon: -96.7970,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Miami",
        lat: 25.7617,
        lon: -80.1918,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Atlanta",
        lat: 33.7490,
        lon: -84.3880,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Denver",
        lat: 39.7392,
        lon: -104.9903,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Seattle",
        lat: 47.6062,
        lon: -122.3321,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "San Francisco",
        lat: 37.7749,
        lon: -122.4194,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Phoenix",
        lat: 33.4484,
        lon: -112.0740,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Washington",
        lat: 38.9072,
        lon: -77.0369,
        min_zoom: 3.2,
    },
    CityLabel {
        name: "Boston",
        lat: 42.3601,
        lon: -71.0589,
        min_zoom: 3.2,
    },
    CityLabel {
        name: "Minneapolis",
        lat: 44.9778,
        lon: -93.2650,
        min_zoom: 3.5,
    },
    CityLabel {
        name: "Detroit",
        lat: 42.3314,
        lon: -83.0458,
        min_zoom: 3.5,
    },
    CityLabel {
        name: "Philadelphia",
        lat: 39.9526,
        lon: -75.1652,
        min_zoom: 3.8,
    },
    // Tier 2 Major US Metros & Key Radar / Severe-Weather Hubs
    CityLabel {
        name: "Oklahoma City",
        lat: 35.4676,
        lon: -97.5164,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Kansas City",
        lat: 39.0997,
        lon: -94.5786,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "St. Louis",
        lat: 38.6270,
        lon: -90.1994,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Nashville",
        lat: 36.1627,
        lon: -86.7816,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "New Orleans",
        lat: 29.9511,
        lon: -90.0715,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Charlotte",
        lat: 35.2271,
        lon: -80.8431,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Indianapolis",
        lat: 39.7684,
        lon: -86.1581,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Columbus",
        lat: 39.9612,
        lon: -82.9988,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Pittsburgh",
        lat: 40.4406,
        lon: -79.9959,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Salt Lake City",
        lat: 40.7608,
        lon: -111.8910,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Las Vegas",
        lat: 36.1699,
        lon: -115.1398,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Portland",
        lat: 45.5152,
        lon: -122.6784,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "San Diego",
        lat: 32.7157,
        lon: -117.1611,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "San Antonio",
        lat: 29.4241,
        lon: -98.4936,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Austin",
        lat: 30.2672,
        lon: -97.7431,
        min_zoom: 4.4,
    },
    CityLabel {
        name: "Tampa",
        lat: 27.9506,
        lon: -82.4572,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Orlando",
        lat: 28.5383,
        lon: -81.3792,
        min_zoom: 4.4,
    },
    CityLabel {
        name: "Jacksonville",
        lat: 30.3322,
        lon: -81.6557,
        min_zoom: 4.4,
    },
    CityLabel {
        name: "Memphis",
        lat: 35.1495,
        lon: -90.0490,
        min_zoom: 4.4,
    },
    CityLabel {
        name: "Omaha",
        lat: 41.2565,
        lon: -95.9345,
        min_zoom: 4.4,
    },
    CityLabel {
        name: "Albuquerque",
        lat: 35.0844,
        lon: -106.6504,
        min_zoom: 4.4,
    },
    CityLabel {
        name: "El Paso",
        lat: 31.7619,
        lon: -106.4850,
        min_zoom: 4.5,
    },
    CityLabel {
        name: "Milwaukee",
        lat: 43.0389,
        lon: -87.9065,
        min_zoom: 4.6,
    },
    CityLabel {
        name: "Cleveland",
        lat: 41.4993,
        lon: -81.6944,
        min_zoom: 4.6,
    },
    CityLabel {
        name: "Cincinnati",
        lat: 39.1031,
        lon: -84.5120,
        min_zoom: 4.6,
    },
    CityLabel {
        name: "Louisville",
        lat: 38.2527,
        lon: -85.7585,
        min_zoom: 4.6,
    },
    CityLabel {
        name: "Raleigh",
        lat: 35.7796,
        lon: -78.6382,
        min_zoom: 4.6,
    },
    CityLabel {
        name: "Baltimore",
        lat: 39.2904,
        lon: -76.6122,
        min_zoom: 4.8,
    },
    CityLabel {
        name: "Sacramento",
        lat: 38.5816,
        lon: -121.4944,
        min_zoom: 4.8,
    },
    CityLabel {
        name: "San Jose",
        lat: 37.3382,
        lon: -121.8863,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Fort Worth",
        lat: 32.7555,
        lon: -97.3308,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Anchorage",
        lat: 61.2181,
        lon: -149.9003,
        min_zoom: 3.5,
    },
    CityLabel {
        name: "Honolulu",
        lat: 21.3069,
        lon: -157.8583,
        min_zoom: 3.5,
    },
    CityLabel {
        name: "San Juan",
        lat: 18.4655,
        lon: -66.1057,
        min_zoom: 4.0,
    },
    // Tier 3 Regional US Cities & Tornado Alley / NEXRAD Coverage Centers
    CityLabel {
        name: "Tulsa",
        lat: 36.1540,
        lon: -95.9928,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Wichita",
        lat: 37.6872,
        lon: -97.3301,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Des Moines",
        lat: 41.5868,
        lon: -93.6250,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Little Rock",
        lat: 34.7465,
        lon: -92.2896,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Birmingham",
        lat: 33.5186,
        lon: -86.8104,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Jackson",
        lat: 32.2988,
        lon: -90.1848,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Shreveport",
        lat: 32.5252,
        lon: -93.7502,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Baton Rouge",
        lat: 30.4515,
        lon: -91.1871,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Mobile",
        lat: 30.6954,
        lon: -88.0399,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Tallahassee",
        lat: 30.4383,
        lon: -84.2807,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Charleston",
        lat: 32.7765,
        lon: -79.9311,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Savannah",
        lat: 32.0809,
        lon: -81.0912,
        min_zoom: 5.5,
    },
    CityLabel {
        name: "Richmond",
        lat: 37.5407,
        lon: -77.4360,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Norfolk",
        lat: 36.8508,
        lon: -76.2859,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Buffalo",
        lat: 42.8864,
        lon: -78.8784,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Albany",
        lat: 42.6526,
        lon: -73.7562,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Hartford",
        lat: 41.7658,
        lon: -72.6734,
        min_zoom: 5.6,
    },
    CityLabel {
        name: "Portland, ME",
        lat: 43.6591,
        lon: -70.2568,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Burlington",
        lat: 44.4759,
        lon: -73.2121,
        min_zoom: 5.6,
    },
    CityLabel {
        name: "Amarillo",
        lat: 35.2220,
        lon: -101.8313,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Lubbock",
        lat: 33.5779,
        lon: -101.8552,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Midland",
        lat: 31.9973,
        lon: -102.0779,
        min_zoom: 5.5,
    },
    CityLabel {
        name: "Corpus Christi",
        lat: 27.8006,
        lon: -97.3964,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Brownsville",
        lat: 25.9017,
        lon: -97.4975,
        min_zoom: 5.6,
    },
    CityLabel {
        name: "Tucson",
        lat: 32.2226,
        lon: -110.9747,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Fresno",
        lat: 36.7378,
        lon: -119.7871,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Reno",
        lat: 39.5296,
        lon: -119.8138,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Boise",
        lat: 43.6150,
        lon: -116.2023,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Spokane",
        lat: 47.6588,
        lon: -117.4260,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Billings",
        lat: 45.7833,
        lon: -108.5007,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Cheyenne",
        lat: 41.1400,
        lon: -104.8202,
        min_zoom: 5.5,
    },
    CityLabel {
        name: "Rapid City",
        lat: 44.0805,
        lon: -103.2310,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Sioux Falls",
        lat: 43.5446,
        lon: -96.7311,
        min_zoom: 5.2,
    },
    CityLabel {
        name: "Fargo",
        lat: 46.8772,
        lon: -96.7898,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Bismarck",
        lat: 46.8083,
        lon: -100.7837,
        min_zoom: 5.4,
    },
    CityLabel {
        name: "Dodge City",
        lat: 37.7528,
        lon: -100.0171,
        min_zoom: 6.0,
    },
    CityLabel {
        name: "Topeka",
        lat: 39.0473,
        lon: -95.6752,
        min_zoom: 6.0,
    },
    CityLabel {
        name: "Springfield, MO",
        lat: 37.2090,
        lon: -93.2923,
        min_zoom: 5.6,
    },
    CityLabel {
        name: "Norman",
        lat: 35.2226,
        lon: -97.4395,
        min_zoom: 6.8,
    },
    CityLabel {
        name: "Huntsville",
        lat: 34.7304,
        lon: -86.5861,
        min_zoom: 5.8,
    },
    CityLabel {
        name: "Knoxville",
        lat: 35.9606,
        lon: -83.9207,
        min_zoom: 5.6,
    },
    CityLabel {
        name: "Fairbanks",
        lat: 64.8378,
        lon: -147.7164,
        min_zoom: 4.5,
    },
    // Major Canadian & Mexican Cities (North America radar coverage)
    CityLabel {
        name: "Toronto",
        lat: 43.6532,
        lon: -79.3832,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Montreal",
        lat: 45.5017,
        lon: -73.5673,
        min_zoom: 3.5,
    },
    CityLabel {
        name: "Vancouver",
        lat: 49.2827,
        lon: -123.1207,
        min_zoom: 3.5,
    },
    CityLabel {
        name: "Calgary",
        lat: 51.0447,
        lon: -114.0719,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Edmonton",
        lat: 53.5461,
        lon: -113.4938,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Ottawa",
        lat: 45.4215,
        lon: -75.6972,
        min_zoom: 4.5,
    },
    CityLabel {
        name: "Winnipeg",
        lat: 49.8951,
        lon: -97.1384,
        min_zoom: 4.2,
    },
    CityLabel {
        name: "Halifax",
        lat: 44.6488,
        lon: -63.5752,
        min_zoom: 4.5,
    },
    CityLabel {
        name: "Mexico City",
        lat: 19.4326,
        lon: -99.1332,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Guadalajara",
        lat: 20.6597,
        lon: -103.3496,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Monterrey",
        lat: 25.6866,
        lon: -100.3161,
        min_zoom: 4.0,
    },
    CityLabel {
        name: "Tijuana",
        lat: 32.5149,
        lon: -117.0382,
        min_zoom: 5.0,
    },
    CityLabel {
        name: "Havana",
        lat: 23.1136,
        lon: -82.3666,
        min_zoom: 4.0,
    },
    // Major Global Cities
    CityLabel {
        name: "London",
        lat: 51.5074,
        lon: -0.1278,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Paris",
        lat: 48.8566,
        lon: 2.3522,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Berlin",
        lat: 52.5200,
        lon: 13.4050,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Madrid",
        lat: 40.4168,
        lon: -3.7038,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Rome",
        lat: 41.9028,
        lon: 12.4964,
        min_zoom: 3.2,
    },
    CityLabel {
        name: "Moscow",
        lat: 55.7558,
        lon: 37.6173,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Cairo",
        lat: 30.0444,
        lon: 31.2357,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Johannesburg",
        lat: -26.2041,
        lon: 28.0473,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Mumbai",
        lat: 19.0760,
        lon: 72.8777,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Beijing",
        lat: 39.9042,
        lon: 116.4074,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Tokyo",
        lat: 35.6762,
        lon: 139.6503,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Seoul",
        lat: 37.5665,
        lon: 126.9780,
        min_zoom: 3.0,
    },
    CityLabel {
        name: "Singapore",
        lat: 1.3521,
        lon: 103.8198,
        min_zoom: 2.8,
    },
    CityLabel {
        name: "Sydney",
        lat: -33.8688,
        lon: 151.2093,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Sao Paulo",
        lat: -23.5505,
        lon: -46.6333,
        min_zoom: 2.5,
    },
    CityLabel {
        name: "Buenos Aires",
        lat: -34.6037,
        lon: -58.3816,
        min_zoom: 2.5,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::MercatorCamera;
    use std::time::Instant;

    #[test]
    fn embedded_us_segments_count_and_oklahoma_vs_ocean_culling() {
        let all = us_state_segments();
        assert_eq!(all.len(), 51_437, "expected exact 51,437 Census segments");

        // Sanity check normalized Web Mercator bounds of every segment
        for seg in all {
            assert!(seg.mx1.is_finite() && seg.my1.is_finite());
            assert!(seg.mx2.is_finite() && seg.my2.is_finite());
            assert!((0.0..=1.0).contains(&seg.mx1));
            assert!((0.0..=1.0).contains(&seg.mx2));
            assert!((0.0..=1.0).contains(&seg.my1));
            assert!((0.0..=1.0).contains(&seg.my2));
        }

        // Oklahoma radar viewport (KTLX)
        let ok_cam = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 6.5,
        };
        let ok_bounds = ok_cam.viewport_bounds(1280.0, 720.0);
        let t0 = Instant::now();
        let ok_count = visible_us_segments(&ok_bounds).count();
        let elapsed_us = t0.elapsed().as_micros();
        eprintln!("Oklahoma visible segments: {ok_count} (culled in {elapsed_us} us)");
        assert!(
            ok_count > 100 && ok_count < 15_000,
            "unexpected OK segment count: {ok_count}"
        );

        // Mid-South-Pacific empty ocean viewport (far from all US states/territories)
        let ocean_cam = MercatorCamera {
            center_lat: -35.0,
            center_lon: -140.0,
            zoom: 6.0,
        };
        let ocean_bounds = ocean_cam.viewport_bounds(1280.0, 720.0);
        let ocean_count = visible_us_segments(&ocean_bounds).count();
        eprintln!("South Pacific ocean visible segments: {ocean_count}");
        assert_eq!(
            ocean_count, 0,
            "empty South Pacific ocean must cull to 0 US segments"
        );

        // Curated cities check
        assert!(major_cities().len() >= 115, "expected ~120 curated cities");
        let ok_cities: Vec<_> = visible_cities(&ok_bounds, ok_cam.zoom)
            .map(|c| c.name)
            .collect();
        assert!(ok_cities.contains(&"Oklahoma City"));
    }
}
