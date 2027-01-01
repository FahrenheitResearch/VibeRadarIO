//! Real-time SPC-style mesoanalysis grids, vertical sounding profiles, and color tables
//! computed directly from live ArWen GPU WRF 3D atmospheric state (`wrfout_d0*`).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Real-time 2D mesoanalysis fields computed from live ArWen 3D WRF output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MesoField {
    SbCape,
    MlCape,
    SbCin,
    Srh01,
    Srh03,
    Shear06,
    Stp,
    Uh25,
    Temp2m,
    Dewpoint2m,
    Mslp,
    Wind10m,
}

impl MesoField {
    pub const ALL: &'static [Self] = &[
        Self::SbCape,
        Self::MlCape,
        Self::SbCin,
        Self::Srh01,
        Self::Srh03,
        Self::Shear06,
        Self::Stp,
        Self::Uh25,
        Self::Temp2m,
        Self::Dewpoint2m,
        Self::Mslp,
        Self::Wind10m,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::SbCape => "SBCAPE",
            Self::MlCape => "MLCAPE",
            Self::SbCin => "SBCIN",
            Self::Srh01 => "SRH01",
            Self::Srh03 => "SRH03",
            Self::Shear06 => "SHR06",
            Self::Stp => "STP",
            Self::Uh25 => "UH25",
            Self::Temp2m => "T2M",
            Self::Dewpoint2m => "TD2M",
            Self::Mslp => "MSLP",
            Self::Wind10m => "WND10",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::SbCape => "Surface-Based CAPE",
            Self::MlCape => "100 hPa Mixed-Layer CAPE",
            Self::SbCin => "Surface-Based CIN",
            Self::Srh01 => "0-1 km Storm-Relative Helicity",
            Self::Srh03 => "0-3 km Storm-Relative Helicity",
            Self::Shear06 => "0-6 km Bulk Wind Shear",
            Self::Stp => "Significant Tornado Parameter",
            Self::Uh25 => "2-5 km Updraft Helicity",
            Self::Temp2m => "2m Temperature",
            Self::Dewpoint2m => "2m Dewpoint",
            Self::Mslp => "Mean Sea-Level Pressure",
            Self::Wind10m => "10m Wind Speed",
        }
    }

    pub const fn unit(self) -> &'static str {
        match self {
            Self::SbCape | Self::MlCape | Self::SbCin => "J/kg",
            Self::Srh01 | Self::Srh03 | Self::Uh25 => "m²/s²",
            Self::Shear06 | Self::Wind10m => "kt",
            Self::Stp => "",
            Self::Temp2m | Self::Dewpoint2m => "°F",
            Self::Mslp => "hPa",
        }
    }

    /// Physical display range `(min, max)` for shading and colorbar ticks.
    pub const fn range(self) -> (f32, f32) {
        match self {
            Self::SbCape | Self::MlCape => (250.0, 5000.0),
            Self::SbCin => (-300.0, -10.0),
            Self::Srh01 => (50.0, 500.0),
            Self::Srh03 => (100.0, 700.0),
            Self::Shear06 => (20.0, 85.0),
            Self::Stp => (0.5, 10.0),
            Self::Uh25 => (25.0, 250.0),
            Self::Temp2m => (20.0, 105.0),
            Self::Dewpoint2m => (45.0, 80.0),
            Self::Mslp => (980.0, 1036.0),
            Self::Wind10m => (10.0, 65.0),
        }
    }

    /// Default isoline contour interval for this field.
    pub const fn default_contour_step(self) -> f32 {
        match self {
            Self::SbCape | Self::MlCape => 500.0,
            Self::SbCin => 50.0,
            Self::Srh01 | Self::Srh03 => 100.0,
            Self::Shear06 | Self::Wind10m => 10.0,
            Self::Stp => 1.0,
            Self::Uh25 => 50.0,
            Self::Temp2m | Self::Dewpoint2m => 5.0,
            Self::Mslp => 2.0,
        }
    }
}

/// One-click SPC Mesoanalysis combo presets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum MesoPreset {
    SupercellStp,
    InstabilityCape,
    KinematicsShear,
    SurfaceTempTd,
    UpdraftHelicity,
    RadarOnly,
}

impl MesoPreset {
    pub const ALL: &'static [Self] = &[
        Self::SupercellStp,
        Self::InstabilityCape,
        Self::KinematicsShear,
        Self::SurfaceTempTd,
        Self::UpdraftHelicity,
        Self::RadarOnly,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::SupercellStp => "Supercell (STP + SRH)",
            Self::InstabilityCape => "Instability (MLCAPE + CIN)",
            Self::KinematicsShear => "Kinematics (Shear + SRH)",
            Self::SurfaceTempTd => "Surface (Td2 + MSLP)",
            Self::UpdraftHelicity => "Updraft Helicity (UH)",
            Self::RadarOnly => "Radar Only",
        }
    }

    pub fn apply(self, settings: &mut MesoOverlaySettings) {
        match self {
            Self::SupercellStp => {
                settings.enabled = true;
                settings.fill_field = Some(MesoField::Stp);
                settings.contour_field = Some(MesoField::Srh01);
                settings.show_wind_barbs = true;
            }
            Self::InstabilityCape => {
                settings.enabled = true;
                settings.fill_field = Some(MesoField::MlCape);
                settings.contour_field = Some(MesoField::SbCin);
                settings.show_wind_barbs = true;
            }
            Self::KinematicsShear => {
                settings.enabled = true;
                settings.fill_field = Some(MesoField::Shear06);
                settings.contour_field = Some(MesoField::Srh03);
                settings.show_wind_barbs = true;
            }
            Self::SurfaceTempTd => {
                settings.enabled = true;
                settings.fill_field = Some(MesoField::Dewpoint2m);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = true;
            }
            Self::UpdraftHelicity => {
                settings.enabled = true;
                settings.fill_field = Some(MesoField::Uh25);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = false;
            }
            Self::RadarOnly => {
                settings.enabled = false;
            }
        }
    }
}

/// User overlay settings for the live ArWen mesoanalysis layer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MesoOverlaySettings {
    pub enabled: bool,
    pub fill_field: Option<MesoField>,
    pub contour_field: Option<MesoField>,
    pub show_wind_barbs: bool,
    pub opacity: f32,
    pub sounding_click_mode: bool,
}

impl Default for MesoOverlaySettings {
    fn default() -> Self {
        Self {
            enabled: false,
            fill_field: Some(MesoField::Stp),
            contour_field: Some(MesoField::Srh01),
            show_wind_barbs: true,
            opacity: 0.62,
            sounding_click_mode: false,
        }
    }
}

/// Complete 2D georeferenced real-time mesoanalysis snapshot derived from an ArWen `wrfout_d0*`.
/// All 2D arrays have length `ny * nx` in row-major `[j * nx + i]` order (south-to-north, west-to-east).
#[derive(Clone, Debug)]
pub struct MesoGrid2D {
    pub id: u64,
    pub nx: usize,
    pub ny: usize,
    pub dx_m: f32,
    pub timestamp_utc: DateTime<Utc>,
    pub source_label: String,
    pub lats: Vec<f32>,
    pub lons: Vec<f32>,
    pub lat_min: f64,
    pub lat_max: f64,
    pub lon_min: f64,
    pub lon_max: f64,
    pub u10_mps: Vec<f32>,
    pub v10_mps: Vec<f32>,
    pub u500_mps: Vec<f32>,
    pub v500_mps: Vec<f32>,
    pub refl_comp_dbz: Vec<f32>,
    pub sbcape: Vec<f32>,
    pub mlcape: Vec<f32>,
    pub sbcin: Vec<f32>,
    pub srh01: Vec<f32>,
    pub srh03: Vec<f32>,
    pub shear06_kt: Vec<f32>,
    pub stp: Vec<f32>,
    pub uh25: Vec<f32>,
    pub t2_f: Vec<f32>,
    pub td2_f: Vec<f32>,
    pub mslp_hpa: Vec<f32>,
    pub wind10_kt: Vec<f32>,
}

impl MesoGrid2D {
    pub fn field_slice(&self, field: MesoField) -> &[f32] {
        match field {
            MesoField::SbCape => &self.sbcape,
            MesoField::MlCape => &self.mlcape,
            MesoField::SbCin => &self.sbcin,
            MesoField::Srh01 => &self.srh01,
            MesoField::Srh03 => &self.srh03,
            MesoField::Shear06 => &self.shear06_kt,
            MesoField::Stp => &self.stp,
            MesoField::Uh25 => &self.uh25,
            MesoField::Temp2m => &self.t2_f,
            MesoField::Dewpoint2m => &self.td2_f,
            MesoField::Mslp => &self.mslp_hpa,
            MesoField::Wind10m => &self.wind10_kt,
        }
    }

    pub fn max_value(&self, field: MesoField) -> f32 {
        self.field_slice(field)
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max)
    }

    pub fn min_value(&self, field: MesoField) -> f32 {
        self.field_slice(field)
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::INFINITY, f32::min)
    }
}

/// Single vertical level in a live ArWen point sounding.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoundingLevel {
    pub z_agl_m: f32,
    pub p_hpa: f32,
    pub t_c: f32,
    pub td_c: f32,
    pub u_mps: f32,
    pub v_mps: f32,
}

/// Vertical thermodynamic sounding and hodograph profile extracted at `(lat, lon)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoundingProfile {
    pub lat: f64,
    pub lon: f64,
    pub timestamp_utc: DateTime<Utc>,
    pub source_label: String,
    pub levels: Vec<SoundingLevel>,
    pub sbcape: f32,
    pub sbcin: f32,
    pub mlcape: f32,
    pub mlcin: f32,
    pub lcl_m: f32,
    pub lfc_m: f32,
    pub srh01: f32,
    pub srh03: f32,
    pub shear06_kt: f32,
    pub stp: f32,
    pub uh25: f32,
    pub t2_f: f32,
    pub td2_f: f32,
    pub bunkers_rm_uv: (f32, f32),
}

fn lerp_stops(stops: &[(f32, [u8; 4])], t: f32) -> [u8; 4] {
    if stops.is_empty() {
        return [0, 0, 0, 0];
    }
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = if (t1 - t0).abs() > 1e-6 {
                ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return [
                (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * f).round() as u8,
                (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * f).round() as u8,
                (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * f).round() as u8,
                (c0[3] as f32 + (c1[3] as f32 - c0[3] as f32) * f).round() as u8,
            ];
        }
    }
    stops[stops.len() - 1].1
}

/// Sample authentic SPC Mesoanalysis RGBA color for any `MesoField` value.
pub fn sample_meso_color(field: MesoField, value: f32) -> [u8; 4] {
    if !value.is_finite() {
        return [0, 0, 0, 0];
    }
    let (lo, hi) = field.range();
    match field {
        MesoField::SbCape | MesoField::MlCape => {
            if value < 250.0 {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [56, 189, 248, 120]),
                    (0.18, [52, 211, 153, 165]),
                    (0.38, [250, 204, 21, 195]),
                    (0.60, [249, 115, 22, 215]),
                    (0.80, [239, 68, 68, 230]),
                    (1.00, [217, 70, 239, 245]),
                ],
                t,
            )
        }
        MesoField::SbCin => {
            if value > -15.0 {
                return [0, 0, 0, 0];
            }
            let t = ((-value - 15.0) / 285.0).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.0, [96, 165, 250, 90]),
                    (0.5, [59, 130, 246, 155]),
                    (1.0, [30, 58, 138, 210]),
                ],
                t,
            )
        }
        MesoField::Srh01 | MesoField::Srh03 => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [34, 211, 238, 115]),
                    (0.28, [163, 230, 53, 170]),
                    (0.55, [250, 204, 21, 205]),
                    (0.78, [244, 63, 94, 228]),
                    (1.00, [192, 38, 211, 245]),
                ],
                t,
            )
        }
        MesoField::Shear06 | MesoField::Wind10m => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [56, 189, 248, 110]),
                    (0.35, [250, 204, 21, 175]),
                    (0.68, [249, 115, 22, 215]),
                    (1.00, [225, 29, 72, 240]),
                ],
                t,
            )
        }
        MesoField::Stp => {
            if value < 0.5 {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [74, 222, 128, 130]),
                    (0.18, [250, 204, 21, 185]),
                    (0.42, [249, 115, 22, 215]),
                    (0.68, [239, 68, 68, 235]),
                    (0.88, [232, 121, 249, 248]),
                    (1.00, [255, 255, 255, 255]),
                ],
                t,
            )
        }
        MesoField::Uh25 => {
            if value < 25.0 {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [250, 204, 21, 145]),
                    (0.35, [249, 115, 22, 205]),
                    (0.70, [239, 68, 68, 235]),
                    (1.00, [240, 171, 252, 255]),
                ],
                t,
            )
        }
        MesoField::Temp2m => {
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [59, 130, 246, 170]),
                    (0.25, [34, 211, 238, 175]),
                    (0.50, [74, 222, 128, 180]),
                    (0.72, [250, 204, 21, 195]),
                    (0.88, [249, 115, 22, 210]),
                    (1.00, [220, 38, 38, 225]),
                ],
                t,
            )
        }
        MesoField::Dewpoint2m => {
            if value < 45.0 {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [134, 239, 172, 125]),
                    (0.35, [34, 197, 94, 175]),
                    (0.65, [20, 184, 166, 205]),
                    (0.85, [59, 130, 246, 225]),
                    (1.00, [168, 85, 247, 240]),
                ],
                t,
            )
        }
        MesoField::Mslp => {
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [192, 38, 211, 175]),
                    (0.35, [56, 189, 248, 140]),
                    (0.65, [148, 163, 184, 100]),
                    (1.00, [245, 158, 11, 160]),
                ],
                t,
            )
        }
    }
}

/// Generate a 256-entry RGBA lookup table for GPU PTX or CPU mesoanalysis shading.
/// Index `0` is always transparent; indices `1..=255` span `field.range()`.
pub fn spc_lut_256(field: MesoField) -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    let (lo, hi) = field.range();
    for i in 1..256 {
        let t = (i - 1) as f32 / 254.0;
        let v = lo + (hi - lo) * t;
        lut[i] = sample_meso_color(field, v);
    }
    lut
}
