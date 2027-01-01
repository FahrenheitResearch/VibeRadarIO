//! Real-time SPC-style mesoanalysis grids, vertical sounding profiles, and color tables
//! computed directly from live ArWen GPU WRF 3D atmospheric state (`wrfout_d0*`).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Real-time 2D mesoanalysis & WOOF / ArWen model plot fields computed from live 3D WRF output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MesoField {
    SbCape,
    MlCape,
    Cape03,
    SbCin,
    Srh01,
    Srh03,
    Shear06,
    Stp,
    Ehi,
    Uh25,
    Temp2m,
    Dewpoint2m,
    Rh2m,
    Mslp,
    Wind10m,
    RelVort500,
}

impl MesoField {
    pub const ALL: &'static [Self] = &[
        Self::Temp2m,
        Self::Dewpoint2m,
        Self::Rh2m,
        Self::Wind10m,
        Self::Mslp,
        Self::SbCape,
        Self::MlCape,
        Self::Cape03,
        Self::SbCin,
        Self::Srh01,
        Self::Srh03,
        Self::Shear06,
        Self::Stp,
        Self::Ehi,
        Self::Uh25,
        Self::RelVort500,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::SbCape => "SBCAPE",
            Self::MlCape => "MLCAPE",
            Self::Cape03 => "3CAPE",
            Self::SbCin => "SBCIN",
            Self::Srh01 => "SRH01",
            Self::Srh03 => "SRH03",
            Self::Shear06 => "SHR06",
            Self::Stp => "STP",
            Self::Ehi => "EHI",
            Self::Uh25 => "UH25",
            Self::Temp2m => "TMP",
            Self::Dewpoint2m => "DP",
            Self::Rh2m => "RH2M",
            Self::Mslp => "MSLP",
            Self::Wind10m => "WND10",
            Self::RelVort500 => "VORT5",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::SbCape => "Surface-Based CAPE",
            Self::MlCape => "100 hPa Mixed-Layer CAPE",
            Self::Cape03 => "0-3 km Surface CAPE",
            Self::SbCin => "Surface-Based CIN",
            Self::Srh01 => "0-1 km Storm-Relative Helicity",
            Self::Srh03 => "0-3 km Storm-Relative Helicity",
            Self::Shear06 => "0-6 km Bulk Wind Shear",
            Self::Stp => "Significant Tornado Parameter",
            Self::Ehi => "0-1 km Energy-Helicity Index",
            Self::Uh25 => "2-5 km Updraft Helicity",
            Self::Temp2m => "2m Temperature (WOOF)",
            Self::Dewpoint2m => "2m Dewpoint (WOOF)",
            Self::Rh2m => "2m Relative Humidity (WOOF)",
            Self::Mslp => "Mean Sea-Level Pressure",
            Self::Wind10m => "10m Wind Speed (WOOF)",
            Self::RelVort500 => "500 hPa Relative Vorticity (WOOF)",
        }
    }

    pub const fn unit(self) -> &'static str {
        match self {
            Self::SbCape | Self::MlCape | Self::Cape03 | Self::SbCin => "J/kg",
            Self::Srh01 | Self::Srh03 | Self::Uh25 => "m²/s²",
            Self::Shear06 | Self::Wind10m => "kt",
            Self::Stp | Self::Ehi => "",
            Self::Temp2m | Self::Dewpoint2m => "°F",
            Self::Rh2m => "%",
            Self::Mslp => "hPa",
            Self::RelVort500 => "1e-5/s",
        }
    }

    /// Physical display range `(min, max)` for shading and colorbar ticks.
    pub const fn range(self) -> (f32, f32) {
        match self {
            Self::SbCape | Self::MlCape => (250.0, 5000.0),
            Self::Cape03 => (25.0, 400.0),
            Self::SbCin => (-300.0, -10.0),
            Self::Srh01 => (50.0, 500.0),
            Self::Srh03 => (100.0, 700.0),
            Self::Shear06 => (20.0, 85.0),
            Self::Stp => (0.5, 10.0),
            Self::Ehi => (0.5, 10.0),
            Self::Uh25 => (25.0, 250.0),
            Self::Temp2m => (-20.0, 110.0),
            Self::Dewpoint2m => (-10.0, 85.0),
            Self::Rh2m => (0.0, 100.0),
            Self::Mslp => (980.0, 1036.0),
            Self::Wind10m => (10.0, 65.0),
            Self::RelVort500 => (-40.0, 60.0),
        }
    }

    /// Whether this field shades the full domain (saturating both ends) rather than
    /// thresholding low values to transparent.
    pub const fn saturates_both_ends(self) -> bool {
        matches!(
            self,
            Self::Temp2m | Self::Dewpoint2m | Self::Rh2m | Self::Mslp | Self::RelVort500
        )
    }

    /// Default isoline contour interval for this field.
    pub const fn default_contour_step(self) -> f32 {
        match self {
            Self::SbCape | Self::MlCape => 500.0,
            Self::Cape03 => 50.0,
            Self::SbCin => 50.0,
            Self::Srh01 | Self::Srh03 => 100.0,
            Self::Shear06 | Self::Wind10m => 10.0,
            Self::Stp | Self::Ehi => 1.0,
            Self::Uh25 => 50.0,
            Self::Temp2m | Self::Dewpoint2m => 5.0,
            Self::Rh2m => 10.0,
            Self::Mslp => 2.0,
            Self::RelVort500 => 10.0,
        }
    }
}

/// One-click WOOF / ArWen model plot & mesoanalysis presets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum MesoPreset {
    SurfaceTemp,
    SurfaceTempTd,
    SurfaceRh,
    SurfaceWind,
    SupercellStp,
    InstabilityCape,
    KinematicsShear,
    UpdraftHelicity,
    EhiSevere,
    Vorticity500,
    RadarOnly,
}

impl MesoPreset {
    pub const ALL: &'static [Self] = &[
        Self::SurfaceTemp,
        Self::SurfaceTempTd,
        Self::SurfaceRh,
        Self::SurfaceWind,
        Self::SupercellStp,
        Self::InstabilityCape,
        Self::KinematicsShear,
        Self::UpdraftHelicity,
        Self::EhiSevere,
        Self::Vorticity500,
        Self::RadarOnly,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::SurfaceTemp => "2m Temp Plot (T2 + MSLP + Barbs)",
            Self::SurfaceTempTd => "2m Dewpoint Plot (Td2 + MSLP + Barbs)",
            Self::SurfaceRh => "2m RH Plot (RH + MSLP + Barbs)",
            Self::SurfaceWind => "10m Wind Plot (WND + MSLP + Barbs)",
            Self::SupercellStp => "Supercell (STP + SRH)",
            Self::InstabilityCape => "Instability (MLCAPE + CIN)",
            Self::KinematicsShear => "Kinematics (Shear + SRH)",
            Self::UpdraftHelicity => "Updraft Helicity (UH)",
            Self::EhiSevere => "Energy-Helicity (EHI + 3CAPE)",
            Self::Vorticity500 => "500 hPa Vorticity (VORT + MSLP)",
            Self::RadarOnly => "Radar Only",
        }
    }

    pub fn apply(self, settings: &mut MesoOverlaySettings) {
        match self {
            Self::SurfaceTemp => {
                settings.enabled = true;
                settings.plot_only = true;
                settings.fill_field = Some(MesoField::Temp2m);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = true;
                settings.opacity = 0.86;
            }
            Self::SurfaceTempTd => {
                settings.enabled = true;
                settings.plot_only = true;
                settings.fill_field = Some(MesoField::Dewpoint2m);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = true;
                settings.opacity = 0.86;
            }
            Self::SurfaceRh => {
                settings.enabled = true;
                settings.plot_only = true;
                settings.fill_field = Some(MesoField::Rh2m);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = true;
                settings.opacity = 0.86;
            }
            Self::SurfaceWind => {
                settings.enabled = true;
                settings.plot_only = true;
                settings.fill_field = Some(MesoField::Wind10m);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = true;
                settings.opacity = 0.86;
            }
            Self::SupercellStp => {
                settings.enabled = true;
                settings.plot_only = false;
                settings.fill_field = Some(MesoField::Stp);
                settings.contour_field = Some(MesoField::Srh01);
                settings.show_wind_barbs = true;
            }
            Self::InstabilityCape => {
                settings.enabled = true;
                settings.plot_only = false;
                settings.fill_field = Some(MesoField::MlCape);
                settings.contour_field = Some(MesoField::SbCin);
                settings.show_wind_barbs = true;
            }
            Self::KinematicsShear => {
                settings.enabled = true;
                settings.plot_only = false;
                settings.fill_field = Some(MesoField::Shear06);
                settings.contour_field = Some(MesoField::Srh03);
                settings.show_wind_barbs = true;
            }
            Self::UpdraftHelicity => {
                settings.enabled = true;
                settings.plot_only = false;
                settings.fill_field = Some(MesoField::Uh25);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = false;
            }
            Self::EhiSevere => {
                settings.enabled = true;
                settings.plot_only = false;
                settings.fill_field = Some(MesoField::Ehi);
                settings.contour_field = Some(MesoField::Cape03);
                settings.show_wind_barbs = true;
            }
            Self::Vorticity500 => {
                settings.enabled = true;
                settings.plot_only = true;
                settings.fill_field = Some(MesoField::RelVort500);
                settings.contour_field = Some(MesoField::Mslp);
                settings.show_wind_barbs = false;
                settings.opacity = 0.86;
            }
            Self::RadarOnly => {
                settings.enabled = false;
                settings.plot_only = false;
            }
        }
    }
}

/// User overlay settings for the live ArWen / WOOF plot & mesoanalysis layer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MesoOverlaySettings {
    pub enabled: bool,
    /// When true, renders the active WOOF/ArWen filled plot cleanly without radar echo clutter.
    #[serde(default)]
    pub plot_only: bool,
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
            plot_only: false,
            fill_field: Some(MesoField::Stp),
            contour_field: Some(MesoField::Srh01),
            show_wind_barbs: true,
            opacity: 0.68,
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
    pub cape03: Vec<f32>,
    pub sbcin: Vec<f32>,
    pub srh01: Vec<f32>,
    pub srh03: Vec<f32>,
    pub shear06_kt: Vec<f32>,
    pub stp: Vec<f32>,
    pub ehi: Vec<f32>,
    pub uh25: Vec<f32>,
    pub t2_f: Vec<f32>,
    pub td2_f: Vec<f32>,
    pub rh2m: Vec<f32>,
    pub mslp_hpa: Vec<f32>,
    pub wind10_kt: Vec<f32>,
    pub vort500: Vec<f32>,
}

impl MesoGrid2D {
    pub fn field_slice(&self, field: MesoField) -> &[f32] {
        match field {
            MesoField::SbCape => &self.sbcape,
            MesoField::MlCape => &self.mlcape,
            MesoField::Cape03 => &self.cape03,
            MesoField::SbCin => &self.sbcin,
            MesoField::Srh01 => &self.srh01,
            MesoField::Srh03 => &self.srh03,
            MesoField::Shear06 => &self.shear06_kt,
            MesoField::Stp => &self.stp,
            MesoField::Ehi => &self.ehi,
            MesoField::Uh25 => &self.uh25,
            MesoField::Temp2m => &self.t2_f,
            MesoField::Dewpoint2m => &self.td2_f,
            MesoField::Rh2m => &self.rh2m,
            MesoField::Mslp => &self.mslp_hpa,
            MesoField::Wind10m => &self.wind10_kt,
            MesoField::RelVort500 => &self.vort500,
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
/// Sample official ArWen / WOOF (rustwx-render / Solarpower07) RGBA color for any `MesoField`.
pub fn sample_meso_color(field: MesoField, value: f32) -> [u8; 4] {
    if !value.is_finite() {
        return [0, 0, 0, 0];
    }
    let (lo, hi) = field.range();
    match field {
        // ArWen / WOOF composite severe CAPE ramp (COMP_SEG0..COMP_SEG5)
        MesoField::SbCape | MesoField::MlCape => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            lerp_stops(
                &[
                    (250.0, [232, 236, 240, 130]),  // COMP_SEG0 start (#ffffff tinted)
                    (900.0, [105, 105, 105, 160]),  // #696969
                    (1300.0, [55, 83, 106, 178]),   // COMP_SEG1 #37536a
                    (1950.0, [167, 200, 206, 194]), // #a7c8ce
                    (2350.0, [233, 221, 150, 208]), // COMP_SEG2 #e9dd96
                    (3000.0, [225, 111, 2, 222]),   // #e16f02
                    (3350.0, [220, 65, 16, 232]),   // COMP_SEG3 #dc4110
                    (3800.0, [139, 9, 80, 240]),    // #8b0950
                    (4050.0, [115, 8, 138, 245]),   // COMP_SEG4 #73088a
                    (4550.0, [218, 153, 231, 248]), // #da99e7
                    (5000.0, [178, 68, 90, 252]),   // COMP_SEG5 #b2445a
                ],
                value,
            )
        }
        // ArWen / WOOF 0-3 km CAPE composite ramp (rustwx-render::colormaps::three_cape)
        MesoField::Cape03 => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [232, 236, 240, 130]),
                    (0.14, [105, 105, 105, 160]),
                    (0.24, [55, 83, 106, 178]),
                    (0.36, [167, 200, 206, 194]),
                    (0.46, [233, 221, 150, 210]),
                    (0.58, [225, 111, 2, 224]),
                    (0.66, [220, 65, 16, 234]),
                    (0.76, [139, 9, 80, 242]),
                    (0.84, [115, 8, 138, 246]),
                    (0.92, [218, 153, 231, 250]),
                    (1.00, [178, 68, 90, 252]),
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
                    (0.0, [140, 178, 192, 95]),
                    (0.5, [76, 114, 138, 158]),
                    (1.0, [29, 53, 87, 215]),
                ],
                t,
            )
        }
        // ArWen / WOOF composite severe SRH & EHI ramps (COMP_SEG0..6 + charcoal-to-cyan extreme)
        MesoField::Srh01 | MesoField::Srh03 | MesoField::Ehi => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [230, 232, 236, 120]),
                    (0.11, [105, 105, 105, 155]),
                    (0.12, [55, 83, 106, 175]),
                    (0.24, [167, 200, 206, 190]),
                    (0.25, [233, 221, 150, 205]),
                    (0.39, [225, 111, 2, 220]),
                    (0.40, [220, 65, 16, 232]),
                    (0.54, [139, 9, 80, 240]),
                    (0.55, [115, 8, 138, 245]),
                    (0.68, [218, 153, 231, 248]),
                    (0.69, [233, 190, 195, 250]),
                    (0.82, [178, 68, 90, 252]),
                    (0.88, [83, 80, 87, 252]),
                    (0.94, [85, 163, 170, 254]),
                    (1.00, [131, 237, 242, 255]), // #83edf2
                ],
                t,
            )
        }
        // ArWen / WOOF WINDS palette (13 exact anchors)
        MesoField::Shear06 | MesoField::Wind10m => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.000, [255, 255, 255, 115]), // #ffffff
                    (0.083, [135, 206, 250, 145]), // #87cefa
                    (0.167, [106, 90, 205, 170]),  // #6a5acd
                    (0.250, [230, 150, 220, 185]), // #e696dc
                    (0.333, [200, 90, 190, 200]),  // #c85abe
                    (0.417, [160, 20, 150, 212]),  // #a01496
                    (0.500, [200, 0, 40, 222]),    // #c80028
                    (0.583, [220, 40, 60, 230]),   // #dc283c
                    (0.667, [240, 80, 80, 236]),   // #f05050
                    (0.750, [250, 240, 100, 242]), // #faf064
                    (0.833, [220, 190, 70, 246]),  // #dcbe46
                    (0.917, [190, 140, 40, 250]),  // #be8c28
                    (1.000, [160, 90, 10, 252]),   // #a05a0a
                ],
                t,
            )
        }
        // ArWen / WOOF STP composite palette (rustwx-render::colormaps::stp)
        MesoField::Stp => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            lerp_stops(
                &[
                    (0.50, [230, 232, 236, 130]),
                    (0.99, [105, 105, 105, 160]), // 0.5-1 COMP_SEG0
                    (1.00, [55, 83, 106, 182]),   // 1-2 COMP_SEG1
                    (1.99, [167, 200, 206, 196]),
                    (2.00, [233, 221, 150, 212]), // 2-3 COMP_SEG2
                    (2.99, [225, 111, 2, 224]),
                    (3.00, [220, 65, 16, 234]),   // 3-4 COMP_SEG3
                    (3.99, [139, 9, 80, 242]),
                    (4.00, [115, 8, 138, 246]),   // 4-5 purple -> blush
                    (4.99, [233, 190, 195, 248]),
                    (5.00, [233, 190, 195, 250]), // 5-6 rose
                    (5.99, [169, 93, 105, 250]),
                    (6.00, [169, 93, 105, 252]),  // 6-8 mauve -> slate
                    (7.99, [128, 106, 112, 252]),
                    (8.00, [83, 80, 87, 254]),    // 8-10 charcoal -> cyan
                    (9.00, [49, 83, 90, 254]),
                    (10.0, [131, 237, 242, 255]), // #83edf2
                ],
                value,
            )
        }
        // ArWen / WOOF Updraft Helicity composite palette (COMP_SEG0..5)
        MesoField::Uh25 => {
            if value < lo {
                return [0, 0, 0, 0];
            }
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [230, 232, 236, 135]),
                    (0.14, [105, 105, 105, 165]),
                    (0.15, [55, 83, 106, 185]),
                    (0.29, [167, 200, 206, 200]),
                    (0.30, [233, 221, 150, 215]),
                    (0.45, [225, 111, 2, 228]),
                    (0.46, [220, 65, 16, 238]),
                    (0.62, [139, 9, 80, 245]),
                    (0.63, [115, 8, 138, 250]),
                    (0.81, [218, 153, 231, 252]),
                    (0.82, [233, 190, 195, 254]),
                    (1.00, [178, 68, 90, 255]),
                ],
                t,
            )
        }
        // ArWen / WOOF 2m Temperature palette (Solarpower07 sfc_F exact °F stops, full -20..110 °F)
        MesoField::Temp2m => lerp_stops(
            &[
                (-20.0, [150, 139, 197, 230]), // #968bc5
                (-10.0, [130, 67, 178, 232]),  // #8243b2
                (-0.5, [118, 39, 164, 234]),   // #7627A4
                (0.0, [160, 64, 178, 234]),    // #A040B2
                (16.0, [247, 247, 255, 230]),  // #f7f7ff
                (31.5, [29, 85, 177, 234]),    // #1D55B1 (just below freezing)
                (32.0, [15, 68, 84, 234]),     // #0F4454 (freezing line break)
                (41.6, [136, 160, 128, 234]),  // #88A080
                (51.2, [248, 238, 162, 236]),  // #F8EEA2
                (60.8, [170, 113, 77, 238]),   // #AA714D
                (70.4, [95, 0, 0, 240]),       // #5F0000
                (79.5, [133, 44, 64, 242]),    // #852C40
                (80.0, [115, 55, 45, 242]),    // #73372D
                (90.0, [182, 147, 137, 244]),  // #B69389
                (99.5, [242, 230, 220, 246]),  // #F2E6DC
                (100.0, [233, 223, 214, 246]), // #E9DFD6
                (110.0, [149, 145, 143, 248]), // #95918F
            ],
            value,
        ),
        // ArWen / WOOF 2m Dewpoint palette (full dryline: dry brown -10..40 °F + 5 moist blocks 40..85 °F)
        MesoField::Dewpoint2m => lerp_stops(
            &[
                (-10.0, [153, 111, 79, 220]),  // #996f4f dry brown
                (10.0, [77, 66, 54, 225]),     // #4d4236 dark dry earth
                (39.5, [242, 242, 216, 225]),  // #f2f2d8 dryline pale sand
                (40.0, [227, 243, 230, 228]),  // #e3f3e6 moist edge
                (49.5, [100, 196, 97, 234]),   // #64c461
                (50.0, [50, 174, 50, 236]),    // #32ae32
                (59.5, [8, 77, 6, 240]),       // #084d06
                (60.0, [102, 163, 173, 240]),  // #66a3ad
                (69.5, [18, 41, 42, 244]),     // #12292a
                (70.0, [102, 103, 157, 246]),  // #66679d
                (79.5, [43, 30, 99, 248]),     // #2b1e63
                (80.0, [113, 66, 112, 250]),   // #714270
                (85.0, [162, 115, 130, 252]),  // #a27382
            ],
            value,
        ),
        // ArWen / WOOF 2m Relative Humidity palette (rustwx-render::colormaps::rh)
        MesoField::Rh2m => lerp_stops(
            &[
                (0.0, [165, 115, 77, 225]),    // #a5734d
                (10.0, [56, 47, 40, 228]),     // #382f28
                (20.0, [110, 101, 89, 230]),   // #6e6559
                (30.0, [165, 155, 142, 230]),  // #a59b8e
                (39.5, [221, 209, 195, 230]),  // #ddd1c3
                (40.0, [200, 215, 192, 232]),  // #c8d7c0
                (89.5, [0, 74, 47, 242]),      // #004a2f
                (90.0, [0, 65, 35, 244]),      // #004123
                (100.0, [40, 88, 140, 248]),   // #28588c
            ],
            value,
        ),
        // ArWen / WOOF 500 hPa Relative Vorticity palette (rustwx-render::colormaps::relvort)
        MesoField::RelVort500 => lerp_stops(
            &[
                (-40.0, [50, 50, 50, 215]),    // #323232
                (-30.0, [112, 112, 112, 205]), // #707070
                (-20.0, [161, 161, 161, 190]), // #a1a1a1
                (-10.0, [214, 214, 214, 175]), // #d6d6d6
                (0.0, [255, 255, 255, 145]),   // #ffffff
                (5.0, [253, 210, 68, 210]),    // #fdd244
                (10.0, [254, 160, 0, 224]),    // #fea000
                (15.0, [241, 103, 2, 232]),    // #f16702
                (20.0, [218, 36, 34, 238]),    // #da2422
                (25.0, [171, 2, 155, 242]),    // #ab029b
                (30.0, [120, 0, 143, 245]),    // #78008f
                (35.0, [68, 0, 139, 248]),     // #44008b
                (40.0, [0, 1, 96, 250]),       // #000160
                (45.0, [36, 68, 136, 252]),    // #244488
                (50.0, [79, 133, 178, 254]),   // #4f85b2
                (55.0, [115, 202, 219, 255]),  // #73cadb
                (60.0, [145, 255, 253, 255]),  // #91fffd
            ],
            value,
        ),
        // ArWen / WOOF GEOPOT_ANOMALY-harmonized MSLP ramp
        MesoField::Mslp => {
            let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
            lerp_stops(
                &[
                    (0.00, [201, 242, 252, 185]), // #c9f2fc
                    (0.18, [123, 43, 141, 175]),  // #7b2b8d
                    (0.36, [112, 137, 203, 145]), // #7089cb
                    (0.55, [220, 228, 238, 105]), // neutral
                    (0.75, [252, 152, 75, 155]),  // #fc984b
                    (1.00, [163, 36, 26, 185]),   // #a3241a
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
