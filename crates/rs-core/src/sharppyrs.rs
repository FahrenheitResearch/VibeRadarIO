//! Native SHARPpyRS sounding profiles, parcel traces, and diagnostic summaries.

use std::sync::LazyLock;

use serde::{Deserialize, Deserializer, Serialize};

/// Parcel selection for sounding diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SharpParcelKind {
    #[default]
    Surface,
    MixedLayer100hPa,
    MostUnstable,
    EffectiveInflow,
    Downdraft,
}

impl SharpParcelKind {
    pub const fn short_code(&self) -> &'static str {
        match self {
            Self::Surface => "SFC",
            Self::MixedLayer100hPa => "ML",
            Self::MostUnstable => "MU",
            Self::EffectiveInflow => "EFF",
            Self::Downdraft => "DCAPE",
        }
    }

    pub const fn label(&self) -> &'static str {
        match self {
            Self::Surface => "Surface-Based",
            Self::MixedLayer100hPa => "100 hPa Mixed-Layer",
            Self::MostUnstable => "Most Unstable",
            Self::EffectiveInflow => "Effective Inflow",
            Self::Downdraft => "Downdraft",
        }
    }
}

/// Parcel diagnostics and ascent samples. Each index in the three trace vectors
/// describes the same point along the ascent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SharpParcelTrace {
    pub kind: SharpParcelKind,
    pub start_p_hpa: f32,
    pub start_t_c: f32,
    pub start_td_c: f32,
    pub cape_jkg: f32,
    pub cin_jkg: f32,
    pub cape_0_3km_jkg: f32,
    /// CAPE in the hail growth zone between -10 °C and -30 °C.
    pub cape_hgz_jkg: f32,
    /// Entraining CAPE for this parcel (Peters et al., 2023).
    pub ecape_jkg: f32,
    pub lcl_hpa: f32,
    pub lcl_m_agl: f32,
    pub lfc_hpa: f32,
    pub lfc_m_agl: f32,
    pub el_hpa: f32,
    pub el_m_agl: f32,
    /// Lifted index at 500 hPa.
    pub li_500_c: f32,
    pub trace_p_hpa: Vec<f32>,
    pub trace_t_c: Vec<f32>,
    /// Parcel virtual temperature in °C.
    pub trace_tv_c: Vec<f32>,
}

/// Environmental thermodynamics and wind at one sounding level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SharpLevel {
    pub p_hpa: f32,
    pub z_agl_m: f32,
    pub t_c: f32,
    pub td_c: f32,
    pub tv_c: f32,
    pub tw_c: f32,
    pub theta_k: f32,
    pub theta_e_k: f32,
    pub qv_gkg: f32,
    pub rh_pct: f32,
    pub u_kt: f32,
    pub v_kt: f32,
    pub wind_dir_deg: f32,
    pub wind_spd_kt: f32,
    pub omega_pa_s: f32,
}

/// Storm motions, effective inflow layer (EIL), and wind profile diagnostics.
/// EIL heights are in metres AGL. All four boundaries are NaN when the layer
/// is absent. Storm-relative helicities are in m²/s².
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SharpHodographMetrics {
    pub bunkers_rm_u_kt: f32,
    pub bunkers_rm_v_kt: f32,
    pub bunkers_lm_u_kt: f32,
    pub bunkers_lm_v_kt: f32,
    pub mean_wind_0_6_u_kt: f32,
    pub mean_wind_0_6_v_kt: f32,
    pub corfidi_up_u_kt: f32,
    pub corfidi_up_v_kt: f32,
    pub corfidi_dn_u_kt: f32,
    pub corfidi_dn_v_kt: f32,

    #[serde(deserialize_with = "eil_boundary")]
    pub eil_base_m: f32,
    #[serde(deserialize_with = "eil_boundary")]
    pub eil_top_m: f32,
    #[serde(deserialize_with = "eil_boundary")]
    pub eil_base_hpa: f32,
    #[serde(deserialize_with = "eil_boundary")]
    pub eil_top_hpa: f32,

    pub srh_0_500m: f32,
    pub srh_0_1km: f32,
    pub srh_0_3km: f32,
    pub srh_eff: f32,
    pub shear_0_1km_kt: f32,
    pub shear_0_3km_kt: f32,
    pub shear_0_6km_kt: f32,
    pub ebwd_kt: f32,
    pub critical_angle_deg: f32,
    pub streamwise_0_500m_pct: f32,
    pub streamwise_eil_pct: f32,
    /// Mean storm-relative inflow speed over 0–1 km AGL.
    pub storm_rel_inflow_kt: f32,
}

impl SharpHodographMetrics {
    /// Initialize a sounding with no effective inflow layer. The derived
    /// default zeroes all fields, including the four boundaries.
    pub fn without_effective_inflow() -> Self {
        Self {
            eil_base_m: f32::NAN,
            eil_top_m: f32::NAN,
            eil_base_hpa: f32::NAN,
            eil_top_hpa: f32::NAN,
            ..Self::default()
        }
    }
}

// JSON represents NaN as null. Keep the native f32 layout in binary formats.
fn eil_boundary<'de, D: Deserializer<'de>>(de: D) -> Result<f32, D::Error> {
    if de.is_human_readable() {
        Ok(Option::<f32>::deserialize(de)?.unwrap_or(f32::NAN))
    } else {
        f32::deserialize(de)
    }
}

/// Primary hazard displayed on the sounding banner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SharpHazardType {
    PdsTor,
    Tor,
    MrglTor,
    Svr,
    MrglSvr,
    FlashFlood,
    Winter,
    #[default]
    None,
}

impl SharpHazardType {
    pub const fn banner_label(&self) -> &'static str {
        match self {
            Self::PdsTor => "PDS TOR",
            Self::Tor => "TOR",
            Self::MrglTor => "MRGL TOR",
            Self::Svr => "SVR",
            Self::MrglSvr => "MRGL SVR",
            Self::FlashFlood => "FLASH FLOOD",
            Self::Winter => "WINTER",
            Self::None => "NONE",
        }
    }

    pub const fn banner_rgb(&self) -> [u8; 3] {
        match self {
            Self::PdsTor => [255, 0, 255],
            Self::Tor => [235, 35, 35],
            Self::MrglTor => [255, 130, 0],
            Self::Svr => [255, 200, 0],
            Self::MrglSvr => [230, 230, 60],
            Self::FlashFlood => [40, 210, 120],
            Self::Winter => [80, 200, 255],
            Self::None => [95, 110, 125],
        }
    }
}

/// One sounding and its parcel, hodograph, and composite diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SharpSoundingAnalysis {
    pub station_label: String,
    pub source_label: String,
    pub valid_utc: String,
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub levels: Vec<SharpLevel>,

    pub sb_parcel: SharpParcelTrace,
    pub ml_parcel: SharpParcelTrace,
    pub mu_parcel: SharpParcelTrace,
    pub eff_parcel: SharpParcelTrace,
    pub hodo: SharpHodographMetrics,

    pub pwat_in: f32,
    pub mean_rh_0_1: f32,
    pub mean_rh_1_3: f32,
    pub mean_rh_3_6: f32,
    pub lr_0_1_ckm: f32,
    pub lr_0_3_ckm: f32,
    pub lr_700_500_ckm: f32,
    pub k_index: f32,
    pub total_totals: f32,
    pub sweat: f32,
    pub dcape_jkg: f32,
    pub downdraft_t_c: f32,

    pub ship: f32,
    pub scp: f32,
    pub stp_fixed: f32,
    pub stp_eff: f32,
    pub ehi_0_1: f32,
    pub ehi_0_3: f32,
    pub dcp: f32,
    pub freezing_level_m: f32,
    pub hgz_bottom_m: f32,
    pub hgz_top_m: f32,
    pub hazard: SharpHazardType,
    pub hazard_reason: String,
}

impl SharpSoundingAnalysis {
    /// Borrow a stored ascent trace. Downdraft returns an empty trace tagged
    /// as Downdraft. Its diagnostics are stored in `dcape_jkg` and `downdraft_t_c`.
    pub fn parcel(&self, kind: SharpParcelKind) -> &SharpParcelTrace {
        match kind {
            SharpParcelKind::Surface => &self.sb_parcel,
            SharpParcelKind::MixedLayer100hPa => &self.ml_parcel,
            SharpParcelKind::MostUnstable => &self.mu_parcel,
            SharpParcelKind::EffectiveInflow => &self.eff_parcel,
            SharpParcelKind::Downdraft => {
                static EMPTY: LazyLock<SharpParcelTrace> = LazyLock::new(|| SharpParcelTrace {
                    kind: SharpParcelKind::Downdraft,
                    ..SharpParcelTrace::default()
                });
                &EMPTY
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::value::{Error, UnitDeserializer};

    #[test]
    fn parcel_codes_and_labels() {
        use SharpParcelKind::*;
        assert_eq!(SharpParcelTrace::default().kind, Surface);
        for (kind, code, label) in [
            (Surface, "SFC", "Surface-Based"),
            (MixedLayer100hPa, "ML", "100 hPa Mixed-Layer"),
            (MostUnstable, "MU", "Most Unstable"),
            (EffectiveInflow, "EFF", "Effective Inflow"),
            (Downdraft, "DCAPE", "Downdraft"),
        ] {
            assert_eq!(kind.short_code(), code);
            assert_eq!(kind.label(), label);
        }
    }

    #[test]
    fn parcel_borrows_each_ascent_and_keeps_downdraft_separate() {
        use SharpParcelKind::*;
        let analysis = SharpSoundingAnalysis::default();
        for (kind, stored) in [
            (Surface, &analysis.sb_parcel),
            (MixedLayer100hPa, &analysis.ml_parcel),
            (MostUnstable, &analysis.mu_parcel),
            (EffectiveInflow, &analysis.eff_parcel),
        ] {
            assert!(std::ptr::eq(analysis.parcel(kind), stored));
        }
        let downdraft = analysis.parcel(Downdraft);
        assert_eq!(downdraft.kind, Downdraft);
        assert!(downdraft.trace_p_hpa.is_empty());
        assert!(downdraft.trace_t_c.is_empty());
        assert!(downdraft.trace_tv_c.is_empty());
    }

    #[test]
    fn absent_inflow_layer_has_no_finite_boundaries() {
        let hodo = SharpHodographMetrics::without_effective_inflow();
        assert!(hodo.eil_base_m.is_nan());
        assert!(hodo.eil_top_m.is_nan());
        assert!(hodo.eil_base_hpa.is_nan());
        assert!(hodo.eil_top_hpa.is_nan());
        let null = UnitDeserializer::<Error>::new();
        assert!(eil_boundary(null).unwrap().is_nan());
    }

    #[test]
    fn hazard_banner_text_and_colors() {
        use SharpHazardType::*;
        assert_eq!(SharpSoundingAnalysis::default().hazard, None);
        for (hazard, label, rgb) in [
            (PdsTor, "PDS TOR", [255, 0, 255]),
            (Tor, "TOR", [235, 35, 35]),
            (MrglTor, "MRGL TOR", [255, 130, 0]),
            (Svr, "SVR", [255, 200, 0]),
            (MrglSvr, "MRGL SVR", [230, 230, 60]),
            (FlashFlood, "FLASH FLOOD", [40, 210, 120]),
            (Winter, "WINTER", [80, 200, 255]),
            (None, "NONE", [95, 110, 125]),
        ] {
            assert_eq!(hazard.banner_label(), label);
            assert_eq!(hazard.banner_rgb(), rgb);
        }
    }
}
