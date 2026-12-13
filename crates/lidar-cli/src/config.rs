//! Pipeline TOML/JSON configuration schema and string enum parsers.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::{CliBreachMode, CliDelineationMethod, CliRoutingMode};

/// Configuration file schema for `lidar pipeline --config <run.toml|run.json>`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PipelineConfig {
    pub(crate) input: Option<PathBuf>,
    pub(crate) out_dir: Option<PathBuf>,
    pub(crate) kernel: Option<usize>,
    pub(crate) min_size: Option<usize>,
    pub(crate) min_depth: Option<f64>,
    pub(crate) interval: Option<f64>,
    pub(crate) delineation_method: Option<String>,
    pub(crate) rain_intensity: Option<f64>,
    pub(crate) duration: Option<f64>,
    pub(crate) time_step: Option<f64>,
    pub(crate) breach_mode: Option<String>,
    pub(crate) breach_max_depth: Option<f64>,
    pub(crate) breach_max_length: Option<u32>,
    pub(crate) breach_fill_remaining: Option<bool>,
    pub(crate) culverts: Option<PathBuf>,
    pub(crate) runoff_coeff: Option<PathBuf>,
    pub(crate) curve_number: Option<PathBuf>,
    pub(crate) cn: Option<f64>,
    pub(crate) infiltration: Option<PathBuf>,
    pub(crate) antecedent_depth: Option<PathBuf>,
    pub(crate) scs_type2_mm: Option<f64>,
    pub(crate) hyetograph_csv: Option<PathBuf>,
    pub(crate) routing: Option<String>,
    pub(crate) green_ampt_ks: Option<f64>,
    pub(crate) green_ampt_psi: Option<f64>,
    pub(crate) green_ampt_dtheta: Option<f64>,
    pub(crate) hazard_dir: Option<PathBuf>,
    pub(crate) recession_et_cm_h: Option<f64>,
    pub(crate) recession_seepage_cm_h: Option<f64>,
    pub(crate) recession_max_h: Option<f64>,
    pub(crate) attenuate_travel_time_h: Option<f64>,
    pub(crate) attenuate_dt_h: Option<f64>,
    pub(crate) attenuate_reservoirs: Option<usize>,
    pub(crate) streams: Option<PathBuf>,
    pub(crate) use_f32: Option<bool>,
    pub(crate) no_rasters: Option<bool>,
    pub(crate) no_vectors: Option<bool>,
    pub(crate) no_graph: Option<bool>,
    pub(crate) compress: Option<bool>,
}

pub(crate) fn load_pipeline_config(path: &Path) -> lidar::Result<PipelineConfig> {
    let raw = std::fs::read_to_string(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let is_json = match ext.as_deref() {
        Some("json") => true,
        Some("toml") => false,
        _ => raw.trim_start().starts_with('{'),
    };
    if is_json {
        serde_json::from_str::<PipelineConfig>(&raw).map_err(|e| {
            lidar::Error::Parse(format!(
                "invalid JSON pipeline config '{}': {e}",
                path.display()
            ))
        })
    } else {
        toml::from_str::<PipelineConfig>(&raw).map_err(|e| {
            lidar::Error::Parse(format!(
                "invalid TOML pipeline config '{}': {e}",
                path.display()
            ))
        })
    }
}

pub(crate) fn parse_breach_mode_str(s: &str) -> lidar::Result<CliBreachMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "complete" => Ok(CliBreachMode::Complete),
        "selective" => Ok(CliBreachMode::Selective),
        "constrained" => Ok(CliBreachMode::Constrained),
        other => Err(lidar::Error::InvalidArgument(format!(
            "invalid breach_mode '{other}'; expected complete, selective, or constrained"
        ))),
    }
}

pub(crate) fn parse_routing_mode_str(s: &str) -> lidar::Result<CliRoutingMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "static" => Ok(CliRoutingMode::Static),
        "fsm" | "fill_spill_merge" | "fill-spill-merge" => Ok(CliRoutingMode::Fsm),
        other => Err(lidar::Error::InvalidArgument(format!(
            "invalid routing '{other}'; expected static or fsm"
        ))),
    }
}

pub(crate) fn parse_delineation_method_str(s: &str) -> lidar::Result<CliDelineationMethod> {
    match s.trim().to_ascii_lowercase().as_str() {
        "level-set" | "level_set" | "levelset" => Ok(CliDelineationMethod::LevelSet),
        "merge-tree" | "merge_tree" | "mergetree" => Ok(CliDelineationMethod::MergeTree),
        other => Err(lidar::Error::InvalidArgument(format!(
            "invalid delineation_method '{other}'; expected level-set or merge-tree"
        ))),
    }
}
