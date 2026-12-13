//! Command-line interface and MCP server for `lidar-rs`: DEM filtering, sink extraction,
//! nested surface depression and mount delineation, and geospatial utilities
//! in pure Rust (powered by `terrio` and `richdem`).

#[cfg(feature = "download")]
mod cmd_federal;
mod cmd_filters;
mod cmd_hydrology;
mod cmd_pointcloud;
mod cmd_raster_ops;
mod config;
mod helpers;
mod mcp;
mod usage;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::{Shell, generate};
use lidar::pointcloud::{
    CsfOptions, GroundFilterMethod, LidarToDtmOptions, PmfOptions, SmrfOptions,
};
use lidar::{BreachMode, DelineationMethod, RoutingMode, Topology};

use crate::helpers::Verbosity;
#[cfg(test)]
use crate::helpers::{parse_return_kinds, parse_u8_list};

#[derive(Parser)]
#[command(
    name = "lidar",
    version,
    about = "Nested surface depression and mount delineation from DEMs in pure Rust",
    long_about = "Pure-Rust port of opengeos/lidar (Wu et al. 2019; Wu 2021) powered by terrio and richdem, with zero GDAL dependencies."
)]
pub(crate) struct Cli {
    /// Print the versioned JSON command catalog without running a command
    #[arg(id = "json_usage", long = "json-usage", global = true, hide = true)]
    _json_usage: bool,
    /// Emit stage progress and per-stage wall-clock timing to stderr
    #[arg(short = 'v', long, global = true, conflicts_with = "quiet")]
    verbose: bool,
    /// Suppress informational human-readable output on stdout (errors and --json output still print)
    #[arg(short = 'q', long, global = true, conflicts_with = "verbose")]
    quiet: bool,
    /// Optional cooperative wall-clock limit in seconds for long-running workflows (pipeline, merge-tree, tiled-depressions, classify-artifacts, connectivity-graph, tiled lidar-to-dtm/chm; no-op on other commands)
    #[arg(long = "max-runtime-secs", global = true, value_name = "SECONDS")]
    max_runtime_secs: Option<f64>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum CliTopology {
    D8,
    D4,
}

impl From<CliTopology> for Topology {
    fn from(t: CliTopology) -> Self {
        match t {
            CliTopology::D8 => Topology::D8,
            CliTopology::D4 => Topology::D4,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum CliBreachMode {
    Complete,
    Selective,
    Constrained,
}

impl From<CliBreachMode> for BreachMode {
    fn from(m: CliBreachMode) -> Self {
        match m {
            CliBreachMode::Complete => BreachMode::Complete,
            CliBreachMode::Selective => BreachMode::Selective,
            CliBreachMode::Constrained => BreachMode::Constrained,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum CliRoutingMode {
    Static,
    Fsm,
}

impl From<CliRoutingMode> for RoutingMode {
    fn from(m: CliRoutingMode) -> Self {
        match m {
            CliRoutingMode::Static => RoutingMode::Static,
            CliRoutingMode::Fsm => RoutingMode::FillSpillMerge,
        }
    }
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq, Eq)]
pub(crate) enum CliDelineationMethod {
    LevelSet,
    MergeTree,
}

impl From<CliDelineationMethod> for DelineationMethod {
    fn from(m: CliDelineationMethod) -> Self {
        match m {
            CliDelineationMethod::LevelSet => DelineationMethod::LevelSet,
            CliDelineationMethod::MergeTree => DelineationMethod::MergeTree,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum CliGroundMethod {
    Preclassified,
    Csf,
    Pmf,
    Smrf,
}

impl From<CliGroundMethod> for GroundFilterMethod {
    fn from(m: CliGroundMethod) -> Self {
        match m {
            CliGroundMethod::Preclassified => GroundFilterMethod::Preclassified,
            CliGroundMethod::Csf => GroundFilterMethod::Csf,
            CliGroundMethod::Pmf => GroundFilterMethod::Pmf,
            CliGroundMethod::Smrf => GroundFilterMethod::Smrf,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum CliClassifyGroundMethod {
    Csf,
    Pmf,
    Smrf,
}

impl CliClassifyGroundMethod {
    fn as_str(self) -> &'static str {
        match self {
            CliClassifyGroundMethod::Csf => "csf",
            CliClassifyGroundMethod::Pmf => "pmf",
            CliClassifyGroundMethod::Smrf => "smrf",
        }
    }
}

impl From<CliClassifyGroundMethod> for GroundFilterMethod {
    fn from(m: CliClassifyGroundMethod) -> Self {
        match m {
            CliClassifyGroundMethod::Csf => GroundFilterMethod::Csf,
            CliClassifyGroundMethod::Pmf => GroundFilterMethod::Pmf,
            CliClassifyGroundMethod::Smrf => GroundFilterMethod::Smrf,
        }
    }
}

pub(crate) const DEFAULT_GROUND_CLASS: u8 = 2;
pub(crate) const DEFAULT_KERNEL_SIZE: usize = 3;
pub(crate) const DEFAULT_MIN_SIZE: usize = 1000;
pub(crate) const DEFAULT_MIN_DEPTH: f64 = 0.3;
pub(crate) const DEFAULT_INTERVAL: f64 = 0.3;
pub(crate) const DEFAULT_RAIN_INTENSITY_CM_H: f64 = 5.0;
pub(crate) const DEFAULT_TIME_STEP_H: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliGraphFormat {
    Json,
    Graphml,
    Csv,
}

impl CliGraphFormat {
    fn as_str(self) -> &'static str {
        match self {
            CliGraphFormat::Json => "json",
            CliGraphFormat::Graphml => "graphml",
            CliGraphFormat::Csv => "csv",
        }
    }

    fn infer_from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("graphml" | "xml") => Self::Graphml,
            Some("csv") => Self::Csv,
            _ => Self::Json,
        }
    }
}

/// Shared tunable CSF, PMF, SMRF, and ROR parameters exposed on ground classification,
/// DTM, and CHM subcommands.
#[derive(Args, Clone, Debug)]
pub(crate) struct GroundFilterArgs {
    /// CSF cloth resolution (particle spacing in CRS units, default 1.0)
    #[arg(long)]
    cloth_resolution: Option<f64>,
    /// CSF cloth rigidness (1 = steep/high relief, 2 = relief, 3 = flat; default 3)
    #[arg(long)]
    rigidness: Option<usize>,
    /// CSF ground classification distance threshold from cloth in CRS vertical units (default 0.5)
    #[arg(long)]
    class_threshold: Option<f64>,
    /// CSF steep-slope post-processing smoothing (use --slope-smooth or --slope-smooth=false; default true)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    slope_smooth: Option<bool>,
    /// PMF maximum window size in CRS units (default 33.0)
    #[arg(long)]
    pmf_max_window: Option<f64>,
    /// PMF terrain slope parameter (default 1.0)
    #[arg(long)]
    pmf_slope: Option<f64>,
    /// PMF initial elevation distance threshold (default 0.15)
    #[arg(long)]
    pmf_initial_distance: Option<f64>,
    /// PMF maximum elevation distance threshold (default 2.5)
    #[arg(long)]
    pmf_max_distance: Option<f64>,
    /// SMRF grid cell size in CRS units (default 1.0)
    #[arg(long)]
    smrf_cell_size: Option<f64>,
    /// SMRF terrain slope threshold (rise over run, default 0.15)
    #[arg(long)]
    smrf_slope: Option<f64>,
    /// SMRF maximum window size in CRS units (default 18 * cell_size)
    #[arg(long)]
    smrf_window: Option<f64>,
    /// SMRF elevation threshold in CRS vertical units (default 0.5)
    #[arg(long)]
    smrf_threshold: Option<f64>,
    /// SMRF elevation scalar multiplier (default 1.25)
    #[arg(long)]
    smrf_scalar: Option<f64>,
    /// Optional Radius Outlier Removal (ROR) 3D search radius applied before ground classification
    #[arg(long)]
    ror_radius: Option<f64>,
    /// Minimum neighbor count within --ror-radius for ROR (default 2)
    #[arg(long, default_value_t = 2)]
    ror_min_neighbors: usize,
    /// Optional Statistical Outlier Removal (SOR) neighbor count mean_k applied before ground classification
    #[arg(long)]
    sor_k: Option<usize>,
    /// Standard-deviation multiplier for SOR when --sor-k is set (default 2.0)
    #[arg(long, default_value_t = 2.0)]
    sor_sigma: f64,
}

impl Default for GroundFilterArgs {
    fn default() -> Self {
        Self {
            cloth_resolution: None,
            rigidness: None,
            class_threshold: None,
            slope_smooth: None,
            pmf_max_window: None,
            pmf_slope: None,
            pmf_initial_distance: None,
            pmf_max_distance: None,
            smrf_cell_size: None,
            smrf_slope: None,
            smrf_window: None,
            smrf_threshold: None,
            smrf_scalar: None,
            ror_radius: None,
            ror_min_neighbors: 2,
            sor_k: None,
            sor_sigma: 2.0,
        }
    }
}

impl GroundFilterArgs {
    fn build_csf(&self, ground_class: u8) -> CsfOptions {
        let mut csf = CsfOptions {
            ground_class,
            ..Default::default()
        };
        if let Some(v) = self.cloth_resolution {
            csf.resolution = v;
        }
        if let Some(v) = self.rigidness {
            csf.rigidness = v;
        }
        if let Some(v) = self.class_threshold {
            csf.threshold = v;
        }
        if let Some(v) = self.slope_smooth {
            csf.smooth = v;
        }
        csf
    }

    fn build_pmf(&self, ground_class: u8) -> PmfOptions {
        let mut pmf = PmfOptions {
            ground_class,
            ..Default::default()
        };
        if let Some(v) = self.pmf_max_window {
            pmf.max_window = v;
        }
        if let Some(v) = self.pmf_slope {
            pmf.slope = v;
        }
        if let Some(v) = self.pmf_initial_distance {
            pmf.initial_distance = v;
        }
        if let Some(v) = self.pmf_max_distance {
            pmf.max_distance = v;
        }
        pmf
    }

    fn build_smrf(&self, ground_class: u8) -> SmrfOptions {
        let mut smrf = SmrfOptions {
            ground_class,
            ..Default::default()
        };
        if let Some(v) = self.smrf_cell_size {
            smrf.cell = v;
        }
        if let Some(v) = self.smrf_slope {
            smrf.slope = v;
        }
        if let Some(v) = self.smrf_window {
            smrf.window = Some(v);
        }
        if let Some(v) = self.smrf_threshold {
            smrf.threshold = v;
        }
        if let Some(v) = self.smrf_scalar {
            smrf.scalar = v;
        }
        smrf
    }

    fn apply_to_dtm(&self, opts: &mut LidarToDtmOptions) {
        opts.csf = self.build_csf(opts.ground_class);
        opts.pmf = self.build_pmf(opts.ground_class);
        opts.smrf = self.build_smrf(opts.ground_class);
        opts.ror_radius = self.ror_radius;
        opts.ror_min_neighbors = self.ror_min_neighbors;
        opts.sor_k = self.sor_k;
        opts.sor_sigma = self.sor_sigma;
    }
}

#[derive(Args)]
pub(crate) struct LidarToDsmArgs {
    /// Input point cloud file (LAS, LAZ, COPC, PLY, E57)
    input: PathBuf,
    /// Output DSM GeoTIFF
    output: PathBuf,
    /// Output pixel resolution
    #[arg(long, default_value_t = 1.0)]
    resolution: f64,
    /// Optional search radius around each cell center
    #[arg(long)]
    radius: Option<f64>,
    /// Optional minimum Z filter
    #[arg(long, allow_hyphen_values = true)]
    min_z: Option<f64>,
    /// Optional maximum Z filter
    #[arg(long, allow_hyphen_values = true)]
    max_z: Option<f64>,
    /// Optional ASPRS classification codes to keep (comma-separated, e.g. "2" or "2,6")
    #[arg(long)]
    classification: Option<String>,
    /// Optional pulse return kinds to keep (comma-separated: first,last,intermediate,only)
    #[arg(long)]
    return_kind: Option<String>,
    /// Grid statistic (max, min, mean, idw, count, stdev)
    #[arg(long, default_value = "max")]
    stat: String,
    /// Gridding method (statistics, linear, nearest)
    #[arg(long, default_value = "statistics")]
    method: String,
    /// Gap-filling window size in cells (0 = none)
    #[arg(long, default_value_t = 0)]
    window_size: usize,
    /// Compress output GeoTIFF with DEFLATE
    #[arg(short = 'c', long)]
    compress: bool,
    /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
    #[arg(long)]
    cog: bool,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct LidarToDtmArgs {
    /// Input point cloud file (LAS, LAZ, COPC, PLY, E57)
    input: PathBuf,
    /// Output DTM GeoTIFF
    output: PathBuf,
    /// Ground classification method (preclassified, csf, pmf, smrf)
    #[arg(long, value_enum, default_value_t = CliGroundMethod::Csf)]
    ground_method: CliGroundMethod,
    /// ASPRS ground class code (default 2)
    #[arg(long, default_value_t = 2)]
    ground_class: u8,
    /// Output pixel resolution
    #[arg(long, default_value_t = 1.0)]
    resolution: f64,
    /// Optional search radius around each cell center
    #[arg(long)]
    radius: Option<f64>,
    /// Gridding method (linear, statistics, nearest)
    #[arg(long, default_value = "linear")]
    method: String,
    /// Grid statistic when --method=statistics (idw, min, mean, max, count, stdev)
    #[arg(long, default_value = "idw")]
    stat: String,
    /// Gap-filling window size in cells
    #[arg(long, default_value_t = 5)]
    window_size: usize,
    /// Strip ASPRS low/high noise outliers via ELM before ground selection
    #[arg(long)]
    remove_outliers: bool,
    /// ELM cell size in CRS horizontal units when --remove-outliers is set
    #[arg(long, default_value_t = 10.0)]
    outlier_cell: f64,
    /// ELM elevation drop threshold in CRS vertical units when --remove-outliers is set
    #[arg(long, default_value_t = 1.0)]
    outlier_threshold: f64,
    /// Compress output GeoTIFF with DEFLATE
    #[arg(short = 'c', long)]
    compress: bool,
    /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
    #[arg(long)]
    cog: bool,
    /// Process large point clouds in overlapping spatial tiles streaming row strips to GeoTIFF
    #[arg(long)]
    tiled: bool,
    /// Core tile size in CRS horizontal units when --tiled is set (default 500.0)
    #[arg(long, default_value_t = 500.0)]
    tile_size: f64,
    /// Overlap halo around each tile in CRS horizontal units when --tiled is set (default 25.0)
    #[arg(long, default_value_t = 25.0)]
    overlap: f64,
    #[command(flatten)]
    ground_filter: GroundFilterArgs,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct LidarToChmArgs {
    /// Input point cloud file (LAS, LAZ, COPC, PLY, E57)
    input: PathBuf,
    /// Output CHM GeoTIFF
    output: PathBuf,
    /// Ground classification method (preclassified, csf, pmf, smrf)
    #[arg(long, value_enum, default_value_t = CliGroundMethod::Csf)]
    ground_method: CliGroundMethod,
    /// ASPRS ground class code (default 2)
    #[arg(long, default_value_t = 2)]
    ground_class: u8,
    /// Output pixel resolution
    #[arg(long, default_value_t = 1.0)]
    resolution: f64,
    /// Optional search radius around each cell center
    #[arg(long)]
    radius: Option<f64>,
    /// Gap-filling window size in cells
    #[arg(long, default_value_t = 5)]
    window_size: usize,
    /// Strip ASPRS low/high noise outliers via ELM before ground selection
    #[arg(long)]
    remove_outliers: bool,
    /// ELM cell size in CRS horizontal units when --remove-outliers is set
    #[arg(long, default_value_t = 10.0)]
    outlier_cell: f64,
    /// ELM elevation drop threshold in CRS vertical units when --remove-outliers is set
    #[arg(long, default_value_t = 1.0)]
    outlier_threshold: f64,
    /// Use Khosravipour et al. (2014) pit-free multi-threshold Delaunay TIN CHM algorithm
    #[arg(long, conflicts_with = "tiled")]
    pit_free: bool,
    /// Comma-separated height-above-ground thresholds for --pit-free (default "0,2,5,10,15")
    #[arg(long, requires = "pit_free")]
    height_thresholds: Option<String>,
    /// Maximum 2D TIN triangle edge length for --pit-free partial canopy surfaces (default 3 * resolution)
    #[arg(long, requires = "pit_free")]
    max_triangle_edge: Option<f64>,
    /// Compress output GeoTIFF with DEFLATE
    #[arg(short = 'c', long)]
    compress: bool,
    /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
    #[arg(long)]
    cog: bool,
    /// Process large point clouds in overlapping spatial tiles streaming row strips to GeoTIFF
    #[arg(long, conflicts_with = "pit_free")]
    tiled: bool,
    /// Core tile size in CRS horizontal units when --tiled is set (default 500.0)
    #[arg(long, default_value_t = 500.0)]
    tile_size: f64,
    /// Overlap halo around each tile in CRS horizontal units when --tiled is set (default 25.0)
    #[arg(long, default_value_t = 25.0)]
    overlap: f64,
    #[command(flatten)]
    ground_filter: GroundFilterArgs,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct PipelineArgs {
    /// Input raw DEM raster (may be omitted when provided in --config)
    #[arg(required_unless_present = "config")]
    input: Option<PathBuf>,
    /// Output directory (may be omitted when provided in --config)
    #[arg(required_unless_present = "config")]
    out_dir: Option<PathBuf>,
    /// Optional TOML or JSON pipeline configuration file (CLI flags override config values; relative paths inside config files resolve against the current working directory)
    #[arg(long)]
    config: Option<PathBuf>,
    /// Median filter kernel size (1 = skip filtering; default 3)
    #[arg(short = 'k', long)]
    kernel: Option<usize>,
    /// Minimum depression size in pixels (default 1000)
    #[arg(short = 'm', long)]
    min_size: Option<usize>,
    /// Minimum depression depth (default 0.3)
    #[arg(short = 'd', long)]
    min_depth: Option<f64>,
    /// Vertical level-set slicing interval (default 0.3)
    #[arg(short = 'i', long)]
    interval: Option<f64>,
    /// Depression delineation algorithm (level-set or merge-tree; default level-set)
    #[arg(long, value_enum)]
    delineation_method: Option<CliDelineationMethod>,
    /// Rainfall intensity in cm/h (default 5.0)
    #[arg(long)]
    rain_intensity: Option<f64>,
    /// Total rainfall duration in hours (defaults to 24.0 when --scs-type2-mm is set, else 50.0)
    #[arg(long)]
    duration: Option<f64>,
    /// Simulation time step in hours (default 1.0)
    #[arg(long)]
    time_step: Option<f64>,
    /// Optional breaching mode (complete, selective, constrained; enables Lindsay 2016 pre-conditioning)
    #[arg(long, value_enum)]
    breach_mode: Option<CliBreachMode>,
    /// Optional selective breaching maximum depth (enables Lindsay 2016 pre-conditioning; pass 0 for unlimited)
    #[arg(long)]
    breach_max_depth: Option<f64>,
    /// Optional selective breaching maximum path length in cells (defaults to 50 when --breach-max-depth is set; pass 0 for unlimited)
    #[arg(long)]
    breach_max_length: Option<u32>,
    /// Fill remaining unbreached depressions after selective/constrained breaching (supports =true/=false to override --config)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    breach_fill_remaining: Option<bool>,
    /// Optional culvert vector (.gpkg, .geojson, .shp) to burn before sink extraction
    #[arg(long)]
    culverts: Option<PathBuf>,
    /// Optional spatially variable runoff-coefficient raster (GeoTIFF, values 0..=1)
    #[arg(long, conflicts_with_all = ["curve_number", "cn"])]
    runoff_coeff: Option<PathBuf>,
    /// Optional NRCS Curve Number (0..=100) raster (GeoTIFF) converted to runoff coefficient via TR-55
    #[arg(long, conflicts_with_all = ["runoff_coeff", "cn"])]
    curve_number: Option<PathBuf>,
    /// Optional uniform NRCS Curve Number in (0, 100] converted to runoff coefficient via TR-55
    #[arg(long, conflicts_with_all = ["runoff_coeff", "curve_number"])]
    cn: Option<f64>,
    /// Optional spatially variable infiltration loss raster (GeoTIFF, cm/h)
    #[arg(long)]
    infiltration: Option<PathBuf>,
    /// Optional antecedent water depth raster (GeoTIFF)
    #[arg(long)]
    antecedent_depth: Option<PathBuf>,
    /// Optional SCS Type II design storm total precipitation in mm (overrides constant rainfall)
    #[arg(long, conflicts_with = "hyetograph_csv")]
    scs_type2_mm: Option<f64>,
    /// Optional custom hyetograph CSV file (`dt_h,intensity_cm_h` columns; mutually exclusive with --scs-type2-mm)
    #[arg(long, conflicts_with = "scs_type2_mm")]
    hyetograph_csv: Option<PathBuf>,
    /// Hydrologic routing mode (static = independent level-set timing, fsm = dynamic Fill-Spill-Merge cascade mass-balance; default static)
    #[arg(long, value_enum)]
    routing: Option<CliRoutingMode>,
    /// Optional Green-Ampt saturated hydraulic conductivity K_s (cm/h; requires --routing fsm and --green-ampt-psi/--green-ampt-dtheta)
    #[arg(long)]
    green_ampt_ks: Option<f64>,
    /// Optional Green-Ampt capillary suction head psi (cm; requires --green-ampt-ks and --green-ampt-dtheta)
    #[arg(long)]
    green_ampt_psi: Option<f64>,
    /// Optional Green-Ampt initial moisture deficit delta_theta in (0, 1] (requires --green-ampt-ks and --green-ampt-psi)
    #[arg(long)]
    green_ampt_dtheta: Option<f64>,
    /// Optional directory to write FSM flood-hazard rasters (max_depth.tif, wse.tif, duration_h.tif; requires --routing fsm)
    #[arg(long)]
    hazard_dir: Option<PathBuf>,
    /// Optional post-storm evapotranspiration rate (cm/h) to simulate FSM recession (requires --routing fsm)
    #[arg(long)]
    recession_et_cm_h: Option<f64>,
    /// Optional post-storm seepage rate (cm/h) to simulate FSM recession (requires --routing fsm)
    #[arg(long)]
    recession_seepage_cm_h: Option<f64>,
    /// Maximum post-storm recession duration in hours (default 168.0 when recession is enabled)
    #[arg(long)]
    recession_max_h: Option<f64>,
    /// Optional mean overland/channel travel time in hours for Nash-cascade FSM hydrograph attenuation (requires --routing fsm)
    #[arg(long)]
    attenuate_travel_time_h: Option<f64>,
    /// Output sampling interval in hours for attenuated FSM hydrograph (default 0.25)
    #[arg(long)]
    attenuate_dt_h: Option<f64>,
    /// Number of equal linear reservoirs in series for FSM hydrograph attenuation (default 2)
    #[arg(long)]
    attenuate_reservoirs: Option<usize>,
    /// Optional stream network vector (.gpkg, .geojson, .shp) for distance-to-stream graph metrics
    #[arg(long)]
    streams: Option<PathBuf>,
    /// Load DEM as f32 (halves peak RAM on large rasters; supports =true/=false to override --config)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    use_f32: Option<bool>,
    /// Skip writing output GeoTIFF rasters (keep CSV, GeoPackage, and graph outputs; supports =true/=false to override --config)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    no_rasters: Option<bool>,
    /// Skip writing output GeoPackage vectors (supports =true/=false to override --config)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    no_vectors: Option<bool>,
    /// Skip writing rating curves and connectivity graph (supports =true/=false to override --config)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    no_graph: Option<bool>,
    /// Compress output GeoTIFFs with DEFLATE (supports =true/=false to override --config)
    #[arg(short = 'c', long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    compress: Option<bool>,
    /// Validate configuration and path collisions and print the planned outputs without running or writing files
    #[arg(long)]
    dry_run: bool,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct TiledDepressionsArgs {
    /// Input DEM raster
    input: PathBuf,
    /// Output directory
    out_dir: PathBuf,
    /// Core tile width/height in pixels
    #[arg(long, default_value_t = 2048)]
    tile_size: usize,
    /// Overlap halo around each tile in pixels
    #[arg(long, default_value_t = 128)]
    overlap: usize,
    /// Median filter kernel size (1 = skip)
    #[arg(short = 'k', long, default_value_t = 3)]
    kernel: usize,
    /// Minimum depression size in pixels
    #[arg(short = 'm', long, default_value_t = 1000)]
    min_size: usize,
    /// Minimum depression depth
    #[arg(short = 'd', long, default_value_t = 0.3)]
    min_depth: f64,
    /// Vertical level-set slicing interval
    #[arg(short = 'i', long, default_value_t = 0.3)]
    interval: f64,
    /// Connectivity topology for per-tile depression filling (d8 or d4)
    #[arg(short = 't', long, value_enum, default_value_t = CliTopology::D8)]
    topology: CliTopology,
    /// Depression delineation algorithm per tile (level-set or merge-tree)
    #[arg(long, value_enum, default_value_t = CliDelineationMethod::LevelSet)]
    delineation_method: CliDelineationMethod,
    /// Write stitched full-DEM GeoTIFF outputs (depression_id.tif, depression_level.tif, depth.tif)
    #[arg(long)]
    write_rasters: bool,
    /// Write stitched depressions.gpkg vector layer
    #[arg(long)]
    write_gpkg: bool,
    /// Optional per-tile depression breaching mode (complete, selective, constrained)
    #[arg(long, value_enum)]
    breach_mode: Option<CliBreachMode>,
    /// Optional maximum per-tile breach depth (enables selective breaching when set; 0 = unlimited)
    #[arg(long)]
    breach_max_depth: Option<f64>,
    /// Optional maximum per-tile breach path length in cells (0 = unlimited)
    #[arg(long)]
    breach_max_length: Option<u32>,
    /// Fill remaining unbreached depressions after per-tile selective/constrained breaching
    #[arg(long)]
    breach_fill_remaining: bool,
    /// Compress stitched GeoTIFF outputs with DEFLATE
    #[arg(short = 'c', long)]
    compress: bool,
    /// Load DEM in f64 precision on the eager/in-memory fallback path (windowed GeoTIFF/COG inputs always read one tile at a time directly into f64)
    #[arg(long, conflicts_with = "use_f32")]
    use_f64: bool,
    /// Load DEM in f32 precision on the eager/in-memory fallback path (default for non-windowed formats; windowed GeoTIFF/COG inputs read one tile at a time directly into f64)
    #[arg(long, hide = true)]
    use_f32: bool,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct ExportFramesArgs {
    /// Background DEM raster
    dem: PathBuf,
    /// Fill-time raster (fill_time.tif)
    fill_time: PathBuf,
    /// Output directory for numbered PNG frames
    out_dir: PathBuf,
    /// Number of frames to export
    #[arg(long, default_value_t = 10)]
    num_steps: usize,
    /// Time step in hours
    #[arg(long, default_value_t = 1.0)]
    time_step: f64,
    /// Optional rainfall intensity in cm/h for banner labels
    #[arg(long)]
    rain_intensity: Option<f64>,
    /// Water overlay opacity (0.0..=1.0)
    #[arg(long, default_value_t = 0.55)]
    water_alpha: f32,
    /// Optional maximum width/height in pixels
    #[arg(long)]
    max_dim: Option<usize>,
    /// Draw a metric scale bar on each frame
    #[arg(long)]
    scale_bar: bool,
    /// Draw a legend box on each frame
    #[arg(long)]
    legend: bool,
    /// Hillshade azimuth in degrees
    #[arg(long, default_value_t = 135.0)]
    azimuth: f64,
    /// Hillshade elevation angle in degrees
    #[arg(long, default_value_t = 45.0)]
    elevation: f64,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct SimulateInundationArgs {
    /// Input sink elevation raster (sink.tif)
    sink: PathBuf,
    /// Input catchment hierarchy raster (catchment_hir.tif)
    catchment: PathBuf,
    /// Output directory for flood_*.tif frames, fill_time.tif, and summary CSV
    out_dir: PathBuf,
    /// Minimum depression size in pixels
    #[arg(short = 'm', long, default_value_t = 1000)]
    min_size: usize,
    /// Minimum depression depth
    #[arg(short = 'd', long, default_value_t = 0.2)]
    min_depth: f64,
    /// Vertical level-set slicing interval (positive; sliced top-down)
    #[arg(short = 'i', long, default_value_t = 0.2)]
    interval: f64,
    /// Rainfall intensity in cm/h
    #[arg(long, default_value_t = 5.0)]
    rain_intensity: f64,
    /// Total rainfall duration in hours (defaults to 24.0 when --scs-type2-mm is set, else 50.0)
    #[arg(long)]
    duration: Option<f64>,
    /// Simulation time step in hours
    #[arg(long, default_value_t = 1.0)]
    time_step: f64,
    /// Hydrologic routing mode (static = independent level-set timing, fsm = dynamic Fill-Spill-Merge cascade mass-balance)
    #[arg(long, value_enum, default_value_t = CliRoutingMode::Static)]
    routing: CliRoutingMode,
    /// Required when --routing fsm; refined DEM raster (e.g. dem.tif) used to compute D8 catchments and overland routing
    #[arg(long)]
    dem: Option<PathBuf>,
    /// Optional SCS Type II design storm total precipitation in mm (overrides constant rainfall)
    #[arg(long, conflicts_with = "hyetograph_csv")]
    scs_type2_mm: Option<f64>,
    /// Optional custom hyetograph CSV file (`dt_h,intensity_cm_h` columns; mutually exclusive with --scs-type2-mm)
    #[arg(long, conflicts_with = "scs_type2_mm")]
    hyetograph_csv: Option<PathBuf>,
    /// Optional runoff coefficient scalar (0..=1) or aligned GeoTIFF raster path
    #[arg(long)]
    runoff_coeff: Option<String>,
    /// Optional vertical infiltration loss rate scalar (cm/h, >= 0) or aligned GeoTIFF raster path
    #[arg(long)]
    infiltration: Option<String>,
    /// Optional antecedent ponded water depth scalar (>= 0) or aligned GeoTIFF raster path
    #[arg(long)]
    antecedent_depth: Option<String>,
    /// Compress output GeoTIFFs with DEFLATE
    #[arg(short = 'c', long)]
    compress: bool,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct AnimateInundationArgs {
    /// Background DEM raster (e.g. dem.tif)
    dem: PathBuf,
    /// Directory containing flood_*.tif rasters from simulate-inundation
    flood_dir: PathBuf,
    /// Output animated GIF path (e.g. inundation.gif)
    output: PathBuf,
    /// Delay between frames in milliseconds
    #[arg(long, default_value_t = 200)]
    delay_ms: u16,
    /// Play only rising water (disable rising-then-falling ping-pong playback)
    #[arg(long)]
    no_ping_pong: bool,
    /// Number of GIF loops (0 = infinite)
    #[arg(long, default_value_t = 0)]
    loops: u16,
    /// Water overlay opacity (0.0..=1.0)
    #[arg(long, default_value_t = 0.55)]
    water_alpha: f32,
    /// Optional maximum width/height in pixels for downscaling large DEMs
    #[arg(long)]
    max_dim: Option<usize>,
    /// Optional time step in hours for frame labels
    #[arg(long, default_value_t = 1.0)]
    time_step: f64,
    /// Optional rainfall intensity in cm/h for the banner title
    #[arg(long)]
    rain_intensity: Option<f64>,
    /// Hillshade azimuth in degrees
    #[arg(long, default_value_t = 135.0)]
    azimuth: f64,
    /// Hillshade elevation angle in degrees
    #[arg(long, default_value_t = 45.0)]
    elevation: f64,
    /// Draw a metric scale bar on each frame
    #[arg(long)]
    scale_bar: bool,
    /// Draw a legend box on each frame
    #[arg(long)]
    legend: bool,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[cfg(feature = "download")]
#[derive(Args)]
pub(crate) struct DownloadArgs {
    /// Output directory for downloaded federal datasets and manifest.json
    #[arg(short = 'o', long)]
    out_dir: PathBuf,
    /// WGS 84 bounding box as 'min_lon,min_lat,max_lon,max_lat'
    #[arg(long, allow_hyphen_values = true, conflicts_with_all = ["huc", "region"])]
    bbox: Option<String>,
    /// USGS WBD Hydrologic Unit Code (2, 4, 6, 8, 10, or 12 digits, e.g. 10160002)
    #[arg(long, conflicts_with_all = ["bbox", "region"])]
    huc: Option<String>,
    /// Local polygon vector file (.geojson, .gpkg, .shp) defining the region of interest
    #[arg(long, conflicts_with_all = ["bbox", "huc"])]
    region: Option<PathBuf>,
    /// Comma-separated datasets to download ('all' or subset of wbd,dem,nhd,nwi,roads,culverts,noaa)
    #[arg(long, default_value = "all")]
    datasets: String,
    /// USGS 3DEP product to download (1m, 10m, 30m, lpc)
    #[arg(long, default_value = "1m")]
    dem_product: String,
    /// USGS WBD hierarchy level (2, 4, 6, 8, 10, or 12)
    #[arg(long, default_value = "12")]
    wbd_level: String,
    /// Optional shared cache directory for 3DEP tiles
    #[arg(long)]
    tile_cache: Option<PathBuf>,
    /// Keep all overlapping 3DEP tile vintages instead of deduplicating to newest publicationDate
    #[arg(long)]
    no_deduplicate: bool,
    /// Skip mosaicking downloaded 3DEP GeoTIFF tiles into dem.tif
    #[arg(long)]
    no_mosaic: bool,
    /// Skip clipping downloaded DEM/vectors to the HUC or vector region boundary
    #[arg(long)]
    no_clip: bool,
    /// Culvert synthesis half-length along stream flowlines in meters
    #[arg(long, default_value_t = 25.0)]
    culvert_half_length: f64,
    /// Culvert synthesis snapping distance in meters
    #[arg(long, default_value_t = 15.0)]
    culvert_snap_distance: f64,
    /// Maximum TNM product records to scan across paginated pages (default 1000)
    #[arg(long)]
    max_products: Option<usize>,
    /// Comma-separated USGS National Transportation MapServer layer IDs (default "29,30,31,32,33,38")
    #[arg(long)]
    transportation_layers: Option<String>,
    /// Per-request HTTP timeout in seconds (default 120)
    #[arg(long)]
    timeout_secs: Option<u64>,
    /// Maximum retry attempts for transient network or 5xx errors (default 4)
    #[arg(long)]
    max_retries: Option<usize>,
    /// ArcGIS ObjectID chunk size for paginated vector downloads (default 250)
    #[arg(long)]
    oid_chunk_size: Option<usize>,
    /// Re-download files even if they already exist locally
    #[arg(long)]
    overwrite: bool,
    /// Query matching USGS 3DEP tiles without downloading data
    #[arg(long)]
    dry_run: bool,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct PreviewArgs {
    /// Input DEM or DSM raster
    dem: PathBuf,
    /// Output PNG file path (in MCP mode, omit -o to return the PNG directly as inline image content)
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    /// Optional fill-time raster (fill_time.tif) to overlay inundation at --hour
    #[arg(long, conflicts_with = "depth")]
    fill_time: Option<PathBuf>,
    /// Inundation snapshot time in hours when --fill-time is set; shows cells first inundated by
    /// this time (defaults to max finite fill time, which can exceed the storm duration because
    /// constant-rain fill_time.tif assumes sustained rainfall; pass the storm duration to stop
    /// at storm end)
    #[arg(long, requires = "fill_time")]
    hour: Option<f64>,
    /// Optional depression depth raster (depth.tif or sink.tif) to overlay positive-depth basins
    #[arg(long, conflicts_with = "fill_time")]
    depth: Option<PathBuf>,
    /// Maximum output width/height in pixels (0 = native resolution)
    #[arg(long, default_value_t = 1024)]
    max_dim: usize,
    /// Overlay opacity (0.0..=1.0)
    #[arg(long, default_value_t = 0.55)]
    water_alpha: f32,
    /// Draw a metric scale bar on the preview
    #[arg(long)]
    scale_bar: bool,
    /// Draw a color legend box on the preview (when an overlay is shown)
    #[arg(long)]
    legend: bool,
    /// Hillshade azimuth in degrees
    #[arg(long, default_value_t = 135.0)]
    azimuth: f64,
    /// Hillshade elevation angle in degrees
    #[arg(long, default_value_t = 45.0)]
    elevation: f64,
    /// Print summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct ConnectivityGraphArgs {
    /// Input DEM raster
    input: PathBuf,
    /// Optional output file path (.json, .graphml, or .csv; prints to stdout if omitted)
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    /// Output graph serialization format (json, graphml, csv; inferred from -o extension when omitted)
    #[arg(long, value_enum)]
    format: Option<CliGraphFormat>,
    /// Median filter kernel size (1 = skip filtering)
    #[arg(short = 'k', long, default_value_t = 3)]
    kernel: usize,
    /// Minimum depression size in pixels
    #[arg(short = 'm', long, default_value_t = 1000)]
    min_size: usize,
    /// Minimum depression depth
    #[arg(short = 'd', long, default_value_t = 0.3)]
    min_depth: f64,
    /// Vertical level-set slicing interval
    #[arg(short = 'i', long, default_value_t = 0.3)]
    interval: f64,
    /// Depression delineation algorithm (level-set or merge-tree)
    #[arg(long, value_enum, default_value_t = CliDelineationMethod::LevelSet)]
    delineation_method: CliDelineationMethod,
    /// Rainfall intensity in cm/h
    #[arg(long, default_value_t = 5.0)]
    rain_intensity: f64,
    /// Total rainfall duration in hours
    #[arg(long, default_value_t = 50.0)]
    duration: f64,
    /// Simulation time step in hours
    #[arg(long, default_value_t = 1.0)]
    time_step: f64,
    /// Hydrologic routing mode (static or fsm)
    #[arg(long, value_enum, default_value_t = CliRoutingMode::Static)]
    routing: CliRoutingMode,
    /// Optional stream network vector (.gpkg, .geojson, .shp) for distance-to-stream edge metrics
    #[arg(long)]
    streams: Option<PathBuf>,
    /// Print graph (or summary when -o is provided) as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub(crate) struct ClassifyArtifactsArgs {
    /// Input DEM raster
    pub(crate) input: PathBuf,
    /// Optional output CSV file for embankment artifact candidates
    #[arg(long)]
    pub(crate) out_csv: Option<PathBuf>,
    /// Optional output JSON file for embankment artifact candidates
    #[arg(long)]
    pub(crate) out_json: Option<PathBuf>,
    /// Median filter kernel size (1 = skip filtering)
    #[arg(short = 'k', long, default_value_t = 3)]
    pub(crate) kernel: usize,
    /// Minimum depression size in pixels
    #[arg(short = 'm', long, default_value_t = 1000)]
    pub(crate) min_size: usize,
    /// Minimum depression depth
    #[arg(short = 'd', long, default_value_t = 0.3)]
    pub(crate) min_depth: f64,
    /// Vertical level-set slicing interval (ignored with --delineation-method merge-tree)
    #[arg(short = 'i', long, default_value_t = 0.3)]
    pub(crate) interval: f64,
    /// Depression delineation algorithm (level-set or merge-tree)
    #[arg(long, value_enum, default_value_t = CliDelineationMethod::MergeTree)]
    pub(crate) delineation_method: CliDelineationMethod,
    /// Maximum search distance across a suspected road/embankment barrier in meters
    #[arg(long, default_value_t = 60.0)]
    pub(crate) max_barrier_width: f64,
    /// Minimum elevation drop below spill rim on the far side of the barrier
    #[arg(long, default_value_t = 0.05)]
    pub(crate) min_exit_drop: f64,
    /// Composite score threshold in [0.0, 1.0] for flagging likely artifacts
    #[arg(long, default_value_t = 0.55)]
    pub(crate) score_threshold: f64,
    /// Evaluate all hierarchy levels instead of only leaf (level 1) depressions
    #[arg(long)]
    pub(crate) all_levels: bool,
    /// Print candidates and summary as JSON
    #[arg(long)]
    pub(crate) json: bool,
}

#[cfg(feature = "download")]
#[derive(Args)]
pub(crate) struct StreamLidarArgs {
    /// Remote public HTTPS COPC (.copc.laz) or Entwine Point Tile (ept.json) URL
    pub(crate) source_url: String,
    /// Output point cloud file (.laz, .las, .copc.laz, .ply, .e57)
    pub(crate) output: PathBuf,
    /// Optional WGS 84 bounding box filter (min_lon,min_lat,max_lon,max_lat)
    #[arg(long, allow_hyphen_values = true, value_name = "MINX,MINY,MAXX,MAXY")]
    pub(crate) bbox_wgs84: Option<String>,
    /// Optional native-CRS bounding box filter (min_x,min_y,max_x,max_y)
    #[arg(long, allow_hyphen_values = true, value_name = "MINX,MINY,MAXX,MAXY")]
    pub(crate) bbox_native: Option<String>,
    /// Optional comma-separated ASPRS classification codes to keep (e.g. 2,6)
    #[arg(long)]
    pub(crate) classifications: Option<String>,
    /// Optional comma-separated return kinds to keep (first,last,only,intermediate)
    #[arg(long)]
    pub(crate) return_kinds: Option<String>,
    /// Maximum octree hierarchy depth to stream
    #[arg(long)]
    pub(crate) max_level: Option<u32>,
    /// Target minimum point spacing in dataset units
    #[arg(long)]
    pub(crate) resolution: Option<f64>,
    /// Optional cap on total streamed points
    #[arg(long)]
    pub(crate) max_points: Option<usize>,
    /// Print summary as JSON
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    /// Apply a moving-window mean filter to a DEM
    MeanFilter {
        /// Input DEM raster
        input: PathBuf,
        /// Output raster
        output: PathBuf,
        /// Square kernel size in pixels
        #[arg(short = 'k', long, default_value_t = 3)]
        kernel_size: usize,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Apply a moving-window median filter to a DEM
    MedianFilter {
        /// Input DEM raster
        input: PathBuf,
        /// Output raster
        output: PathBuf,
        /// Square kernel size in pixels
        #[arg(short = 'k', long, default_value_t = 3)]
        kernel_size: usize,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Apply a 2D Gaussian smoothing filter to a DEM
    GaussianFilter {
        /// Input DEM raster
        input: PathBuf,
        /// Output raster
        output: PathBuf,
        /// Standard deviation (sigma) in pixels
        #[arg(short = 's', long, default_value_t = 1.0)]
        sigma: f64,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Apply an edge-preserving 2D bilateral filter to a DEM
    BilateralFilter {
        /// Input DEM raster
        input: PathBuf,
        /// Output filtered DEM raster
        output: PathBuf,
        /// Spatial Gaussian standard deviation in pixels
        #[arg(long, default_value_t = 1.5)]
        spatial_sigma: f64,
        /// Elevation range Gaussian standard deviation in vertical DEM units
        #[arg(long, default_value_t = 0.5)]
        range_sigma: f64,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Apply Lindsay et al. (2019) feature-preserving DEM smoothing
    FeaturePreservingSmoothing {
        /// Input DEM raster
        input: PathBuf,
        /// Output smoothed DEM raster
        output: PathBuf,
        /// Odd square filter window size in pixels
        #[arg(long, default_value_t = 11)]
        filter_size: usize,
        /// Maximum angle difference between neighboring surface normals (degrees)
        #[arg(long, default_value_t = 15.0)]
        norm_diff: f64,
        /// Number of elevation-fitting iterations
        #[arg(long, default_value_t = 3)]
        num_iter: usize,
        /// Optional maximum absolute elevation change per cell
        #[arg(long)]
        max_z_change: Option<f64>,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute Tarboton (1997) D-infinity flow direction and/or flow accumulation rasters
    Dinf {
        /// Input hydro-conditioned DEM raster
        input: PathBuf,
        /// Optional output D-infinity flow direction raster (radians in [0, 2*pi))
        #[arg(long, required_unless_present = "accumulation")]
        direction: Option<PathBuf>,
        /// Optional output D-infinity flow accumulation raster (contributing area in cells)
        #[arg(long, required_unless_present = "direction")]
        accumulation: Option<PathBuf>,
        /// Compress output GeoTIFF(s) with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute Multiple Flow Direction (MFD; Quinn 1991 / Freeman 1991) flow accumulation
    Mfd {
        /// Input hydro-conditioned DEM raster
        input: PathBuf,
        /// Output MFD flow accumulation raster
        output: PathBuf,
        /// Flow partitioning exponent (1.1 = Freeman 1991, 1.0 = Quinn 1991)
        #[arg(short = 'p', long, default_value_t = 1.1)]
        exponent: f64,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute Topographic Wetness Index (TWI = ln(a / tan(beta)))
    Twi {
        /// Input DEM raster
        input: PathBuf,
        /// Output TWI GeoTIFF
        output: PathBuf,
        /// Optional precomputed flow accumulation raster (defaults to D-infinity accumulation)
        #[arg(long)]
        flow_acc: Option<PathBuf>,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute Height Above Nearest Drainage (HAND) relative to a stream mask or D8 threshold
    Hand {
        /// Input hydro-conditioned DEM raster
        input: PathBuf,
        /// Output HAND GeoTIFF
        output: PathBuf,
        /// Optional binary stream mask raster (> 0 = stream cell; overrides --stream-threshold)
        #[arg(long, conflicts_with = "stream_threshold")]
        stream_mask: Option<PathBuf>,
        /// D8 flow accumulation threshold in cells for stream extraction (default 100.0)
        #[arg(long, conflicts_with = "stream_mask")]
        stream_threshold: Option<f64>,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Burn stream polylines into a DEM with optional AGREE-style smooth buffer
    BurnStreams {
        /// Input DEM raster
        input: PathBuf,
        /// Input stream polyline vector (.geojson, .gpkg, .shp)
        streams: PathBuf,
        /// Output burned DEM GeoTIFF
        output: PathBuf,
        /// Sharp elevation drop applied to stream cells (vertical DEM units)
        #[arg(long, default_value_t = 1.0)]
        depth: f64,
        /// Additional half-width around the stream centerline in cells (0 = 1-cell wide)
        #[arg(long, default_value_t = 0)]
        width: usize,
        /// Optional AGREE-style smooth buffer radius in cells outside the stream channel
        #[arg(long, default_value_t = 0)]
        buffer_cells: usize,
        /// Smooth elevation drop tapering linearly across --buffer-cells
        #[arg(long, default_value_t = 0.0)]
        smooth_drop: f64,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Exact bottom-up Union-Find merge-tree nested depression delineation and continuous rating curves
    MergeTree {
        /// Input sink elevation raster (e.g., sink.tif from extract-sinks)
        input: PathBuf,
        /// Output directory for depression_id.tif, depression_level.tif, depressions_info.csv, merge_tree_nodes.json, and rating_curves.csv
        out_dir: PathBuf,
        /// Optional source or refined DEM for exact exterior root outlet finalization
        #[arg(long)]
        dem: Option<PathBuf>,
        /// Indicate --dem is already pit-refined (skips redundant Priority-Flood pass)
        #[arg(long, requires = "dem")]
        dem_is_refined: bool,
        /// Minimum number of pixels for a depression branch
        #[arg(short = 'm', long, default_value_t = 1000)]
        min_size: usize,
        /// Minimum vertical relief for a depression branch
        #[arg(short = 'd', long, default_value_t = 0.3)]
        min_depth: f64,
        /// Grid connectivity topology (d8 or d4)
        #[arg(short = 't', long, value_enum, default_value_t = CliTopology::D8)]
        topology: CliTopology,
        /// Optional cap on emitted rating-curve breakpoints per node (0 disables rating_curves.csv)
        #[arg(long)]
        max_rating_curve_points: Option<usize>,
        /// Compress output GeoTIFFs with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Extract surface depressions (sinks) and generate a refined DEM
    ExtractSinks {
        /// Input DEM raster
        input: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Minimum number of pixels for a depression
        #[arg(short = 'm', long, default_value_t = 1000)]
        min_size: usize,
        /// Optional pre-filled DEM raster
        #[arg(long)]
        filled_dem: Option<PathBuf>,
        /// Connectivity topology for depression filling (d8 or d4)
        #[arg(short = 't', long, value_enum, default_value_t = CliTopology::D8)]
        topology: CliTopology,
        /// Remove intermediate files and keep only the joined GeoPackage
        #[arg(long)]
        drop_intermediates: bool,
        /// Compress output GeoTIFFs with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Delineate nested surface depression hierarchy using the level-set method (Wu et al. 2019)
    DelineateDepressions {
        /// Input sink raster (e.g., sink.tif produced by extract-sinks)
        in_sink: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Minimum number of pixels for a depression
        #[arg(short = 'm', long, default_value_t = 1000)]
        min_size: usize,
        /// Minimum depth of a depression
        #[arg(short = 'd', long, default_value_t = 0.3)]
        min_depth: f64,
        /// Vertical slicing interval (positive; sliced top-down)
        #[arg(short = 'i', long, default_value_t = 0.3)]
        interval: f64,
        /// Export individual shapefiles per hierarchy level under shp-level/
        #[arg(long)]
        level_shp: bool,
        /// Also export combined level GeoTIFFs when --level-shp is set
        #[arg(long, requires = "level_shp")]
        comb_tif: bool,
        /// Also export a unified multi-level GeoPackage (depressions.gpkg) with full attribute names
        #[arg(long)]
        gpkg: bool,
        /// Compress output GeoTIFFs with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Delineate nested hierarchy of elevated features (mounts / peaks / canopies)
    DelineateMounts {
        /// Input DEM or DSM raster
        input: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Minimum number of pixels for a mount
        #[arg(short = 'm', long, default_value_t = 1000)]
        min_size: usize,
        /// Minimum height of a mount
        #[arg(short = 'H', long, default_value_t = 0.3)]
        min_height: f64,
        /// Vertical slicing interval
        #[arg(short = 'i', long, default_value_t = 0.3)]
        interval: f64,
        /// Export individual shapefiles per hierarchy level
        #[arg(long)]
        level_shp: bool,
        /// Also export combined level GeoTIFFs when --level-shp is set
        #[arg(long, requires = "level_shp")]
        comb_tif: bool,
        /// Also export a unified multi-level GeoPackage with full attribute names
        #[arg(long)]
        gpkg: bool,
        /// Compress output GeoTIFFs with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Invert (flip) a DEM upside-down so elevated features become depressions
    FlipDem {
        /// Input DEM raster
        input: PathBuf,
        /// Output inverted DEM raster
        output: PathBuf,
        /// Base elevation offset added to the flipped DEM
        #[arg(long, default_value_t = 100.0, allow_hyphen_values = true)]
        delta: f64,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Polygonize a raster band into a vector file (Shapefile, GeoPackage, GeoJSON, etc.)
    Polygonize {
        /// Input raster
        input: PathBuf,
        /// Output vector file
        output: PathBuf,
        /// Output attribute field name
        #[arg(short = 'f', long, default_value = "id")]
        field_name: String,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Mosaic multiple rasters into a single GeoTIFF or COG
    Mosaic {
        /// Input raster files
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output mosaic GeoTIFF
        #[arg(short = 'o', long)]
        output: PathBuf,
        /// Resampling method (nearest, bilinear, cubic, etc.)
        #[arg(short = 'r', long, default_value = "nearest")]
        resampling: String,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
        #[arg(long)]
        cog: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Reproject a raster to a target CRS
    Reproject {
        /// Input raster
        input: PathBuf,
        /// Output raster
        output: PathBuf,
        /// Destination CRS (e.g., EPSG:4326, EPSG:5070, WKT, or PROJ)
        #[arg(long)]
        crs: String,
        /// Resampling method (nearest, bilinear, cubic, etc.)
        #[arg(short = 'r', long, default_value = "nearest")]
        resampling: String,
        /// Optional target pixel resolution
        #[arg(long)]
        resolution: Option<f64>,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
        #[arg(long)]
        cog: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Resample a raster to a target pixel resolution
    Resample {
        /// Input raster
        input: PathBuf,
        /// Output raster
        output: PathBuf,
        /// Target pixel resolution
        #[arg(long)]
        resolution: f64,
        /// Resampling method (nearest, bilinear, cubic, etc.)
        #[arg(short = 'r', long, default_value = "bilinear")]
        resampling: String,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
        #[arg(long)]
        cog: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Clip a raster by a polygon vector mask
    Clip {
        /// Input raster
        input: PathBuf,
        /// Polygon mask vector file (GeoJSON, Shapefile, GeoPackage, etc.)
        mask: PathBuf,
        /// Output clipped raster
        output: PathBuf,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Write output as a Cloud Optimized GeoTIFF (COG) with overviews
        #[arg(long)]
        cog: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Convert a raster to a Cloud Optimized GeoTIFF (COG)
    ToCog {
        /// Input raster
        input: PathBuf,
        /// Output COG file
        output: PathBuf,
        /// Compression codec (DEFLATE, LZW, ZSTD, etc.)
        #[arg(short = 'c', long, default_value = "DEFLATE")]
        compression: String,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Assign a CRS to a raster without reprojecting pixels
    AddCrs {
        /// Input raster
        input: PathBuf,
        /// CRS string or numeric EPSG code (e.g., 4326 or EPSG:5070)
        crs: String,
        /// Output raster (overwrites input in place if omitted)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Join a CSV attribute table onto a vector file
    JoinTables {
        /// Input vector file
        in_vector: PathBuf,
        /// Input CSV file
        in_csv: PathBuf,
        /// Output vector file (.gpkg, .shp, .geojson, etc.)
        out_vector: PathBuf,
        /// Join column in vector file
        #[arg(long, default_value = "id")]
        vec_col: String,
        /// Join column in CSV file
        #[arg(long, default_value = "region_id")]
        csv_col: String,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Convert a CSV file with latitude/longitude columns into a WGS 84 point vector file
    CsvToVector {
        /// Input CSV file
        in_csv: PathBuf,
        /// Output vector file (.shp, .gpkg, .geojson, etc.)
        out_vector: PathBuf,
        /// Latitude column name
        #[arg(long, default_value = "latitude")]
        latitude: String,
        /// Longitude column name
        #[arg(long, default_value = "longitude")]
        longitude: String,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Convert a LiDAR point cloud between formats (LAS, LAZ, COPC, PLY, E57)
    ConvertLidar {
        /// Input point cloud file
        input: PathBuf,
        /// Output point cloud file
        output: PathBuf,
        /// Optional LAS point data record format (0..=10)
        #[arg(long)]
        point_format: Option<u8>,
        /// Optional LAS minor version (e.g. 4 for LAS 1.4)
        #[arg(long)]
        minor_version: Option<u8>,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Classify ground points in a LiDAR point cloud using CSF, PMF, or SMRF
    ClassifyGround {
        /// Input point cloud file (LAS, LAZ, COPC, PLY, E57)
        input: PathBuf,
        /// Output classified point cloud file
        output: PathBuf,
        /// Ground classification algorithm (csf, pmf, smrf)
        #[arg(long, value_enum, default_value_t = CliClassifyGroundMethod::Csf)]
        method: CliClassifyGroundMethod,
        #[command(flatten)]
        ground_filter: Box<GroundFilterArgs>,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Grid a LiDAR point cloud into a Digital Surface Model (DSM) GeoTIFF
    LidarToDsm(Box<LidarToDsmArgs>),
    /// Generate a bare-earth Digital Terrain Model (DTM) from a LiDAR point cloud using CSF/PMF/SMRF/preclassified ground points
    LidarToDtm(Box<LidarToDtmArgs>),
    /// Generate a Canopy Height Model (CHM = DSM - DTM) from a LiDAR point cloud
    LidarToChm(Box<LidarToChmArgs>),
    /// Breach depressions using Lindsay (2016) least-cost breaching (complete, selective, or constrained)
    BreachDepressions {
        /// Input DEM raster
        input: PathBuf,
        /// Output conditioned DEM raster
        output: PathBuf,
        /// Breaching mode (complete, selective, constrained)
        #[arg(long, value_enum, default_value_t = CliBreachMode::Selective)]
        mode: CliBreachMode,
        /// Maximum breach depth in elevation units (defaults to 1.5 for selective/constrained; pass 0 for unlimited)
        #[arg(long)]
        max_depth: Option<f64>,
        /// Maximum breach path length in cells (defaults to 50 for selective/constrained; pass 0 for unlimited)
        #[arg(long)]
        max_length: Option<u32>,
        /// Fill remaining unbreached depressions after selective/constrained breaching
        #[arg(long)]
        fill_remaining: bool,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Burn polyline or point culvert vectors across road embankments into a DEM
    BurnCulverts {
        /// Input DEM raster
        input: PathBuf,
        /// Input culvert polyline or point vector (.geojson, .gpkg, .shp)
        culverts: PathBuf,
        /// Output hydro-conditioned DEM raster
        output: PathBuf,
        /// Half-width of carved culvert channel in grid cells (0 = 1-cell wide)
        #[arg(long, default_value_t = 0)]
        half_width: usize,
        /// Elevation drop below endpoint elevation (vertical DEM units)
        #[arg(long, default_value_t = 0.05)]
        depth_offset: f64,
        /// Search radius in cells around culvert point features
        #[arg(long, default_value_t = 5)]
        point_radius: usize,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run the complete in-memory hydrology pipeline from a raw DEM to vectors, rating curves, connectivity graph, and inundation rasters
    Pipeline(Box<PipelineArgs>),
    /// Delineate nested depressions across large DEMs using parallel overlapping tiles
    TiledDepressions(Box<TiledDepressionsArgs>),
    /// Export numbered PNG inundation frames with optional scale bar and legend
    ExportFrames(Box<ExportFramesArgs>),
    /// Delineate contributing catchments for extracted sinks (ports 2_Delineate_Catchment.py)
    DelineateCatchments {
        /// Partially-filled / refined DEM raster (e.g. dem.tif from extract-sinks)
        dem: PathBuf,
        /// Sink region raster (region.tif / sink.tif) or sink polygon vector (.shp / .gpkg)
        sink: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Compress output GeoTIFFs with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Delineate overland spill flow paths between sinks (ports 3_Flow_Path.py)
    DelineateFlowPaths {
        /// Fully filled DEM raster (e.g. dem_filled.tif from extract-sinks)
        dem_filled: PathBuf,
        /// Sink region raster (region.tif / sink.tif) or sink polygon vector (.shp / .gpkg)
        sink: PathBuf,
        /// Output polyline vector file (.shp, .gpkg, .geojson)
        output: PathBuf,
        /// Rainfall intensity in cm/h
        #[arg(long, default_value_t = 5.0)]
        rain_intensity: f64,
        /// Optional refined/partially-filled DEM (dem.tif); required to compute sink volume, cat_area, time_inund, and rank (otherwise left 0 / unranked)
        #[arg(long)]
        refined_dem: Option<PathBuf>,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Delineate nested catchment hierarchy across depression levels (ports 5_Catchment_Hierarchy.py)
    CatchmentHierarchy {
        /// Partially-filled / refined DEM raster (e.g. dem.tif from extract-sinks)
        dem: PathBuf,
        /// Directory containing Single_level_*.shp (or .tif) from delineate-depressions --level-shp
        level_dir: PathBuf,
        /// Output catchment hierarchy GeoTIFF (e.g. catchment_hir.tif)
        output: PathBuf,
        /// Compress output GeoTIFF with DEFLATE
        #[arg(short = 'c', long)]
        compress: bool,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Simulate surface inundation dynamics over time (ports 6_Simulate Inundation.py)
    SimulateInundation(Box<SimulateInundationArgs>),
    /// Render shaded-relief inundation animation as an animated GIF (ports 7_Play_Animation.py)
    AnimateInundation(Box<AnimateInundationArgs>),
    /// Download authoritative open U.S. federal data (USGS 3DEP DEM/LPC, WBD, NHD, Transportation, USFWS NWI, NOAA Atlas 14) for a region
    #[cfg(feature = "download")]
    Download(Box<DownloadArgs>),
    /// Fetch NOAA Atlas 14 precipitation frequency depth table (mm) for a WGS 84 latitude/longitude point
    #[cfg(feature = "download")]
    NoaaAtlas14 {
        /// Query latitude in decimal degrees (WGS 84, -90..=90)
        #[arg(long, allow_hyphen_values = true)]
        lat: f64,
        /// Query longitude in decimal degrees (WGS 84, -180..=180)
        #[arg(long, allow_hyphen_values = true)]
        lon: f64,
        /// Optional output JSON file path to save the parsed table
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Per-request HTTP timeout in seconds (default 120)
        #[arg(long)]
        timeout_secs: Option<u64>,
        /// Maximum retry attempts for transient network or 5xx errors (default 4)
        #[arg(long)]
        max_retries: Option<usize>,
        /// Re-fetch even if --output already exists with matching coordinates
        #[arg(long)]
        overwrite: bool,
        /// Print full table as JSON
        #[arg(long)]
        json: bool,
    },
    /// Synthesize deterministic road-stream culvert breach polylines by intersecting stream and road vectors
    SynthesizeCulverts {
        /// Stream flowline vector file (e.g. NHD .gpkg, .geojson, .shp)
        streams: PathBuf,
        /// Road/railway centerline vector file (e.g. USGS Transportation .gpkg, .geojson, .shp)
        roads: PathBuf,
        /// Output culvert breach polyline vector file (.gpkg or .shp)
        output: PathBuf,
        /// Half-length extracted along each stream on both sides of a crossing (meters)
        #[arg(long, default_value_t = 25.0)]
        half_length: f64,
        /// Minimum distance between distinct crossings in meters
        #[arg(long, default_value_t = 15.0)]
        snap_distance: f64,
        /// Optional target projected CRS (e.g. EPSG:26914); auto-selects local UTM if omitted for WGS 84 inputs
        #[arg(long)]
        crs: Option<String>,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Render a shaded-relief PNG preview of a DEM, optional depression depth overlay, or inundation snapshot
    Preview(Box<PreviewArgs>),
    /// Print metadata summary for a raster, vector dataset, or LiDAR point cloud
    Info {
        /// Input raster, vector, or point cloud file
        input: PathBuf,
        /// Compute per-band raster statistics (min, max, mean, stddev)
        #[arg(long)]
        stats: bool,
        /// Print metadata as JSON
        #[arg(long)]
        json: bool,
    },
    /// Convert an NRCS SCS Curve Number (scalar or GeoTIFF raster) and storm rainfall into runoff depth and runoff coefficient
    CnToRunoff {
        /// Uniform NRCS Curve Number in (0, 100]
        #[arg(
            long,
            conflicts_with = "cn_raster",
            required_unless_present = "cn_raster"
        )]
        cn: Option<f64>,
        /// Input NRCS Curve Number GeoTIFF raster
        #[arg(long, conflicts_with = "cn", requires = "output")]
        cn_raster: Option<PathBuf>,
        /// Storm precipitation depth in millimeters (alias: --rainfall-mm)
        #[arg(long = "precip-mm", visible_alias = "rainfall-mm")]
        precip_mm: f64,
        /// Initial abstraction ratio lambda (Ia = lambda * S; standard NRCS TR-55 default 0.2)
        #[arg(long, default_value_t = 0.2)]
        ia_ratio: f64,
        /// Output effective runoff-coefficient GeoTIFF path (required when --cn-raster is set)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Print summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Compute stage-area-volume rating curves for nested surface depressions
    RatingCurves {
        /// Input DEM raster (or pre-extracted sink raster when --is-sink is passed)
        input: PathBuf,
        /// Optional output CSV path (writes CSV to stdout when omitted and --json is not set)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Treat input as a pre-extracted sink elevation raster (skips smoothing and sink extraction)
        #[arg(long)]
        is_sink: bool,
        /// Median filter kernel size when input is a raw DEM (1 = skip filtering)
        #[arg(short = 'k', long, default_value_t = 3)]
        kernel: usize,
        /// Minimum depression size in pixels
        #[arg(short = 'm', long, default_value_t = 1000)]
        min_size: usize,
        /// Minimum depression depth
        #[arg(short = 'd', long, default_value_t = 0.3)]
        min_depth: f64,
        /// Vertical level-set slicing interval
        #[arg(short = 'i', long, default_value_t = 0.3)]
        interval: f64,
        /// Optional stage sampling interval for rating curves (defaults to --interval; ignored with --delineation-method merge-tree)
        #[arg(long)]
        curve_interval: Option<f64>,
        /// Connectivity topology for sink extraction (d8 or d4)
        #[arg(short = 't', long, value_enum, default_value_t = CliTopology::D8)]
        topology: CliTopology,
        /// Depression delineation algorithm (level-set or merge-tree)
        #[arg(long, value_enum, default_value_t = CliDelineationMethod::LevelSet)]
        delineation_method: CliDelineationMethod,
        /// Print rating curves (or summary when -o is provided) as JSON
        #[arg(long)]
        json: bool,
    },
    /// Build a directed depression fill-and-spill / merge connectivity graph (JSON, GraphML, or edge CSV)
    ConnectivityGraph(Box<ConnectivityGraphArgs>),
    /// Classify depressions as likely road/embankment artifacts vs natural sinks
    ClassifyArtifacts(Box<ClassifyArtifactsArgs>),
    /// Stream an Area of Interest from a remote HTTPS COPC or EPT point cloud to a local file
    #[cfg(feature = "download")]
    StreamLidar(Box<StreamLidarArgs>),
    /// Generate shell completion scripts (bash, zsh, fish, powershell, elvish)
    Completions {
        /// Target shell
        #[arg(value_enum)]
        shell: Shell,
    },
    /// Run a Model Context Protocol (MCP) server over stdin/stdout for AI agents
    Mcp {
        /// Cooperative guardrail restricting MCP tool path arguments to the given directory before invocation (repeatable; pair with OS sandboxing for kernel-level isolation)
        #[arg(long = "allow-dir", value_name = "DIR")]
        allow_dir: Vec<PathBuf>,
        /// Optional per-tool execution timeout in seconds (kills and reaps the direct tool subprocess; grandchildren of wrapper launchers are not killed)
        #[arg(long = "tool-timeout-secs", value_name = "SECONDS")]
        tool_timeout_secs: Option<f64>,
    },
}

fn dispatch(
    command: Commands,
    lidar_cmd: Option<Vec<OsString>>,
    verbosity: Verbosity,
    max_runtime_secs: Option<f64>,
) -> lidar::Result<()> {
    if let Some(secs) = max_runtime_secs {
        helpers::parse_positive_duration("--max-runtime-secs", secs)?;
    }
    let cmd_started = Instant::now();
    let emit_cmd_elapsed = !matches!(command, Commands::Mcp { .. } | Commands::Completions { .. });
    match command {
        cmd @ (Commands::MeanFilter { .. }
        | Commands::MedianFilter { .. }
        | Commands::GaussianFilter { .. }
        | Commands::BilateralFilter { .. }
        | Commands::FeaturePreservingSmoothing { .. }
        | Commands::Dinf { .. }
        | Commands::Mfd { .. }
        | Commands::Twi { .. }
        | Commands::Hand { .. }
        | Commands::BurnStreams { .. }
        | Commands::FlipDem { .. }
        | Commands::BreachDepressions { .. }
        | Commands::BurnCulverts { .. }
        | Commands::SynthesizeCulverts { .. }) => cmd_filters::run(cmd, verbosity)?,
        cmd @ (Commands::Polygonize { .. }
        | Commands::Mosaic { .. }
        | Commands::Reproject { .. }
        | Commands::Resample { .. }
        | Commands::Clip { .. }
        | Commands::ToCog { .. }
        | Commands::AddCrs { .. }
        | Commands::JoinTables { .. }
        | Commands::CsvToVector { .. }
        | Commands::Preview(..)
        | Commands::Info { .. }) => cmd_raster_ops::run(cmd, verbosity)?,
        cmd @ (Commands::ConvertLidar { .. }
        | Commands::ClassifyGround { .. }
        | Commands::LidarToDsm(..)
        | Commands::LidarToDtm(..)
        | Commands::LidarToChm(..)) => cmd_pointcloud::run(cmd, verbosity, max_runtime_secs)?,
        #[cfg(feature = "download")]
        cmd @ Commands::StreamLidar(..) => cmd_pointcloud::run(cmd, verbosity, max_runtime_secs)?,
        cmd @ (Commands::MergeTree { .. }
        | Commands::ExtractSinks { .. }
        | Commands::DelineateDepressions { .. }
        | Commands::DelineateMounts { .. }
        | Commands::ClassifyArtifacts(..)
        | Commands::Pipeline(..)
        | Commands::TiledDepressions(..)
        | Commands::ExportFrames(..)
        | Commands::DelineateCatchments { .. }
        | Commands::DelineateFlowPaths { .. }
        | Commands::CatchmentHierarchy { .. }
        | Commands::SimulateInundation(..)
        | Commands::AnimateInundation(..)
        | Commands::CnToRunoff { .. }
        | Commands::RatingCurves { .. }
        | Commands::ConnectivityGraph(..)) => cmd_hydrology::run(cmd, verbosity, max_runtime_secs)?,
        #[cfg(feature = "download")]
        cmd @ (Commands::Download(..) | Commands::NoaaAtlas14 { .. }) => {
            cmd_federal::run(cmd, verbosity)?
        }
        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            generate(shell, &mut cmd, "lidar", &mut std::io::stdout());
        }
        Commands::Mcp {
            allow_dir,
            tool_timeout_secs,
        } => {
            if std::env::var_os("LIDAR_MCP_TOOL").is_some() {
                return Err(lidar::Error::InvalidArgument(
                    "refusing to start recursive `lidar mcp` inside an MCP tool subprocess".into(),
                ));
            }
            let tool_timeout = tool_timeout_secs
                .map(|secs| helpers::parse_positive_duration("--tool-timeout-secs", secs))
                .transpose()?;
            let cmd = match lidar_cmd {
                Some(c) => c,
                None => mcp::this_binary()?,
            };
            mcp::serve_with_options(cmd, allow_dir, tool_timeout)?;
        }
    }

    if verbosity.is_verbose() && emit_cmd_elapsed {
        eprintln!(
            "[lidar] completed in {:.3}s",
            cmd_started.elapsed().as_secs_f64()
        );
    }

    Ok(())
}

/// Runs the `lidar` CLI with `args` (program name first) and returns a process exit code
/// (`0` on success, `1` on runtime error, `2` on argument usage error).
pub fn run(args: Vec<OsString>) -> i32 {
    run_as(args, None)
}

/// Runs the `lidar` CLI with `args`, using `lidar_cmd` as the command line invoked by `lidar mcp`
/// for child tool calls (e.g., `[python, "-m", "lidar_rs"]` when run from the Python package).
pub fn run_as(args: Vec<OsString>, lidar_cmd: Option<Vec<OsString>>) -> i32 {
    usage::with_clap_stack(move || run_as_inner(args, lidar_cmd))
}

fn run_as_inner(args: Vec<OsString>, lidar_cmd: Option<Vec<OsString>>) -> i32 {
    if let Some(catalog_res) = usage::requested(&args) {
        match catalog_res {
            Ok(catalog) => match serde_json::to_string_pretty(&catalog) {
                Ok(json) => {
                    println!("{json}");
                    return 0;
                }
                Err(e) => {
                    eprintln!("error: failed serializing command catalog: {e}");
                    return 1;
                }
            },
            Err(msg) => {
                eprintln!("error: {msg}");
                return 2;
            }
        }
    }
    let cli = match Cli::try_parse_from(&args) {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            return code;
        }
    };
    if cli.verbose && cli.quiet {
        eprintln!("error: --verbose and --quiet cannot be used together");
        return 2;
    }
    let verbosity = Verbosity::from_flags(cli.verbose, cli.quiet);
    match dispatch(cli.command, lidar_cmd, verbosity, cli.max_runtime_secs) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lidar::pointcloud::{PointWriteOptions, ReturnKind, write_lidar};
    use lidar::{image_to_cog, load_raster, save_raster};
    use serde_json::json;

    #[test]
    fn tiled_depressions_defaults_to_f32_and_accepts_f64_or_compat_f32() {
        usage::with_clap_stack(|| {
            let cli =
                Cli::try_parse_from(["lidar", "tiled-depressions", "dem.tif", "out"]).unwrap();
            match cli.command {
                Commands::TiledDepressions(args) => {
                    assert!(!args.use_f64);
                    assert!(!args.use_f32);
                }
                _ => panic!("expected TiledDepressions"),
            }

            let cli_compat =
                Cli::try_parse_from(["lidar", "tiled-depressions", "dem.tif", "out", "--use-f32"])
                    .unwrap();
            match cli_compat.command {
                Commands::TiledDepressions(args) => assert!(!args.use_f64),
                _ => panic!("expected TiledDepressions"),
            }

            let cli_f64 =
                Cli::try_parse_from(["lidar", "tiled-depressions", "dem.tif", "out", "--use-f64"])
                    .unwrap();
            match cli_f64.command {
                Commands::TiledDepressions(args) => assert!(args.use_f64),
                _ => panic!("expected TiledDepressions"),
            }

            assert!(
                Cli::try_parse_from([
                    "lidar",
                    "tiled-depressions",
                    "dem.tif",
                    "out",
                    "--use-f32",
                    "--use-f64",
                ])
                .is_err()
            );
        });
    }

    #[test]
    fn pipeline_breach_max_length_requires_breach_max_depth() {
        // Without --breach-max-depth or --breach-mode (and without config), dispatch rejects --breach-max-length.
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                "dem.tif".into(),
                "out".into(),
                "--breach-max-length".into(),
                "25".into(),
            ]),
            1
        );

        usage::with_clap_stack(|| {
            let cli = Cli::try_parse_from([
                "lidar",
                "pipeline",
                "dem.tif",
                "out",
                "--breach-max-depth",
                "1.5",
                "--breach-max-length",
                "0",
            ])
            .unwrap();
            match cli.command {
                Commands::Pipeline(args) => {
                    assert_eq!(args.breach_max_depth, Some(1.5));
                    assert_eq!(args.breach_max_length, Some(0));
                }
                _ => panic!("expected Pipeline"),
            }
        });
    }

    #[test]
    fn parse_u8_list_and_return_kinds_reject_empty_input() {
        assert!(parse_u8_list("").is_err());
        assert!(parse_u8_list("  ,  ").is_err());
        assert_eq!(parse_u8_list("2, 6").unwrap(), vec![2, 6]);

        assert!(parse_return_kinds("").is_err());
        assert!(parse_return_kinds(" , ").is_err());
        assert_eq!(
            parse_return_kinds("first,only").unwrap(),
            vec![ReturnKind::First, ReturnKind::Only]
        );
    }

    #[test]
    fn preview_rejects_invalid_hour_and_avoids_creating_output_dir_on_missing_dem() {
        let tmp = tempfile::tempdir().unwrap();
        let missing_dem = tmp.path().join("does_not_exist.tif");
        let nested_out_dir = tmp.path().join("nested_out");
        let out_png = nested_out_dir.join("preview.png");

        let code = run(vec![
            "lidar".into(),
            "preview".into(),
            missing_dem.as_os_str().to_os_string(),
            "-o".into(),
            out_png.as_os_str().to_os_string(),
        ]);
        assert_eq!(code, 1);
        assert!(
            !nested_out_dir.exists(),
            "preview must not create output parent directories when input DEM fails to load"
        );

        let code_bad_hour = run(vec![
            "lidar".into(),
            "preview".into(),
            missing_dem.as_os_str().to_os_string(),
            "--fill-time".into(),
            missing_dem.as_os_str().to_os_string(),
            "--hour=-1".into(),
            "-o".into(),
            out_png.as_os_str().to_os_string(),
        ]);
        assert_eq!(code_bad_hour, 1);
        assert!(!nested_out_dir.exists());
    }

    #[test]
    fn preview_renders_cog_to_valid_png_with_requested_max_dim() {
        let tmp = tempfile::tempdir().unwrap();
        let src_tif = tmp.path().join("dem_1024.tif");
        let cog_tif = tmp.path().join("dem_1024_cog.tif");
        let out_png = tmp.path().join("preview_256.png");

        let (w, h) = (1024usize, 1024usize);
        let mut data = Vec::with_capacity(w * h);
        for r in 0..h {
            for c in 0..w {
                let dx = c as f64 - 512.0;
                let dy = r as f64 - 512.0;
                data.push(100.0 + 0.02 * (dx * dx + dy * dy).sqrt());
            }
        }
        let mut dem = lidar::Array2D::from_vec(w, h, data).unwrap();
        dem.set_no_data(-9999.0);
        dem.geotransform = [500_000.0, 1.0, 0.0, 4_001_024.0, 0.0, -1.0];
        lidar::save_raster(&dem, &src_tif, None, false).unwrap();

        image_to_cog(&src_tif, &cog_tif, None).unwrap();

        let code = run(vec![
            "lidar".into(),
            "preview".into(),
            cog_tif.as_os_str().to_os_string(),
            "--max-dim".into(),
            "256".into(),
            "-o".into(),
            out_png.as_os_str().to_os_string(),
        ]);
        assert_eq!(code, 0);
        let bytes = std::fs::read(&out_png).unwrap();
        assert!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "preview output must be a valid PNG"
        );
        // PNG IHDR width/height are big-endian u32 at bytes 16..24.
        let png_w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let png_h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        assert_eq!(png_w, 256);
        assert_eq!(png_h, 256);
    }

    #[test]
    fn every_exposed_subcommand_supports_json_flag() {
        let mut count = 0usize;
        for cmd in usage::commands() {
            count += 1;
            let has_json = cmd
                .get_arguments()
                .any(|arg| arg.get_long() == Some("json"));
            assert!(
                has_json,
                "subcommand `{}` is missing `--json` flag",
                cmd.get_name()
            );
        }
        assert!(
            count >= 28,
            "expected at least 28 exposed subcommands, got {count}"
        );
    }

    #[test]
    fn parses_new_subcommands_and_upgraded_flags() {
        usage::with_clap_stack(|| {
            // classify-ground with smrf and --json
            let cli = Cli::try_parse_from([
                "lidar",
                "classify-ground",
                "in.laz",
                "out.laz",
                "--method",
                "smrf",
                "--json",
            ])
            .unwrap();
            match cli.command {
                Commands::ClassifyGround { method, json, .. } => {
                    assert_eq!(method.as_str(), "smrf");
                    assert!(json);
                }
                _ => panic!("expected ClassifyGround"),
            }

            // simulate-inundation with FSM, SCS Type II, and forcing flags
            let cli = Cli::try_parse_from([
                "lidar",
                "simulate-inundation",
                "sink.tif",
                "cat.tif",
                "out",
                "--routing",
                "fsm",
                "--scs-type2-mm",
                "100",
                "--runoff-coeff",
                "0.75",
                "--infiltration",
                "0.2",
                "--antecedent-depth",
                "0.05",
                "--json",
            ])
            .unwrap();
            match cli.command {
                Commands::SimulateInundation(args) => {
                    assert_eq!(RoutingMode::from(args.routing), RoutingMode::FillSpillMerge);
                    assert_eq!(args.scs_type2_mm, Some(100.0));
                    assert_eq!(args.runoff_coeff.as_deref(), Some("0.75"));
                    assert_eq!(args.infiltration.as_deref(), Some("0.2"));
                    assert_eq!(args.antecedent_depth.as_deref(), Some("0.05"));
                    assert_eq!(args.duration, None);
                    assert!(args.json);
                }
                _ => panic!("expected SimulateInundation"),
            }

            // pipeline with --curve-number, --breach-mode, --breach-fill-remaining
            let cli = Cli::try_parse_from([
                "lidar",
                "pipeline",
                "dem.tif",
                "out",
                "--curve-number",
                "cn.tif",
                "--breach-mode",
                "constrained",
                "--breach-fill-remaining",
            ])
            .unwrap();
            match cli.command {
                Commands::Pipeline(args) => {
                    assert_eq!(args.curve_number, Some(PathBuf::from("cn.tif")));
                    assert!(matches!(args.breach_mode, Some(CliBreachMode::Constrained)));
                    assert_eq!(args.breach_fill_remaining, Some(true));
                }
                _ => panic!("expected Pipeline"),
            }
            // --curve-number conflicts with --runoff-coeff
            assert!(
                Cli::try_parse_from([
                    "lidar",
                    "pipeline",
                    "dem.tif",
                    "out",
                    "--curve-number",
                    "cn.tif",
                    "--runoff-coeff",
                    "rc.tif",
                ])
                .is_err()
            );

            // delineate-mounts with --gpkg and --comb-tif
            let cli = Cli::try_parse_from([
                "lidar",
                "delineate-mounts",
                "dsm.tif",
                "out",
                "--level-shp",
                "--comb-tif",
                "--gpkg",
                "--json",
            ])
            .unwrap();
            match cli.command {
                Commands::DelineateMounts {
                    level_shp,
                    comb_tif,
                    gpkg,
                    json,
                    ..
                } => {
                    assert!(level_shp && comb_tif && gpkg && json);
                }
                _ => panic!("expected DelineateMounts"),
            }

            // tiled-depressions with -t d4
            let cli =
                Cli::try_parse_from(["lidar", "tiled-depressions", "dem.tif", "out", "-t", "d4"])
                    .unwrap();
            match cli.command {
                Commands::TiledDepressions(args) => {
                    assert_eq!(Topology::from(args.topology), Topology::D4);
                }
                _ => panic!("expected TiledDepressions"),
            }
        });
    }

    #[cfg(feature = "download")]
    #[test]
    fn parses_noaa_atlas14_and_download_tuning_flags() {
        usage::with_clap_stack(|| {
            let cli = Cli::try_parse_from([
                "lidar",
                "noaa-atlas14",
                "--lat",
                "47.098",
                "--lon",
                "-99.095",
                "-o",
                "noaa.json",
                "--json",
            ])
            .unwrap();
            match cli.command {
                Commands::NoaaAtlas14 {
                    lat,
                    lon,
                    output,
                    json,
                    ..
                } => {
                    assert!((lat - 47.098).abs() < 1e-9);
                    assert!((lon - (-99.095)).abs() < 1e-9);
                    assert_eq!(output, Some(PathBuf::from("noaa.json")));
                    assert!(json);
                }
                _ => panic!("expected NoaaAtlas14"),
            }

            let cli = Cli::try_parse_from([
                "lidar",
                "download",
                "-o",
                "out",
                "--bbox",
                "-99.1,47.0,-99.0,47.1",
                "--max-products",
                "50",
                "--transportation-layers",
                "29,30,38",
                "--timeout-secs",
                "45",
                "--max-retries",
                "2",
                "--oid-chunk-size",
                "100",
                "--dry-run",
                "--json",
            ])
            .unwrap();
            match cli.command {
                Commands::Download(args) => {
                    assert_eq!(args.max_products, Some(50));
                    assert_eq!(args.transportation_layers.as_deref(), Some("29,30,38"));
                    assert_eq!(args.timeout_secs, Some(45));
                    assert_eq!(args.max_retries, Some(2));
                    assert_eq!(args.oid_chunk_size, Some(100));
                }
                _ => panic!("expected Download"),
            }
        });
    }

    #[test]
    fn classify_ground_and_simulate_inundation_advanced_and_pipeline_cn_execute_cleanly() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. classify-ground (SMRF) end-to-end
        let in_las = tmp.path().join("pts.las");
        let out_las = tmp.path().join("pts_ground.las");
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut zs = Vec::new();
        let mut cls = Vec::new();
        for r in 0..12 {
            for c in 0..12 {
                xs.push(500_000.0 + c as f64);
                ys.push(4_000_000.0 + r as f64);
                zs.push(100.0);
                cls.push(1u8);
            }
        }
        xs.push(500_006.0);
        ys.push(4_000_006.0);
        zs.push(115.0);
        cls.push(1u8);
        let cloud = lidar::pointcloud::PointCloud::new(
            vec![
                lidar::pointcloud::Dimension::new("x", lidar::pointcloud::Values::F64(xs)),
                lidar::pointcloud::Dimension::new("y", lidar::pointcloud::Values::F64(ys)),
                lidar::pointcloud::Dimension::new("z", lidar::pointcloud::Values::F64(zs)),
                lidar::pointcloud::Dimension::new(
                    "classification",
                    lidar::pointcloud::Values::U8(cls),
                ),
            ],
            terrio::crs::SpatialRef::parse("EPSG:32615").unwrap(),
        );
        write_lidar(&cloud, &in_las, &PointWriteOptions::default()).unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "classify-ground".into(),
                in_las.as_os_str().to_os_string(),
                out_las.as_os_str().to_os_string(),
                "--method".into(),
                "smrf".into(),
                "--json".into(),
            ]),
            0
        );
        assert!(out_las.exists());
        // Path collision must fail.
        assert_eq!(
            run(vec![
                "lidar".into(),
                "classify-ground".into(),
                in_las.as_os_str().to_os_string(),
                in_las.as_os_str().to_os_string(),
            ]),
            1
        );

        // 2. pipeline with --curve-number and --breach-mode selective --breach-fill-remaining
        let dem_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/dem.tif");
        let dem = load_raster::<f64>(&dem_path, None).unwrap();
        let cn_path = tmp.path().join("cn.tif");
        let mut cn =
            lidar::Array2D::from_vec(dem.width(), dem.height(), vec![80.0; dem.data().len()])
                .unwrap();
        cn.copy_metadata_from(&dem);
        cn.set_no_data(-9999.0);
        save_raster(&cn, &cn_path, None, false).unwrap();

        let pipe_dir = tmp.path().join("pipe_cn");
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                dem_path.as_os_str().to_os_string(),
                pipe_dir.as_os_str().to_os_string(),
                "--curve-number".into(),
                cn_path.as_os_str().to_os_string(),
                "--breach-mode".into(),
                "selective".into(),
                "--breach-max-depth".into(),
                "0.3".into(),
                "--breach-fill-remaining".into(),
                "--scs-type2-mm".into(),
                "100".into(),
                "--duration".into(),
                "12".into(),
                "--time-step".into(),
                "4".into(),
                "--no-vectors".into(),
                "--no-graph".into(),
                "--json".into(),
            ]),
            0
        );
        assert!(pipe_dir.join("summary.json").exists());

        // 3. simulate-inundation with --routing fsm, --dem, --runoff-coeff scalar, --scs-type2-mm
        let sink_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/sink.tif");
        let sim_dir = tmp.path().join("sim_fsm");
        assert_eq!(
            run(vec![
                "lidar".into(),
                "simulate-inundation".into(),
                sink_path.as_os_str().to_os_string(),
                sink_path.as_os_str().to_os_string(),
                sim_dir.as_os_str().to_os_string(),
                "--routing".into(),
                "fsm".into(),
                "--dem".into(),
                dem_path.as_os_str().to_os_string(),
                "--runoff-coeff".into(),
                "0.75".into(),
                "--infiltration".into(),
                "0.1".into(),
                "--antecedent-depth".into(),
                "0.0".into(),
                "--scs-type2-mm".into(),
                "100".into(),
                "--duration".into(),
                "12".into(),
                "--time-step".into(),
                "4".into(),
                "--json".into(),
            ]),
            0
        );
        assert!(sim_dir.join("fill_time.tif").exists());
        assert!(sim_dir.join("fsm_basins.csv").exists());
        assert!(sim_dir.join("inundation_summary.csv").exists());

        // 4. simulate-inundation with --dem and --routing static must return an error
        let invalid_dir = tmp.path().join("sim_static_dem");
        assert_eq!(
            run(vec![
                "lidar".into(),
                "simulate-inundation".into(),
                sink_path.as_os_str().to_os_string(),
                sink_path.as_os_str().to_os_string(),
                invalid_dir.as_os_str().to_os_string(),
                "--routing".into(),
                "static".into(),
                "--dem".into(),
                dem_path.as_os_str().to_os_string(),
            ]),
            1
        );

        // 5. simulate-inundation with --routing fsm without --dem must return an error
        let missing_dem_dir = tmp.path().join("sim_fsm_no_dem");
        assert_eq!(
            run(vec![
                "lidar".into(),
                "simulate-inundation".into(),
                sink_path.as_os_str().to_os_string(),
                sink_path.as_os_str().to_os_string(),
                missing_dem_dir.as_os_str().to_os_string(),
                "--routing".into(),
                "fsm".into(),
            ]),
            1
        );

        // 6. pipeline --curve-number colliding with an output path in out_dir must fail before writing
        let collide_dir = tmp.path().join("pipe_cn_collide");
        std::fs::create_dir_all(&collide_dir).unwrap();
        let colliding_cn = collide_dir.join("fill_time.tif");
        std::fs::copy(&cn_path, &colliding_cn).unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                dem_path.as_os_str().to_os_string(),
                collide_dir.as_os_str().to_os_string(),
                "--curve-number".into(),
                colliding_cn.as_os_str().to_os_string(),
                "--no-vectors".into(),
                "--no-graph".into(),
            ]),
            1
        );
    }

    #[test]
    fn verbosity_flags_completions_and_ground_filter_tuning_parse() {
        usage::with_clap_stack(|| {
            // --verbose and --quiet are global and mutually exclusive
            let cli_v = Cli::try_parse_from([
                "lidar",
                "-v",
                "cn-to-runoff",
                "--cn",
                "80",
                "--precip-mm",
                "100",
            ])
            .unwrap();
            assert!(cli_v.verbose);
            assert!(!cli_v.quiet);

            let cli_q = Cli::try_parse_from([
                "lidar",
                "cn-to-runoff",
                "--cn",
                "80",
                "--rainfall-mm",
                "100",
                "-q",
            ])
            .unwrap();
            assert!(!cli_q.verbose);
            assert!(cli_q.quiet);

            assert!(
                Cli::try_parse_from([
                    "lidar",
                    "-v",
                    "-q",
                    "cn-to-runoff",
                    "--cn",
                    "80",
                    "--precip-mm",
                    "100",
                ])
                .is_err()
            );
            // Split positions (`-v <subcmd> -q`) must also be rejected cleanly.
            assert_eq!(
                run(vec![
                    "lidar".into(),
                    "-v".into(),
                    "cn-to-runoff".into(),
                    "--cn".into(),
                    "80".into(),
                    "--precip-mm".into(),
                    "100".into(),
                    "-q".into(),
                ]),
                2
            );
            assert_eq!(GroundFilterArgs::default().ror_min_neighbors, 2);

            // completions supports bash, zsh, fish, powershell, elvish
            for sh in ["bash", "zsh", "fish", "powershell", "elvish"] {
                let cli = Cli::try_parse_from(["lidar", "completions", sh]).unwrap();
                assert!(matches!(cli.command, Commands::Completions { .. }));
            }

            // tunable CSF/PMF/SMRF + ROR flags on classify-ground, lidar-to-dtm, lidar-to-chm
            let cli = Cli::try_parse_from([
                "lidar",
                "classify-ground",
                "in.laz",
                "out.laz",
                "--method",
                "csf",
                "--cloth-resolution",
                "1.5",
                "--rigidness",
                "2",
                "--class-threshold",
                "0.4",
                "--slope-smooth=false",
                "--ror-radius",
                "2.0",
                "--ror-min-neighbors",
                "3",
            ])
            .unwrap();
            match cli.command {
                Commands::ClassifyGround { ground_filter, .. } => {
                    assert_eq!(ground_filter.cloth_resolution, Some(1.5));
                    assert_eq!(ground_filter.rigidness, Some(2));
                    assert_eq!(ground_filter.class_threshold, Some(0.4));
                    assert_eq!(ground_filter.slope_smooth, Some(false));
                    assert_eq!(ground_filter.ror_radius, Some(2.0));
                    assert_eq!(ground_filter.ror_min_neighbors, 3);
                }
                _ => panic!("expected ClassifyGround"),
            }

            // `--slope-smooth` with `require_equals = true` must NOT consume positional `in.laz`
            let cli_smooth_bare = Cli::try_parse_from([
                "lidar",
                "classify-ground",
                "--slope-smooth",
                "in.laz",
                "out.laz",
            ])
            .unwrap();
            match cli_smooth_bare.command {
                Commands::ClassifyGround {
                    input,
                    output,
                    ground_filter,
                    ..
                } => {
                    assert_eq!(input, PathBuf::from("in.laz"));
                    assert_eq!(output, PathBuf::from("out.laz"));
                    assert_eq!(ground_filter.slope_smooth, Some(true));
                }
                _ => panic!("expected ClassifyGround"),
            }
            let cli_smooth_false = Cli::try_parse_from([
                "lidar",
                "classify-ground",
                "--slope-smooth=false",
                "in.laz",
                "out.laz",
            ])
            .unwrap();
            match cli_smooth_false.command {
                Commands::ClassifyGround {
                    input,
                    output,
                    ground_filter,
                    ..
                } => {
                    assert_eq!(input, PathBuf::from("in.laz"));
                    assert_eq!(output, PathBuf::from("out.laz"));
                    assert_eq!(ground_filter.slope_smooth, Some(false));
                }
                _ => panic!("expected ClassifyGround"),
            }

            let cli_dtm = Cli::try_parse_from([
                "lidar",
                "lidar-to-dtm",
                "in.laz",
                "dtm.tif",
                "--ground-method",
                "pmf",
                "--pmf-max-window",
                "25.0",
                "--pmf-slope",
                "0.8",
                "--pmf-initial-distance",
                "0.2",
                "--pmf-max-distance",
                "3.0",
            ])
            .unwrap();
            match cli_dtm.command {
                Commands::LidarToDtm(args) => {
                    let ground_filter = &args.ground_filter;
                    assert_eq!(ground_filter.pmf_max_window, Some(25.0));
                    assert_eq!(ground_filter.pmf_slope, Some(0.8));
                    assert_eq!(ground_filter.pmf_initial_distance, Some(0.2));
                    assert_eq!(ground_filter.pmf_max_distance, Some(3.0));
                }
                _ => panic!("expected LidarToDtm"),
            }

            let cli_chm = Cli::try_parse_from([
                "lidar",
                "lidar-to-chm",
                "in.laz",
                "chm.tif",
                "--ground-method",
                "smrf",
                "--smrf-cell-size",
                "1.2",
                "--smrf-slope",
                "0.2",
                "--smrf-window",
                "20.0",
                "--smrf-threshold",
                "0.6",
                "--smrf-scalar",
                "1.3",
                "--ror-radius",
                "1.5",
            ])
            .unwrap();
            match cli_chm.command {
                Commands::LidarToChm(args) => {
                    let ground_filter = &args.ground_filter;
                    assert_eq!(ground_filter.smrf_cell_size, Some(1.2));
                    assert_eq!(ground_filter.smrf_slope, Some(0.2));
                    assert_eq!(ground_filter.smrf_window, Some(20.0));
                    assert_eq!(ground_filter.smrf_threshold, Some(0.6));
                    assert_eq!(ground_filter.smrf_scalar, Some(1.3));
                    assert_eq!(ground_filter.ror_radius, Some(1.5));
                }
                _ => panic!("expected LidarToChm"),
            }

            // pipeline --cn conflicts with --runoff-coeff and --curve-number
            assert!(
                Cli::try_parse_from([
                    "lidar",
                    "pipeline",
                    "dem.tif",
                    "out",
                    "--cn",
                    "80",
                    "--runoff-coeff",
                    "rc.tif",
                ])
                .is_err()
            );
            assert!(
                Cli::try_parse_from([
                    "lidar",
                    "pipeline",
                    "dem.tif",
                    "out",
                    "--cn",
                    "80",
                    "--curve-number",
                    "cn.tif",
                ])
                .is_err()
            );
        });
    }

    #[test]
    fn pipeline_config_toml_json_and_cn_scalar_execute_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let dem_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/dem.tif");

        // 1. TOML config with CLI override of out_dir and --cn scalar
        let toml_out = tmp.path().join("pipe_toml");
        let toml_override_out = tmp.path().join("pipe_toml_override");
        let toml_cfg = tmp.path().join("run.toml");
        std::fs::write(
            &toml_cfg,
            format!(
                "input = {:?}\nout_dir = {:?}\nkernel = 3\nmin_size = 1000\nmin_depth = 0.3\ninterval = 0.5\nrain_intensity = 5.0\nduration = 10.0\ntime_step = 5.0\ncn = 80.0\nno_rasters = true\nno_vectors = true\nno_graph = true\n",
                dem_path.to_str().unwrap(),
                toml_out.to_str().unwrap(),
            ),
        )
        .unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "-v".into(),
                "pipeline".into(),
                "--config".into(),
                toml_cfg.as_os_str().to_os_string(),
                "--json".into(),
            ]),
            0
        );
        assert!(toml_out.join("summary.json").exists());
        assert!(
            !toml_out.join("fill_time.tif").exists(),
            "TOML no_rasters = true should skip raster export"
        );

        // CLI positional out_dir + --cn + bidirectional --no-rasters=false override config values
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                dem_path.as_os_str().to_os_string(),
                toml_override_out.as_os_str().to_os_string(),
                "--config".into(),
                toml_cfg.as_os_str().to_os_string(),
                "--cn".into(),
                "85".into(),
                "--no-rasters=false".into(),
                "-q".into(),
            ]),
            0
        );
        assert!(toml_override_out.join("summary.json").exists());
        assert!(
            toml_override_out.join("fill_time.tif").exists(),
            "--no-rasters=false must override no_rasters = true from TOML config"
        );

        // 2. JSON config
        let json_out = tmp.path().join("pipe_json");
        let json_cfg = tmp.path().join("run.json");
        std::fs::write(
            &json_cfg,
            serde_json::to_string_pretty(&json!({
                "input": dem_path,
                "out_dir": json_out,
                "kernel": 3,
                "min_size": 1000,
                "min_depth": 0.3,
                "interval": 0.5,
                "duration": 10.0,
                "time_step": 5.0,
                "routing": "fsm",
                "cn": 75.0,
                "no_rasters": true,
                "no_vectors": true,
                "no_graph": true
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                "--config".into(),
                json_cfg.as_os_str().to_os_string(),
                "--json".into(),
            ]),
            0
        );
        assert!(json_out.join("summary.json").exists());
        assert!(json_out.join("fsm_basins.csv").exists());

        // 3. Invalid config with unknown field must fail cleanly
        let bad_cfg = tmp.path().join("bad.toml");
        std::fs::write(&bad_cfg, "not_a_real_field = 123\n").unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                "--config".into(),
                bad_cfg.as_os_str().to_os_string(),
            ]),
            1
        );

        // 4. Config with conflicting runoff_coeff + cn must fail cleanly
        let conflict_cfg = tmp.path().join("conflict.toml");
        std::fs::write(
            &conflict_cfg,
            format!(
                "input = {:?}\nout_dir = {:?}\ncn = 80.0\nrunoff_coeff = {:?}\n",
                dem_path.to_str().unwrap(),
                tmp.path().join("conflict_out").to_str().unwrap(),
                dem_path.to_str().unwrap(),
            ),
        )
        .unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                "--config".into(),
                conflict_cfg.as_os_str().to_os_string(),
            ]),
            1
        );

        // 5. Config with breach_max_depth + CLI --breach-max-length + CLI --routing overriding config routing
        let breach_cfg_out = tmp.path().join("pipe_breach_cfg");
        let breach_cfg = tmp.path().join("breach.toml");
        std::fs::write(
            &breach_cfg,
            format!(
                "input = {:?}\nout_dir = {:?}\nbreach_max_depth = 0.5\nrouting = \"not_parsed_when_cli_overrides\"\ninterval = 0.5\nduration = 10.0\ntime_step = 5.0\nno_rasters = true\nno_vectors = true\nno_graph = true\n",
                dem_path.to_str().unwrap(),
                breach_cfg_out.to_str().unwrap(),
            ),
        )
        .unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                "--config".into(),
                breach_cfg.as_os_str().to_os_string(),
                "--breach-max-length".into(),
                "25".into(),
                "--routing".into(),
                "static".into(),
                "-q".into(),
            ]),
            0
        );
        assert!(breach_cfg_out.join("summary.json").exists());

        // 6. --config path colliding with an enabled output file in out_dir must fail before writing
        let cfg_collide_dir = tmp.path().join("pipe_cfg_collide");
        std::fs::create_dir_all(&cfg_collide_dir).unwrap();
        let colliding_cfg = cfg_collide_dir.join("summary.json");
        std::fs::write(
            &colliding_cfg,
            serde_json::to_string(&json!({
                "input": dem_path,
                "out_dir": cfg_collide_dir,
                "no_rasters": true,
                "no_vectors": true,
                "no_graph": true
            }))
            .unwrap(),
        )
        .unwrap();
        let before = std::fs::read_to_string(&colliding_cfg).unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "pipeline".into(),
                "--config".into(),
                colliding_cfg.as_os_str().to_os_string(),
            ]),
            1
        );
        assert_eq!(std::fs::read_to_string(&colliding_cfg).unwrap(), before);
    }

    #[test]
    fn cn_to_runoff_rating_curves_and_connectivity_graph_subcommands_execute() {
        let tmp = tempfile::tempdir().unwrap();
        let dem_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/dem.tif");

        // 1. cn-to-runoff scalar + custom ia-ratio + JSON
        assert_eq!(
            run(vec![
                "lidar".into(),
                "cn-to-runoff".into(),
                "--cn".into(),
                "80".into(),
                "--precip-mm".into(),
                "100".into(),
                "--json".into(),
            ]),
            0
        );
        assert_eq!(
            run(vec![
                "lidar".into(),
                "cn-to-runoff".into(),
                "--cn".into(),
                "80".into(),
                "--rainfall-mm".into(),
                "100".into(),
                "--ia-ratio".into(),
                "0.05".into(),
                "--json".into(),
            ]),
            0
        );
        // Invalid CN (> 100) must fail
        assert_eq!(
            run(vec![
                "lidar".into(),
                "cn-to-runoff".into(),
                "--cn".into(),
                "120".into(),
                "--precip-mm".into(),
                "100".into(),
            ]),
            1
        );

        // 2. rating-curves CSV output
        let rc_csv = tmp.path().join("rating_curves.csv");
        assert_eq!(
            run(vec![
                "lidar".into(),
                "rating-curves".into(),
                dem_path.as_os_str().to_os_string(),
                "-o".into(),
                rc_csv.as_os_str().to_os_string(),
                "--interval".into(),
                "0.5".into(),
                "--json".into(),
            ]),
            0
        );
        let rc_text = std::fs::read_to_string(&rc_csv).unwrap();
        assert!(rc_text.starts_with("dep_id,level,region_id,stage,depth,area,volume\n"));
        assert!(rc_text.lines().count() > 2);

        // 3. connectivity-graph in JSON, GraphML, and CSV formats
        let g_json = tmp.path().join("graph.json");
        let g_gml = tmp.path().join("graph.graphml");
        let g_csv = tmp.path().join("edges.csv");
        for (out_path, expected_prefix) in [
            (&g_json, "{"),
            (&g_gml, "<?xml"),
            (
                &g_csv,
                "from_id,to_id,edge_type,spill_time_h,spill_runoff_mm,merge_time_h,spill_elev,length_m,dist_to_stream",
            ),
        ] {
            assert_eq!(
                run(vec![
                    "lidar".into(),
                    "connectivity-graph".into(),
                    dem_path.as_os_str().to_os_string(),
                    "-o".into(),
                    out_path.as_os_str().to_os_string(),
                    "--interval".into(),
                    "0.5".into(),
                    "--duration".into(),
                    "10".into(),
                    "--time-step".into(),
                    "5".into(),
                    "--json".into(),
                ]),
                0
            );
            let txt = std::fs::read_to_string(out_path).unwrap();
            assert!(
                txt.starts_with(expected_prefix),
                "unexpected content in {}: {}",
                out_path.display(),
                &txt[..txt.len().min(80)]
            );
        }

        // connectivity-graph -o colliding with --streams must fail before writing
        let streams_dummy = tmp.path().join("streams.geojson");
        std::fs::write(
            &streams_dummy,
            "{\"type\":\"FeatureCollection\",\"features\":[]}",
        )
        .unwrap();
        assert_eq!(
            run(vec![
                "lidar".into(),
                "connectivity-graph".into(),
                dem_path.as_os_str().to_os_string(),
                "--streams".into(),
                streams_dummy.as_os_str().to_os_string(),
                "-o".into(),
                streams_dummy.as_os_str().to_os_string(),
            ]),
            1
        );
    }

    #[test]
    fn commands_enum_stays_compact_for_small_stacks() {
        let sz = std::mem::size_of::<Commands>();
        assert!(
            sz <= 256,
            "Commands enum grew too large ({sz} bytes); box large variants into Args structs"
        );
    }
}
