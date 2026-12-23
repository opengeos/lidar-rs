//! # lidar-rs
//!
//! Pure-Rust port of [`opengeos/lidar`](https://github.com/opengeos/lidar) for
//! delineating the nested hierarchy of surface depressions and elevated features
//! (mounts) in digital elevation models (DEMs), powered by
//! [`terrio`](https://github.com/opengeos/terrio) for GDAL-free geospatial I/O
//! and [`richdem`](https://github.com/opengeos/richdem-rs) for Priority-Flood
//! depression filling.
//!
//! ## Features
//!
//! - **DEM smoothing (`filtering`):** Mean, median, and Gaussian filters with
//!   NoData safety and symmetric boundary reflection.
//! - **Sink extraction (`filling`):** Priority-Flood depression filling via
//!   `richdem`, 4-connected region grouping, artifact depression removal,
//!   refined DEM generation, geometric/topographic depression attributes, and
//!   GeoTIFF / CSV / Shapefile / GeoPackage export via `terrio`.
//! - **Nested depression hierarchy (`slicing`):** Wu et al. (2019) level-set
//!   algorithm for delineating nested surface depressions, computing 18
//!   topological & geometric attributes, and exporting per-level shapefiles.
//! - **Nested mount hierarchy (`mounts`):** DEM inversion (`flip_dem`) and
//!   nested elevated feature delineation (`delineate_mounts`).
//! - **Geospatial raster & vector utilities (`raster_ops`):** Pure-Rust
//!   `polygonize`, `mosaic`, `reproject_image`, `resample`, `clip_image`,
//!   `image_to_cog`, `add_crs`, `join_csv_to_vector`, and `csv_points_to_vector`.
//! - **LiDAR point clouds (`pointcloud`):** Pure-Rust LAS/LAZ/COPC/PLY/E57
//!   reading, writing, format conversion, and DSM gridding via `terrio`.
//!
//! ## Citations
//!
//! - Wu, Q., Lane, C.R., Prenger, J., & Zhang, X. (2026). Open-source,
//!   high-performance nested depression delineation and fill-and-spill
//!   inundation simulation. *EarthArXiv*. <https://doi.org/10.31223/X5PN9K>
//! - Wu, Q. (2026). lidar-rs: High-performance nested depression delineation
//!   and fill-and-spill inundation simulation. *Zenodo*.
//!   <https://doi.org/10.5281/zenodo.24411444>
//! - Wu, Q. (2021). lidar: A Python package for delineating nested surface
//!   depressions from digital elevation data. *Journal of Open Source Software*,
//!   6(59), 2965. <https://doi.org/10.21105/joss.02965>
//! - Wu, Q., Lane, C.R., Wang, L., Vanderhoof, M.K., Christensen, J.R., &
//!   Liu, H. (2019). Efficient Delineation of Nested Depression Hierarchy in
//!   Digital Elevation Models for Hydrological Analysis Using Level-Set Method.
//!   *Journal of the American Water Resources Association*, 55(2), 354–368.
//!   <https://doi.org/10.1111/1752-1688.12689>

pub mod animation;
pub mod catchment;
pub mod conditioning;
pub mod derivatives;
pub mod error;
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
pub mod federal;
pub mod filling;
pub mod filtering;
pub mod fsm;
pub mod graph;
pub mod inundation;
pub mod merge_tree;
pub mod mounts;
#[cfg(feature = "pointcloud")]
pub mod pointcloud;
pub mod progress;
pub mod raster_ops;
pub mod region;
pub mod slicing;
pub mod tiling;

pub use animation::{
    ANIMATION_BANNER_HEIGHT, AnimateInundationOptions, AnimateInundationResult, HillshadeOptions,
    animate_inundation, animate_inundation_to_bytes, animate_inundation_to_bytes_with_spill_paths,
    compute_hillshade_rgb, encode_rgb_to_png_bytes, export_inundation_frames_png,
    load_dem_for_preview, render_dem_preview_png_bytes, render_inundation_frame_png_bytes,
};
pub use catchment::{
    CatchmentHierarchyOptions, CatchmentHierarchyRecord, CatchmentHierarchyResult, CatchmentRecord,
    DelineateCatchmentsOptions, DelineateCatchmentsResult, DelineateFlowPathsOptions,
    DelineateFlowPathsResult, FlowPathRecord, InMemoryCatchmentHierarchy, InMemoryCatchments,
    d8_flow_directions_resolved, d8_watersheds, delineate_catchment_hierarchy,
    delineate_catchment_hierarchy_in_memory, delineate_catchment_hierarchy_weighted_in_memory,
    delineate_catchments, delineate_catchments_in_memory, delineate_flow_paths,
    extract_sink_labels_from_raster, write_catchment_hierarchy_csv, write_catchments_csv,
    write_flowpaths_csv,
};
pub use conditioning::{
    ArtifactClassifierOptions, BreachMode, BreachOptions, BurnCulvertsOptions,
    EmbankmentArtifactCandidate, SynthesizeCulvertsOptions, breach_depressions,
    breach_depressions_file, breach_depressions_file_with_no_data, burn_culverts,
    burn_culverts_file, classify_embankment_artifacts, synthesize_culverts,
    write_embankment_artifacts_csv,
};
pub use derivatives::{
    BurnStreamsOptions, burn_streams, burn_streams_file, compute_hand, compute_hand_from_threshold,
    compute_twi, dinf_flow_accumulation, dinf_flow_direction, mfd_flow_accumulation,
};
pub use error::{Error, Result};
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
pub use federal::{
    Bbox, DemDownloadResult, DemProduct, DownloadOptions, FederalBundleOptions,
    FederalBundleResult, FederalDataset, NoaaAtlas14Table, Region, ResolvedRegion, TnmProductItem,
    WbdLevel, download_3dep_dem, download_federal_data, download_nhd, download_nwi, download_roads,
    download_wbd, fetch_noaa_atlas14, parse_dataset_list, query_3dep_copc_products,
    query_3dep_products, resolve_region, transform_wgs84_bbox_to_crs, vector_file_bbox_wgs84,
};
#[cfg(all(
    feature = "download",
    feature = "pointcloud",
    not(target_arch = "wasm32")
))]
pub use federal::{
    EptStreamOptions, lidar_to_chm_tiled_remote_aoi, lidar_to_dtm_tiled_remote_aoi,
    stream_remote_pointcloud_aoi, stream_remote_pointcloud_to_file,
};
pub use filling::{
    ExtractSinksOptions, ExtractSinksResult, InMemorySinks, SinkDepression, extract_sinks,
    extract_sinks_in_memory, extract_sinks_with_filled_in_memory, write_sink_csv,
};
pub use filtering::{
    FeaturePreservingOptions, bilateral_filter, bilateral_filter_file,
    feature_preserving_smoothing, feature_preserving_smoothing_file, gaussian_filter,
    gaussian_filter_file, mean_filter, mean_filter_file, median_filter, median_filter_file,
};
pub use fsm::{
    FsmBasinSummary, FsmForcing, FsmHazardRasters, FsmHydrographPoint, FsmMassBalance,
    FsmSimulationResult, RecessionCurvePoint, RecessionForcing, RecessionOptions, RecessionResult,
    RoutingMode, SpatialGreenAmpt, SpillAttenuationOptions, attenuate_fsm_hydrograph,
    attenuate_fsm_hydrograph_with_options, compute_fsm_hazard_rasters, estimate_mean_travel_time_h,
    fsm_basins_to_csv_string, fsm_hydrograph_to_csv_string, integrate_fsm_hydrograph_m3,
    simulate_fill_spill_merge_in_memory, simulate_fill_spill_merge_in_memory_with_control,
    simulate_fill_spill_merge_with_green_ampt_in_memory,
    simulate_fill_spill_merge_with_green_ampt_in_memory_with_control,
    simulate_fill_spill_merge_with_merge_tree_in_memory,
    simulate_fill_spill_merge_with_merge_tree_in_memory_with_control,
    simulate_post_storm_recession, simulate_post_storm_recession_with_forcing,
    write_fsm_basins_csv, write_fsm_hazard_rasters, write_fsm_hydrograph_csv,
};
#[cfg(feature = "serde")]
pub use graph::write_connectivity_graph_json;
pub use graph::{
    ConnectivityGraph, GraphEdge, GraphNode, RatingCurvePoint, RatingCurvesFromDemOptions,
    build_connectivity_graph, compute_rating_curves, compute_rating_curves_from_dem,
    connectivity_graph_edges_to_csv_string, connectivity_graph_to_graphml_string,
    rating_curves_to_csv_string, write_connectivity_graph_edges_csv, write_connectivity_graphml,
    write_rating_curves_csv, write_spill_paths_vector,
};
pub use inundation::{
    ForcingInput, GreenAmptParams, InMemoryFullPipeline, InMemoryFullPipelineOptions,
    InMemoryInundationPipeline, InundationForcing, InundationPipelineOptions, InundationStep,
    InundationStepSummary, RunPipelineOptions, RunPipelineResult, ScsStormType,
    SimulateInundationAdvancedOptions, SimulateInundationAdvancedResult, SimulateInundationOptions,
    SimulateInundationResult, SpillFlowPath, alternating_block_hyetograph, chicago_hyetograph,
    clip_hyetograph, compute_inundation_step_summaries, cumulative_runoff_mm,
    delineate_spill_flow_paths_in_memory, format_inundation_curve_csv,
    green_ampt_hyetograph_losses, green_ampt_infiltration_rate_cm_h, hyetograph_totals,
    load_hyetograph_csv, parse_hyetograph_csv, run_full_pipeline_in_memory,
    run_full_pipeline_in_memory_with_control, run_pipeline, run_pipeline_with_control,
    scale_forcing_by_rainfall_grid, scs_cn_incremental_hyetograph, scs_curve_number_runoff,
    scs_curve_number_runoff_scalar, scs_curve_number_runoff_with_ia, scs_hyetograph,
    scs_type2_hyetograph, simulate_inundation, simulate_inundation_advanced,
    simulate_inundation_in_memory, simulate_inundation_in_memory_with_control,
    simulate_inundation_pipeline_in_memory, simulate_inundation_with_forcing_in_memory,
    simulate_inundation_with_weighted_catchment_in_memory,
    simulate_inundation_with_weighted_catchment_in_memory_with_control,
    uniform_runoff_coeff_raster_for_cn, validate_pipeline_options, write_inundation_summary_csv,
};
pub use merge_tree::{
    MergeTreeNode, MergeTreeOptions, MergeTreeResult, delineate_depressions_merge_tree_in_memory,
    delineate_depressions_merge_tree_in_memory_with_control,
    delineate_depressions_merge_tree_with_dem_in_memory,
    delineate_depressions_merge_tree_with_dem_in_memory_with_control, write_pour_points_vector,
};
pub use mounts::{
    DelineateMountsResult, delineate_mounts, delineate_mounts_in_memory, flip_dem, flip_dem_file,
};
#[cfg(feature = "pointcloud")]
pub use pointcloud::{
    CsfOptions, GroundClassifyOptions, GroundFilterMethod, LidarReadOptions, LidarToDsmOptions,
    LidarToDtmOptions, PitFreeChmOptions, PmfOptions, ReturnKind, SmrfOptions,
    TiledPointCloudOptions, classify_ground, classify_ground_with_options, convert_lidar,
    filter_by_classification, filter_outliers_elm, filter_outliers_ror,
    filter_outliers_statistical, lidar_to_chm, lidar_to_chm_pit_free, lidar_to_chm_tiled,
    lidar_to_chm_tiled_with_control, lidar_to_dsm, lidar_to_dtm, lidar_to_dtm_tiled,
    lidar_to_dtm_tiled_with_control, normalize_hag, points_to_chm, points_to_chm_pit_free,
    points_to_dsm, points_to_dtm, read_lidar, read_lidar_filtered, read_lidar_in_polygon,
    read_lidar_windowed, write_lidar,
};
pub use progress::{
    CancellationToken, ExecutionControl, FnProgress, ProgressCallback, ProgressEvent,
};
pub use raster_ops::{
    RasterOutputOptions, add_crs, clip_image, clip_image_with_options, csv_points_to_vector,
    image_to_cog, join_csv_to_vector, mosaic, mosaic_with_options, parse_resampling, polygonize,
    polygonize_array, reproject_image, reproject_image_with_options, resample,
    resample_with_options,
};
pub use region::{
    CrsMetricScale, RegionProps, crs_metric_scale, region_group, region_group_slice, region_props,
    region_props_xy,
};
pub use slicing::{
    DelineateOptions, DelineateResult, DelineationMethod, InMemoryDepressions, NestedDepression,
    build_enclosing_depressions_layer, delineate_depressions, delineate_depressions_in_memory,
    delineate_depressions_in_memory_with_control, depressions_to_wkb, write_depressions_csv,
    write_depressions_vector, write_depressions_vector_with_enclosing,
};
pub use tiling::{
    TiledDelineationOptions, TiledDelineationResult, TiledOutputOptions,
    delineate_depressions_tiled, delineate_depressions_tiled_with_control,
    delineate_depressions_tiled_with_outputs, load_dem_f32,
};
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
pub use tiling::{
    delineate_depressions_tiled_remote_cog, delineate_depressions_tiled_remote_cog_with_control,
};

/// Re-exports from `richdem` (`Array2D`, `Topology`, `load_raster`, `save_raster`).
pub use richdem::{Array2D, Topology, load_raster, save_raster};
/// Re-export of `terrio::ops::Resampling`.
pub use terrio::ops::Resampling;

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
