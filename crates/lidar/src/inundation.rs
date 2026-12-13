//! Level-set surface inundation dynamics simulation.
//!
//! Pure-Rust port of `6_Simulate Inundation.py` from `opengeos/lidar`'s ArcGIS
//! Hydrology Analyst toolbox.
//!
//! Given a sink elevation raster (`sink.tif`) and a catchment hierarchy raster
//! (`catchment_hir.tif`, where each depression pixel stores its contributing
//! catchment area in map units squared), [`simulate_inundation`] computes the
//! time-to-inundation for every depression cell in a **single parallel level-set pass**
//! (avoiding redundant re-slicing across timesteps) and emits time-series inundation
//! GeoTIFFs (`flood_01.tif`, `flood_02.tif`, …), `fill_time.tif`, and
//! `inundation_summary.csv`.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use richdem::{
    Array2D, D8Flowdir, D8X, D8Y, DemNum, FLOWDIR_NO_DATA, NO_FLOW, Topology, load_raster,
    save_raster,
};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::catchment::{
    CatchmentHierarchyRecord, d8_flow_directions_resolved,
    delineate_catchment_hierarchy_weighted_with_flowdirs_mode,
    delineate_catchment_hierarchy_with_flowdirs, delineate_catchment_hierarchy_with_flowdirs_mode,
    write_catchment_hierarchy_csv,
};
use crate::conditioning::{BreachOptions, BurnCulvertsOptions, breach_depressions, burn_culverts};
use crate::error::{Error, Result};
use crate::filling::{InMemorySinks, extract_sinks_in_memory};
use crate::filtering::median_filter;
use crate::fsm::{
    FsmBasinSummary, FsmForcing, FsmHazardRasters, FsmHydrographPoint, FsmMassBalance,
    OutletSearchScratch, RecessionOptions, RecessionResult, RoutingMode, SpillAttenuationOptions,
    attenuate_fsm_hydrograph_with_options, compute_fsm_hazard_rasters,
    simulate_fill_spill_merge_in_memory,
    simulate_fill_spill_merge_with_forcing_flowdirs_and_merge_tree, simulate_post_storm_recession,
    write_fsm_basins_csv, write_fsm_hazard_rasters, write_fsm_hydrograph_csv,
};
#[cfg(feature = "serde")]
use crate::graph::write_connectivity_graph_json;
use crate::graph::{
    build_connectivity_graph, compute_rating_curves, write_connectivity_graphml,
    write_rating_curves_csv, write_spill_paths_vector,
};
use crate::merge_tree::{
    MergeTreeOptions, delineate_depressions_merge_tree_with_dem_in_memory_with_control,
};
use crate::progress::ExecutionControl;
use crate::raster_ops::ensure_no_path_collision;
use crate::region::{region_basic_stats, region_group};
use crate::slicing::{
    DelineationMethod, InMemoryDepressions, delineate_depressions_in_memory,
    delineate_depressions_in_memory_with_control, write_depressions_csv, write_depressions_vector,
};

/// Maximum vertical slices permitted per region to guard against tiny intervals.
const MAX_SLICES_PER_REGION: usize = 100_000;
/// Maximum number of output simulation frames permitted in one run.
const MAX_SIMULATION_STEPS: usize = 10_000;

/// Options controlling [`simulate_inundation`] and [`simulate_inundation_in_memory`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SimulateInundationOptions {
    /// Minimum number of pixels for a valid depression slice (default `1000`).
    pub min_size: usize,
    /// Minimum depth for a valid depression slice (default `0.2`).
    pub min_depth: f64,
    /// Vertical level-set slicing interval (positive; sliced top-down, default `0.2`).
    pub interval: f64,
    /// Rainfall intensity in **cm/h** (default `5.0`, converted to m/h internally).
    pub rain_intensity_cm_h: f64,
    /// Total rainfall duration in **hours** (default `50.0`).
    pub rain_duration_h: f64,
    /// Output simulation time step in **hours** (default `1.0`).
    pub time_step_h: f64,
    /// Compress output GeoTIFFs with DEFLATE.
    pub compress: bool,
}

impl Default for SimulateInundationOptions {
    fn default() -> Self {
        Self {
            min_size: 1000,
            min_depth: 0.2,
            interval: 0.2,
            rain_intensity_cm_h: 5.0,
            rain_duration_h: 50.0,
            time_step_h: 1.0,
            compress: false,
        }
    }
}

/// Summary metrics for one time step of [`simulate_inundation`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InundationStep {
    /// 1-based iteration index.
    pub step: usize,
    /// Elapsed rainfall duration in hours.
    pub time_hours: f64,
    /// Number of inundated pixels at this time step.
    pub inundated_cells: usize,
    /// Inundated surface area in map units squared.
    pub inundated_area: f64,
    /// Fraction of total valid sink area inundated (`0.0..=1.0`).
    pub inundated_fraction: f64,
    /// Path to `flood_<step>.tif`.
    pub raster_path: PathBuf,
}

/// Output paths and per-step summary produced by [`simulate_inundation`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SimulateInundationResult {
    /// Time-ordered paths to `flood_01.tif`, `flood_02.tif`, …
    pub frame_paths: Vec<PathBuf>,
    /// Path to `fill_time.tif` (`f64`, hours until each sink pixel inundates; `-1.0` = dry/NoData).
    /// With constant rainfall (static mode, or FSM without a hyetograph) timing assumes sustained
    /// rainfall, so values can exceed the storm duration.
    pub fill_time_path: PathBuf,
    /// Path to `inundation_summary.csv`.
    pub summary_csv_path: PathBuf,
    /// Number of top-level sink regions simulated.
    pub num_regions: usize,
    /// Per-timestep inundation summary records.
    pub steps: Vec<InundationStep>,
}

fn validate_options(opts: &SimulateInundationOptions) -> Result<usize> {
    validate_options_with_hyetograph(opts, false)
}

pub(crate) fn validate_options_with_hyetograph(
    opts: &SimulateInundationOptions,
    has_hyetograph: bool,
) -> Result<usize> {
    if !opts.min_depth.is_finite() || opts.min_depth < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "min_depth must be finite and >= 0, got {}",
            opts.min_depth
        )));
    }
    if !opts.interval.is_finite() || opts.interval == 0.0 {
        return Err(Error::InvalidArgument(format!(
            "interval must be finite and non-zero, got {}",
            opts.interval
        )));
    }
    if !opts.rain_intensity_cm_h.is_finite()
        || (!has_hyetograph && opts.rain_intensity_cm_h <= 0.0)
        || (has_hyetograph && opts.rain_intensity_cm_h < 0.0)
    {
        return Err(Error::InvalidArgument(format!(
            "rain_intensity_cm_h must be finite and {}, got {}",
            if has_hyetograph { ">= 0" } else { "> 0" },
            opts.rain_intensity_cm_h
        )));
    }
    if !opts.rain_duration_h.is_finite() || opts.rain_duration_h <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "rain_duration_h must be finite and > 0, got {}",
            opts.rain_duration_h
        )));
    }
    if !opts.time_step_h.is_finite() || opts.time_step_h <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "time_step_h must be finite and > 0, got {}",
            opts.time_step_h
        )));
    }
    let n_steps_f = ((opts.rain_duration_h + 1e-9) / opts.time_step_h).floor();
    if !n_steps_f.is_finite() || n_steps_f < 1.0 || n_steps_f > MAX_SIMULATION_STEPS as f64 {
        return Err(Error::InvalidArgument(format!(
            "simulation produces {n_steps_f} steps; must be between 1 and {MAX_SIMULATION_STEPS}"
        )));
    }
    Ok(n_steps_f as usize)
}

/// Validate simulation options (min_depth, non-zero interval, rain intensity, duration,
/// time step, and `1..=MAX_SIMULATION_STEPS` step count) and return the number of steps.
pub fn validate_simulation_options(
    opts: &SimulateInundationOptions,
    has_hyetograph: bool,
) -> Result<usize> {
    validate_options_with_hyetograph(opts, has_hyetograph)
}

struct RegionFillTask {
    bbox: (usize, usize, usize, usize),
    roi_elev: Vec<f64>,
    roi_catchment: Vec<f64>,
}

/// Computes the minimum inundation time (in hours) for every cell in a single sink region
/// in one top-down level-set pass.
fn region_fill_times(
    task: &RegionFillTask,
    options: &SimulateInundationOptions,
    metrics: (f64, f64, f64),
) -> Result<Vec<f64>> {
    let min_size = options.min_size;
    let min_depth = options.min_depth;
    let step = options.interval.abs();
    let rain_m_h = options.rain_intensity_cm_h / 100.0;
    let (_, _, cell_area) = metrics;
    let (r0, c0, r1, c1) = task.bbox;
    let bh = r1 - r0;
    let bw = c1 - c0;
    let mut img = task.roi_elev.clone();
    let mut fill_time = vec![f64::INFINITY; bw * bh];

    let mut min_elev = f64::INFINITY;
    let mut max_elev = f64::NEG_INFINITY;
    for &v in &img {
        if v.is_finite() {
            if v < min_elev {
                min_elev = v;
            }
            if v > max_elev {
                max_elev = v;
            }
        }
    }
    if !min_elev.is_finite() || !max_elev.is_finite() {
        return Ok(fill_time);
    }

    let elev_span = (max_elev - min_elev).max(0.0);
    let est_slices = (elev_span / step).ceil();
    if !est_slices.is_finite() || est_slices > MAX_SLICES_PER_REGION as f64 {
        return Err(Error::InvalidArgument(format!(
            "interval={step} requires {est_slices} slices (exceeds MAX_SLICES_PER_REGION={MAX_SLICES_PER_REGION})"
        )));
    }
    if elev_span > 0.0 && max_elev - step >= max_elev {
        return Err(Error::InvalidArgument(format!(
            "interval={step} is smaller than floating-point precision at elevation {max_elev}"
        )));
    }

    let mut slice_idx = 0usize;
    loop {
        if slice_idx > 0 && elev_span == 0.0 {
            break;
        }
        if slice_idx > MAX_SLICES_PER_REGION {
            return Err(Error::InvalidArgument(format!(
                "inundation slicing exceeded MAX_SLICES_PER_REGION ({MAX_SLICES_PER_REGION})"
            )));
        }
        let elev = max_elev - (slice_idx as f64) * step;
        if slice_idx > 0 && elev <= min_elev {
            break;
        }
        slice_idx += 1;

        for v in &mut img {
            if v.is_finite() && *v > elev {
                *v = f64::NAN;
            }
        }

        let (label_objects, nb_labels) = region_group(&img, bw, bh, min_size, |v| v.is_finite());
        if nb_labels == 0 {
            break;
        }

        let objects = region_basic_stats(&label_objects, nb_labels, &img, bw, bh, cell_area);
        for obj in &objects {
            if obj.max_depth < min_depth {
                continue;
            }
            let (or0, oc0, or1, oc1) = obj.bbox;
            let mut raw_cat = 0.0f64;
            for r in or0..or1 {
                let off = r * bw;
                for c in oc0..oc1 {
                    if label_objects[off + c] == obj.label {
                        let v = task.roi_catchment[off + c];
                        if v.is_finite() && v > raw_cat {
                            raw_cat = v;
                        }
                    }
                }
            }
            // If catchment raster is 0/missing across this slice, fall back to direct rainfall
            // over the depression's own footprint so valid depressions still simulate cleanly.
            let cat_area = if raw_cat > 0.0 { raw_cat } else { obj.area };
            if cat_area <= 0.0 {
                continue;
            }
            let t_fill = obj.volume / (cat_area * rain_m_h);
            for r in or0..or1 {
                let off = r * bw;
                for c in oc0..oc1 {
                    if label_objects[off + c] == obj.label && t_fill < fill_time[off + c] {
                        fill_time[off + c] = t_fill;
                    }
                }
            }
        }
    }

    Ok(fill_time)
}

/// Computes the per-pixel minimum time to inundation (hours) in memory.
///
/// Pixels that never inundate (or lie outside valid sink regions) are assigned `-1.0`
/// (the output raster's NoData value).
pub fn simulate_inundation_in_memory(
    sink: &Array2D<f64>,
    catchment_area: &Array2D<f64>,
    options: &SimulateInundationOptions,
) -> Result<(Array2D<f64>, usize)> {
    simulate_inundation_in_memory_with_control(
        sink,
        catchment_area,
        options,
        &ExecutionControl::default(),
    )
}

/// Runs [`simulate_inundation_in_memory`] with progress reporting and cooperative cancellation
/// via [`ExecutionControl`].
pub fn simulate_inundation_in_memory_with_control(
    sink: &Array2D<f64>,
    catchment_area: &Array2D<f64>,
    options: &SimulateInundationOptions,
    control: &ExecutionControl,
) -> Result<(Array2D<f64>, usize)> {
    control.check_cancelled()?;
    let _ = validate_options(options)?;
    validate_grid_alignment(sink, catchment_area, "catchment raster")?;
    let w = sink.width();
    let h = sink.height();

    let (_, _, rx, ry, cell_area) =
        crate::region::safe_crs_metric_basis(&sink.projection, &sink.geotransform, w, h);
    let metrics = (rx, ry, cell_area);
    let nd = sink.no_data();
    let c_nd = catchment_area.no_data();

    control.report(
        "region_group",
        0.10,
        Some("Grouping connected sink regions".into()),
    );
    let (labels, nb_regions_u32) = region_group(sink.data(), w, h, options.min_size, |v| {
        v.is_finite() && !v.rd_eq(nd)
    });
    control.check_cancelled()?;
    let nb_regions = nb_regions_u32 as usize;

    let mut fill_time_data = vec![-1.0f64; w * h];
    if nb_regions == 0 {
        let mut out = Array2D::from_vec(w, h, fill_time_data)?;
        out.copy_metadata_from(sink);
        out.set_no_data(-1.0);
        control.report("complete", 1.0, Some("No sink regions to simulate".into()));
        return Ok((out, 0));
    }

    // Compute per-region bounding boxes.
    let mut bboxes = vec![(usize::MAX, usize::MAX, 0usize, 0usize); nb_regions];
    for r in 0..h {
        let off = r * w;
        for c in 0..w {
            let lbl = labels[off + c];
            if lbl > 0 {
                let b = &mut bboxes[(lbl - 1) as usize];
                if r < b.0 {
                    b.0 = r;
                }
                if c < b.1 {
                    b.1 = c;
                }
                if r + 1 > b.2 {
                    b.2 = r + 1;
                }
                if c + 1 > b.3 {
                    b.3 = c + 1;
                }
            }
        }
    }

    let sdata = sink.data();
    let cdata = catchment_area.data();
    let tasks: Vec<RegionFillTask> = (0..nb_regions)
        .map(|ri| {
            let lbl = (ri + 1) as u32;
            let bbox = bboxes[ri];
            let (r0, c0, r1, c1) = bbox;
            let bh = r1 - r0;
            let bw = c1 - c0;
            let mut roi_elev = vec![f64::NAN; bw * bh];
            let mut roi_catchment = vec![0.0f64; bw * bh];
            for r in r0..r1 {
                let g_off = r * w;
                let l_off = (r - r0) * bw;
                for c in c0..c1 {
                    if labels[g_off + c] == lbl {
                        roi_elev[l_off + (c - c0)] = sdata[g_off + c];
                        let cv = cdata[g_off + c];
                        roi_catchment[l_off + (c - c0)] =
                            if cv.is_finite() && !cv.rd_eq(c_nd) && cv > 0.0 {
                                cv
                            } else {
                                0.0
                            };
                    }
                }
            }
            RegionFillTask {
                bbox,
                roi_elev,
                roi_catchment,
            }
        })
        .collect();

    let done_count = std::sync::Mutex::new(0usize);
    let run_task = |t: &RegionFillTask| -> Result<Vec<f64>> {
        control.check_cancelled()?;
        let res = region_fill_times(t, options, metrics)?;
        control.check_cancelled()?;
        if control.progress.is_some() && nb_regions > 0 {
            let mut done = done_count
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *done += 1;
            let frac = 0.15 + 0.80 * (*done as f64 / nb_regions as f64);
            control.report(
                "simulate",
                frac,
                Some(format!("Simulated region {}/{nb_regions}", *done)),
            );
        }
        Ok(res)
    };

    #[cfg(feature = "parallel")]
    let region_results: Result<Vec<Vec<f64>>> = tasks.par_iter().map(run_task).collect();

    #[cfg(not(feature = "parallel"))]
    let region_results: Result<Vec<Vec<f64>>> = tasks.iter().map(run_task).collect();

    let region_results = region_results?;
    for (task, times) in tasks.iter().zip(region_results) {
        let (r0, c0, r1, c1) = task.bbox;
        let bw = c1 - c0;
        for r in r0..r1 {
            let g_off = r * w;
            let l_off = (r - r0) * bw;
            for c in c0..c1 {
                let t = times[l_off + (c - c0)];
                if t.is_finite() {
                    fill_time_data[g_off + c] = t;
                }
            }
        }
    }

    let mut out = Array2D::from_vec(w, h, fill_time_data)?;
    out.copy_metadata_from(sink);
    out.set_no_data(-1.0);
    control.check_cancelled()?;
    control.report(
        "complete",
        1.0,
        Some(format!("Simulated inundation across {nb_regions} regions")),
    );
    Ok((out, nb_regions))
}

/// Per-step inundation metrics without a filesystem path (used by in-memory pipelines).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InundationStepSummary {
    /// 1-based iteration index.
    pub step: usize,
    /// Elapsed rainfall duration in hours.
    pub time_hours: f64,
    /// Number of inundated pixels at this time step.
    pub inundated_cells: usize,
    /// Inundated surface area in map units squared.
    pub inundated_area: f64,
    /// Fraction of total valid sink area inundated (`0.0..=1.0`).
    pub inundated_fraction: f64,
}

/// Options for the end-to-end in-memory hydrology & inundation pipeline
/// ([`simulate_inundation_pipeline_in_memory`]).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InundationPipelineOptions {
    /// Median smoothing filter kernel size (`<= 1` skips smoothing; default `3`).
    pub kernel_size: usize,
    /// Simulation and level-set parameters.
    pub simulation: SimulateInundationOptions,
}

impl Default for InundationPipelineOptions {
    fn default() -> Self {
        Self {
            kernel_size: 3,
            simulation: SimulateInundationOptions::default(),
        }
    }
}

/// Overland spill flow path connecting a fully filled upstream depression to a
/// downstream receiving depression (or the DEM outlet boundary).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SpillFlowPath {
    /// Upstream depression ID that fills and begins spilling.
    pub from_dep_id: u32,
    /// Hierarchy level of the spilling depression.
    pub from_level: u32,
    /// Downstream receiving depression ID, or `0` when spilling to the DEM boundary.
    ///
    /// When non-zero, identifies a distinct downstream depression (never the spilling basin, its
    /// descendants, or an enclosing ancestor ring). Interior `NO_FLOW` micro-pits are stepped
    /// across rather than used as fallback targets, and a basin with no reachable overland outlet
    /// emits no spill path.
    pub to_dep_id: u32,
    /// Time in hours when the upstream depression becomes fully filled and begins spilling.
    pub spill_time_h: f64,
    /// Time in hours when the spilling depression merges with its downstream/enclosing water body
    /// (`None` if it does not merge): under static routing, the time when the overland saddle
    /// channel cells submerge; under Fill-Spill-Merge routing, the exact child-to-parent merge
    /// event time when all sibling basins under the enclosing parent reach spill capacity.
    pub merge_time_h: Option<f64>,
    /// Saddle / pour-point elevation where water overflows out of the upstream depression.
    pub spill_elev: f64,
    /// Ordered raster cell coordinates `(col, row)` along the overland spill path from
    /// the upstream rim across the saddle to the downstream shoreline.
    pub cells: Vec<(usize, usize)>,
}

/// Full in-memory outputs of [`simulate_inundation_pipeline_in_memory`].
#[derive(Debug, Clone)]
pub struct InMemoryInundationPipeline {
    /// Intermediate sink extraction outputs (`dem_refined`, `sink`, `depth`, `region`, ...).
    pub sinks: InMemorySinks,
    /// Nested depression hierarchy outputs (`depression_id`, `depression_level`, `depressions`, ...).
    pub depressions: InMemoryDepressions,
    /// Nested catchment hierarchy raster (contributing area in map units squared).
    pub catchment_hierarchy: Array2D<f64>,
    /// Per-level catchment hierarchy statistics.
    pub catchment_records: Vec<CatchmentHierarchyRecord>,
    /// Per-cell minimum time to inundation in hours (`-1.0` = dry / NoData).
    pub fill_time: Array2D<f64>,
    /// Number of top-level sink regions simulated.
    pub num_regions: usize,
    /// Per-timestep cumulative inundation metrics computed in a single O(N + steps) pass.
    pub steps: Vec<InundationStepSummary>,
    /// Overland fill-and-spill flow paths connecting upstream depressions to downstream
    /// receivers once each upstream depression fills to its spill point.
    pub spill_paths: Vec<SpillFlowPath>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapCell {
    pub(crate) elev: f64,
    pub(crate) idx: usize,
}

impl PartialEq for HeapCell {
    fn eq(&self, other: &Self) -> bool {
        self.elev.to_bits() == other.elev.to_bits() && self.idx == other.idx
    }
}

impl Eq for HeapCell {}

impl PartialOrd for HeapCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by elevation, tie-broken deterministically by cell index.
        other
            .elev
            .total_cmp(&self.elev)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Traces D8 flow downhill from `start_idx` to a receiving pit (`NO_FLOW`) or DEM boundary,
/// returning `Some((trace, target_dep_id))` when the path drains away from `in_source` into a
/// distinct downstream depression (`target_dep_id != 0`, excluded from `desc_ids` and
/// `ancestor_ids`, truncated to the last cell inside `target_dep_id`, and not terminating in an
/// enclosing ancestor-ring pit) or reaches the DEM boundary (`target_dep_id == 0`).
///
/// Tracing all the way to the receiving pit (rather than stopping at a dry outer rim) produces
/// the complete physical overland flow channel so rendering can dynamically trim submerged ends
/// at any simulation timestamp `t`.
///
/// Returns `None` when the path drains back into `in_source` (memoized in `drains_to_source`)
/// or terminates at an interior `NO_FLOW` micro-pit or cycle without a valid downstream target
/// (memoized in `trapped_in_pit`), so the outward Priority-Flood search steps across
/// sub-threshold micro-pits until it locates a valid overland outlet.
/// Identifies NoData cells (`FLOWDIR_NO_DATA`) that are 4-connected to the outer raster
/// boundary. Interior NoData voids (e.g. lake dropouts surrounded by valid DEM cells) remain
/// `false` so they are never mistaken for clipped-watershed domain exits.
pub(crate) fn compute_exterior_nodata_mask(flowdirs: &[u8], w: usize, h: usize) -> Vec<bool> {
    let n = w * h;
    let mut exterior = vec![false; n];
    if w == 0 || h == 0 {
        return exterior;
    }
    let mut queue = VecDeque::new();
    let mut seed = |r: usize, c: usize, exterior: &mut [bool]| {
        let idx = r * w + c;
        if flowdirs[idx] == FLOWDIR_NO_DATA && !exterior[idx] {
            exterior[idx] = true;
            queue.push_back(idx);
        }
    };
    for c in 0..w {
        seed(0, c, &mut exterior);
        if h > 1 {
            seed(h - 1, c, &mut exterior);
        }
    }
    for r in 1..h.saturating_sub(1) {
        seed(r, 0, &mut exterior);
        if w > 1 {
            seed(r, w - 1, &mut exterior);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let r = idx / w;
        let c = idx % w;
        let nbrs = [
            (r > 0).then(|| idx - w),
            (r + 1 < h).then(|| idx + w),
            (c > 0).then(|| idx - 1),
            (c + 1 < w).then(|| idx + 1),
        ];
        for nidx in nbrs.into_iter().flatten() {
            if flowdirs[nidx] == FLOWDIR_NO_DATA && !exterior[nidx] {
                exterior[nidx] = true;
                queue.push_back(nidx);
            }
        }
    }
    exterior
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_downstream_away_from_source(
    start_idx: usize,
    w: usize,
    h: usize,
    flowdirs: &[u8],
    exterior_nodata: &[bool],
    dep_ids: &[i32],
    in_source: &[bool],
    desc_ids: &HashSet<u32>,
    ancestor_ids: &HashSet<u32>,
    drains_to_source: &mut [u32],
    trapped_in_pit: &mut [u32],
    reject_gen: u32,
    seen_stamp: &mut [u32],
    stamp: u32,
) -> Option<(Vec<usize>, u32)> {
    let is_ancestor =
        |idx: usize| dep_ids[idx] > 0 && ancestor_ids.contains(&(dep_ids[idx] as u32));
    let mut trace = Vec::new();
    let mut target_dep = 0u32;
    let mut last_target_len = 0usize;
    let mut cur = start_idx;
    let max_steps = w * h;

    for _ in 0..max_steps {
        if in_source[cur] || drains_to_source[cur] == reject_gen {
            for &idx in &trace {
                drains_to_source[idx] = reject_gen;
            }
            return None;
        }
        // Only short-circuit on `trapped_in_pit` before entering a downstream target: a trace
        // that already passed through `target_dep` still needs to check whether the terminal pit
        // is an ancestor-ring trap (rejected) or an unlabelled pit (truncated back to `target_dep`).
        if target_dep == 0 && trapped_in_pit[cur] == reject_gen {
            for &idx in &trace {
                trapped_in_pit[idx] = reject_gen;
            }
            return None;
        }
        if seen_stamp[cur] == stamp {
            break;
        }
        seen_stamp[cur] = stamp;
        trace.push(cur);

        let did = dep_ids[cur];
        if did > 0 {
            let uid = did as u32;
            if !desc_ids.contains(&uid) && !ancestor_ids.contains(&uid) {
                target_dep = uid;
                last_target_len = trace.len();
            }
        }

        let r = cur / w;
        let c = cur % w;
        let on_boundary = r == 0 || r + 1 == h || c == 0 || c + 1 == w;
        let dir = flowdirs[cur] as usize;
        if dir == FLOWDIR_NO_DATA as usize {
            // Pop the NoData cell. Accept as a clipped-watershed boundary exit only when the
            // NoData cell is connected to the raster border (never for interior NoData voids)
            // and the preceding valid cell is not part of an enclosing ancestor ring.
            trace.pop();
            let prev_is_ancestor = trace.last().is_some_and(|&prev| is_ancestor(prev));
            if !trace.is_empty() && !prev_is_ancestor {
                if target_dep != 0 {
                    trace.truncate(last_target_len);
                    return Some((trace, target_dep));
                }
                if exterior_nodata[cur] {
                    return Some((trace, 0));
                }
            }
            for &idx in &trace {
                trapped_in_pit[idx] = reject_gen;
            }
            return None;
        }
        if dir == NO_FLOW as usize || dir > 8 {
            if target_dep != 0 && !is_ancestor(cur) {
                trace.truncate(last_target_len);
                return Some((trace, target_dep));
            }
            let touches_exterior_nodata = (1..=8).any(|d| {
                let nr = r as isize + D8Y[d] as isize;
                let nc = c as isize + D8X[d] as isize;
                nr >= 0
                    && nc >= 0
                    && nr < h as isize
                    && nc < w as isize
                    && exterior_nodata[(nr as usize) * w + (nc as usize)]
            });
            if (on_boundary || touches_exterior_nodata) && !is_ancestor(cur) {
                return Some((trace, 0));
            }
            for &idx in &trace {
                trapped_in_pit[idx] = reject_gen;
            }
            return None;
        }
        let nr = r as isize + D8Y[dir] as isize;
        let nc = c as isize + D8X[dir] as isize;
        if nr < 0 || nc < 0 || nr >= h as isize || nc >= w as isize {
            if target_dep != 0 {
                trace.truncate(last_target_len);
            }
            return Some((trace, target_dep));
        }
        cur = (nr as usize) * w + (nc as usize);
    }

    let end_in_ancestor = trace.last().is_some_and(|&last| is_ancestor(last));
    if target_dep != 0 && !end_in_ancestor {
        trace.truncate(last_target_len);
        Some((trace, target_dep))
    } else {
        for &idx in &trace {
            trapped_in_pit[idx] = reject_gen;
        }
        None
    }
}

/// Delineates overland fill-and-spill flow paths connecting each nested depression to its
/// downstream receiving depression (or DEM boundary) once the upstream depression fills.
///
/// For each depression `A`, expands outward from `A`'s footprint in elevation order
/// (Priority-Flood) on `dem_refined` to locate the lowest saddle cell whose resolved D8
/// flow path drains away from `A`, then traces downhill into the receiving downstream
/// depression `B`. Opposing sibling paths across a shared saddle are resolved so only the
/// upstream (earlier-filling / higher) depression spills into the downstream basin.
pub fn delineate_spill_flow_paths_in_memory(
    dem_refined: &Array2D<f64>,
    depressions: &InMemoryDepressions,
    fill_time: &Array2D<f64>,
) -> Result<Vec<SpillFlowPath>> {
    delineate_spill_flow_paths_impl(dem_refined, depressions, fill_time, None)
}

/// Internal variant of [`delineate_spill_flow_paths_in_memory`] reusing precomputed
/// resolved D8 flow directions (`d8_flow_directions_resolved`) across pipeline stages.
pub(crate) fn delineate_spill_flow_paths_with_flowdirs(
    dem_refined: &Array2D<f64>,
    depressions: &InMemoryDepressions,
    fill_time: &Array2D<f64>,
    flowdirs: &Array2D<D8Flowdir>,
) -> Result<Vec<SpillFlowPath>> {
    if flowdirs.width() != dem_refined.width() || flowdirs.height() != dem_refined.height() {
        return Err(Error::DimensionMismatch(format!(
            "flowdirs ({}x{}) does not match DEM ({}x{})",
            flowdirs.width(),
            flowdirs.height(),
            dem_refined.width(),
            dem_refined.height()
        )));
    }
    delineate_spill_flow_paths_impl(dem_refined, depressions, fill_time, Some(flowdirs))
}

fn delineate_spill_flow_paths_impl(
    dem_refined: &Array2D<f64>,
    depressions: &InMemoryDepressions,
    fill_time: &Array2D<f64>,
    precomputed_flowdirs: Option<&Array2D<D8Flowdir>>,
) -> Result<Vec<SpillFlowPath>> {
    let w = dem_refined.width();
    let h = dem_refined.height();
    let n = w * h;
    if n == 0 || depressions.depressions.is_empty() {
        return Ok(Vec::new());
    }
    if depressions.depression_id.width() != w || depressions.depression_id.height() != h {
        return Err(Error::DimensionMismatch(format!(
            "depression_id ({}x{}) does not match DEM ({w}x{h})",
            depressions.depression_id.width(),
            depressions.depression_id.height()
        )));
    }
    if fill_time.width() != w || fill_time.height() != h {
        return Err(Error::DimensionMismatch(format!(
            "fill_time ({}x{}) does not match DEM ({w}x{h})",
            fill_time.width(),
            fill_time.height()
        )));
    }

    let owned_flowdirs;
    let flowdirs = match precomputed_flowdirs {
        Some(f) => f,
        None => {
            owned_flowdirs = d8_flow_directions_resolved(dem_refined)?;
            &owned_flowdirs
        }
    };
    let fdata = flowdirs.data();
    let exterior_nodata = compute_exterior_nodata_mask(fdata, w, h);
    let zdata = dem_refined.data();
    let z_nd = dem_refined.no_data();
    let dep_ids = depressions.depression_id.data();
    let ft_data = fill_time.data();
    let ft_nd = fill_time.no_data();

    // Build parent/children lookup tables for the nested depression tree.
    let mut children_map: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut parent_map: HashMap<u32, u32> = HashMap::new();
    let mut dep_by_id: HashMap<u32, &crate::slicing::NestedDepression> = HashMap::new();
    for d in &depressions.depressions {
        dep_by_id.insert(d.id, d);
        children_map.insert(d.id, d.children_ids.clone());
        if d.parent_id > 0 {
            parent_map.insert(d.id, d.parent_id);
        }
        for &cid in &d.children_ids {
            parent_map.entry(cid).or_insert(d.id);
        }
    }

    // Group pixel indices by innermost depression ID once (O(N)).
    let mut pixels_by_id: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, &did) in dep_ids.iter().enumerate() {
        if did > 0 {
            pixels_by_id.entry(did as u32).or_default().push(idx);
        }
    }

    // Process from lowest level upward so child spills are discovered deterministically.
    let mut ordered_deps: Vec<&crate::slicing::NestedDepression> = depressions
        .depressions
        .iter()
        .filter(|d| parent_map.contains_key(&d.id) || depressions.num_regions > 1)
        .collect();
    ordered_deps.sort_by_key(|d| (d.level, d.id));
    if ordered_deps.is_empty() {
        return Ok(Vec::new());
    }

    let search_one = |dep: &crate::slicing::NestedDepression,
                      scratch: &mut OutletSearchScratch|
     -> Option<SpillFlowPath> {
        // Only delineate inter-depression spill paths for nested depressions (those enclosed
        // by a parent) OR when multiple top-level sink regions exist. A single top-level root
        // covering the entire basin spills off the DEM boundary only after everything is full.
        if !parent_map.contains_key(&dep.id) && depressions.num_regions <= 1 {
            return None;
        }

        // Collect all descendant IDs (including dep.id) and strictly enclosing ancestor IDs.
        let mut desc_ids: HashSet<u32> = HashSet::new();
        let mut stack = vec![dep.id];
        while let Some(cur_id) = stack.pop() {
            if desc_ids.insert(cur_id)
                && let Some(kids) = children_map.get(&cur_id)
            {
                stack.extend(kids.iter().copied());
            }
        }
        let mut ancestor_ids: HashSet<u32> = HashSet::new();
        let mut anc = parent_map.get(&dep.id).copied();
        while let Some(pid) = anc {
            ancestor_ids.insert(pid);
            anc = parent_map.get(&pid).copied();
        }

        // Gather source cell mask M_A.
        let mut source_cells: Vec<usize> = Vec::new();
        for &id in &desc_ids {
            if let Some(pts) = pixels_by_id.get(&id) {
                source_cells.extend(pts.iter().copied());
            }
        }
        if source_cells.is_empty() {
            return None;
        }

        // Compute baseline full-fill time of `dep` as the 95th-percentile valid `fill_time`
        // over `dep.id`'s own cells (falling back to all cells in `source_cells`). Once the
        // spill outlet cell `cell_indices[0]` is found below, `spill_time_h` is raised to at
        // least that outlet cell's valid fill time so spilling never starts before water
        // reaches the saddle rim.
        let mut rim_times: Vec<f64> = pixels_by_id
            .get(&dep.id)
            .into_iter()
            .flatten()
            .filter_map(|&idx| {
                let ft = ft_data[idx];
                (ft.is_finite() && !ft.rd_eq(ft_nd) && ft >= 0.0).then_some(ft)
            })
            .collect();
        if rim_times.is_empty() {
            rim_times = source_cells
                .iter()
                .filter_map(|&idx| {
                    let ft = ft_data[idx];
                    (ft.is_finite() && !ft.rd_eq(ft_nd) && ft >= 0.0).then_some(ft)
                })
                .collect();
        }
        if rim_times.is_empty() {
            return None;
        }
        rim_times.sort_by(f64::total_cmp);
        let p95_idx = ((rim_times.len() - 1) * 95) / 100;
        let baseline_spill_time_h = rim_times[p95_idx];

        scratch.pf_gen = scratch.pf_gen.wrapping_add(1);
        if scratch.pf_gen == 0 {
            scratch.visited_pf.fill(0);
            scratch.drains_to_source.fill(0);
            scratch.trapped_in_pit.fill(0);
            scratch.pf_gen = 1;
        }
        let pf_gen = scratch.pf_gen;
        for &idx in &source_cells {
            scratch.in_source[idx] = true;
            scratch.visited_pf[idx] = pf_gen;
            scratch.parent_cell[idx] = usize::MAX;
        }

        // Seed min-heap with perimeter cells of M_A.
        scratch.heap.clear();
        for &idx in &source_cells {
            let r = idx / w;
            let c = idx % w;
            let mut on_perimeter = false;
            for d in 1..=8 {
                let nr = r as isize + D8Y[d] as isize;
                let nc = c as isize + D8X[d] as isize;
                if nr >= 0 && nc >= 0 && nr < h as isize && nc < w as isize {
                    let nidx = (nr as usize) * w + (nc as usize);
                    if !scratch.in_source[nidx] {
                        on_perimeter = true;
                        break;
                    }
                }
            }
            if on_perimeter {
                let z = zdata[idx];
                if z.is_finite() && !z.rd_eq(z_nd) {
                    scratch.heap.push(HeapCell { elev: z, idx });
                }
            }
        }

        let mut spill_elev = f64::NEG_INFINITY;
        let mut found_path: Option<(Vec<usize>, u32, f64)> = None;

        while let Some(HeapCell { elev, idx: cur }) = scratch.heap.pop() {
            if elev > spill_elev {
                spill_elev = elev;
            }
            if !scratch.in_source[cur] {
                scratch.trace_gen = scratch.trace_gen.wrapping_add(1);
                if scratch.trace_gen == 0 {
                    scratch.trace_seen.fill(0);
                    scratch.trace_gen = 1;
                }
                if let Some((down_trace, target_dep)) = trace_downstream_away_from_source(
                    cur,
                    w,
                    h,
                    fdata,
                    &exterior_nodata,
                    dep_ids,
                    &scratch.in_source,
                    &desc_ids,
                    &ancestor_ids,
                    &mut scratch.drains_to_source,
                    &mut scratch.trapped_in_pit,
                    pf_gen,
                    &mut scratch.trace_seen,
                    scratch.trace_gen,
                ) {
                    // Backtrack from `cur` to the source rim cell in M_A.
                    let mut up_path = Vec::new();
                    let mut p = cur;
                    while p != usize::MAX {
                        up_path.push(p);
                        if scratch.in_source[p] {
                            break;
                        }
                        p = scratch.parent_cell[p];
                    }
                    up_path.reverse();
                    // Combine rim -> saddle (`up_path`) + saddle -> downstream (`down_trace[1..]`).
                    if down_trace.len() > 1 {
                        up_path.extend_from_slice(&down_trace[1..]);
                    }
                    found_path = Some((up_path, target_dep, spill_elev));
                    break;
                }
            }

            let r = cur / w;
            let c = cur % w;
            for d in 1..=8 {
                let nr = r as isize + D8Y[d] as isize;
                let nc = c as isize + D8X[d] as isize;
                if nr < 0 || nc < 0 || nr >= h as isize || nc >= w as isize {
                    continue;
                }
                let nidx = (nr as usize) * w + (nc as usize);
                if scratch.visited_pf[nidx] == pf_gen {
                    continue;
                }
                let nz = zdata[nidx];
                if !nz.is_finite() || nz.rd_eq(z_nd) {
                    continue;
                }
                scratch.visited_pf[nidx] = pf_gen;
                scratch.parent_cell[nidx] = cur;
                scratch.heap.push(HeapCell {
                    elev: nz,
                    idx: nidx,
                });
            }
        }

        // Clear source flags for the next depression.
        for &idx in &source_cells {
            scratch.in_source[idx] = false;
        }

        let (cell_indices, to_dep_id, s_elev) = found_path?;
        if cell_indices.len() < 2 {
            return None;
        }

        // Ensure spill_time_h is at least the selected outlet rim cell's fill time when valid,
        // falling back to the 95th-percentile basin fill time when outlet timing is unavailable.
        let outlet_ft = ft_data[cell_indices[0]];
        let spill_time_h = if outlet_ft.is_finite() && !outlet_ft.rd_eq(ft_nd) && outlet_ft >= 0.0 {
            baseline_spill_time_h.max(outlet_ft)
        } else {
            baseline_spill_time_h
        };

        // Compute merge_time_h from the interior overland channel cells (excluding source rim
        // and final target shoreline pixel).
        let interior = if cell_indices.len() > 2 {
            &cell_indices[1..cell_indices.len() - 1]
        } else {
            &cell_indices[..]
        };
        let mut max_saddle_ft = 0.0f64;
        let mut all_submerge = true;
        for &idx in interior {
            let ft = ft_data[idx];
            if ft.is_finite() && !ft.rd_eq(ft_nd) && ft >= 0.0 {
                if ft > max_saddle_ft {
                    max_saddle_ft = ft;
                }
            } else {
                all_submerge = false;
            }
        }
        let merge_time_h = if all_submerge {
            if max_saddle_ft <= spill_time_h + 1e-6 {
                // Saddle is already submerged when upstream fills; no visible overland channel.
                return None;
            }
            Some(max_saddle_ft)
        } else {
            None
        };

        let cells: Vec<(usize, usize)> = cell_indices
            .into_iter()
            .map(|idx| (idx % w, idx / w))
            .collect();

        Some(SpillFlowPath {
            from_dep_id: dep.id,
            from_level: dep.level,
            to_dep_id,
            spill_time_h,
            merge_time_h,
            spill_elev: s_elev,
            cells,
        })
    };

    #[cfg(feature = "parallel")]
    let mut raw_paths: Vec<SpillFlowPath> = {
        // Cap concurrent O(N) Priority-Flood scratch buffers (~25 bytes/cell on 64-bit) to a
        // fixed memory budget (256 MiB) so large DEMs never OOM from per-thread allocations.
        const MAX_SPILL_SCRATCH_BUDGET_BYTES: usize = 256 * 1024 * 1024;
        let per_scratch_bytes = n
            .saturating_mul(
                std::mem::size_of::<bool>()
                    + 4 * std::mem::size_of::<u32>()
                    + std::mem::size_of::<usize>(),
            )
            .max(1);
        let max_workers = (MAX_SPILL_SCRATCH_BUDGET_BYTES / per_scratch_bytes)
            .clamp(1, rayon::current_num_threads().min(ordered_deps.len()));

        if max_workers <= 1 || ordered_deps.len() < 4 {
            let mut scratch = OutletSearchScratch::new(n);
            ordered_deps
                .iter()
                .filter_map(|&dep| search_one(dep, &mut scratch))
                .collect()
        } else {
            let chunk_size = ordered_deps.len().div_ceil(max_workers);
            ordered_deps
                .par_chunks(chunk_size)
                .flat_map_iter(|chunk| {
                    let mut scratch = OutletSearchScratch::new(n);
                    let mut local = Vec::with_capacity(chunk.len());
                    for &dep in chunk {
                        if let Some(p) = search_one(dep, &mut scratch) {
                            local.push(p);
                        }
                    }
                    local
                })
                .collect()
        }
    };
    #[cfg(not(feature = "parallel"))]
    let mut raw_paths: Vec<SpillFlowPath> = {
        let mut scratch = OutletSearchScratch::new(n);
        ordered_deps
            .iter()
            .filter_map(|&dep| search_one(dep, &mut scratch))
            .collect()
    };

    // Deterministic order prior to sibling deduplication.
    raw_paths.sort_by_key(|p| (p.from_level, p.from_dep_id, p.to_dep_id));

    // Deduplicate opposing sibling spills (A -> B and B -> A) in O(P) via HashMap: keep only
    // the earlier-filling (or higher-floor) upstream basin spilling into the downstream receiver.
    let mut pair_to_idx: HashMap<(u32, u32), usize> = HashMap::with_capacity(raw_paths.len());
    for (i, p) in raw_paths.iter().enumerate() {
        if p.to_dep_id != 0 {
            pair_to_idx.entry((p.from_dep_id, p.to_dep_id)).or_insert(i);
        }
    }
    let mut keep = vec![true; raw_paths.len()];
    for i in 0..raw_paths.len() {
        if !keep[i] || raw_paths[i].to_dep_id == 0 {
            continue;
        }
        let rev_key = (raw_paths[i].to_dep_id, raw_paths[i].from_dep_id);
        if let Some(&j) = pair_to_idx.get(&rev_key)
            && j > i
            && keep[j]
        {
            let i_earlier = raw_paths[i].spill_time_h < raw_paths[j].spill_time_h - 1e-6;
            let j_earlier = raw_paths[j].spill_time_h < raw_paths[i].spill_time_h - 1e-6;
            if j_earlier {
                keep[i] = false;
            } else if i_earlier {
                keep[j] = false;
            } else {
                let i_min = dep_by_id
                    .get(&raw_paths[i].from_dep_id)
                    .map_or(0.0, |d| d.min_elev);
                let j_min = dep_by_id
                    .get(&raw_paths[j].from_dep_id)
                    .map_or(0.0, |d| d.min_elev);
                if j_min > i_min {
                    keep[i] = false;
                } else {
                    keep[j] = false;
                }
            }
        }
    }

    let mut result: Vec<SpillFlowPath> = raw_paths
        .into_iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(p))
        .collect();
    result.sort_by(|a, b| {
        a.spill_time_h
            .total_cmp(&b.spill_time_h)
            .then_with(|| a.from_dep_id.cmp(&b.from_dep_id))
    });
    Ok(result)
}

/// Computes cumulative per-step inundation metrics in O(W*H + num_steps) time without
/// rescanning the raster for each time step.
pub fn compute_inundation_step_summaries(
    sink: &Array2D<f64>,
    fill_time: &Array2D<f64>,
    num_steps: usize,
    time_step_h: f64,
) -> Vec<InundationStepSummary> {
    let (_, _, _, _, cell_area) = crate::region::safe_crs_metric_basis(
        &sink.projection,
        &sink.geotransform,
        sink.width(),
        sink.height(),
    );
    let sink_nd = sink.no_data();
    let total_sink_cells = sink
        .data()
        .iter()
        .filter(|&&v| v.is_finite() && !v.rd_eq(sink_nd))
        .count();

    let ft_nd = fill_time.no_data();
    let mut newly_wet = vec![0usize; num_steps];
    for &ft in fill_time.data() {
        if !ft.is_finite() || ft.rd_eq(ft_nd) || ft < 0.0 {
            continue;
        }
        let mut step_1based = if ft <= 0.0 {
            1usize
        } else {
            let est = (ft / time_step_h).ceil();
            if !est.is_finite() || est > num_steps as f64 + 1.0 {
                continue;
            }
            (est as usize).max(1)
        };
        // Guard against floating-point boundary rounding so the bucket matches `ft <= k * dt` exactly.
        while step_1based > 1 && ((step_1based - 1) as f64) * time_step_h >= ft {
            step_1based -= 1;
        }
        while step_1based <= num_steps && (step_1based as f64) * time_step_h < ft {
            step_1based += 1;
        }
        if step_1based <= num_steps {
            newly_wet[step_1based - 1] += 1;
        }
    }

    let mut steps = Vec::with_capacity(num_steps);
    let mut cumulative = 0usize;
    for (idx, count) in newly_wet.into_iter().enumerate() {
        cumulative += count;
        let k = idx + 1;
        let t_hours = k as f64 * time_step_h;
        steps.push(InundationStepSummary {
            step: k,
            time_hours: t_hours,
            inundated_cells: cumulative,
            inundated_area: cumulative as f64 * cell_area,
            inundated_fraction: if total_sink_cells > 0 {
                cumulative as f64 / total_sink_cells as f64
            } else {
                0.0
            },
        });
    }
    steps
}

/// Runs the end-to-end in-memory hydrology & inundation pipeline:
/// optional median filter → sink extraction → nested depression hierarchy →
/// nested catchment hierarchy → inundation simulation → O(N + steps) step summaries.
pub fn simulate_inundation_pipeline_in_memory(
    raw_dem: &Array2D<f64>,
    options: &InundationPipelineOptions,
) -> Result<InMemoryInundationPipeline> {
    let num_steps = validate_options(&options.simulation)?;
    let sim_opts = &options.simulation;

    let smoothed;
    let dem = if options.kernel_size > 1 {
        smoothed = median_filter(raw_dem, options.kernel_size)?;
        &smoothed
    } else {
        raw_dem
    };

    let sinks = extract_sinks_in_memory(dem, sim_opts.min_size, Topology::D8)?;
    let depressions = delineate_depressions_in_memory(
        &sinks.sink,
        sim_opts.min_size,
        sim_opts.min_depth,
        sim_opts.interval,
    )?;
    let flowdirs = d8_flow_directions_resolved(&sinks.dem_refined)?;
    let (catchment_hierarchy, catchment_records) = delineate_catchment_hierarchy_with_flowdirs(
        &sinks.dem_refined,
        &depressions.depression_level,
        sim_opts.min_size,
        &flowdirs,
    )?;
    let (fill_time, num_regions) =
        simulate_inundation_in_memory(&sinks.sink, &catchment_hierarchy, sim_opts)?;
    let steps =
        compute_inundation_step_summaries(&sinks.sink, &fill_time, num_steps, sim_opts.time_step_h);
    let spill_paths = delineate_spill_flow_paths_with_flowdirs(
        &sinks.dem_refined,
        &depressions,
        &fill_time,
        &flowdirs,
    )?;

    Ok(InMemoryInundationPipeline {
        sinks,
        depressions,
        catchment_hierarchy,
        catchment_records,
        fill_time,
        num_regions,
        steps,
        spill_paths,
    })
}

/// Optional spatially variable hydrologic forcing and storm hyetograph inputs for
/// [`simulate_inundation_with_forcing_in_memory`].
#[derive(Debug, Clone, Default)]
pub struct InundationForcing<'a> {
    /// Optional per-cell effective runoff coefficient raster (`0.0..=1.0`).
    /// When `None`, spatially uniform `C = 1.0` is assumed.
    pub runoff_coeff: Option<&'a Array2D<f64>>,
    /// Optional per-cell vertical infiltration / karst swallow-hole loss rate raster (`cm/h`).
    pub infiltration_cm_h: Option<&'a Array2D<f64>>,
    /// Optional per-cell antecedent water depth raster (vertical DEM units `>= 0.0`) pre-filling
    /// depressions before storm onset.
    pub antecedent_depth: Option<&'a Array2D<f64>>,
    /// Optional piecewise-constant storm hyetograph as `(step_duration_h, intensity_cm_h)` pairs.
    /// When `Some`, overrides constant `options.rain_intensity_cm_h`.
    pub hyetograph: Option<&'a [(f64, f64)]>,
}

/// Computes scalar NRCS TR-55 storm runoff depth (mm) and effective runoff coefficient (`Q / P`)
/// from a uniform Curve Number `cn` in `(0, 100]`, precipitation depth `precip_mm > 0`, and
/// initial abstraction ratio `ia_ratio >= 0` (`Ia = ia_ratio * S`, standard TR-55 default `0.2`).
///
/// Returns `(runoff_mm, runoff_coeff)`.
pub fn scs_curve_number_runoff_scalar(
    cn: f64,
    precip_mm: f64,
    ia_ratio: f64,
) -> Result<(f64, f64)> {
    if !cn.is_finite() || cn <= 0.0 || cn > 100.0 {
        return Err(Error::InvalidArgument(format!(
            "cn must be finite and in (0, 100], got {cn}"
        )));
    }
    if !precip_mm.is_finite() || precip_mm <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "precip_mm must be finite and > 0, got {precip_mm}"
        )));
    }
    if !ia_ratio.is_finite() || ia_ratio < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ia_ratio must be finite and >= 0, got {ia_ratio}"
        )));
    }
    let s = 25_400.0 / cn - 254.0;
    if s <= 0.0 {
        return Ok((precip_mm, 1.0));
    }
    let ia = ia_ratio * s;
    if !s.is_finite() || !ia.is_finite() || precip_mm <= ia {
        Ok((0.0, 0.0))
    } else {
        let q = (precip_mm - ia).powi(2) / (precip_mm - ia + s);
        let rc = (q / precip_mm).clamp(0.0, 1.0);
        Ok((rc * precip_mm, rc))
    }
}

/// Converts an NRCS Curve Number (`CN` in `(0, 100]`) raster and storm precipitation
/// depth (`precip_mm > 0`) into a spatially variable effective runoff-coefficient raster
/// (`Q / P` in `[0, 1]`) using the NRCS TR-55 rainfall-runoff equation with configurable
/// initial abstraction ratio `ia_ratio >= 0` (`S = 25400 / CN - 254`, `Ia = ia_ratio * S`).
///
/// Non-finite and NoData CN cells propagate as NoData (`-9999.0`) in the output raster.
pub fn scs_curve_number_runoff_with_ia(
    cn: &Array2D<f64>,
    precip_mm: f64,
    ia_ratio: f64,
) -> Result<Array2D<f64>> {
    if !precip_mm.is_finite() || precip_mm <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "precip_mm must be finite and > 0, got {precip_mm}"
        )));
    }
    if !ia_ratio.is_finite() || ia_ratio < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "ia_ratio must be finite and >= 0, got {ia_ratio}"
        )));
    }
    const OUT_NODATA: f64 = -9999.0;
    let nd = cn.no_data();
    let data: Vec<f64> = cn
        .data()
        .iter()
        .map(|&v| {
            if !v.is_finite() || v.rd_eq(nd) {
                return OUT_NODATA;
            }
            if v <= 0.0 {
                return 0.0;
            }
            let c = v.min(100.0);
            let s = 25_400.0 / c - 254.0;
            if s <= 0.0 {
                return 1.0;
            }
            let ia = ia_ratio * s;
            if !s.is_finite() || !ia.is_finite() || precip_mm <= ia {
                0.0
            } else {
                let q = (precip_mm - ia).powi(2) / (precip_mm - ia + s);
                (q / precip_mm).clamp(0.0, 1.0)
            }
        })
        .collect();
    let mut out = Array2D::from_vec(cn.width(), cn.height(), data)?;
    out.copy_metadata_from(cn);
    out.set_no_data(OUT_NODATA);
    Ok(out)
}

/// Builds a spatially uniform effective runoff-coefficient raster aligned to `dem_path`
/// from a scalar NRCS Curve Number `cn_value` in `(0, 100]` and storm depth `precip_mm > 0`.
pub fn uniform_runoff_coeff_raster_for_cn(
    dem_path: impl AsRef<Path>,
    cn_value: f64,
    precip_mm: f64,
) -> Result<Array2D<f64>> {
    let dem_path = dem_path.as_ref();
    let (_, rc_scalar) = scs_curve_number_runoff_scalar(cn_value, precip_mm, 0.2)?;

    let (width, height, geotransform, projection) = if let Some(p_str) = dem_path.to_str()
        && let Ok(lazy) = terrio::open_raster_lazy(p_str)
    {
        let crs = lazy.crs();
        let proj = crs.to_wkt().or_else(|| crs.to_proj4()).unwrap_or_default();
        (lazy.width(), lazy.height(), lazy.geo_transform(), proj)
    } else {
        let dem = load_raster::<f64>(dem_path, None)?;
        (
            dem.width(),
            dem.height(),
            dem.geotransform,
            dem.projection.clone(),
        )
    };
    let n = width.checked_mul(height).ok_or_else(|| {
        Error::DimensionMismatch(format!("raster dimensions overflow ({width}x{height})"))
    })?;
    let mut rc_arr = Array2D::from_vec(width, height, vec![rc_scalar; n])?;
    rc_arr.geotransform = geotransform;
    rc_arr.projection = projection;
    rc_arr.set_no_data(-9999.0);
    Ok(rc_arr)
}

/// Converts an NRCS Curve Number (`CN` in `(0, 100]`) raster and storm precipitation
/// depth (`precip_mm > 0`) into a spatially variable effective runoff-coefficient raster
/// (`Q / P` in `[0, 1]`) using the standard NRCS TR-55 rainfall-runoff equation
/// (`S = 25400 / CN - 254`, `Ia = 0.2 * S`).
///
/// Non-finite and NoData CN cells propagate as NoData (`-9999.0`) in the output raster.
pub fn scs_curve_number_runoff(cn: &Array2D<f64>, precip_mm: f64) -> Result<Array2D<f64>> {
    scs_curve_number_runoff_with_ia(cn, precip_mm, 0.2)
}

/// Official NRCS TR-55 (1986) 24-hour synthetic rainfall distribution types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ScsStormType {
    /// Pacific maritime climate with wet winters and dry summers (peaks near `t/T = 0.417`).
    TypeI,
    /// Pacific Northwest coastal climate, least intense peak (peaks near `t/T = 0.333`).
    TypeIA,
    /// Interior continental U.S. convective storms, sharpest peak (peaks near `t/T = 0.500`).
    TypeII,
    /// Gulf of Mexico and Atlantic coastal tropical storm regime (peaks near `t/T = 0.500`).
    TypeIII,
}

impl std::str::FromStr for ScsStormType {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "i" | "1" | "type1" | "type_1" | "type-1" | "typei" | "type_i" | "type-i" => {
                Ok(Self::TypeI)
            }
            "ia" | "1a" | "type1a" | "type_1a" | "type-1a" | "typeia" | "type_ia" | "type-ia" => {
                Ok(Self::TypeIA)
            }
            "ii" | "2" | "type2" | "type_2" | "type-2" | "typeii" | "type_ii" | "type-ii" => {
                Ok(Self::TypeII)
            }
            "iii" | "3" | "type3" | "type_3" | "type-3" | "typeiii" | "type_iii" | "type-iii" => {
                Ok(Self::TypeIII)
            }
            other => Err(Error::InvalidArgument(format!(
                "unknown SCS storm type '{other}'; expected TypeI, TypeIA, TypeII, or TypeIII"
            ))),
        }
    }
}

/// Generates a piecewise-constant NRCS TR-55 synthetic design storm hyetograph
/// (`TypeI`, `TypeIA`, `TypeII`, or `TypeIII`) as `(step_duration_h, intensity_cm_h)` pairs
/// whose cumulative depth equals `total_precip_mm`.
pub fn scs_hyetograph(
    storm_type: ScsStormType,
    total_precip_mm: f64,
    duration_h: f64,
    time_step_h: f64,
) -> Result<Vec<(f64, f64)>> {
    if !total_precip_mm.is_finite() || total_precip_mm <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "total_precip_mm must be finite and > 0, got {total_precip_mm}"
        )));
    }
    if !duration_h.is_finite()
        || duration_h <= 0.0
        || !time_step_h.is_finite()
        || time_step_h <= 0.0
    {
        return Err(Error::InvalidArgument(
            "duration_h and time_step_h must be finite and > 0".into(),
        ));
    }

    // Standard 24-h NRCS TR-55 Appendix B dimensionless cumulative rainfall tables `(t/T, P/P_tot)`.
    const TYPE1: &[(f64, f64)] = &[
        (0.0, 0.000),
        (2.0 / 24.0, 0.035),
        (4.0 / 24.0, 0.076),
        (6.0 / 24.0, 0.125),
        (7.0 / 24.0, 0.156),
        (8.0 / 24.0, 0.194),
        (8.5 / 24.0, 0.219),
        (9.0 / 24.0, 0.254),
        (9.5 / 24.0, 0.303),
        (9.75 / 24.0, 0.362),
        (10.0 / 24.0, 0.515),
        (10.5 / 24.0, 0.583),
        (11.0 / 24.0, 0.624),
        (11.5 / 24.0, 0.654),
        (12.0 / 24.0, 0.682),
        (13.0 / 24.0, 0.727),
        (14.0 / 24.0, 0.767),
        (16.0 / 24.0, 0.830),
        (20.0 / 24.0, 0.926),
        (1.0, 1.000),
    ];
    const TYPE1A: &[(f64, f64)] = &[
        (0.0, 0.000),
        (2.0 / 24.0, 0.050),
        (4.0 / 24.0, 0.116),
        (6.0 / 24.0, 0.206),
        (7.0 / 24.0, 0.268),
        (7.5 / 24.0, 0.310),
        (8.0 / 24.0, 0.425),
        (8.5 / 24.0, 0.480),
        (9.0 / 24.0, 0.520),
        (9.5 / 24.0, 0.550),
        (10.0 / 24.0, 0.577),
        (11.0 / 24.0, 0.624),
        (12.0 / 24.0, 0.664),
        (13.0 / 24.0, 0.701),
        (14.0 / 24.0, 0.736),
        (16.0 / 24.0, 0.800),
        (20.0 / 24.0, 0.906),
        (1.0, 1.000),
    ];
    const TYPE2: &[(f64, f64)] = &[
        (0.000, 0.000),
        (0.083, 0.022),
        (0.167, 0.048),
        (0.250, 0.080),
        (0.333, 0.120),
        (0.417, 0.181),
        (0.458, 0.235),
        (0.479, 0.283),
        (0.490, 0.357),
        (0.500, 0.663),
        (0.521, 0.735),
        (0.542, 0.772),
        (0.583, 0.820),
        (0.667, 0.880),
        (0.750, 0.922),
        (0.833, 0.952),
        (0.917, 0.977),
        (1.000, 1.000),
    ];
    const TYPE3: &[(f64, f64)] = &[
        (0.0, 0.000),
        (2.0 / 24.0, 0.020),
        (4.0 / 24.0, 0.043),
        (6.0 / 24.0, 0.072),
        (8.0 / 24.0, 0.114),
        (9.0 / 24.0, 0.148),
        (10.0 / 24.0, 0.189),
        (11.0 / 24.0, 0.250),
        (11.5 / 24.0, 0.298),
        (11.75 / 24.0, 0.339),
        (12.0 / 24.0, 0.500),
        (12.25 / 24.0, 0.661),
        (12.5 / 24.0, 0.702),
        (13.0 / 24.0, 0.751),
        (14.0 / 24.0, 0.811),
        (16.0 / 24.0, 0.886),
        (18.0 / 24.0, 0.928),
        (20.0 / 24.0, 0.957),
        (22.0 / 24.0, 0.980),
        (1.0, 1.000),
    ];

    let table: &[(f64, f64)] = match storm_type {
        ScsStormType::TypeI => TYPE1,
        ScsStormType::TypeIA => TYPE1A,
        ScsStormType::TypeII => TYPE2,
        ScsStormType::TypeIII => TYPE3,
    };

    let interp = |u: f64| -> f64 {
        let u = u.clamp(0.0, 1.0);
        for w in table.windows(2) {
            if u <= w[1].0 {
                let f = if w[1].0 > w[0].0 {
                    (u - w[0].0) / (w[1].0 - w[0].0)
                } else {
                    0.0
                };
                return w[0].1 + f * (w[1].1 - w[0].1);
            }
        }
        1.0
    };
    let raw_steps = ((duration_h / time_step_h) - 1e-12).ceil().max(1.0);
    if !raw_steps.is_finite() || raw_steps > MAX_SIMULATION_STEPS as f64 {
        return Err(Error::InvalidArgument(format!(
            "hyetograph requires {raw_steps} steps (duration_h={duration_h}, time_step_h={time_step_h}), exceeding MAX_SIMULATION_STEPS ({MAX_SIMULATION_STEPS})"
        )));
    }
    let n_steps = raw_steps as usize;
    let t_eps = 1e-12 * duration_h.max(1.0);
    let mut out = Vec::with_capacity(n_steps);
    let mut prev_t = 0.0f64;
    let mut prev_frac = 0.0f64;
    for k in 1..=n_steps {
        if prev_t >= duration_h - t_eps {
            break;
        }
        let t = if k == n_steps {
            duration_h
        } else {
            (k as f64 * time_step_h).min(duration_h)
        };
        let dt = t - prev_t;
        if dt <= 0.0 {
            break;
        }
        let frac = interp(t / duration_h);
        let d_mm = ((frac - prev_frac) * total_precip_mm).max(0.0);
        let intensity_cm_h = (d_mm / 10.0) / dt;
        if !intensity_cm_h.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "SCS hyetograph step {k} produced non-finite intensity ({intensity_cm_h})"
            )));
        }
        out.push((dt, intensity_cm_h));
        prev_t = t;
        prev_frac = frac;
    }
    if out.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "duration_h={duration_h} is too short to produce a hyetograph step"
        )));
    }
    Ok(out)
}

/// Generates a piecewise-constant SCS Type II design storm hyetograph as
/// `(step_duration_h, intensity_cm_h)` pairs whose cumulative depth equals `total_precip_mm`.
pub fn scs_type2_hyetograph(
    total_precip_mm: f64,
    duration_h: f64,
    time_step_h: f64,
) -> Result<Vec<(f64, f64)>> {
    scs_hyetograph(
        ScsStormType::TypeII,
        total_precip_mm,
        duration_h,
        time_step_h,
    )
}

/// Generates a Chow, Maidment & Mays (1988) alternating-block design storm hyetograph
/// `[(time_step_h, intensity_cm_h)]` from an IDF intensity curve sampled at durations
/// `d_k = (k + 1) * time_step_h`.
///
/// Places the largest incremental rainfall block at the storm center `(n - 1) / 2` and
/// alternates descending blocks to the right and left, conserving total rainfall depth
/// `idf_intensities_cm_h.last() * n * time_step_h` exactly.
pub fn alternating_block_hyetograph(
    idf_intensities_cm_h: &[f64],
    time_step_h: f64,
) -> Result<Vec<(f64, f64)>> {
    if idf_intensities_cm_h.is_empty() {
        return Err(Error::InvalidArgument(
            "idf_intensities_cm_h must not be empty".into(),
        ));
    }
    if idf_intensities_cm_h.len() > MAX_SIMULATION_STEPS {
        return Err(Error::InvalidArgument(format!(
            "idf_intensities_cm_h length ({}) exceeds MAX_SIMULATION_STEPS ({MAX_SIMULATION_STEPS})",
            idf_intensities_cm_h.len()
        )));
    }
    if !time_step_h.is_finite() || time_step_h <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "time_step_h must be finite and > 0, got {time_step_h}"
        )));
    }

    let n = idf_intensities_cm_h.len();
    let mut blocks_cm_h = Vec::with_capacity(n);
    let mut prev_cum_cm = 0.0f64;
    for (k, &intensity) in idf_intensities_cm_h.iter().enumerate() {
        if !intensity.is_finite() || intensity < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "invalid IDF intensity at index {k}: {intensity} (must be finite and >= 0)"
            )));
        }
        let dur_h = (k + 1) as f64 * time_step_h;
        let cum_cm = intensity * dur_h;
        if !cum_cm.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "IDF cumulative rainfall overflowed at step {k}"
            )));
        }
        if cum_cm + 1e-12 < prev_cum_cm {
            return Err(Error::InvalidArgument(format!(
                "IDF cumulative rainfall decreased at step {k}: {cum_cm:.6} cm < {prev_cum_cm:.6} cm"
            )));
        }
        let inc_cm = (cum_cm - prev_cum_cm).max(0.0);
        let block_intensity = inc_cm / time_step_h;
        if !block_intensity.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "alternating-block intensity overflowed at step {k}"
            )));
        }
        blocks_cm_h.push(block_intensity);
        prev_cum_cm = cum_cm.max(prev_cum_cm);
    }

    // Sort descending so the largest incremental block sits at storm center.
    blocks_cm_h.sort_by(|a, b| b.total_cmp(a));

    let mut ordered = vec![0.0f64; n];
    let center = (n - 1) / 2;
    ordered[center] = blocks_cm_h[0];
    let mut idx = 1usize;
    let mut offset = 1usize;
    while idx < n {
        if center + offset < n {
            ordered[center + offset] = blocks_cm_h[idx];
            idx += 1;
        }
        if idx < n && center >= offset {
            ordered[center - offset] = blocks_cm_h[idx];
            idx += 1;
        }
        offset += 1;
    }

    Ok(ordered
        .into_iter()
        .map(|inten| (time_step_h, inten))
        .collect())
}

/// Generates a Keifer & Chu (1957) Chicago design storm hyetograph
/// `[(dt_h, intensity_cm_h)]` from a Sherman IDF curve `i(t_min) = a / (t_min + b)^c`
/// (with `i` in `cm/h` and `t_min` in minutes) and storm advancement coefficient
/// `r in (0, 1)`.
///
/// Uses the exact analytical cumulative integral of the Chicago storm so total rainfall
/// depth equals `duration_h * a / (duration_h * 60 + b)^c` to machine precision across
/// all valid parameters (including `b == 0.0`).
pub fn chicago_hyetograph(
    a: f64,
    b: f64,
    c: f64,
    r: f64,
    duration_h: f64,
    time_step_h: f64,
) -> Result<Vec<(f64, f64)>> {
    if !a.is_finite() || a <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "Chicago IDF parameter a must be finite and > 0, got {a}"
        )));
    }
    if !b.is_finite() || b < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "Chicago IDF parameter b must be finite and >= 0, got {b}"
        )));
    }
    if !c.is_finite() || c <= 0.0 || c >= 1.0 {
        return Err(Error::InvalidArgument(format!(
            "Chicago IDF parameter c must be finite and in (0, 1), got {c}"
        )));
    }
    if !r.is_finite() || r <= 0.0 || r >= 1.0 {
        return Err(Error::InvalidArgument(format!(
            "Chicago peak-time ratio r must be finite and in (0, 1), got {r}"
        )));
    }
    if !duration_h.is_finite()
        || duration_h <= 0.0
        || !time_step_h.is_finite()
        || time_step_h <= 0.0
    {
        return Err(Error::InvalidArgument(
            "duration_h and time_step_h must be finite and > 0".into(),
        ));
    }

    let raw_steps = ((duration_h / time_step_h) - 1e-12).ceil().max(1.0);
    if !raw_steps.is_finite() || raw_steps > MAX_SIMULATION_STEPS as f64 {
        return Err(Error::InvalidArgument(format!(
            "chicago_hyetograph requires {raw_steps} steps, exceeding MAX_SIMULATION_STEPS ({MAX_SIMULATION_STEPS})"
        )));
    }
    let n_steps = raw_steps as usize;
    let total_min = duration_h * 60.0;
    let t_peak_min = r * total_min;

    // Exact cumulative IDF rainfall depth in cm for duration `d_min` minutes:
    // P_idf(d_min) = (d_min / 60) * a / (d_min + b)^c.
    let p_idf_cm = |d_min: f64| -> f64 {
        if d_min <= 0.0 {
            0.0
        } else {
            (d_min / 60.0) * a / (d_min + b).powf(c)
        }
    };
    let p_tot_cm = p_idf_cm(total_min);
    if !p_tot_cm.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "Chicago hyetograph total depth overflowed to non-finite value ({p_tot_cm})"
        )));
    }
    let cum_cm = |t_min: f64| -> f64 {
        let t_clamped = t_min.clamp(0.0, total_min);
        if t_clamped <= t_peak_min {
            r * p_tot_cm - r * p_idf_cm((t_peak_min - t_clamped) / r)
        } else {
            r * p_tot_cm + (1.0 - r) * p_idf_cm((t_clamped - t_peak_min) / (1.0 - r))
        }
    };

    let t_eps = 1e-12 * duration_h.max(1.0);
    let mut out = Vec::with_capacity(n_steps);
    let mut prev_t_h = 0.0f64;
    let mut prev_p_cm = 0.0f64;
    for k in 1..=n_steps {
        if prev_t_h >= duration_h - t_eps {
            break;
        }
        let t_h = if k == n_steps {
            duration_h
        } else {
            (k as f64 * time_step_h).min(duration_h)
        };
        let dt_h = t_h - prev_t_h;
        if dt_h <= 0.0 {
            break;
        }
        let p_cm = cum_cm(t_h * 60.0);
        if !p_cm.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "Chicago hyetograph step {k} produced non-finite cumulative depth ({p_cm})"
            )));
        }
        let dp_cm = (p_cm - prev_p_cm).max(0.0);
        let intensity_cm_h = dp_cm / dt_h;
        if !intensity_cm_h.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "Chicago hyetograph step {k} produced non-finite intensity ({intensity_cm_h})"
            )));
        }
        out.push((dt_h, intensity_cm_h));
        prev_t_h = t_h;
        prev_p_cm = p_cm;
    }
    if out.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "duration_h={duration_h} is too short to produce a hyetograph step"
        )));
    }
    Ok(out)
}

/// Parses a rain-gauge hyetograph CSV string into `(dt_h, intensity_cm_h)` pairs.
///
/// Supported header formats (case-insensitive, whitespace trimmed, blank and `#` comment
/// lines ignored):
/// - `dt_h,intensity_cm_h`: step duration in hours (`> 0`) and rainfall intensity in `cm/h` (`>= 0`).
/// - `time_h,precip_mm`: strictly increasing elapsed timestamps in hours (an optional initial
///   `0.0,0.0` anchor row is accepted) and incremental precipitation depth in `mm` (`>= 0`)
///   over each interval `(prev_time_h, time_h]`.
pub fn parse_hyetograph_csv(csv_text: &str) -> Result<Vec<(f64, f64)>> {
    #[derive(Clone, Copy)]
    enum CsvMode {
        DtIntensity,
        TimePrecip,
    }

    let trimmed_text = csv_text.strip_prefix('\u{feff}').unwrap_or(csv_text);
    let mut mode: Option<CsvMode> = None;
    let mut out: Vec<(f64, f64)> = Vec::new();
    let mut prev_time_h = 0.0f64;
    let mut saw_first_time_row = false;

    for (line_idx, raw_line) in trimmed_text.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() != 2 {
            return Err(Error::InvalidArgument(format!(
                "hyetograph CSV line {line_no}: expected 2 columns, got {}",
                parts.len()
            )));
        }

        let Some(active_mode) = mode else {
            let h0 = parts[0].to_ascii_lowercase();
            let h1 = parts[1].to_ascii_lowercase();
            mode = match (h0.as_str(), h1.as_str()) {
                ("dt_h", "intensity_cm_h") => Some(CsvMode::DtIntensity),
                ("time_h", "precip_mm") => Some(CsvMode::TimePrecip),
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "hyetograph CSV line {line_no}: unrecognized header '{},{}'; expected 'dt_h,intensity_cm_h' or 'time_h,precip_mm'",
                        parts[0], parts[1]
                    )));
                }
            };
            continue;
        };

        let v0: f64 = parts[0].parse().map_err(|_| {
            Error::InvalidArgument(format!(
                "hyetograph CSV line {line_no}: invalid numeric value '{}'",
                parts[0]
            ))
        })?;
        let v1: f64 = parts[1].parse().map_err(|_| {
            Error::InvalidArgument(format!(
                "hyetograph CSV line {line_no}: invalid numeric value '{}'",
                parts[1]
            ))
        })?;
        if !v0.is_finite() || !v1.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "hyetograph CSV line {line_no}: values must be finite"
            )));
        }

        match active_mode {
            CsvMode::DtIntensity => {
                if v0 <= 0.0 || v1 < 0.0 {
                    return Err(Error::InvalidArgument(format!(
                        "hyetograph CSV line {line_no}: require dt_h > 0 and intensity_cm_h >= 0, got ({v0}, {v1})"
                    )));
                }
                out.push((v0, v1));
            }
            CsvMode::TimePrecip => {
                if v1 < 0.0 {
                    return Err(Error::InvalidArgument(format!(
                        "hyetograph CSV line {line_no}: precip_mm must be >= 0, got {v1}"
                    )));
                }
                if !saw_first_time_row && v0 == 0.0 {
                    if v1 > 0.0 {
                        return Err(Error::InvalidArgument(format!(
                            "hyetograph CSV line {line_no}: non-zero precip_mm ({v1}) at time_h = 0"
                        )));
                    }
                    saw_first_time_row = true;
                    prev_time_h = 0.0;
                    continue;
                }
                if v0 <= prev_time_h {
                    return Err(Error::InvalidArgument(format!(
                        "hyetograph CSV line {line_no}: time_h ({v0}) must strictly increase past {prev_time_h}"
                    )));
                }
                let dt_h = v0 - prev_time_h;
                let intensity_cm_h = (v1 / 10.0) / dt_h;
                if !intensity_cm_h.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "hyetograph CSV line {line_no}: interval dt_h={dt_h} produces non-finite intensity"
                    )));
                }
                out.push((dt_h, intensity_cm_h));
                prev_time_h = v0;
                saw_first_time_row = true;
            }
        }

        if out.len() > MAX_SIMULATION_STEPS {
            return Err(Error::InvalidArgument(format!(
                "hyetograph CSV exceeds MAX_SIMULATION_STEPS ({MAX_SIMULATION_STEPS})"
            )));
        }
    }

    if out.is_empty() {
        return Err(Error::InvalidArgument(
            "hyetograph CSV contains no rainfall steps".into(),
        ));
    }
    Ok(out)
}

/// Maximum CSV file size (64 MiB) accepted by [`load_hyetograph_csv`] to prevent
/// unbounded memory allocation on malformed or oversized inputs.
const MAX_HYETOGRAPH_CSV_BYTES: u64 = 64 * 1024 * 1024;

/// Loads a rain-gauge hyetograph CSV file (`dt_h,intensity_cm_h` or `time_h,precip_mm`)
/// into `(dt_h, intensity_cm_h)` pairs.
pub fn load_hyetograph_csv(path: impl AsRef<Path>) -> Result<Vec<(f64, f64)>> {
    use std::io::Read as _;
    let path = path.as_ref();
    let file = File::open(path)?;
    if let Ok(meta) = file.metadata()
        && meta.len() > MAX_HYETOGRAPH_CSV_BYTES
    {
        return Err(Error::InvalidArgument(format!(
            "hyetograph CSV '{}' ({} bytes) exceeds maximum allowed size ({MAX_HYETOGRAPH_CSV_BYTES} bytes)",
            path.display(),
            meta.len()
        )));
    }
    let mut text = String::new();
    let read_bytes = file
        .take(MAX_HYETOGRAPH_CSV_BYTES + 1)
        .read_to_string(&mut text)?;
    if read_bytes as u64 > MAX_HYETOGRAPH_CSV_BYTES {
        return Err(Error::InvalidArgument(format!(
            "hyetograph CSV '{}' exceeds maximum allowed size ({MAX_HYETOGRAPH_CSV_BYTES} bytes)",
            path.display()
        )));
    }
    parse_hyetograph_csv(&text)
}

/// Scales an optional base runoff-coefficient raster by a spatially variable storm
/// precipitation grid (`rainfall_grid_mm / reference_precip_mm`).
///
/// For each valid cell `(r, c)`:
/// `out(r, c) = C_base(r, c) * (rainfall_grid_mm(r, c) / reference_precip_mm)`,
/// where `C_base` defaults to `1.0` when `base_runoff_coeff` is `None`.
///
/// Masked NoData cells in either `rainfall_grid_mm` or `base_runoff_coeff` are written as
/// `0.0` (zero effective runoff) rather than NoData, preventing downstream
/// `InundationForcing::runoff_coeff` consumers (which default NoData cells to `C = 1.0`)
/// from inadvertently attributing full runoff to masked areas.
///
/// Validates grid alignment between `base_runoff_coeff` and `rainfall_grid_mm`, requires
/// `reference_precip_mm` to be finite and `> 0.0`, and validates that all non-NoData cells
/// in `rainfall_grid_mm` and `base_runoff_coeff` are finite and `>= 0.0`. To avoid clipping
/// when passing the output into `InundationForcing::runoff_coeff` (which clamps to
/// `[0.0, 1.0]`), normalize with `reference_precip_mm >= max(rainfall_grid_mm)` and pair
/// with a hyetograph scaled to `reference_precip_mm`.
pub fn scale_forcing_by_rainfall_grid(
    base_runoff_coeff: Option<&Array2D<f64>>,
    rainfall_grid_mm: &Array2D<f64>,
    reference_precip_mm: f64,
) -> Result<Array2D<f64>> {
    if !reference_precip_mm.is_finite() || reference_precip_mm <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "reference_precip_mm must be finite and > 0, got {reference_precip_mm}"
        )));
    }
    if let Some(base) = base_runoff_coeff {
        validate_grid_alignment(rainfall_grid_mm, base, "base_runoff_coeff")?;
    }

    const OUT_NODATA: f64 = -9999.0;
    let p_nd = rainfall_grid_mm.no_data();
    let p_data = rainfall_grid_mm.data();
    let base_info = base_runoff_coeff.map(|b| (b.data(), b.no_data()));

    let mut out_data = Vec::with_capacity(p_data.len());
    for (idx, &p) in p_data.iter().enumerate() {
        if p.rd_eq(p_nd) {
            out_data.push(0.0);
            continue;
        }
        if !p.is_finite() || p < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "rainfall_grid_mm contains invalid value {p} at cell {idx} (must be finite and >= 0)"
            )));
        }
        let c_base = match base_info {
            Some((bdata, bnd)) => {
                let bv = bdata[idx];
                if bv.rd_eq(bnd) {
                    out_data.push(0.0);
                    continue;
                }
                if !bv.is_finite() || bv < 0.0 {
                    return Err(Error::InvalidArgument(format!(
                        "base_runoff_coeff contains invalid value {bv} at cell {idx} (must be finite and >= 0)"
                    )));
                }
                bv.clamp(0.0, 1.0)
            }
            None => 1.0,
        };
        out_data.push(c_base * (p / reference_precip_mm));
    }

    let mut out = Array2D::from_vec(
        rainfall_grid_mm.width(),
        rainfall_grid_mm.height(),
        out_data,
    )?;
    out.copy_metadata_from(rainfall_grid_mm);
    out.set_no_data(OUT_NODATA);
    Ok(out)
}

/// Converts a raw rainfall hyetograph `[(dt_h, intensity_cm_h)]` into a time-varying
/// incremental SCS-CN excess-rainfall hyetograph `[(dt_h, excess_cm_h)]`, accounting
/// for initial abstraction `Ia = initial_abstraction_ratio * S` (standard NRCS TR-55
/// uses `0.2`; Hawkins et al. 2002 / NRCS NEH-630 updates recommend `0.05`).
///
/// Exact conservation properties:
/// - Initial steps while cumulative rainfall `P(t) <= Ia` emit exactly `0.0` cm/h.
/// - The cumulative excess depth across all returned steps equals the storm-total
///   SCS-CN runoff `Q(P_total)`.
pub fn scs_cn_incremental_hyetograph(
    raw_hyetograph: &[(f64, f64)],
    curve_number: f64,
    initial_abstraction_ratio: f64,
) -> Result<Vec<(f64, f64)>> {
    if raw_hyetograph.is_empty() {
        return Err(Error::InvalidArgument(
            "raw_hyetograph must not be empty".into(),
        ));
    }
    if !curve_number.is_finite() || curve_number <= 0.0 || curve_number > 100.0 {
        return Err(Error::InvalidArgument(format!(
            "curve_number must be finite and in (0, 100], got {curve_number}"
        )));
    }
    if !initial_abstraction_ratio.is_finite() || initial_abstraction_ratio < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "initial_abstraction_ratio must be finite and >= 0, got {initial_abstraction_ratio}"
        )));
    }
    for (idx, &(dt, intensity)) in raw_hyetograph.iter().enumerate() {
        if !dt.is_finite() || dt <= 0.0 || !intensity.is_finite() || intensity < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "invalid hyetograph step {idx}: dt={dt}, intensity_cm_h={intensity}"
            )));
        }
    }

    let s_mm = if (curve_number - 100.0).abs() <= 1e-12 {
        0.0
    } else {
        (25_400.0 / curve_number - 254.0).max(0.0)
    };
    let ia_mm = initial_abstraction_ratio * s_mm;

    let mut out = Vec::with_capacity(raw_hyetograph.len());
    let mut cum_p_mm = 0.0f64;
    let mut prev_q_mm = 0.0f64;

    for &(dt_h, intensity_cm_h) in raw_hyetograph {
        let dp_mm = dt_h * intensity_cm_h * 10.0;
        cum_p_mm += dp_mm;
        let cum_q_mm = if cum_p_mm <= ia_mm {
            0.0
        } else if s_mm <= 0.0 {
            cum_p_mm
        } else {
            let pe = cum_p_mm - ia_mm;
            (pe * pe) / (pe + s_mm)
        };
        let dq_mm = (cum_q_mm - prev_q_mm).max(0.0);
        prev_q_mm = cum_q_mm;
        let excess_cm_h = dq_mm / (dt_h * 10.0);
        out.push((dt_h, excess_cm_h));
    }

    Ok(out)
}

/// Green-Ampt physically based soil infiltration parameters (Green & Ampt, 1911;
/// Mein & Larson, 1973).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GreenAmptParams {
    /// Saturated hydraulic conductivity `K_s` in `cm/h` (must be finite and `> 0.0`).
    pub ks_cm_h: f64,
    /// Wetting-front capillary suction head `psi` in `cm` (must be finite and `>= 0.0`).
    pub psi_cm: f64,
    /// Initial soil moisture deficit `delta_theta = theta_s - theta_i` in `(0.0, 1.0]`.
    pub delta_theta: f64,
}

impl GreenAmptParams {
    /// Validates Green-Ampt soil parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.ks_cm_h.is_finite() || self.ks_cm_h <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "ks_cm_h must be finite and > 0, got {}",
                self.ks_cm_h
            )));
        }
        if !self.psi_cm.is_finite() || self.psi_cm < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "psi_cm must be finite and >= 0, got {}",
                self.psi_cm
            )));
        }
        if !self.delta_theta.is_finite() || self.delta_theta <= 0.0 || self.delta_theta > 1.0 {
            return Err(Error::InvalidArgument(format!(
                "delta_theta must be finite and in (0, 1], got {}",
                self.delta_theta
            )));
        }
        Ok(())
    }
}

/// Evaluates the instantaneous Green-Ampt infiltration capacity `f(F)` in `cm/h`:
/// `f = K_s * (1 + psi * delta_theta / F)` for `F > 0`.
///
/// Returns `f64::INFINITY` when `F <= 0` and `psi * delta_theta > 0`, or `K_s` when
/// `psi == 0`.
pub fn green_ampt_infiltration_rate_cm_h(params: GreenAmptParams, cumulative_f_cm: f64) -> f64 {
    let m = params.psi_cm * params.delta_theta;
    if m <= 0.0 {
        return params.ks_cm_h;
    }
    if cumulative_f_cm <= 0.0 {
        return f64::INFINITY;
    }
    params.ks_cm_h * (1.0 + m / cumulative_f_cm)
}

/// Solves the implicit ponded Green-Ampt equation for cumulative infiltration `F_new` (cm)
/// over ponded duration `dt_h` (hours) starting from `f_old_cm` (cm):
///
/// `F_new - F_old - psi * delta_theta * ln((F_new + psi * delta_theta) / (F_old + psi * delta_theta)) = K_s * dt_h`
///
/// Uses safeguarded Newton-Raphson on the strictly convex, strictly increasing residual
/// to achieve `< 1e-13` relative precision across all valid parameter regimes, including
/// `f_old_cm == 0.0`.
pub(crate) fn solve_green_ampt_ponded(params: GreenAmptParams, f_old_cm: f64, dt_h: f64) -> f64 {
    if dt_h <= 0.0 {
        return f_old_cm.max(0.0);
    }
    let f_old = f_old_cm.max(0.0);
    let ks_dt = params.ks_cm_h * dt_h;
    let m = params.psi_cm * params.delta_theta;
    if m <= 0.0 {
        return f_old + ks_dt;
    }

    let g = |f: f64| -> f64 { (f - f_old) - m * ((f + m) / (f_old + m)).ln() - ks_dt };

    let mut lo = f_old + ks_dt;
    let mut hi = lo + (2.0 * m * ks_dt).sqrt().max(ks_dt);
    let mut expand_iters = 0usize;
    while g(hi) < 0.0 {
        if expand_iters >= 128 {
            return hi;
        }
        expand_iters += 1;
        let next_hi = lo + 2.0 * (hi - lo);
        if !next_hi.is_finite() || next_hi <= hi {
            return lo;
        }
        hi = next_hi;
    }

    let mut x = 0.5 * (lo + hi);
    for _ in 0..64 {
        let fx = g(x);
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let tol = 1e-13 * (1.0 + x);
        if fx.abs() <= tol || (hi - lo) <= tol {
            break;
        }
        let dfx = x / (x + m);
        let cand = if dfx > 1e-15 { x - fx / dfx } else { f64::NAN };
        if cand.is_finite() && cand > lo && cand < hi {
            x = cand;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    x
}

/// Computes step-integrated Green-Ampt infiltration and returns the resulting ponded
/// excess-rainfall hyetograph `[(dt_h, excess_cm_h)]` for a raw rainfall hyetograph
/// `[(dt_h, intensity_cm_h)]`.
///
/// Handles all three Mein-Larson regimes cleanly at every step:
/// 1. `i <= K_s`: no ponding possible; all rainfall infiltrates (`excess = 0`).
/// 2. `i > K_s` with `F_old < F_p`: computes exact mid-step ponding time
///    `dt_p = (F_p - F_old) / i` where `F_p = K_s * psi * delta_theta / (i - K_s)`
///    and integrates the implicit Green-Ampt equation over `dt - dt_p`.
/// 3. `i > K_s` with `F_old >= F_p`: integrates the implicit Green-Ampt equation
///    over the entire step `dt`.
pub fn green_ampt_hyetograph_losses(
    raw_hyetograph: &[(f64, f64)],
    params: GreenAmptParams,
) -> Result<Vec<(f64, f64)>> {
    params.validate()?;
    if raw_hyetograph.is_empty() {
        return Err(Error::InvalidArgument(
            "raw_hyetograph must not be empty".into(),
        ));
    }
    for (idx, &(dt, intensity)) in raw_hyetograph.iter().enumerate() {
        if !dt.is_finite() || dt <= 0.0 || !intensity.is_finite() || intensity < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "invalid hyetograph step {idx}: dt={dt}, intensity_cm_h={intensity}"
            )));
        }
    }

    let m = params.psi_cm * params.delta_theta;
    let ks = params.ks_cm_h;
    let mut cum_f_cm = 0.0f64;
    let mut out = Vec::with_capacity(raw_hyetograph.len());

    for &(dt_h, i_cm_h) in raw_hyetograph {
        let rain_cm = i_cm_h * dt_h;
        if i_cm_h <= ks {
            cum_f_cm += rain_cm;
            out.push((dt_h, 0.0));
            continue;
        }
        let fp = if m > 0.0 { ks * m / (i_cm_h - ks) } else { 0.0 };
        if cum_f_cm >= fp {
            let f_new = solve_green_ampt_ponded(params, cum_f_cm, dt_h);
            let df = (f_new - cum_f_cm).clamp(0.0, rain_cm);
            cum_f_cm += df;
            let excess_cm_h = ((rain_cm - df) / dt_h).max(0.0);
            out.push((dt_h, excess_cm_h));
        } else if cum_f_cm + rain_cm <= fp {
            cum_f_cm += rain_cm;
            out.push((dt_h, 0.0));
        } else {
            // Ponding begins mid-step at dt_p.
            let dt_p = (fp - cum_f_cm) / i_cm_h;
            let dt_rem = (dt_h - dt_p).max(0.0);
            let f_new = solve_green_ampt_ponded(params, fp, dt_rem);
            let df = (f_new - cum_f_cm).clamp(0.0, rain_cm);
            cum_f_cm += df;
            let excess_cm_h = ((rain_cm - df) / dt_h).max(0.0);
            out.push((dt_h, excess_cm_h));
        }
    }

    Ok(out)
}

/// Integrates cumulative storm rainfall / effective runoff depth (mm) up to `t_hours`.
///
/// When `hyetograph` is `Some`, integrates piecewise-constant `(dt_h, intensity_cm_h)` steps
/// up to `t_hours`. Otherwise uses constant `t_hours * rain_intensity_cm_h * 10.0`.
pub fn cumulative_runoff_mm(
    t_hours: f64,
    rain_intensity_cm_h: f64,
    hyetograph: Option<&[(f64, f64)]>,
) -> f64 {
    if !t_hours.is_finite() || t_hours <= 0.0 {
        return 0.0;
    }
    let Some(steps) = hyetograph else {
        return t_hours * rain_intensity_cm_h * 10.0;
    };
    let mut rem_t = t_hours;
    let mut total_mm = 0.0f64;
    for &(dt, intensity_cm_h) in steps {
        if rem_t <= 0.0 {
            break;
        }
        if dt <= 0.0 {
            continue;
        }
        let used = rem_t.min(dt);
        total_mm += used * intensity_cm_h * 10.0;
        rem_t -= used;
    }
    total_mm
}

/// Formats time-series inundation step summaries as CSV with integrated cumulative runoff (mm).
pub fn format_inundation_curve_csv(
    steps: &[InundationStepSummary],
    rain_intensity_cm_h: f64,
    hyetograph: Option<&[(f64, f64)]>,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::from(
        "step,time_hours,runoff_mm,inundated_cells,inundated_area,inundated_fraction\n",
    );
    for s in steps {
        let runoff_mm = cumulative_runoff_mm(s.time_hours, rain_intensity_cm_h, hyetograph);
        let _ = writeln!(
            out,
            "{},{:.4},{:.4},{},{:.4},{:.6}",
            s.step,
            s.time_hours,
            runoff_mm,
            s.inundated_cells,
            s.inundated_area,
            s.inundated_fraction
        );
    }
    out
}

/// Maps a required cumulative effective runoff depth (meters) onto elapsed time (hours)
/// along a piecewise-constant hyetograph `[(dt_h, intensity_cm_h)]`, deducting optional
/// continuous vertical loss rate `loss_m_h`.
///
/// `req_volume_m3` is the initial remaining deficit (`full_capacity_m3 - initial_storage`),
/// while `full_capacity_m3` is the empty-basin capacity so infiltration during dry/low-rain
/// steps can drain pre-existing antecedent water down to zero storage (`rem_vol <= full_capacity_m3`).
fn invert_hyetograph_time(
    req_volume_m3: f64,
    full_capacity_m3: f64,
    eff_cat_area_m2: f64,
    dep_area_m2: f64,
    loss_m_h: f64,
    hyetograph: &[(f64, f64)],
) -> f64 {
    if req_volume_m3 <= 0.0 {
        return 0.0;
    }
    let max_deficit = full_capacity_m3.max(req_volume_m3);
    let mut rem_vol = req_volume_m3;
    let mut elapsed_h = 0.0f64;
    for &(dt, rain_cm_h) in hyetograph {
        if dt <= 0.0 {
            continue;
        }
        let inflow_m3_h = eff_cat_area_m2 * (rain_cm_h / 100.0) - dep_area_m2 * loss_m_h;
        if inflow_m3_h > 0.0 {
            let step_vol = inflow_m3_h * dt;
            if step_vol >= rem_vol {
                return elapsed_h + rem_vol / inflow_m3_h;
            }
            rem_vol -= step_vol;
        } else if inflow_m3_h < 0.0 {
            // Vertical infiltration exceeds rainfall: stored water drains down to zero storage
            // (deficit capped at full slice capacity `max_deficit`).
            rem_vol = (rem_vol - inflow_m3_h * dt).min(max_deficit);
        }
        elapsed_h += dt;
    }
    f64::INFINITY
}

struct ForcedRegionFillTask {
    bbox: (usize, usize, usize, usize),
    roi_elev: Vec<f64>,
    roi_catchment: Vec<f64>,
    roi_weighted_catchment: Option<Vec<f64>>,
    roi_runoff_coeff: Option<Vec<f64>>,
    roi_infil_m_h: Option<Vec<f64>>,
    roi_antecedent: Option<Vec<f64>>,
}

fn region_fill_times_forced(
    task: &ForcedRegionFillTask,
    options: &SimulateInundationOptions,
    hyetograph: Option<&[(f64, f64)]>,
    metrics: (f64, f64, f64),
) -> Result<Vec<f64>> {
    let min_size = options.min_size;
    let min_depth = options.min_depth;
    let step = options.interval.abs();
    let rain_m_h = options.rain_intensity_cm_h / 100.0;
    let (_, _, cell_area) = metrics;
    let (r0, c0, r1, c1) = task.bbox;
    let bh = r1 - r0;
    let bw = c1 - c0;
    let mut img = task.roi_elev.clone();
    let mut fill_time = vec![f64::INFINITY; bw * bh];

    // Cells with antecedent depth > 0 are already inundated at t = 0.0 h.
    if let Some(ref ant) = task.roi_antecedent {
        for (ft, (&z, &h0)) in fill_time.iter_mut().zip(img.iter().zip(ant.iter())) {
            if z.is_finite() && h0 > 0.0 {
                *ft = 0.0;
            }
        }
    }

    let mut min_elev = f64::INFINITY;
    let mut max_elev = f64::NEG_INFINITY;
    for &v in &img {
        if v.is_finite() {
            if v < min_elev {
                min_elev = v;
            }
            if v > max_elev {
                max_elev = v;
            }
        }
    }
    if !min_elev.is_finite() || !max_elev.is_finite() {
        return Ok(fill_time);
    }

    let elev_span = (max_elev - min_elev).max(0.0);
    let est_slices = (elev_span / step).ceil();
    if !est_slices.is_finite() || est_slices > MAX_SLICES_PER_REGION as f64 {
        return Err(Error::InvalidArgument(format!(
            "interval={step} requires {est_slices} slices (exceeds MAX_SLICES_PER_REGION={MAX_SLICES_PER_REGION})"
        )));
    }
    if elev_span > 0.0 && max_elev - step >= max_elev {
        return Err(Error::InvalidArgument(format!(
            "interval={step} is smaller than floating-point precision at elevation {max_elev}"
        )));
    }

    let mut slice_idx = 0usize;
    loop {
        if slice_idx > 0 && elev_span == 0.0 {
            break;
        }
        if slice_idx > MAX_SLICES_PER_REGION {
            return Err(Error::InvalidArgument(format!(
                "inundation slicing exceeded MAX_SLICES_PER_REGION ({MAX_SLICES_PER_REGION})"
            )));
        }
        let elev = max_elev - (slice_idx as f64) * step;
        if slice_idx > 0 && elev <= min_elev {
            break;
        }
        slice_idx += 1;

        for v in &mut img {
            if v.is_finite() && *v > elev {
                *v = f64::NAN;
            }
        }

        let (label_objects, nb_labels) = region_group(&img, bw, bh, min_size, |v| v.is_finite());
        if nb_labels == 0 {
            break;
        }

        let objects = region_basic_stats(&label_objects, nb_labels, &img, bw, bh, cell_area);
        for obj in &objects {
            if obj.max_depth < min_depth {
                continue;
            }
            let (or0, oc0, or1, oc1) = obj.bbox;
            // Sample maximum valid catchment area across the slice (so compound slices do not
            // pick an inner child's catchment area from `first_pixel`) while computing remaining
            // unfilled volume (deducting antecedent water) and mean C / infiltration.
            let mut raw_cat = 0.0f64;
            let mut raw_eff_cat = 0.0f64;
            let mut ant_vol = 0.0f64;
            let mut c_sum = 0.0f64;
            let mut c_cnt = 0usize;
            let mut inf_sum = 0.0f64;
            let mut inf_cnt = 0usize;
            for r in or0..or1 {
                let off = r * bw;
                for c in oc0..oc1 {
                    if label_objects[off + c] != obj.label {
                        continue;
                    }
                    let cv = task.roi_catchment[off + c];
                    if cv.is_finite() && cv > raw_cat {
                        raw_cat = cv;
                    }
                    if let Some(ref wcat) = task.roi_weighted_catchment {
                        let wv = wcat[off + c];
                        if wv.is_finite() && wv > raw_eff_cat {
                            raw_eff_cat = wv;
                        }
                    }
                    if let Some(ref ant) = task.roi_antecedent {
                        let h0 = ant[off + c].max(0.0);
                        if h0 > 0.0 {
                            let cell_depth = (obj.max_elev - img[off + c]).max(0.0);
                            ant_vol += h0.min(cell_depth) * cell_area;
                        }
                    }
                    if let Some(ref rc) = task.roi_runoff_coeff {
                        c_sum += rc[off + c].clamp(0.0, 1.0);
                        c_cnt += 1;
                    }
                    if let Some(ref inf) = task.roi_infil_m_h {
                        inf_sum += inf[off + c].max(0.0);
                        inf_cnt += 1;
                    }
                }
            }
            let cat_area = if raw_cat > 0.0 { raw_cat } else { obj.area };
            if cat_area <= 0.0 {
                continue;
            }
            let rem_vol = if task.roi_antecedent.is_some() {
                (obj.volume - ant_vol).max(0.0)
            } else {
                obj.volume
            };
            let mean_c = if c_cnt > 0 { c_sum / c_cnt as f64 } else { 1.0 };
            let mean_inf_m_h = if inf_cnt > 0 {
                inf_sum / inf_cnt as f64
            } else {
                0.0
            };
            // When an upland catchment-weighted effective area raster is available, use it
            // directly instead of approximating upland runoff with the depression floor's mean C.
            let eff_cat = if task.roi_weighted_catchment.is_some() {
                if raw_cat > 0.0 {
                    raw_eff_cat
                } else {
                    obj.area * mean_c
                }
            } else {
                cat_area * mean_c
            };

            let t_fill = if rem_vol <= 0.0 {
                0.0
            } else if let Some(hyeto) = hyetograph {
                invert_hyetograph_time(rem_vol, obj.volume, eff_cat, obj.area, mean_inf_m_h, hyeto)
            } else {
                let net_q = eff_cat * rain_m_h - obj.area * mean_inf_m_h;
                if net_q <= 0.0 {
                    f64::INFINITY
                } else {
                    rem_vol / net_q
                }
            };
            if !t_fill.is_finite() {
                continue;
            }
            for r in or0..or1 {
                let off = r * bw;
                for c in oc0..oc1 {
                    if label_objects[off + c] == obj.label && t_fill < fill_time[off + c] {
                        fill_time[off + c] = t_fill;
                    }
                }
            }
        }
    }

    Ok(fill_time)
}

pub(crate) fn validate_grid_alignment<T: DemNum, U: DemNum>(
    reference: &Array2D<T>,
    candidate: &Array2D<U>,
    name: &str,
) -> Result<()> {
    let w = reference.width();
    let h = reference.height();
    let ref_gt = reference.geotransform;
    let cell_x = ref_gt[1].hypot(ref_gt[2]).max(1e-9);
    let cell_y = ref_gt[4].hypot(ref_gt[5]).max(1e-9);
    if candidate.width() != w || candidate.height() != h {
        return Err(Error::DimensionMismatch(format!(
            "{name} ({}x{}) does not match reference ({w}x{h})",
            candidate.width(),
            candidate.height()
        )));
    }
    for (k, (&a, &b)) in candidate.geotransform.iter().zip(ref_gt.iter()).enumerate() {
        let tol = match k {
            0 => 1e-3 * cell_x,
            3 => 1e-3 * cell_y,
            _ => 1e-6 * a.abs().max(b.abs()).max(1e-12),
        };
        if !a.is_finite() || !b.is_finite() || (a - b).abs() > tol {
            return Err(Error::DimensionMismatch(format!(
                "{name} geotransform[{k}] ({a}) does not match reference ({b})"
            )));
        }
    }
    if !reference.projection.is_empty()
        && !candidate.projection.is_empty()
        && let Ok(s_srs) = terrio::crs::SpatialRef::parse(&reference.projection)
        && !s_srs.is_unknown()
        && let Ok(a_srs) = terrio::crs::SpatialRef::parse(&candidate.projection)
        && !a_srs.is_unknown()
        && !s_srs.same_as(&a_srs)
    {
        return Err(Error::InvalidArgument(format!(
            "{name} CRS ({}) does not match reference CRS ({})",
            a_srs.label(),
            s_srs.label()
        )));
    }
    Ok(())
}

pub(crate) fn validate_forcing_grids(
    sink: &Array2D<f64>,
    forcing: &InundationForcing<'_>,
) -> Result<()> {
    if let Some(rc) = forcing.runoff_coeff {
        validate_grid_alignment(sink, rc, "runoff_coeff")?;
    }
    if let Some(inf) = forcing.infiltration_cm_h {
        validate_grid_alignment(sink, inf, "infiltration_cm_h")?;
    }
    if let Some(ant) = forcing.antecedent_depth {
        validate_grid_alignment(sink, ant, "antecedent_depth")?;
    }
    Ok(())
}

/// Computes per-pixel inundation times in memory with optional spatially variable runoff
/// coefficients, vertical infiltration losses, antecedent ponded water depths, and a
/// time-varying storm hyetograph.
pub fn simulate_inundation_with_forcing_in_memory(
    sink: &Array2D<f64>,
    catchment_area: &Array2D<f64>,
    options: &SimulateInundationOptions,
    forcing: &InundationForcing<'_>,
) -> Result<(Array2D<f64>, usize)> {
    simulate_inundation_with_weighted_catchment_in_memory(
        sink,
        catchment_area,
        None,
        options,
        forcing,
    )
}

/// Computes per-pixel inundation times in memory with optional upland catchment-weighted
/// effective area raster (from [`crate::delineate_catchment_hierarchy_weighted_in_memory`])
/// and hydrologic forcing.
///
/// When `weighted_catchment_area` is `Some`, each depression slice uses its true upland
/// catchment-weighted effective contributing area `sum(cell_area * C_i)` rather than
/// multiplying total `catchment_area` by the local depression floor's average `C`.
///
/// Note on `forcing.runoff_coeff`: NoData or non-finite cells in `runoff_coeff` default to
/// `1.0` (matching the uniform-forcing default). Callers passing partially masked rasters
/// should fill upland NoData cells with `0.0` if excluded areas should contribute zero runoff.
pub fn simulate_inundation_with_weighted_catchment_in_memory(
    sink: &Array2D<f64>,
    catchment_area: &Array2D<f64>,
    weighted_catchment_area: Option<&Array2D<f64>>,
    options: &SimulateInundationOptions,
    forcing: &InundationForcing<'_>,
) -> Result<(Array2D<f64>, usize)> {
    simulate_inundation_with_weighted_catchment_in_memory_with_control(
        sink,
        catchment_area,
        weighted_catchment_area,
        options,
        forcing,
        &ExecutionControl::default(),
    )
}

/// Runs [`simulate_inundation_with_weighted_catchment_in_memory`] with progress reporting and
/// cooperative cancellation via [`ExecutionControl`].
pub fn simulate_inundation_with_weighted_catchment_in_memory_with_control(
    sink: &Array2D<f64>,
    catchment_area: &Array2D<f64>,
    weighted_catchment_area: Option<&Array2D<f64>>,
    options: &SimulateInundationOptions,
    forcing: &InundationForcing<'_>,
    control: &ExecutionControl,
) -> Result<(Array2D<f64>, usize)> {
    control.check_cancelled()?;
    if weighted_catchment_area.is_none()
        && forcing.runoff_coeff.is_none()
        && forcing.infiltration_cm_h.is_none()
        && forcing.antecedent_depth.is_none()
        && forcing.hyetograph.is_none()
    {
        return simulate_inundation_in_memory_with_control(sink, catchment_area, options, control);
    }
    let _ = validate_options_with_hyetograph(options, forcing.hyetograph.is_some())?;
    if let Some(hyeto) = forcing.hyetograph {
        if hyeto.is_empty() {
            return Err(Error::InvalidArgument(
                "hyetograph must not be empty when provided".into(),
            ));
        }
        for (idx, &(dt, intensity)) in hyeto.iter().enumerate() {
            if !dt.is_finite() || dt <= 0.0 || !intensity.is_finite() || intensity < 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "invalid hyetograph step {idx}: dt={dt}, intensity_cm_h={intensity}"
                )));
            }
        }
    }
    let w = sink.width();
    let h = sink.height();
    validate_grid_alignment(sink, catchment_area, "catchment raster")?;
    if let Some(wcat) = weighted_catchment_area {
        validate_grid_alignment(sink, wcat, "weighted catchment raster")?;
    }
    validate_forcing_grids(sink, forcing)?;

    let (_, _, rx, ry, cell_area) =
        crate::region::safe_crs_metric_basis(&sink.projection, &sink.geotransform, w, h);
    let metrics = (rx, ry, cell_area);
    let nd = sink.no_data();
    let c_nd = catchment_area.no_data();
    let wc_nd = weighted_catchment_area.map(|wc| wc.no_data());

    let (labels, nb_regions_u32) = region_group(sink.data(), w, h, options.min_size, |v| {
        v.is_finite() && !v.rd_eq(nd)
    });
    let nb_regions = nb_regions_u32 as usize;

    let mut fill_time_data = vec![-1.0f64; w * h];
    if nb_regions == 0 {
        let mut out = Array2D::from_vec(w, h, fill_time_data)?;
        out.copy_metadata_from(sink);
        out.set_no_data(-1.0);
        return Ok((out, 0));
    }

    let mut bboxes = vec![(usize::MAX, usize::MAX, 0usize, 0usize); nb_regions];
    for r in 0..h {
        let off = r * w;
        for c in 0..w {
            let lbl = labels[off + c];
            if lbl > 0 {
                let b = &mut bboxes[(lbl - 1) as usize];
                b.0 = b.0.min(r);
                b.1 = b.1.min(c);
                b.2 = b.2.max(r + 1);
                b.3 = b.3.max(c + 1);
            }
        }
    }

    let sdata = sink.data();
    let cdata = catchment_area.data();
    let wcdata = weighted_catchment_area.map(|wc| wc.data());
    let tasks: Vec<ForcedRegionFillTask> = (0..nb_regions)
        .map(|ri| {
            let lbl = (ri + 1) as u32;
            let bbox = bboxes[ri];
            let (r0, c0, r1, c1) = bbox;
            let bh = r1 - r0;
            let bw = c1 - c0;
            let mut roi_elev = vec![f64::NAN; bw * bh];
            let mut roi_catchment = vec![0.0f64; bw * bh];
            let mut roi_wcat = weighted_catchment_area.map(|_| vec![0.0f64; bw * bh]);
            let mut roi_rc = forcing.runoff_coeff.map(|_| vec![1.0f64; bw * bh]);
            let mut roi_inf = forcing.infiltration_cm_h.map(|_| vec![0.0f64; bw * bh]);
            let mut roi_ant = forcing.antecedent_depth.map(|_| vec![0.0f64; bw * bh]);
            for r in r0..r1 {
                let g_off = r * w;
                let l_off = (r - r0) * bw;
                for c in c0..c1 {
                    if labels[g_off + c] == lbl {
                        let gi = g_off + c;
                        let li = l_off + (c - c0);
                        roi_elev[li] = sdata[gi];
                        let cv = cdata[gi];
                        roi_catchment[li] = if cv.is_finite() && !cv.rd_eq(c_nd) && cv > 0.0 {
                            cv
                        } else {
                            0.0
                        };
                        if let (Some(dst), Some(src), Some(wnd)) = (&mut roi_wcat, wcdata, wc_nd) {
                            let wv = src[gi];
                            if wv.is_finite() && !wv.rd_eq(wnd) && wv > 0.0 {
                                dst[li] = wv;
                            }
                        }
                        if let (Some(dst), Some(src)) = (&mut roi_rc, forcing.runoff_coeff) {
                            let v = src.get_i(gi);
                            if v.is_finite() && !v.rd_eq(src.no_data()) {
                                dst[li] = v.clamp(0.0, 1.0);
                            }
                        }
                        if let (Some(dst), Some(src)) = (&mut roi_inf, forcing.infiltration_cm_h) {
                            let v = src.get_i(gi);
                            if v.is_finite() && !v.rd_eq(src.no_data()) && v > 0.0 {
                                dst[li] = v / 100.0; // cm/h -> m/h
                            }
                        }
                        if let (Some(dst), Some(src)) = (&mut roi_ant, forcing.antecedent_depth) {
                            let v = src.get_i(gi);
                            if v.is_finite() && !v.rd_eq(src.no_data()) && v > 0.0 {
                                dst[li] = v;
                            }
                        }
                    }
                }
            }
            ForcedRegionFillTask {
                bbox,
                roi_elev,
                roi_catchment,
                roi_weighted_catchment: roi_wcat,
                roi_runoff_coeff: roi_rc,
                roi_infil_m_h: roi_inf,
                roi_antecedent: roi_ant,
            }
        })
        .collect();

    let done_count = std::sync::Mutex::new(0usize);
    let run_forced = |t: &ForcedRegionFillTask| -> Result<Vec<f64>> {
        control.check_cancelled()?;
        let res = region_fill_times_forced(t, options, forcing.hyetograph, metrics)?;
        control.check_cancelled()?;
        if control.progress.is_some() && nb_regions > 0 {
            let mut done = done_count
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *done += 1;
            let frac = 0.15 + 0.80 * (*done as f64 / nb_regions as f64);
            control.report(
                "simulate",
                frac,
                Some(format!("Simulated forced region {}/{nb_regions}", *done)),
            );
        }
        Ok(res)
    };

    #[cfg(feature = "parallel")]
    let region_results: Result<Vec<Vec<f64>>> = tasks.par_iter().map(run_forced).collect();

    #[cfg(not(feature = "parallel"))]
    let region_results: Result<Vec<Vec<f64>>> = tasks.iter().map(run_forced).collect();

    for (task, times) in tasks.iter().zip(region_results?) {
        let (r0, c0, r1, c1) = task.bbox;
        let bw = c1 - c0;
        for r in r0..r1 {
            let g_off = r * w;
            let l_off = (r - r0) * bw;
            for c in c0..c1 {
                let t = times[l_off + (c - c0)];
                if t.is_finite() {
                    fill_time_data[g_off + c] = t;
                }
            }
        }
    }

    let mut out = Array2D::from_vec(w, h, fill_time_data)?;
    out.copy_metadata_from(sink);
    out.set_no_data(-1.0);
    control.check_cancelled()?;
    control.report(
        "complete",
        1.0,
        Some(format!("Simulated inundation across {nb_regions} regions")),
    );
    Ok((out, nb_regions))
}

/// Options for [`run_full_pipeline_in_memory`] (shared core orchestration for Rust, Python, and WASM).
pub struct InMemoryFullPipelineOptions<'a> {
    /// Median filter kernel size (`<= 1` skips smoothing).
    pub kernel_size: usize,
    /// Optional selective/constrained depression breaching applied after optional smoothing and prior to sink extraction.
    pub breach: Option<BreachOptions>,
    /// Algorithm used to delineate the nested depression hierarchy (`LevelSet` by default, or `MergeTree`).
    pub delineation_method: DelineationMethod,
    /// Level-set and inundation simulation parameters.
    pub simulation: SimulateInundationOptions,
    /// Hydrologic routing strategy (`RoutingMode::Static` or `RoutingMode::FillSpillMerge`).
    pub routing: RoutingMode,
    /// Hydrologic forcing (runoff coefficient raster, infiltration raster, antecedent depth, hyetograph).
    pub forcing: InundationForcing<'a>,
    /// Effective scalar runoff multiplier used for reporting cumulative runoff (mm) when no spatially
    /// variable raster is used (default `1.0`).
    pub scalar_runoff_coeff: f64,
    /// Optional stream polyline vector for computing spill-to-stream distances on the connectivity graph.
    pub stream_vector: Option<&'a Path>,
    /// Optional Green-Ampt ponding/infiltration parameters (requires `RoutingMode::FillSpillMerge`).
    pub green_ampt: Option<GreenAmptParams>,
    /// Compute per-cell FSM hazard rasters (`max_depth`, `wse`, `duration_h`; requires `RoutingMode::FillSpillMerge`).
    pub compute_fsm_hazard: bool,
    /// Optional post-storm ET/seepage recession options (requires `RoutingMode::FillSpillMerge`).
    pub fsm_recession: Option<RecessionOptions>,
}

impl Default for InMemoryFullPipelineOptions<'_> {
    fn default() -> Self {
        Self {
            kernel_size: 3,
            breach: None,
            delineation_method: DelineationMethod::LevelSet,
            simulation: SimulateInundationOptions {
                min_depth: 0.3,
                interval: 0.3,
                ..SimulateInundationOptions::default()
            },
            routing: RoutingMode::Static,
            forcing: InundationForcing::default(),
            scalar_runoff_coeff: 1.0,
            stream_vector: None,
            green_ampt: None,
            compute_fsm_hazard: false,
            fsm_recession: None,
        }
    }
}

/// Complete in-memory outputs from [`run_full_pipeline_in_memory`].
pub struct InMemoryFullPipeline {
    pub sinks: InMemorySinks,
    pub depressions: InMemoryDepressions,
    pub catchment_hierarchy: Array2D<f64>,
    pub catchment_records: Vec<CatchmentHierarchyRecord>,
    pub fill_time: Array2D<f64>,
    pub num_regions: usize,
    pub steps: Vec<InundationStepSummary>,
    pub spill_paths: Vec<SpillFlowPath>,
    pub rating_curves: Vec<crate::graph::RatingCurvePoint>,
    pub connectivity_graph: crate::graph::ConnectivityGraph,
    pub inundation_curve_csv: String,
    /// Dynamic Fill-Spill-Merge per-basin summaries (populated when `routing == RoutingMode::FillSpillMerge`).
    pub fsm_basins: Option<Vec<FsmBasinSummary>>,
    /// Dynamic Fill-Spill-Merge watershed mass balance (populated when `routing == RoutingMode::FillSpillMerge`).
    pub fsm_mass_balance: Option<FsmMassBalance>,
    /// Dynamic Fill-Spill-Merge watershed outlet hydrograph and dynamic connectivity curve
    /// (populated when `routing == RoutingMode::FillSpillMerge`).
    pub fsm_hydrograph: Option<Vec<FsmHydrographPoint>>,
    /// Optional FSM hazard rasters (populated when `options.compute_fsm_hazard` is `true`).
    pub fsm_hazard: Option<FsmHazardRasters>,
    /// Optional post-storm recession result (populated when `options.fsm_recession` is `Some`).
    pub fsm_recession: Option<RecessionResult>,
}

fn effective_runoff_scale(
    sink: &Array2D<f64>,
    runoff_coeff: Option<&Array2D<f64>>,
    scalar_fallback: f64,
) -> f64 {
    let fallback = if scalar_fallback.is_finite() {
        scalar_fallback.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let Some(rc) = runoff_coeff else {
        return fallback;
    };
    let s_nd = sink.no_data();
    let rc_nd = rc.no_data();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for (&sv, &cv) in sink.data().iter().zip(rc.data().iter()) {
        if sv.is_finite() && !sv.rd_eq(s_nd) {
            let eff = if cv.is_finite() && !cv.rd_eq(rc_nd) {
                cv.clamp(0.0, 1.0)
            } else {
                1.0
            };
            sum += eff;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / cnt as f64 } else { fallback }
}

/// Runs the complete in-memory hydrology pipeline (optional median filter -> optional breaching ->
/// sink extraction -> nested depression hierarchy -> catchment hierarchy -> forced inundation ->
/// spill flow paths -> rating curves -> connectivity graph) without touching the filesystem.
pub fn run_full_pipeline_in_memory(
    raw_dem: &Array2D<f64>,
    options: &InMemoryFullPipelineOptions<'_>,
) -> Result<InMemoryFullPipeline> {
    run_full_pipeline_in_memory_with_control(raw_dem, options, &ExecutionControl::default())
}

/// Runs [`run_full_pipeline_in_memory`] with progress reporting and cooperative cancellation
/// via [`ExecutionControl`].
pub fn run_full_pipeline_in_memory_with_control(
    raw_dem: &Array2D<f64>,
    options: &InMemoryFullPipelineOptions<'_>,
    control: &ExecutionControl,
) -> Result<InMemoryFullPipeline> {
    control.check_cancelled()?;
    if options.routing != RoutingMode::FillSpillMerge
        && (options.green_ampt.is_some()
            || options.compute_fsm_hazard
            || options.fsm_recession.is_some())
    {
        return Err(Error::InvalidArgument(
            "green_ampt, compute_fsm_hazard, and fsm_recession require RoutingMode::FillSpillMerge"
                .into(),
        ));
    }
    let num_steps = validate_options_with_hyetograph(
        &options.simulation,
        options.forcing.hyetograph.is_some(),
    )?;
    let sim_opts = &options.simulation;

    let mut dem = std::borrow::Cow::Borrowed(raw_dem);
    if options.kernel_size > 1 {
        control.report(
            "filter",
            0.10,
            Some(format!(
                "Applying {}x{} median filter",
                options.kernel_size, options.kernel_size
            )),
        );
        dem = std::borrow::Cow::Owned(median_filter(dem.as_ref(), options.kernel_size)?);
    }
    control.check_cancelled()?;
    if let Some(ref breach_opts) = options.breach {
        control.report(
            "condition",
            0.20,
            Some("Applying depression breaching".into()),
        );
        dem = std::borrow::Cow::Owned(breach_depressions(dem.as_ref(), breach_opts)?);
    }
    control.check_cancelled()?;

    control.report(
        "extract_sinks",
        0.30,
        Some("Extracting surface sinks".into()),
    );
    let sinks = extract_sinks_in_memory(dem.as_ref(), sim_opts.min_size, Topology::D8)?;
    control.check_cancelled()?;

    control.report(
        "delineate",
        0.45,
        Some("Delineating nested depression hierarchy".into()),
    );
    let sub_cancel = control.cancel_only();
    let (depressions, precomputed_rating_curves, merge_tree_nodes) =
        match options.delineation_method {
            DelineationMethod::LevelSet => (
                delineate_depressions_in_memory_with_control(
                    &sinks.sink,
                    sim_opts.min_size,
                    sim_opts.min_depth,
                    sim_opts.interval,
                    &sub_cancel,
                )?,
                None,
                None,
            ),
            DelineationMethod::MergeTree => {
                let mt_opts = MergeTreeOptions {
                    min_size: sim_opts.min_size,
                    min_depth: sim_opts.min_depth,
                    topology: Topology::D8,
                    dem_is_refined: true,
                    max_rating_curve_points: None,
                };
                let mt = delineate_depressions_merge_tree_with_dem_in_memory_with_control(
                    &sinks.sink,
                    &sinks.dem_refined,
                    &mt_opts,
                    &sub_cancel,
                )?;
                (mt.depressions, Some(mt.rating_curves), Some(mt.nodes))
            }
        };
    control.check_cancelled()?;

    control.report(
        "catchments",
        0.65,
        Some("Computing D8 flow directions and catchment hierarchy".into()),
    );
    let flowdirs = d8_flow_directions_resolved(&sinks.dem_refined)?;
    let (cat_topo, cat_inclusive_min) = match options.delineation_method {
        DelineationMethod::LevelSet => (Topology::D4, false),
        DelineationMethod::MergeTree => (Topology::D8, true),
    };
    let (catchment_hierarchy, weighted_catchment_hierarchy, catchment_records) =
        if options.routing == RoutingMode::Static && options.forcing.runoff_coeff.is_some() {
            let w_res = delineate_catchment_hierarchy_weighted_with_flowdirs_mode(
                &sinks.dem_refined,
                &depressions.depression_level,
                sim_opts.min_size,
                options.forcing.runoff_coeff,
                &flowdirs,
                cat_topo,
                cat_inclusive_min,
            )?;
            (
                w_res.unweighted_catchment_hierarchy,
                Some(w_res.catchment_hierarchy),
                w_res.records,
            )
        } else {
            let (ch, recs) = delineate_catchment_hierarchy_with_flowdirs_mode(
                &sinks.dem_refined,
                &depressions.depression_level,
                sim_opts.min_size,
                &flowdirs,
                cat_topo,
                cat_inclusive_min,
            )?;
            (ch, None, recs)
        };
    control.check_cancelled()?;

    control.report(
        "inundation",
        0.80,
        Some("Simulating surface inundation dynamics".into()),
    );
    let (
        fill_time,
        num_regions,
        spill_paths,
        fsm_basins,
        fsm_mass_balance,
        fsm_hydrograph,
        fsm_hazard,
        fsm_recession,
    ) = match options.routing {
        RoutingMode::Static => {
            let (ft, nr) = simulate_inundation_with_weighted_catchment_in_memory_with_control(
                &sinks.sink,
                &catchment_hierarchy,
                weighted_catchment_hierarchy.as_ref(),
                sim_opts,
                &options.forcing,
                &sub_cancel,
            )?;
            let sp = delineate_spill_flow_paths_with_flowdirs(
                &sinks.dem_refined,
                &depressions,
                &ft,
                &flowdirs,
            )?;
            (ft, nr, sp, None, None, None, None, None)
        }
        RoutingMode::FillSpillMerge => {
            let fsm_forcing = FsmForcing {
                base: options.forcing.clone(),
                green_ampt: options.green_ampt,
                ..Default::default()
            };
            let fsm = simulate_fill_spill_merge_with_forcing_flowdirs_and_merge_tree(
                &sinks.dem_refined,
                &sinks.sink,
                &depressions,
                sim_opts,
                &fsm_forcing,
                &flowdirs,
                merge_tree_nodes.as_deref(),
                &sub_cancel,
            )?;
            let hazard = if options.compute_fsm_hazard {
                Some(compute_fsm_hazard_rasters(
                    &sinks.dem_refined,
                    &fsm.fill_time,
                    &depressions,
                    &fsm,
                    fsm.mass_balance.duration_h,
                )?)
            } else {
                None
            };
            let recession = if let Some(ref rec_opts) = options.fsm_recession {
                Some(simulate_post_storm_recession(
                    &sinks.dem_refined,
                    &depressions,
                    &fsm,
                    rec_opts,
                )?)
            } else {
                None
            };
            (
                fsm.fill_time,
                fsm.num_regions,
                fsm.spill_paths,
                Some(fsm.basins),
                Some(fsm.mass_balance),
                Some(fsm.hydrograph),
                hazard,
                recession,
            )
        }
    };
    control.check_cancelled()?;
    let steps =
        compute_inundation_step_summaries(&sinks.sink, &fill_time, num_steps, sim_opts.time_step_h);
    let rating_curves = match precomputed_rating_curves {
        Some(curves) => curves,
        None => compute_rating_curves(&sinks.sink, &depressions, sim_opts.interval.abs())?,
    };

    // Scale reported cumulative runoff depth using the mean effective runoff coefficient across
    // the whole valid DEM domain when a runoff_coeff raster is supplied, or scalar_runoff_coeff
    // otherwise.
    let runoff_scale = effective_runoff_scale(
        &sinks.dem_refined,
        options.forcing.runoff_coeff,
        options.scalar_runoff_coeff,
    );
    let eff_rain = sim_opts.rain_intensity_cm_h * runoff_scale;
    let scaled_hyeto: Option<Vec<(f64, f64)>> = options.forcing.hyetograph.map(|h| {
        h.iter()
            .map(|&(dt, cm_h)| (dt, cm_h * runoff_scale))
            .collect()
    });
    let mut connectivity_graph = build_connectivity_graph(
        &depressions,
        &catchment_records,
        &fill_time,
        &spill_paths,
        eff_rain,
        scaled_hyeto.as_deref(),
        options.stream_vector,
    )?;
    if let Some(ref basins) = fsm_basins {
        apply_fsm_merge_times(&mut connectivity_graph, basins);
    }
    let inundation_curve_csv =
        format_inundation_curve_csv(&steps, eff_rain, scaled_hyeto.as_deref());

    control.check_cancelled()?;
    control.report(
        "complete",
        1.0,
        Some("In-memory hydrology pipeline complete".into()),
    );

    Ok(InMemoryFullPipeline {
        sinks,
        depressions,
        catchment_hierarchy,
        catchment_records,
        fill_time,
        num_regions,
        steps,
        spill_paths,
        rating_curves,
        connectivity_graph,
        inundation_curve_csv,
        fsm_basins,
        fsm_mass_balance,
        fsm_hydrograph,
        fsm_hazard,
        fsm_recession,
    })
}

/// Updates hierarchical `"merge"` edge timestamps on a [`crate::graph::ConnectivityGraph`] to use
/// the exact child-to-parent merge event times simulated by Fill-Spill-Merge routing.
///
/// Uses the sustained-rainfall merge times so `merge` edges share the timing convention of the
/// graph's raster-derived node fill times and spill edges, rather than the storm-bounded
/// `merge_time_h` reported in `fsm_basins.csv`.
fn apply_fsm_merge_times(graph: &mut crate::graph::ConnectivityGraph, basins: &[FsmBasinSummary]) {
    let merge_by_id: HashMap<u32, Option<f64>> = basins
        .iter()
        .map(|b| (b.dep_id, b.sustained_merge_time_h))
        .collect();
    for edge in &mut graph.edges {
        if edge.edge_type == "merge"
            && let Some(&mt) = merge_by_id.get(&edge.from_id)
        {
            edge.merge_time_h = mt;
        }
    }
}

/// Options for the all-in-one end-to-end [`run_pipeline`] workflow.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RunPipelineOptions {
    /// Median filter kernel size (`<= 1` skips smoothing; default `3`).
    pub kernel_size: usize,
    /// Optional selective depression breaching applied prior to sink extraction.
    pub breach: Option<BreachOptions>,
    /// Optional culvert vector path burned into the DEM prior to sink extraction.
    pub culverts_vector: Option<PathBuf>,
    /// Culvert burning parameters used when `culverts_vector` is `Some`.
    pub burn_culverts: BurnCulvertsOptions,
    /// Algorithm used to delineate the nested depression hierarchy (`LevelSet` by default, or `MergeTree`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub delineation_method: DelineationMethod,
    /// Level-set and inundation simulation parameters.
    pub simulation: SimulateInundationOptions,
    /// Hydrologic routing strategy (`RoutingMode::Static` by default, or `RoutingMode::FillSpillMerge`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub routing: RoutingMode,
    /// Optional spatially variable runoff-coefficient raster path (`0.0..=1.0`).
    pub runoff_coeff_path: Option<PathBuf>,
    /// Optional spatially variable infiltration loss raster path (`cm/h`).
    pub infiltration_path: Option<PathBuf>,
    /// Optional antecedent water-depth raster path (vertical DEM units).
    pub antecedent_depth_path: Option<PathBuf>,
    /// Optional piecewise-constant storm hyetograph `[(dt_h, intensity_cm_h)]`.
    pub hyetograph: Option<Vec<(f64, f64)>>,
    /// Optional Green-Ampt soil infiltration parameters applied dynamically during
    /// Fill-Spill-Merge routing (`None` by default).
    #[cfg_attr(feature = "serde", serde(default))]
    pub green_ampt: Option<GreenAmptParams>,
    /// Optional output directory for FSM hazard rasters (`max_depth.tif`, `wse.tif`,
    /// `duration_h.tif`). Requires `routing == RoutingMode::FillSpillMerge`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_hazard_dir: Option<PathBuf>,
    /// Optional post-storm ET + seepage recession options (writes `fsm_recession_drain_time.tif`
    /// and `fsm_recession_curve.csv` into `out_dir`). Requires `routing == RoutingMode::FillSpillMerge`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_recession: Option<RecessionOptions>,
    /// Optional Nash-cascade hydrograph attenuation options (writes
    /// `fsm_hydrograph_attenuated.csv` into `out_dir`). Requires `routing == RoutingMode::FillSpillMerge`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_attenuation: Option<SpillAttenuationOptions>,
    /// Optional stream/ditch polyline vector path for computing spill-to-stream distances.
    pub stream_vector: Option<PathBuf>,
    /// Load source DEM as `f32` before widening to reduce peak I/O memory (default `false`).
    pub use_f32: bool,
    /// Save raster GeoTIFF outputs (`depth.tif`, `depression_id.tif`, `depression_level.tif`, `catchment_hir.tif`, `fill_time.tif`).
    pub save_rasters: bool,
    /// Export unified `depressions.gpkg` and `spill_paths.gpkg` vector layers (default `true`).
    pub export_vectors: bool,
    /// Export `rating_curves.csv`, `connectivity_graph.graphml`, and (when compiled with
    /// the `serde` feature) `connectivity_graph.json` (default `true`). Note: `summary.json`
    /// also serializes the full [`RunPipelineResult`] under `serde`, and a minimal numeric
    /// JSON object when built without `serde`.
    pub export_graph: bool,
}

impl Default for RunPipelineOptions {
    fn default() -> Self {
        Self {
            kernel_size: 3,
            breach: None,
            culverts_vector: None,
            burn_culverts: BurnCulvertsOptions::default(),
            delineation_method: DelineationMethod::LevelSet,
            simulation: SimulateInundationOptions {
                min_depth: 0.3,
                interval: 0.3,
                ..SimulateInundationOptions::default()
            },
            routing: RoutingMode::Static,
            runoff_coeff_path: None,
            infiltration_path: None,
            antecedent_depth_path: None,
            hyetograph: None,
            green_ampt: None,
            fsm_hazard_dir: None,
            fsm_recession: None,
            fsm_attenuation: None,
            stream_vector: None,
            use_f32: false,
            save_rasters: true,
            export_vectors: true,
            export_graph: true,
        }
    }
}

/// Output summary and generated file paths from [`run_pipeline`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RunPipelineResult {
    pub out_dir: PathBuf,
    pub width: usize,
    pub height: usize,
    pub num_sink_regions: usize,
    pub num_depressions: usize,
    pub max_level: u32,
    pub total_storage_m3: f64,
    pub num_spill_paths: usize,
    pub depressions_csv: PathBuf,
    pub catchments_csv: PathBuf,
    pub inundation_csv: PathBuf,
    pub summary_json: PathBuf,
    pub depressions_gpkg: Option<PathBuf>,
    pub spill_paths_gpkg: Option<PathBuf>,
    pub rating_curves_csv: Option<PathBuf>,
    pub connectivity_graph_json: Option<PathBuf>,
    pub connectivity_graphml: Option<PathBuf>,
    /// Routing strategy executed (`Static` or `FillSpillMerge`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub routing: RoutingMode,
    /// Path to `fsm_basins.csv` when `routing == RoutingMode::FillSpillMerge`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_basins_csv: Option<PathBuf>,
    /// Path to `fsm_hydrograph.csv` when `routing == RoutingMode::FillSpillMerge`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_hydrograph_csv: Option<PathBuf>,
    /// Watershed-scale mass balance summary when `routing == RoutingMode::FillSpillMerge`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_mass_balance: Option<FsmMassBalance>,
    /// Path to `max_depth.tif` when `fsm_hazard_dir` is set.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_hazard_max_depth_tif: Option<PathBuf>,
    /// Path to `wse.tif` when `fsm_hazard_dir` is set.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_hazard_wse_tif: Option<PathBuf>,
    /// Path to `duration_h.tif` when `fsm_hazard_dir` is set.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_hazard_duration_tif: Option<PathBuf>,
    /// Path to `fsm_recession_drain_time.tif` when `fsm_recession` is set.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_recession_drain_time_tif: Option<PathBuf>,
    /// Path to `fsm_recession_curve.csv` when `fsm_recession` is set.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_recession_curve_csv: Option<PathBuf>,
    /// Path to `fsm_hydrograph_attenuated.csv` when `fsm_attenuation` is set.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fsm_hydrograph_attenuated_csv: Option<PathBuf>,
}

/// Runs the complete `lidar-rs` workflow end to end in memory from a single DEM file
/// with zero intermediate GeoTIFF re-reads, writing structured CSV, JSON, GraphML,
/// GeoPackage, and optional compressed GeoTIFF outputs into `out_dir`.
pub fn run_pipeline(
    in_dem: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: &RunPipelineOptions,
) -> Result<RunPipelineResult> {
    run_pipeline_with_control(in_dem, out_dir, options, &ExecutionControl::default())
}

fn validate_custom_hyetograph(custom: &[(f64, f64)]) -> Result<()> {
    if custom.is_empty() {
        return Err(Error::InvalidArgument(
            "custom hyetograph must not be empty".into(),
        ));
    }
    if custom.len() > MAX_SIMULATION_STEPS {
        return Err(Error::InvalidArgument(format!(
            "custom hyetograph length ({}) exceeds MAX_SIMULATION_STEPS ({MAX_SIMULATION_STEPS})",
            custom.len()
        )));
    }
    for (i, &(dt, intensity)) in custom.iter().enumerate() {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "custom hyetograph step {i} has invalid dt_h={dt} (must be finite and > 0)"
            )));
        }
        if !intensity.is_finite() || intensity < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "custom hyetograph step {i} has invalid intensity_cm_h={intensity} (must be finite and >= 0)"
            )));
        }
    }
    Ok(())
}

/// Clip a hyetograph `[(dt_h, intensity_cm_h)]` to at most `max_duration_h` hours.
///
/// Preserves the full series unchanged when its total duration is already `<= max_duration_h`.
pub fn clip_hyetograph(steps: &[(f64, f64)], max_duration_h: f64) -> Vec<(f64, f64)> {
    if !max_duration_h.is_finite() || max_duration_h <= 0.0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(steps.len());
    let mut elapsed = 0.0;
    for &(dt, intensity) in steps {
        if !dt.is_finite() || dt <= 0.0 {
            continue;
        }
        let rem = max_duration_h - elapsed;
        if rem <= 1e-12 {
            break;
        }
        let eff_dt = dt.min(rem);
        out.push((eff_dt, intensity));
        elapsed += eff_dt;
    }
    out
}

/// Validate [`RunPipelineOptions`] up front (kernel, min_size, breach, simulation step
/// bounds, supplied hyetograph, Green-Ampt, post-FSM recession, and attenuation options) and
/// return the number of simulation timesteps.
pub fn validate_pipeline_options(options: &RunPipelineOptions) -> Result<usize> {
    if options.kernel_size > 1 {
        crate::filtering::validate_kernel_size(options.kernel_size)?;
    }
    if options.simulation.min_size == 0 {
        return Err(Error::InvalidArgument("min_size must be >= 1".into()));
    }
    if let Some(ref b) = options.breach {
        if let Some(md) = b.max_depth
            && (!md.is_finite() || md <= 0.0)
        {
            return Err(Error::InvalidArgument(format!(
                "breach max_depth must be finite and > 0, got {md}"
            )));
        }
        if let Some(ml) = b.max_length
            && ml == 0
        {
            return Err(Error::InvalidArgument(
                "breach max_length must be >= 1".into(),
            ));
        }
    }
    if let Some(ref hyeto) = options.hyetograph {
        validate_custom_hyetograph(hyeto)?;
    }
    let num_steps =
        validate_options_with_hyetograph(&options.simulation, options.hyetograph.is_some())?;
    if let Some(ga) = options.green_ampt {
        ga.validate()?;
        if options.routing == RoutingMode::Static {
            return Err(Error::InvalidArgument(
                "green_ampt infiltration is only supported with RoutingMode::FillSpillMerge (for Static routing, pre-adjust the hyetograph with green_ampt_hyetograph_losses)".into(),
            ));
        }
    }
    let has_post_fsm = options.fsm_hazard_dir.is_some()
        || options.fsm_recession.is_some()
        || options.fsm_attenuation.is_some();
    if has_post_fsm && options.routing != RoutingMode::FillSpillMerge {
        return Err(Error::InvalidArgument(
            "fsm_hazard_dir, fsm_recession, and fsm_attenuation require RoutingMode::FillSpillMerge"
                .into(),
        ));
    }
    if let Some(ref rec) = options.fsm_recession {
        if !rec.et_cm_h.is_finite() || rec.et_cm_h < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "recession et_cm_h must be finite and >= 0, got {}",
                rec.et_cm_h
            )));
        }
        if !rec.seepage_cm_h.is_finite() || rec.seepage_cm_h < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "recession seepage_cm_h must be finite and >= 0, got {}",
                rec.seepage_cm_h
            )));
        }
        if !rec.max_recession_h.is_finite() || rec.max_recession_h <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "recession max_recession_h must be finite and > 0, got {}",
                rec.max_recession_h
            )));
        }
    }
    if let Some(ref att) = options.fsm_attenuation {
        let storm_dur_h = if let Some(ref hyeto) = options.hyetograph {
            hyeto
                .iter()
                .map(|&(dt, _)| dt)
                .sum::<f64>()
                .min(options.simulation.rain_duration_h)
        } else {
            options.simulation.rain_duration_h
        };
        crate::fsm::validate_attenuation_options(att, Some(storm_dur_h))?;
    }
    Ok(num_steps)
}

/// Runs [`run_pipeline`] with progress reporting and cooperative cancellation via
/// [`ExecutionControl`].
///
/// Reports progress across each pipeline stage (`load`, `filter`, `condition`,
/// `extract_sinks`, `delineate`, `catchments`, `inundation`, `save_outputs`, `complete`)
/// and checks `control.check_cancelled()` between stages so cancellation aborts cleanly
/// with [`Error::Cancelled`].
pub fn run_pipeline_with_control(
    in_dem: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: &RunPipelineOptions,
    control: &ExecutionControl,
) -> Result<RunPipelineResult> {
    control.check_cancelled()?;
    let in_dem = in_dem.as_ref();
    let out_dir = out_dir.as_ref();

    let num_steps = validate_pipeline_options(options)?;
    let sim_opts = &options.simulation;

    // Guard against output paths resolving to the input DEM before writing anything.
    let depressions_csv = out_dir.join("depressions.csv");
    let catchments_csv = out_dir.join("catchments.csv");
    let inundation_csv = out_dir.join("inundation_curve.csv");
    let summary_json = out_dir.join("summary.json");
    let mut candidate_outputs = vec![
        depressions_csv.clone(),
        catchments_csv.clone(),
        inundation_csv.clone(),
        summary_json.clone(),
    ];
    if options.save_rasters {
        for name in [
            "depth.tif",
            "depression_id.tif",
            "depression_level.tif",
            "catchment_hir.tif",
            "fill_time.tif",
        ] {
            candidate_outputs.push(out_dir.join(name));
        }
    }
    if options.export_vectors {
        candidate_outputs.push(out_dir.join("depressions.gpkg"));
        candidate_outputs.push(out_dir.join("spill_paths.gpkg"));
    }
    if options.export_graph {
        candidate_outputs.push(out_dir.join("rating_curves.csv"));
        candidate_outputs.push(out_dir.join("connectivity_graph.graphml"));
        #[cfg(feature = "serde")]
        candidate_outputs.push(out_dir.join("connectivity_graph.json"));
    }
    if options.routing == RoutingMode::FillSpillMerge {
        candidate_outputs.push(out_dir.join("fsm_basins.csv"));
        candidate_outputs.push(out_dir.join("fsm_hydrograph.csv"));
    }
    if let Some(ref hdir) = options.fsm_hazard_dir {
        candidate_outputs.push(hdir.join("max_depth.tif"));
        candidate_outputs.push(hdir.join("wse.tif"));
        candidate_outputs.push(hdir.join("duration_h.tif"));
    }
    if options.fsm_recession.is_some() {
        candidate_outputs.push(out_dir.join("fsm_recession_drain_time.tif"));
        candidate_outputs.push(out_dir.join("fsm_recession_curve.csv"));
    }
    if options.fsm_attenuation.is_some() {
        candidate_outputs.push(out_dir.join("fsm_hydrograph_attenuated.csv"));
    }
    let candidate_refs: Vec<&Path> = candidate_outputs.iter().map(PathBuf::as_path).collect();
    crate::raster_ops::ensure_no_path_collision(in_dem, &candidate_refs)?;
    for opt_in in [
        options.culverts_vector.as_deref(),
        options.runoff_coeff_path.as_deref(),
        options.infiltration_path.as_deref(),
        options.antecedent_depth_path.as_deref(),
        options.stream_vector.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        crate::raster_ops::ensure_no_path_collision(opt_in, &candidate_refs)?;
    }

    control.check_cancelled()?;
    control.report(
        "load",
        0.05,
        Some(format!("Loading DEM {}", in_dem.display())),
    );
    control.check_cancelled()?;
    std::fs::create_dir_all(out_dir)?;
    if let Some(ref hdir) = options.fsm_hazard_dir {
        std::fs::create_dir_all(hdir)?;
    }
    // Recheck collisions after `out_dir` (and `fsm_hazard_dir`) exist so non-canonical paths
    // like `<new_dir>/../dem.tif` resolve via canonicalization before any writes.
    crate::raster_ops::ensure_no_path_collision(in_dem, &candidate_refs)?;
    for opt_in in [
        options.culverts_vector.as_deref(),
        options.runoff_coeff_path.as_deref(),
        options.infiltration_path.as_deref(),
        options.antecedent_depth_path.as_deref(),
        options.stream_vector.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        crate::raster_ops::ensure_no_path_collision(opt_in, &candidate_refs)?;
    }

    let mut dem = if options.use_f32 {
        let d32 = load_raster::<f32>(in_dem, None)?;
        let nd32 = d32.no_data();
        let out_nd = if nd32.is_finite() {
            nd32 as f64
        } else {
            f64::NAN
        };
        let data: Vec<f64> = d32
            .data()
            .iter()
            .map(|&v| {
                if v.rd_eq(nd32) || !v.is_finite() {
                    out_nd
                } else {
                    v as f64
                }
            })
            .collect();
        let mut out = Array2D::from_vec(d32.width(), d32.height(), data)?;
        out.copy_metadata_from(&d32);
        out.set_no_data(out_nd);
        out
    } else {
        load_raster::<f64>(in_dem, None)?
    };

    // Smooth raw DEM noise FIRST, then apply culvert burning and selective breaching so a
    // median filter never smooths away a 1-cell culvert cut or breach channel.
    control.check_cancelled()?;
    if options.kernel_size > 1 {
        control.report(
            "filter",
            0.15,
            Some(format!(
                "Applying {}x{} median filter",
                options.kernel_size, options.kernel_size
            )),
        );
        dem = median_filter(&dem, options.kernel_size)?;
    }
    control.check_cancelled()?;
    if options.culverts_vector.is_some() || options.breach.is_some() {
        control.report(
            "condition",
            0.25,
            Some("Applying hydro-conditioning (culverts / breaching)".into()),
        );
        if let Some(ref culv) = options.culverts_vector {
            let (burned, _) = burn_culverts(&dem, culv, &options.burn_culverts)?;
            dem = burned;
        }
        control.check_cancelled()?;
        if let Some(ref breach_opts) = options.breach {
            dem = breach_depressions(&dem, breach_opts)?;
        }
    }

    control.check_cancelled()?;
    control.report(
        "extract_sinks",
        0.35,
        Some("Extracting surface sinks".into()),
    );
    let sinks = extract_sinks_in_memory(&dem, sim_opts.min_size, Topology::D8)?;
    let dem_width = dem.width();
    let dem_height = dem.height();
    let dem_geotransform = dem.geotransform;
    let dem_projection = dem.projection.clone();
    // Source DEM and unused `dem_filled` / `region` buffers are no longer needed once sinks
    // have been extracted; drop them before downstream hierarchy and inundation allocations.
    drop(dem);
    let crate::filling::InMemorySinks {
        dem_filled,
        dem_refined,
        dem_diff,
        region,
        depth: sink_depth_full,
        sink,
        depressions: sink_depressions,
    } = sinks;
    let num_sink_regions = sink_depressions.len();
    drop((dem_filled, dem_diff, region, sink_depressions));
    let (_, _, _, _, cell_area) = crate::region::safe_crs_metric_basis(
        &dem_projection,
        &dem_geotransform,
        dem_width,
        dem_height,
    );
    let d_nd = sink_depth_full.no_data();
    let total_storage_m3: f64 = sink_depth_full
        .data()
        .iter()
        .filter(|&&v| v.is_finite() && !v.rd_eq(d_nd) && v > 0.0)
        .map(|&v| v * cell_area)
        .sum();
    let sink_depth = options.save_rasters.then_some(sink_depth_full);

    control.check_cancelled()?;
    control.report(
        "delineate",
        0.50,
        Some("Delineating nested depression hierarchy".into()),
    );
    let sub_cancel = control.cancel_only();
    let (depressions, precomputed_rating_curves, merge_tree_nodes) =
        match options.delineation_method {
            DelineationMethod::LevelSet => (
                delineate_depressions_in_memory_with_control(
                    &sink,
                    sim_opts.min_size,
                    sim_opts.min_depth,
                    sim_opts.interval,
                    &sub_cancel,
                )?,
                None,
                None,
            ),
            DelineationMethod::MergeTree => {
                let mt_opts = MergeTreeOptions {
                    min_size: sim_opts.min_size,
                    min_depth: sim_opts.min_depth,
                    topology: Topology::D8,
                    dem_is_refined: true,
                    max_rating_curve_points: if options.export_graph { None } else { Some(0) },
                };
                let mt = delineate_depressions_merge_tree_with_dem_in_memory_with_control(
                    &sink,
                    &dem_refined,
                    &mt_opts,
                    &sub_cancel,
                )?;
                (mt.depressions, Some(mt.rating_curves), Some(mt.nodes))
            }
        };

    control.check_cancelled()?;
    control.report(
        "catchments",
        0.65,
        Some("Computing D8 flow directions and catchment hierarchy".into()),
    );
    let rc_arr = match &options.runoff_coeff_path {
        Some(p) => Some(load_raster::<f64>(p, None)?),
        None => None,
    };
    let inf_arr = match &options.infiltration_path {
        Some(p) => Some(load_raster::<f64>(p, None)?),
        None => None,
    };
    let ant_arr = match &options.antecedent_depth_path {
        Some(p) => Some(load_raster::<f64>(p, None)?),
        None => None,
    };
    let flowdirs = d8_flow_directions_resolved(&dem_refined)?;
    let (cat_topo, cat_inclusive_min) = match options.delineation_method {
        DelineationMethod::LevelSet => (Topology::D4, false),
        DelineationMethod::MergeTree => (Topology::D8, true),
    };
    let (catchment_hierarchy, weighted_catchment_hierarchy, catchment_records) =
        if options.routing == RoutingMode::Static && rc_arr.is_some() {
            let w_res = delineate_catchment_hierarchy_weighted_with_flowdirs_mode(
                &dem_refined,
                &depressions.depression_level,
                sim_opts.min_size,
                rc_arr.as_ref(),
                &flowdirs,
                cat_topo,
                cat_inclusive_min,
            )?;
            (
                w_res.unweighted_catchment_hierarchy,
                Some(w_res.catchment_hierarchy),
                w_res.records,
            )
        } else {
            let (ch, recs) = delineate_catchment_hierarchy_with_flowdirs_mode(
                &dem_refined,
                &depressions.depression_level,
                sim_opts.min_size,
                &flowdirs,
                cat_topo,
                cat_inclusive_min,
            )?;
            (ch, None, recs)
        };

    control.check_cancelled()?;
    control.report(
        "inundation",
        0.80,
        Some("Simulating surface inundation dynamics".into()),
    );
    let forcing = InundationForcing {
        runoff_coeff: rc_arr.as_ref(),
        infiltration_cm_h: inf_arr.as_ref(),
        antecedent_depth: ant_arr.as_ref(),
        hyetograph: options.hyetograph.as_deref(),
    };
    let (
        fill_time,
        spill_paths,
        fsm_basins,
        fsm_basins_csv,
        fsm_hydrograph_csv,
        fsm_mass_balance,
        fsm_hazard_max_depth_tif,
        fsm_hazard_wse_tif,
        fsm_hazard_duration_tif,
        fsm_recession_drain_time_tif,
        fsm_recession_curve_csv,
        fsm_hydrograph_attenuated_csv,
    ) = match options.routing {
        RoutingMode::Static => {
            let (ft, _num_sim_regions) =
                simulate_inundation_with_weighted_catchment_in_memory_with_control(
                    &sink,
                    &catchment_hierarchy,
                    weighted_catchment_hierarchy.as_ref(),
                    sim_opts,
                    &forcing,
                    &sub_cancel,
                )?;
            let sp = delineate_spill_flow_paths_with_flowdirs(
                &dem_refined,
                &depressions,
                &ft,
                &flowdirs,
            )?;
            (
                ft, sp, None, None, None, None, None, None, None, None, None, None,
            )
        }
        RoutingMode::FillSpillMerge => {
            let fsm_forcing = FsmForcing {
                base: forcing,
                green_ampt: options.green_ampt,
                ..Default::default()
            };
            let fsm = simulate_fill_spill_merge_with_forcing_flowdirs_and_merge_tree(
                &dem_refined,
                &sink,
                &depressions,
                sim_opts,
                &fsm_forcing,
                &flowdirs,
                merge_tree_nodes.as_deref(),
                &sub_cancel,
            )?;
            control.check_cancelled()?;
            let basins_csv = out_dir.join("fsm_basins.csv");
            write_fsm_basins_csv(&fsm.basins, &basins_csv)?;
            let hydrograph_csv = out_dir.join("fsm_hydrograph.csv");
            write_fsm_hydrograph_csv(&fsm.hydrograph, &hydrograph_csv)?;

            let (hz_md, hz_wse, hz_dur) = if let Some(ref hdir) = options.fsm_hazard_dir {
                control.check_cancelled()?;
                let hazards = compute_fsm_hazard_rasters(
                    &dem_refined,
                    &fsm.fill_time,
                    &depressions,
                    &fsm,
                    fsm.mass_balance.duration_h,
                )?;
                let (md, wse, dur) = write_fsm_hazard_rasters(&hazards, hdir, sim_opts.compress)?;
                (Some(md), Some(wse), Some(dur))
            } else {
                (None, None, None)
            };

            let (rec_drain, rec_curve) = if let Some(ref rec_opts) = options.fsm_recession {
                control.check_cancelled()?;
                let rec =
                    simulate_post_storm_recession(&dem_refined, &depressions, &fsm, rec_opts)?;
                let drain_tif = out_dir.join("fsm_recession_drain_time.tif");
                let curve_csv = out_dir.join("fsm_recession_curve.csv");
                save_raster(
                    &rec.drain_time_h,
                    &drain_tif,
                    Some("fsm_recession_drain_time"),
                    sim_opts.compress,
                )?;
                let mut csv_buf =
                    String::from("time_h,stored_vol_m3,inundated_area_m2,wet_basin_count\n");
                for pt in &rec.curve {
                    use std::fmt::Write as _;
                    let _ = writeln!(
                        csv_buf,
                        "{:.6},{:.4},{:.4},{}",
                        pt.time_h, pt.stored_vol_m3, pt.inundated_area_m2, pt.wet_basin_count
                    );
                }
                std::fs::write(&curve_csv, csv_buf)?;
                (Some(drain_tif), Some(curve_csv))
            } else {
                (None, None)
            };

            let att_csv = if let Some(ref att_opts) = options.fsm_attenuation {
                control.check_cancelled()?;
                let attenuated = attenuate_fsm_hydrograph_with_options(&fsm.hydrograph, att_opts)?;
                let att_path = out_dir.join("fsm_hydrograph_attenuated.csv");
                write_fsm_hydrograph_csv(&attenuated, &att_path)?;
                Some(att_path)
            } else {
                None
            };

            (
                fsm.fill_time,
                fsm.spill_paths,
                Some(fsm.basins),
                Some(basins_csv),
                Some(hydrograph_csv),
                Some(fsm.mass_balance),
                hz_md,
                hz_wse,
                hz_dur,
                rec_drain,
                rec_curve,
                att_csv,
            )
        }
    };
    let steps =
        compute_inundation_step_summaries(&sink, &fill_time, num_steps, sim_opts.time_step_h);

    control.check_cancelled()?;
    control.report(
        "save_outputs",
        0.92,
        Some(format!("Saving outputs to {}", out_dir.display())),
    );
    control.check_cancelled()?;

    let runoff_scale = effective_runoff_scale(&dem_refined, rc_arr.as_ref(), 1.0);
    let eff_rain = sim_opts.rain_intensity_cm_h * runoff_scale;
    let scaled_hyeto: Option<Vec<(f64, f64)>> = options.hyetograph.as_ref().map(|h| {
        h.iter()
            .map(|&(dt, cm_h)| (dt, cm_h * runoff_scale))
            .collect()
    });

    write_depressions_csv(&depressions.depressions, &depressions_csv)?;
    write_catchment_hierarchy_csv(&catchment_records, &catchments_csv)?;
    std::fs::write(
        &inundation_csv,
        format_inundation_curve_csv(&steps, eff_rain, scaled_hyeto.as_deref()),
    )?;

    if options.save_rasters {
        let comp = sim_opts.compress;
        if let Some(ref depth_arr) = sink_depth {
            save_raster(depth_arr, out_dir.join("depth.tif"), None, comp)?;
        }
        save_raster(
            &depressions.depression_id,
            out_dir.join("depression_id.tif"),
            None,
            comp,
        )?;
        save_raster(
            &depressions.depression_level,
            out_dir.join("depression_level.tif"),
            None,
            comp,
        )?;
        save_raster(
            &catchment_hierarchy,
            out_dir.join("catchment_hir.tif"),
            None,
            comp,
        )?;
        save_raster(&fill_time, out_dir.join("fill_time.tif"), None, comp)?;
    }

    let (depressions_gpkg, spill_paths_gpkg) = if options.export_vectors {
        let dg = out_dir.join("depressions.gpkg");
        let sg = out_dir.join("spill_paths.gpkg");
        write_depressions_vector(&depressions.depression_id, &depressions.depressions, &dg)?;
        write_spill_paths_vector(
            &spill_paths,
            &dem_geotransform,
            &dem_projection,
            eff_rain,
            scaled_hyeto.as_deref(),
            &sg,
        )?;
        (Some(dg), Some(sg))
    } else {
        (None, None)
    };

    let (rating_curves_csv, connectivity_graph_json, connectivity_graphml) = if options.export_graph
    {
        let rc_path = out_dir.join("rating_curves.csv");
        let curves = match precomputed_rating_curves {
            Some(c) => c,
            None => compute_rating_curves(&sink, &depressions, sim_opts.interval.abs())?,
        };
        write_rating_curves_csv(&curves, &rc_path)?;

        let mut graph = build_connectivity_graph(
            &depressions,
            &catchment_records,
            &fill_time,
            &spill_paths,
            eff_rain,
            scaled_hyeto.as_deref(),
            options.stream_vector.as_deref(),
        )?;
        if let Some(ref basins) = fsm_basins {
            apply_fsm_merge_times(&mut graph, basins);
        }
        let gml_path = out_dir.join("connectivity_graph.graphml");
        write_connectivity_graphml(&graph, &gml_path)?;

        #[cfg(feature = "serde")]
        let gj_path = {
            let p = out_dir.join("connectivity_graph.json");
            write_connectivity_graph_json(&graph, &p)?;
            Some(p)
        };
        #[cfg(not(feature = "serde"))]
        let gj_path = None;

        (Some(rc_path), gj_path, Some(gml_path))
    } else {
        (None, None, None)
    };

    let result = RunPipelineResult {
        out_dir: out_dir.to_path_buf(),
        width: dem_width,
        height: dem_height,
        num_sink_regions,
        num_depressions: depressions.depressions.len(),
        max_level: depressions.max_level,
        total_storage_m3,
        num_spill_paths: spill_paths.len(),
        depressions_csv,
        catchments_csv,
        inundation_csv,
        summary_json: summary_json.clone(),
        depressions_gpkg,
        spill_paths_gpkg,
        rating_curves_csv,
        connectivity_graph_json,
        connectivity_graphml,
        routing: options.routing,
        fsm_basins_csv,
        fsm_hydrograph_csv,
        fsm_mass_balance,
        fsm_hazard_max_depth_tif,
        fsm_hazard_wse_tif,
        fsm_hazard_duration_tif,
        fsm_recession_drain_time_tif,
        fsm_recession_curve_csv,
        fsm_hydrograph_attenuated_csv,
    };

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string_pretty(&result)
            .map_err(|e| Error::Algorithm(format!("failed to serialize summary: {e}")))?;
        std::fs::write(&summary_json, json)?;
    }
    #[cfg(not(feature = "serde"))]
    {
        std::fs::write(
            &summary_json,
            format!(
                "{{\"width\":{},\"height\":{},\"num_depressions\":{},\"max_level\":{},\"total_storage_m3\":{:.4},\"num_spill_paths\":{}}}\n",
                result.width,
                result.height,
                result.num_depressions,
                result.max_level,
                result.total_storage_m3,
                result.num_spill_paths
            ),
        )?;
    }

    control.check_cancelled()?;
    control.report("complete", 1.0, Some("Pipeline complete".into()));
    Ok(result)
}

/// A hydrologic forcing parameter supplied either as a spatially uniform scalar or a
/// path to an aligned GeoTIFF raster.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ForcingInput {
    /// Spatially uniform scalar value applied across the entire grid.
    Scalar(f64),
    /// Path to an aligned GeoTIFF raster.
    Raster(PathBuf),
}

impl ForcingInput {
    /// Parses a string specification as either a finite scalar value or an existing raster path.
    pub fn parse_spec(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if let Ok(val) = trimmed.parse::<f64>()
            && val.is_finite()
        {
            return Ok(Self::Scalar(val));
        }
        let path = Path::new(trimmed);
        if path.exists() {
            return Ok(Self::Raster(path.to_path_buf()));
        }
        Err(Error::InvalidArgument(format!(
            "invalid forcing input '{spec}': expected a finite number or an existing GeoTIFF path"
        )))
    }
}

/// Options for [`simulate_inundation_advanced`], extending [`SimulateInundationOptions`]
/// with optional Fill-Spill-Merge routing, SCS Type II design storms, and spatially
/// variable or uniform scalar hydrologic forcing.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SimulateInundationAdvancedOptions {
    /// Base level-set and timestep simulation parameters.
    pub simulation: SimulateInundationOptions,
    /// Hydrologic routing strategy (`RoutingMode::Static` by default, or `RoutingMode::FillSpillMerge`).
    pub routing: RoutingMode,
    /// Refined DEM raster path (`dem.tif`) required when `routing == RoutingMode::FillSpillMerge`
    /// so upland runoff outside depressions is routed accurately. Must be `None` when
    /// `routing == RoutingMode::Static`.
    pub dem_path: Option<PathBuf>,
    /// Optional SCS Type II design storm total precipitation in millimeters.
    pub scs_type2_mm: Option<f64>,
    /// Optional custom time-varying rainfall hyetograph `Vec<(dt_h, intensity_cm_h)>`.
    /// Mutually exclusive with `scs_type2_mm`.
    pub hyetograph: Option<Vec<(f64, f64)>>,
    /// Optional effective runoff coefficient (`0.0..=1.0`, scalar or aligned GeoTIFF).
    pub runoff_coeff: Option<ForcingInput>,
    /// Optional vertical infiltration loss rate (`cm/h`, `>= 0.0`, scalar or aligned GeoTIFF).
    pub infiltration_cm_h: Option<ForcingInput>,
    /// Optional antecedent ponded water depth (vertical DEM units `>= 0.0`, scalar or aligned GeoTIFF).
    pub antecedent_depth: Option<ForcingInput>,
}

/// Output summary and generated file paths from [`simulate_inundation_advanced`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SimulateInundationAdvancedResult {
    /// Core inundation outputs (`fill_time.tif`, `flood_*.tif`, `inundation_summary.csv`, steps).
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub simulation: SimulateInundationResult,
    /// Routing strategy executed (`Static` or `FillSpillMerge`).
    pub routing: RoutingMode,
    /// Path to `fsm_basins.csv` when `routing == RoutingMode::FillSpillMerge`.
    pub fsm_basins_csv: Option<PathBuf>,
    /// Watershed-scale mass balance summary when `routing == RoutingMode::FillSpillMerge`.
    pub fsm_mass_balance: Option<FsmMassBalance>,
}

fn load_forcing_input(
    input: &ForcingInput,
    template: &Array2D<f64>,
    label: &str,
    min_val: f64,
    max_val: Option<f64>,
) -> Result<Array2D<f64>> {
    match input {
        ForcingInput::Scalar(val) => {
            if !val.is_finite() || *val < min_val || max_val.is_some_and(|hi| *val > hi) {
                return Err(Error::InvalidArgument(format!(
                    "invalid {label} scalar {val}: out of valid range"
                )));
            }
            let mut arr = Array2D::from_vec(
                template.width(),
                template.height(),
                vec![*val; template.data().len()],
            )?;
            arr.copy_metadata_from(template);
            arr.set_no_data(f64::NAN);
            Ok(arr)
        }
        ForcingInput::Raster(path) => Ok(load_raster::<f64>(path, None)?),
    }
}

/// Collects existing `flood_*.tif(f)` paths inside `out_dir` so they can be checked against
/// caller inputs before cleanup and safely removed without touching protected input files.
fn existing_flood_frames(out_dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(out_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|n| n.to_str())
            {
                let lower = name.to_ascii_lowercase();
                if lower.starts_with("flood_")
                    && (lower.ends_with(".tif") || lower.ends_with(".tiff"))
                {
                    found.push(p);
                }
            }
        }
    }
    found
}

/// Removes stale `flood_*.tif(f)` frames, writes `fill_time.tif`, each `flood_<step>.tif` frame,
/// and `inundation_summary.csv` into `out_dir`.
fn write_inundation_frames_and_summary(
    sink: &Array2D<f64>,
    fill_time: &Array2D<f64>,
    num_regions: usize,
    out_dir: &Path,
    frame_paths: Vec<PathBuf>,
    options: &SimulateInundationOptions,
) -> Result<SimulateInundationResult> {
    let fill_time_path = out_dir.join("fill_time.tif");
    let summary_csv_path = out_dir.join("inundation_summary.csv");
    // Remove stale flood_*.tif(f) frames from any prior run in out_dir so rerun outputs
    // with a different step count cannot interleave with old frames.
    for p in existing_flood_frames(out_dir) {
        let _ = std::fs::remove_file(&p);
    }

    save_raster(
        fill_time,
        &fill_time_path,
        Some("simulate_inundation: fill_time_hours"),
        options.compress,
    )?;

    let w = sink.width();
    let h = sink.height();
    let (_, _, _, _, cell_area) =
        crate::region::safe_crs_metric_basis(&sink.projection, &sink.geotransform, w, h);
    let nd = sink.no_data();
    let total_sink_cells = sink
        .data()
        .iter()
        .filter(|&&v| v.is_finite() && !v.rd_eq(nd))
        .count();

    let ft_data = fill_time.data();
    let mut steps = Vec::with_capacity(frame_paths.len());
    let mut frame_arr = Array2D::from_vec(w, h, vec![0u32; w * h])?;
    frame_arr.copy_metadata_from(sink);
    frame_arr.set_no_data(0);

    for (i, frame_path) in frame_paths.iter().enumerate() {
        let step_num = i + 1;
        let t_hours = (step_num as f64) * options.time_step_h;
        let mut inundated_cells = 0usize;
        for (dst, &ft) in frame_arr.data_mut().iter_mut().zip(ft_data.iter()) {
            if ft >= 0.0 && ft.is_finite() && ft <= t_hours {
                *dst = 1;
                inundated_cells += 1;
            } else {
                *dst = 0;
            }
        }
        save_raster(
            &frame_arr,
            frame_path,
            Some(&format!("simulate_inundation(t={t_hours:.2}h)")),
            options.compress,
        )?;

        let inundated_area = inundated_cells as f64 * cell_area;
        let inundated_fraction = if total_sink_cells > 0 {
            inundated_cells as f64 / total_sink_cells as f64
        } else {
            0.0
        };
        steps.push(InundationStep {
            step: step_num,
            time_hours: t_hours,
            inundated_cells,
            inundated_area,
            inundated_fraction,
            raster_path: frame_path.clone(),
        });
    }

    write_inundation_summary_csv(&steps, &summary_csv_path)?;

    Ok(SimulateInundationResult {
        frame_paths,
        fill_time_path,
        summary_csv_path,
        num_regions,
        steps,
    })
}

/// Simulates surface inundation dynamics over time and writes `flood_*.tif`,
/// `fill_time.tif`, and `inundation_summary.csv` into `out_dir`.
///
/// Pure-Rust port of `6_Simulate Inundation.py`.
pub fn simulate_inundation(
    in_sink: impl AsRef<Path>,
    in_catchment: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: &SimulateInundationOptions,
) -> Result<SimulateInundationResult> {
    let n_steps = validate_options(options)?;
    let in_sink = in_sink.as_ref();
    let in_catchment = in_catchment.as_ref();
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;

    let fill_time_path = out_dir.join("fill_time.tif");
    let summary_csv_path = out_dir.join("inundation_summary.csv");

    let digits = (n_steps as f64).log10().floor() as usize + 1;
    let frame_paths: Vec<PathBuf> = (1..=n_steps)
        .map(|k| out_dir.join(format!("flood_{k:0digits$}.tif")))
        .collect();

    let stale_frames = existing_flood_frames(out_dir);
    let mut protected: Vec<&Path> = Vec::with_capacity(frame_paths.len() + stale_frames.len() + 2);
    protected.push(&fill_time_path);
    protected.push(&summary_csv_path);
    for p in &frame_paths {
        protected.push(p.as_path());
    }
    for p in &stale_frames {
        protected.push(p.as_path());
    }
    ensure_no_path_collision(in_sink, &protected)?;
    ensure_no_path_collision(in_catchment, &protected)?;

    let sink = load_raster::<f64>(in_sink, None)?;
    let catchment = load_raster::<f64>(in_catchment, None)?;
    let (fill_time, num_regions) = simulate_inundation_in_memory(&sink, &catchment, options)?;

    write_inundation_frames_and_summary(
        &sink,
        &fill_time,
        num_regions,
        out_dir,
        frame_paths,
        options,
    )
}

/// Compute the total storm duration (hours) and total precipitation (mm) of a hyetograph
/// `[(dt_h, intensity_cm_h)]`, optionally clipped to `max_duration_h`.
///
/// Non-finite or negative `max_duration_h` values are treated as uncapped.
pub fn hyetograph_totals(steps: &[(f64, f64)], max_duration_h: Option<f64>) -> (f64, f64) {
    let mut elapsed_h = 0.0;
    let mut precip_mm = 0.0;
    let cap = max_duration_h.filter(|v| v.is_finite() && *v >= 0.0);
    for &(dt, intensity) in steps {
        if !dt.is_finite() || dt <= 0.0 {
            continue;
        }
        let eff_dt = match cap {
            Some(limit) => {
                let rem = (limit - elapsed_h).max(0.0);
                if rem <= 0.0 {
                    break;
                }
                dt.min(rem)
            }
            None => dt,
        };
        elapsed_h += eff_dt;
        if intensity.is_finite() && intensity > 0.0 {
            precip_mm += eff_dt * intensity * 10.0;
        }
    }
    (elapsed_h, precip_mm)
}

/// Simulates surface inundation dynamics with optional dynamic Fill-Spill-Merge routing,
/// SCS Type II design storm hyetograph, and spatially variable or uniform scalar forcing
/// (runoff coefficient, infiltration, antecedent water depth).
///
/// `in_catchment` is used for `RoutingMode::Static` routing. When
/// `options.routing == RoutingMode::FillSpillMerge`, D8 catchments and overland spill
/// routes are computed directly from the required `options.dem_path` refined DEM raster.
pub fn simulate_inundation_advanced(
    in_sink: impl AsRef<Path>,
    in_catchment: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    options: &SimulateInundationAdvancedOptions,
) -> Result<SimulateInundationAdvancedResult> {
    match options.routing {
        RoutingMode::Static if options.dem_path.is_some() => {
            return Err(Error::InvalidArgument(
                "--dem is only supported with --routing fsm".into(),
            ));
        }
        RoutingMode::FillSpillMerge if options.dem_path.is_none() => {
            return Err(Error::InvalidArgument(
                "--dem is required when routing is FillSpillMerge so upland runoff outside depressions is routed accurately"
                    .into(),
            ));
        }
        _ => {}
    }
    if options.scs_type2_mm.is_some() && options.hyetograph.is_some() {
        return Err(Error::InvalidArgument(
            "cannot specify both scs_type2_mm and custom hyetograph".into(),
        ));
    }
    let sim_opts = &options.simulation;
    let has_hyeto = options.scs_type2_mm.is_some() || options.hyetograph.is_some();
    let n_steps = validate_options_with_hyetograph(sim_opts, has_hyeto)?;
    let hyetograph = if let Some(ref custom) = options.hyetograph {
        validate_custom_hyetograph(custom)?;
        Some(custom.clone())
    } else {
        options
            .scs_type2_mm
            .map(|mm| scs_type2_hyetograph(mm, sim_opts.rain_duration_h, sim_opts.time_step_h))
            .transpose()?
    };

    let in_sink = in_sink.as_ref();
    let in_catchment = in_catchment.as_ref();
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;

    let fill_time_path = out_dir.join("fill_time.tif");
    let summary_csv_path = out_dir.join("inundation_summary.csv");
    let fsm_csv_path = out_dir.join("fsm_basins.csv");
    let digits = (n_steps as f64).log10().floor() as usize + 1;
    let frame_paths: Vec<PathBuf> = (1..=n_steps)
        .map(|k| out_dir.join(format!("flood_{k:0digits$}.tif")))
        .collect();

    let stale_frames = existing_flood_frames(out_dir);
    let mut protected: Vec<&Path> = Vec::with_capacity(frame_paths.len() + stale_frames.len() + 3);
    protected.push(&fill_time_path);
    protected.push(&summary_csv_path);
    if options.routing == RoutingMode::FillSpillMerge {
        protected.push(&fsm_csv_path);
    }
    for p in &frame_paths {
        protected.push(p.as_path());
    }
    for p in &stale_frames {
        protected.push(p.as_path());
    }
    ensure_no_path_collision(in_sink, &protected)?;
    ensure_no_path_collision(in_catchment, &protected)?;
    if let Some(ref dem_p) = options.dem_path {
        ensure_no_path_collision(dem_p, &protected)?;
    }
    for forcing_in in [
        &options.runoff_coeff,
        &options.infiltration_cm_h,
        &options.antecedent_depth,
    ] {
        if let Some(ForcingInput::Raster(p)) = forcing_in {
            ensure_no_path_collision(p, &protected)?;
        }
    }

    let sink = load_raster::<f64>(in_sink, None)?;
    let rc_arr = options
        .runoff_coeff
        .as_ref()
        .map(|f| load_forcing_input(f, &sink, "runoff_coeff", 0.0, Some(1.0)))
        .transpose()?;
    let infil_arr = options
        .infiltration_cm_h
        .as_ref()
        .map(|f| load_forcing_input(f, &sink, "infiltration", 0.0, None))
        .transpose()?;
    let ant_arr = options
        .antecedent_depth
        .as_ref()
        .map(|f| load_forcing_input(f, &sink, "antecedent_depth", 0.0, None))
        .transpose()?;

    let forcing = InundationForcing {
        runoff_coeff: rc_arr.as_ref(),
        infiltration_cm_h: infil_arr.as_ref(),
        antecedent_depth: ant_arr.as_ref(),
        hyetograph: hyetograph.as_deref(),
    };

    let (fill_time, num_regions, fsm_basins_csv, fsm_mass_balance) = match options.routing {
        RoutingMode::Static => {
            let catchment = load_raster::<f64>(in_catchment, None)?;
            let (ft, nr) =
                simulate_inundation_with_forcing_in_memory(&sink, &catchment, sim_opts, &forcing)?;
            (ft, nr, None, None)
        }
        RoutingMode::FillSpillMerge => {
            let dem_path = options.dem_path.as_deref().ok_or_else(|| {
                Error::InvalidArgument(
                    "--dem is required when routing is FillSpillMerge so upland runoff outside depressions is routed accurately"
                        .into(),
                )
            })?;
            let dem_refined = load_raster::<f64>(dem_path, None)?;
            let deps = delineate_depressions_in_memory(
                &sink,
                sim_opts.min_size,
                sim_opts.min_depth,
                sim_opts.interval,
            )?;
            let fsm = simulate_fill_spill_merge_in_memory(
                &dem_refined,
                &sink,
                &deps,
                sim_opts,
                &forcing,
            )?;
            write_fsm_basins_csv(&fsm.basins, &fsm_csv_path)?;
            (
                fsm.fill_time,
                fsm.num_regions,
                Some(fsm_csv_path),
                Some(fsm.mass_balance),
            )
        }
    };

    let simulation = write_inundation_frames_and_summary(
        &sink,
        &fill_time,
        num_regions,
        out_dir,
        frame_paths,
        sim_opts,
    )?;

    Ok(SimulateInundationAdvancedResult {
        simulation,
        routing: options.routing,
        fsm_basins_csv,
        fsm_mass_balance,
    })
}

/// Writes `inundation_summary.csv`.
pub fn write_inundation_summary_csv(
    steps: &[InundationStep],
    path: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(
        w,
        "step,time_hours,inundated_cells,inundated_area,inundated_fraction"
    )?;
    for s in steps {
        writeln!(
            w,
            "{},{:.4},{},{:.4},{:.6}",
            s.step, s.time_hours, s.inundated_cells, s.inundated_area, s.inundated_fraction
        )?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_bowl_inundates_monotonically_from_bottom_up() {
        // 10x10 sink with a deep inner 4x4 core (elev 10.0) inside a shallower rim (elev 12.0).
        let mut sink_data = vec![12.0; 100];
        for r in 3..7 {
            for c in 3..7 {
                sink_data[r * 10 + c] = 10.0;
            }
        }
        let mut sink = Array2D::from_vec(10, 10, sink_data).unwrap();
        sink.set_no_data(0.0);
        let mut cat = Array2D::from_vec(10, 10, vec![200.0; 100]).unwrap();
        cat.set_no_data(0.0);

        let opts = SimulateInundationOptions {
            min_size: 4,
            min_depth: 0.0,
            interval: 0.5,
            rain_intensity_cm_h: 5.0,
            rain_duration_h: 20.0,
            time_step_h: 2.0,
            compress: false,
        };
        let (ft, n_reg) = simulate_inundation_in_memory(&sink, &cat, &opts).unwrap();
        assert_eq!(n_reg, 1);
        let core_t = ft.get(4, 4);
        let rim_t = ft.get(0, 0);
        assert!(core_t >= 0.0 && rim_t >= 0.0);
        assert!(
            core_t <= rim_t,
            "inner core ({core_t}h) should inundate no later than outer rim ({rim_t}h)"
        );
    }

    #[test]
    fn spill_path_crosses_sub_threshold_micropit_into_downstream_depression() {
        // 11x25 terrain inside a compound parent sink (id=1, level=2) containing two
        // sibling leaf basins:
        //   - upstream basin A (id=2, level=1) at cols 2..6, rows 3..8 (floor 10.0)
        //   - downstream basin B (id=3, level=1) at cols 18..22, rows 3..8 (floor 8.0)
        // Separated by a saddle containing a small sub-threshold micro-pit at (col=11, row=5, z=11.4)
        // between a 11.6 rim on A's side and a 11.55 bump on B's side. The spill path from A
        // must cross the micro-pit and terminate inside downstream basin B (id=3), never stopping
        // at the parent ring (id=1).
        let w = 25usize;
        let h = 11usize;
        let mut z = vec![20.0f64; w * h];
        let mut dep_id = vec![0i32; w * h];
        let mut dep_lvl = vec![0i32; w * h];
        let mut ft = vec![-1.0f64; w * h];

        for r in 1..10 {
            for c in 1..24 {
                z[r * w + c] = 14.0;
                dep_id[r * w + c] = 1;
                dep_lvl[r * w + c] = 2;
                ft[r * w + c] = 10.0;
            }
        }
        // Saddle corridor along row 5 from col 6..18 with a micro-pit at col 11.
        let corridor_z = [
            (6, 11.55),
            (7, 11.60),
            (8, 11.58),
            (9, 11.52),
            (10, 11.46),
            (11, 11.40), // local micro-pit inside parent ring (id=1)
            (12, 11.48),
            (13, 11.55), // low micro-ridge separating pit from B
            (14, 11.30),
            (15, 10.80),
            (16, 10.20),
            (17, 9.60),
        ];
        for (c, elev) in corridor_z {
            z[5 * w + c] = elev;
        }
        // Basin A (id=2, fills early at 2.0h)
        for r in 3..8 {
            for c in 2..6 {
                let d = ((r as isize - 5).abs() + (c as isize - 4).abs()) as f64;
                z[r * w + c] = 10.0 + 0.3 * d;
                dep_id[r * w + c] = 2;
                dep_lvl[r * w + c] = 1;
                ft[r * w + c] = 2.0;
            }
        }
        // Basin B (id=3, deeper, fills later at 5.0h)
        for r in 3..8 {
            for c in 18..22 {
                let d = ((r as isize - 5).abs() + (c as isize - 20).abs()) as f64;
                z[r * w + c] = 8.0 + 0.3 * d;
                dep_id[r * w + c] = 3;
                dep_lvl[r * w + c] = 1;
                ft[r * w + c] = 5.0;
            }
        }

        let mut dem = Array2D::from_vec(w, h, z).unwrap();
        dem.set_no_data(-9999.0);
        let mut id_arr = Array2D::from_vec(w, h, dep_id).unwrap();
        id_arr.set_no_data(0);
        let mut lvl_arr = Array2D::from_vec(w, h, dep_lvl).unwrap();
        lvl_arr.set_no_data(0);
        let mut ft_arr = Array2D::from_vec(w, h, ft).unwrap();
        ft_arr.set_no_data(-1.0);

        let dummy_dep = |id: u32, level: u32, min_elev: f64, children_ids: Vec<u32>| {
            crate::slicing::NestedDepression {
                id,
                level,
                count: 20,
                area: 20.0,
                volume: 20.0,
                avg_depth: 1.0,
                max_depth: 2.0,
                min_elev,
                max_elev: min_elev + 2.0,
                children_ids,
                region_id: 1,
                perimeter: 16.0,
                major_axis: 5.0,
                minor_axis: 5.0,
                elongatedness: 1.0,
                eccentricity: 0.0,
                orientation: 0.0,
                area_bbox_ratio: 1.0,
                parent_id: 0,
                circularity: 1.0,
                depth_diam_ratio: 0.2,
                hypsometric_integral: 0.5,
                rim_slope_deg: 20.0,
                artifact_flag: false,
            }
        };
        let deps = InMemoryDepressions {
            depression_id: id_arr,
            depression_level: lvl_arr,
            depressions: vec![
                dummy_dep(1, 2, 8.0, vec![2, 3]),
                dummy_dep(2, 1, 10.0, vec![]),
                dummy_dep(3, 1, 8.0, vec![]),
            ],
            num_regions: 1,
            max_level: 2,
        };

        let paths = delineate_spill_flow_paths_in_memory(&dem, &deps, &ft_arr).unwrap();
        assert_eq!(paths.len(), 1, "expected 1 deduplicated spill path A -> B");
        let p = &paths[0];
        assert_eq!(p.from_dep_id, 2);
        assert_eq!(
            p.to_dep_id, 3,
            "spill path must cross the micro-pit and connect to downstream basin 3, not parent 1"
        );
        let &(end_c, end_r) = p.cells.last().unwrap();
        assert_eq!(
            deps.depression_id.get(end_c, end_r),
            3,
            "path endpoint ({end_c}, {end_r}) must lie inside downstream basin 3"
        );
    }

    #[test]
    fn trace_rejects_ancestor_micropit_even_after_visiting_downstream_basin() {
        // 1x4 strip: cell 0 (source) -> cell 1 (downstream basin B=3) -> cell 2 (parent ring=1)
        // -> cell 3 (NO_FLOW pit in parent ring=1).
        // D8 code 5 moves east (+1 col, 0 row).
        let w = 4usize;
        let h = 1usize;
        let flowdirs = [NO_FLOW as u8, 5u8, 5u8, NO_FLOW as u8];
        let dep_ids = [2i32, 3, 1, 1];
        let in_source = [true, false, false, false];
        let desc_ids: HashSet<u32> = [2].into_iter().collect();
        let ancestor_ids: HashSet<u32> = [1].into_iter().collect();
        let mut drains_to_source = vec![0u32; w * h];
        let mut trapped_in_pit = vec![0u32; w * h];
        let mut seen_stamp = vec![0u32; w * h];

        let exterior_nodata = compute_exterior_nodata_mask(&flowdirs, w, h);
        let res = trace_downstream_away_from_source(
            1,
            w,
            h,
            &flowdirs,
            &exterior_nodata,
            &dep_ids,
            &in_source,
            &desc_ids,
            &ancestor_ids,
            &mut drains_to_source,
            &mut trapped_in_pit,
            1,
            &mut seen_stamp,
            1,
        );
        assert!(
            res.is_none(),
            "trace terminating in an ancestor-ring NO_FLOW pit must be rejected even after visiting basin 3"
        );
        assert_eq!(trapped_in_pit[3], 1);
    }

    #[test]
    fn spill_path_omitted_when_no_downstream_outlet_is_reachable() {
        // Isolated child basin (id=2) inside parent ring (id=1) whose only neighbor outside
        // the child is a micro-pit inside parent ring (id=1), surrounded completely by NoData
        // so neither a distinct downstream depression nor the DEM edge is reachable.
        let w = 9usize;
        let h = 7usize;
        let nd = -9999.0f64;
        let mut z = vec![nd; w * h];
        let mut dep_id = vec![0i32; w * h];
        let mut dep_lvl = vec![0i32; w * h];
        let mut ft = vec![-1.0f64; w * h];

        for r in 1..6 {
            for c in 1..8 {
                z[r * w + c] = 14.0;
                dep_id[r * w + c] = 1;
                dep_lvl[r * w + c] = 2;
                ft[r * w + c] = 10.0;
            }
        }
        // Child basin (id=2) at cols 2..4, rows 2..5
        for r in 2..5 {
            for c in 2..4 {
                z[r * w + c] = 10.0;
                dep_id[r * w + c] = 2;
                dep_lvl[r * w + c] = 1;
                ft[r * w + c] = 2.0;
            }
        }
        // Micro-pit inside parent ring (id=1) at (col=6, row=3)
        z[3 * w + 4] = 12.0;
        z[3 * w + 5] = 11.5;
        z[3 * w + 6] = 11.0;

        let mut dem = Array2D::from_vec(w, h, z).unwrap();
        dem.set_no_data(nd);
        let mut id_arr = Array2D::from_vec(w, h, dep_id).unwrap();
        id_arr.set_no_data(0);
        let mut lvl_arr = Array2D::from_vec(w, h, dep_lvl).unwrap();
        lvl_arr.set_no_data(0);
        let mut ft_arr = Array2D::from_vec(w, h, ft).unwrap();
        ft_arr.set_no_data(-1.0);

        let dummy_dep = |id: u32, level: u32, min_elev: f64, children_ids: Vec<u32>| {
            crate::slicing::NestedDepression {
                id,
                level,
                count: 6,
                area: 6.0,
                volume: 6.0,
                avg_depth: 1.0,
                max_depth: 2.0,
                min_elev,
                max_elev: min_elev + 2.0,
                children_ids,
                region_id: 1,
                perimeter: 10.0,
                major_axis: 3.0,
                minor_axis: 2.0,
                elongatedness: 1.5,
                eccentricity: 0.0,
                orientation: 0.0,
                area_bbox_ratio: 1.0,
                parent_id: 0,
                circularity: 1.0,
                depth_diam_ratio: 0.2,
                hypsometric_integral: 0.5,
                rim_slope_deg: 20.0,
                artifact_flag: false,
            }
        };
        let deps = InMemoryDepressions {
            depression_id: id_arr,
            depression_level: lvl_arr,
            depressions: vec![
                dummy_dep(1, 2, 10.0, vec![2]),
                dummy_dep(2, 1, 10.0, vec![]),
            ],
            num_regions: 1,
            max_level: 2,
        };

        let paths = delineate_spill_flow_paths_in_memory(&dem, &deps, &ft_arr).unwrap();
        assert!(
            paths.is_empty(),
            "isolated basin with only ancestor-ring micro-pits and no reachable outlet should emit no spill path, got {paths:?}"
        );
    }

    #[test]
    fn trace_handles_boundary_no_flow_and_truncates_target_before_grid_exit() {
        // 3x5 grid:
        // Row 1 has interior cells (cols 1..4) and boundary cell (col 4, row 1).
        // Case 1: unlabelled interior NO_FLOW pit at (col=2, row=1) -> rejected (None).
        // Case 2: flow from (col=3, row=1) east to boundary NO_FLOW cell (col=4, row=1) -> Some((.., 0)).
        // Case 3: flow from (col=1, row=1, dep=3) east through unlabelled (col=2..4) and exiting
        //         grid -> Some((trace, 3)) truncated so endpoint lies inside dep 3.
        let w = 5usize;
        let h = 3usize;
        let mut flowdirs = vec![NO_FLOW as u8; w * h];
        let mut dep_ids = vec![0i32; w * h];
        let in_source = vec![false; w * h];
        let desc_ids: HashSet<u32> = [2].into_iter().collect();
        let ancestor_ids: HashSet<u32> = HashSet::new();
        let mut drains_to_source = vec![0u32; w * h];
        let mut trapped_in_pit = vec![0u32; w * h];
        let mut seen_stamp = vec![0u32; w * h];

        // Interior pit at (2, 1), boundary NO_FLOW at (4, 1), east flow at (3, 1) -> (4, 1)
        flowdirs[w + 3] = 5u8; // east -> (4, 1) which is NO_FLOW on boundary

        let exterior_nodata = compute_exterior_nodata_mask(&flowdirs, w, h);
        let interior_pit = trace_downstream_away_from_source(
            w + 2,
            w,
            h,
            &flowdirs,
            &exterior_nodata,
            &dep_ids,
            &in_source,
            &desc_ids,
            &ancestor_ids,
            &mut drains_to_source,
            &mut trapped_in_pit,
            1,
            &mut seen_stamp,
            1,
        );
        assert!(
            interior_pit.is_none(),
            "unlabelled interior NO_FLOW micro-pit must be rejected"
        );

        let boundary_exit = trace_downstream_away_from_source(
            w + 3,
            w,
            h,
            &flowdirs,
            &exterior_nodata,
            &dep_ids,
            &in_source,
            &desc_ids,
            &ancestor_ids,
            &mut drains_to_source,
            &mut trapped_in_pit,
            2,
            &mut seen_stamp,
            2,
        );
        let (b_trace, b_target) =
            boundary_exit.expect("boundary NO_FLOW cell must be accepted as a DEM-edge spill");
        assert_eq!(b_target, 0);
        assert_eq!(*b_trace.last().unwrap(), w + 4);

        // Now connect (1, 1, dep=3) -> (2, 1) -> (3, 1) -> (4, 1) -> off-grid east
        dep_ids[w + 1] = 3;
        flowdirs[w + 1] = 5u8;
        flowdirs[w + 2] = 5u8;
        flowdirs[w + 4] = 5u8;
        let trunc = trace_downstream_away_from_source(
            w + 1,
            w,
            h,
            &flowdirs,
            &exterior_nodata,
            &dep_ids,
            &in_source,
            &desc_ids,
            &ancestor_ids,
            &mut drains_to_source,
            &mut trapped_in_pit,
            3,
            &mut seen_stamp,
            3,
        );
        let (t_trace, t_target) = trunc.expect("trace visiting target 3 should succeed");
        assert_eq!(t_target, 3);
        assert_eq!(
            dep_ids[*t_trace.last().unwrap()],
            3,
            "trace must be truncated to end inside target depression 3"
        );
    }

    #[test]
    fn scs_cn_preserves_small_positive_cn_values() {
        let mut cn = Array2D::from_vec(4, 1, vec![5e-7, 0.0, 100.0, -9999.0]).unwrap();
        cn.set_no_data(-9999.0);
        // For CN = 5e-7, S ~= 5.08e10 and Ia ~= 1.016e10 > 6e9 -> Q must be 0.0.
        let coeff = scs_curve_number_runoff(&cn, 6e9).unwrap();
        assert_eq!(coeff.data()[0], 0.0);
        assert_eq!(coeff.data()[1], 0.0);
        assert!((coeff.data()[2] - 1.0).abs() < 1e-12);
        assert_eq!(coeff.data()[3], coeff.no_data());
    }

    #[test]
    fn invert_hyetograph_drains_antecedent_water_up_to_full_capacity() {
        // 10 m^3 slice with 6 m^3 antecedent storage -> initial deficit = 4 m^3.
        // Hour 1: rain=0, loss=4 m^3/h -> drains 4 m^3 (deficit rises from 4 to 8 m^3, NOT capped at 4).
        // Hour 2: inflow=4 m^3/h -> adds 4 m^3 (deficit drops from 8 to 4 m^3 -> NOT filled yet).
        // Hour 3: inflow=4 m^3/h -> adds 4 m^3 (fills exactly at t = 3.0 h).
        let hyeto = [(1.0, 0.0), (1.0, 800.0), (1.0, 800.0)];
        // eff_cat=1 m^2, dep_area=1 m^2, loss=4 m/h:
        //   step 1: 1*(0) - 4 = -4 m^3/h
        //   step 2: 1*(8) - 4 = +4 m^3/h
        //   step 3: 1*(8) - 4 = +4 m^3/h
        let t = invert_hyetograph_time(4.0, 10.0, 1.0, 1.0, 4.0, &hyeto);
        assert!(
            (t - 3.0).abs() < 1e-12,
            "expected fill at t=3.0 h after antecedent drainage, got {t}"
        );
    }

    #[test]
    fn forced_inundation_rejects_one_pixel_shift_and_crs_mismatch() {
        let mut sink = Array2D::from_vec(4, 4, vec![100.0f64; 16]).unwrap();
        sink.set_no_data(-9999.0);
        sink.geotransform = [500_000.0, 1.0, 0.0, 5_000_000.0, 0.0, -1.0];
        sink.projection = "EPSG:26916".to_string();

        let mut cat = Array2D::from_vec(4, 4, vec![16.0f64; 16]).unwrap();
        cat.set_no_data(0.0);
        cat.geotransform = sink.geotransform;
        cat.projection = sink.projection.clone();

        let opts = SimulateInundationOptions::default();

        // 1-pixel origin shift at northing 5,000,000 must fail.
        let mut shifted_rc = Array2D::from_vec(4, 4, vec![0.5f64; 16]).unwrap();
        shifted_rc.geotransform = [500_000.0, 1.0, 0.0, 5_000_001.0, 0.0, -1.0];
        shifted_rc.projection = sink.projection.clone();
        let err_shift = simulate_inundation_with_forcing_in_memory(
            &sink,
            &cat,
            &opts,
            &InundationForcing {
                runoff_coeff: Some(&shifted_rc),
                ..Default::default()
            },
        );
        assert!(err_shift.is_err(), "1-pixel origin shift must be rejected");

        // CRS mismatch must fail.
        let mut wrong_crs_rc = Array2D::from_vec(4, 4, vec![0.5f64; 16]).unwrap();
        wrong_crs_rc.geotransform = sink.geotransform;
        wrong_crs_rc.projection = "EPSG:4326".to_string();
        let err_crs = simulate_inundation_with_forcing_in_memory(
            &sink,
            &cat,
            &opts,
            &InundationForcing {
                runoff_coeff: Some(&wrong_crs_rc),
                ..Default::default()
            },
        );
        assert!(err_crs.is_err(), "CRS mismatch must be rejected");
    }

    #[test]
    fn run_pipeline_with_control_reports_monotonic_stages_and_honors_cancellation() {
        use std::sync::{Arc, Mutex};

        use crate::progress::{CancellationToken, ProgressEvent};

        let dem_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/dem.tif");
        let tmp = tempfile::tempdir().unwrap();

        let opts = RunPipelineOptions {
            kernel_size: 3,
            simulation: SimulateInundationOptions {
                min_size: 1000,
                min_depth: 0.3,
                interval: 0.5,
                rain_intensity_cm_h: 5.0,
                rain_duration_h: 10.0,
                time_step_h: 5.0,
                compress: false,
            },
            save_rasters: false,
            export_vectors: false,
            export_graph: false,
            ..Default::default()
        };

        // 1. Progress events must arrive in monotonic stage order with fractions in [0.0, 1.0].
        let events: Arc<Mutex<Vec<ProgressEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&events);
        let ctrl = ExecutionControl::new().with_progress_fn(move |ev| {
            captured.lock().unwrap().push(ev.clone());
        });
        let res = run_pipeline_with_control(&dem_path, tmp.path().join("ok"), &opts, &ctrl)
            .expect("pipeline should complete");
        assert!(res.num_depressions > 0);

        let recorded = events.lock().unwrap();
        let stages: Vec<&str> = recorded.iter().map(|e| e.stage.as_str()).collect();
        assert_eq!(
            stages,
            vec![
                "load",
                "filter",
                "extract_sinks",
                "delineate",
                "catchments",
                "inundation",
                "save_outputs",
                "complete"
            ]
        );
        let mut prev = -1.0f64;
        for ev in recorded.iter() {
            assert!(
                (0.0..=1.0).contains(&ev.fraction),
                "fraction out of range: {}",
                ev.fraction
            );
            assert!(
                ev.fraction >= prev,
                "fractions must be monotonic: {} < {prev}",
                ev.fraction
            );
            prev = ev.fraction;
        }
        assert_eq!(recorded.last().unwrap().fraction, 1.0);

        // 2. Pre-cancelled token aborts cleanly before creating outputs.
        let pre_tok = CancellationToken::new();
        pre_tok.cancel();
        let pre_dir = tmp.path().join("pre_cancelled");
        let pre_err = run_pipeline_with_control(
            &dem_path,
            &pre_dir,
            &opts,
            &ExecutionControl::new().with_cancel(pre_tok),
        );
        assert!(matches!(pre_err, Err(Error::Cancelled)));
        assert!(
            !pre_dir.exists(),
            "pre-cancelled pipeline must not create output directory"
        );

        // 3. Mid-run cancellation triggered from callback aborts cleanly.
        let mid_tok = CancellationToken::new();
        let trigger = mid_tok.clone();
        let mid_stages: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let mid_seen = Arc::clone(&mid_stages);
        let mid_ctrl = ExecutionControl::new()
            .with_cancel(mid_tok)
            .with_progress_fn(move |ev| {
                mid_seen.lock().unwrap().push(ev.stage.clone());
                if ev.stage == "extract_sinks" {
                    trigger.cancel();
                }
            });
        let mid_dir = tmp.path().join("mid_cancelled");
        let mid_err = run_pipeline_with_control(&dem_path, &mid_dir, &opts, &mid_ctrl);
        assert!(matches!(mid_err, Err(Error::Cancelled)));
        assert!(
            !mid_dir.join("summary.json").exists(),
            "mid-run cancelled pipeline must not write summary.json"
        );
        let seen = mid_stages.lock().unwrap();
        assert!(seen.iter().any(|s| s == "extract_sinks"));
        assert!(!seen.iter().any(|s| s == "complete"));
    }

    #[test]
    fn scs_curve_number_runoff_with_custom_ia_ratio_matches_tr55_exact() {
        // CN = 80 => S = 25400/80 - 254 = 63.5 mm.
        // P = 100 mm, ia_ratio = 0.05 => Ia = 3.175 mm.
        // Q = (100 - 3.175)^2 / (100 - 3.175 + 63.5) = 96.825^2 / 160.325 = 58.4754755964...
        let expected_q = (100.0 - 3.175_f64).powi(2) / (100.0 - 3.175 + 63.5);
        let expected_rc = expected_q / 100.0;

        let (q, rc) = scs_curve_number_runoff_scalar(80.0, 100.0, 0.05).unwrap();
        assert!((q - expected_q).abs() < 1e-10);
        assert!((rc - expected_rc).abs() < 1e-12);

        let mut cn = Array2D::from_vec(2, 1, vec![80.0, -9999.0]).unwrap();
        cn.set_no_data(-9999.0);
        let rc_arr = scs_curve_number_runoff_with_ia(&cn, 100.0, 0.05).unwrap();
        assert!((rc_arr.data()[0] - expected_rc).abs() < 1e-12);
        assert_eq!(rc_arr.data()[1], rc_arr.no_data());

        // CN = 100 (impervious, S = 0) with tiny precip_mm must not underflow (precip_mm - ia)^2
        let (q_tiny, rc_tiny) = scs_curve_number_runoff_scalar(100.0, 1e-200, 0.2).unwrap();
        assert_eq!(q_tiny, 1e-200);
        assert_eq!(rc_tiny, 1.0);
        let cn100 = Array2D::from_vec(1, 1, vec![100.0]).unwrap();
        let rc100 = scs_curve_number_runoff_with_ia(&cn100, 1e-200, 0.2).unwrap();
        assert_eq!(rc100.data()[0], 1.0);

        // Reject negative ia_ratio and out-of-range CN
        assert!(scs_curve_number_runoff_scalar(80.0, 100.0, -0.1).is_err());
        assert!(scs_curve_number_runoff_scalar(0.0, 100.0, 0.2).is_err());
        assert!(scs_curve_number_runoff_scalar(101.0, 100.0, 0.2).is_err());
        assert!(scs_curve_number_runoff_with_ia(&cn, 100.0, -0.1).is_err());
    }

    #[test]
    fn hyetograph_totals_and_advanced_custom_hyetograph_validation() {
        let steps = [(1.0, 2.0), (2.0, 5.0), (3.0, 1.0)];
        let (dur, mm) = hyetograph_totals(&steps, None);
        assert!((dur - 6.0).abs() < 1e-12);
        assert!((mm - (20.0 + 100.0 + 30.0)).abs() < 1e-12);

        // Clipping mid-step at 2.0 h integrates step 1 (20 mm) + half of step 2 (50 mm).
        let (cdur, cmm) = hyetograph_totals(&steps, Some(2.0));
        assert!((cdur - 2.0).abs() < 1e-12);
        assert!((cmm - 70.0).abs() < 1e-12);

        let tmp = tempfile::tempdir().unwrap();
        let dummy = tmp.path().join("missing.tif");
        let base_sim = SimulateInundationOptions::default();

        // Empty custom hyetograph rejected with InvalidArgument before I/O.
        let err = simulate_inundation_advanced(
            &dummy,
            &dummy,
            tmp.path(),
            &SimulateInundationAdvancedOptions {
                simulation: base_sim.clone(),
                hyetograph: Some(vec![]),
                ..Default::default()
            },
        );
        assert!(
            matches!(err, Err(Error::InvalidArgument(ref m)) if m.contains("must not be empty")),
            "expected InvalidArgument(must not be empty), got: {err:?}"
        );

        // Non-positive dt or negative intensity rejected with InvalidArgument before I/O.
        for (bad, expected) in [
            (vec![(0.0, 2.0)], "invalid dt_h"),
            (vec![(1.0, -1.0)], "invalid intensity_cm_h"),
            (vec![(f64::NAN, 2.0)], "invalid dt_h"),
        ] {
            let err = simulate_inundation_advanced(
                &dummy,
                &dummy,
                tmp.path(),
                &SimulateInundationAdvancedOptions {
                    simulation: base_sim.clone(),
                    hyetograph: Some(bad),
                    ..Default::default()
                },
            );
            assert!(
                matches!(err, Err(Error::InvalidArgument(ref m)) if m.contains(expected)),
                "expected InvalidArgument({expected}), got: {err:?}"
            );
        }

        // Excess length > MAX_SIMULATION_STEPS rejected with InvalidArgument before I/O.
        let too_long = vec![(0.01, 1.0); MAX_SIMULATION_STEPS + 1];
        let err = simulate_inundation_advanced(
            &dummy,
            &dummy,
            tmp.path(),
            &SimulateInundationAdvancedOptions {
                simulation: base_sim,
                hyetograph: Some(too_long),
                ..Default::default()
            },
        );
        assert!(
            matches!(err, Err(Error::InvalidArgument(ref m)) if m.contains("MAX_SIMULATION_STEPS")),
            "expected InvalidArgument(MAX_SIMULATION_STEPS), got: {err:?}"
        );
    }
}
