//! Depression delineation, inundation simulation, connectivity graph, and pipeline handlers.

use lidar::{
    AnimateInundationOptions, ArtifactClassifierOptions, BreachMode, BreachOptions,
    CatchmentHierarchyOptions, DelineateCatchmentsOptions, DelineateFlowPathsOptions,
    DelineateOptions, ExtractSinksOptions, ForcingInput, GreenAmptParams, HillshadeOptions,
    InMemoryFullPipelineOptions, MergeTreeOptions, RatingCurvesFromDemOptions, RecessionOptions,
    RoutingMode, RunPipelineOptions, SimulateInundationAdvancedOptions, SimulateInundationOptions,
    SpillAttenuationOptions, TiledDelineationOptions, TiledOutputOptions, Topology,
    animate_inundation, classify_embankment_artifacts, clip_hyetograph,
    compute_rating_curves_from_dem, connectivity_graph_to_graphml_string,
    delineate_catchment_hierarchy, delineate_catchments, delineate_depressions,
    delineate_depressions_merge_tree_in_memory_with_control,
    delineate_depressions_merge_tree_with_dem_in_memory_with_control,
    delineate_depressions_tiled_with_control, delineate_flow_paths, delineate_mounts,
    export_inundation_frames_png, extract_sinks, extract_sinks_in_memory, hyetograph_totals,
    load_hyetograph_csv, load_raster, median_filter, rating_curves_to_csv_string,
    run_full_pipeline_in_memory_with_control, run_pipeline_with_control, save_raster,
    scs_curve_number_runoff, scs_curve_number_runoff_scalar, scs_curve_number_runoff_with_ia,
    scs_type2_hyetograph, simulate_inundation, simulate_inundation_advanced,
    uniform_runoff_coeff_raster_for_cn, validate_pipeline_options,
    write_connectivity_graph_edges_csv, write_connectivity_graph_json, write_connectivity_graphml,
    write_depressions_csv, write_embankment_artifacts_csv, write_rating_curves_csv,
};
use richdem::DemNum;
use serde_json::json;

use crate::config::{
    PipelineConfig, load_pipeline_config, parse_breach_mode_str, parse_delineation_method_str,
    parse_routing_mode_str,
};
use crate::helpers::{
    Verbosity, ensure_no_cli_path_collision, ensure_parent_dir, make_cli_control, print_json,
};
use crate::{
    AnimateInundationArgs, ClassifyArtifactsArgs, CliDelineationMethod, CliGraphFormat,
    CliRoutingMode, Commands, ConnectivityGraphArgs, DEFAULT_INTERVAL, DEFAULT_KERNEL_SIZE,
    DEFAULT_MIN_DEPTH, DEFAULT_MIN_SIZE, DEFAULT_RAIN_INTENSITY_CM_H, DEFAULT_TIME_STEP_H,
    ExportFramesArgs, PipelineArgs, SimulateInundationArgs, TiledDepressionsArgs,
};

pub(crate) fn run(
    command: Commands,
    verbosity: Verbosity,
    max_runtime_secs: Option<f64>,
) -> lidar::Result<()> {
    match command {
        Commands::MergeTree {
            input,
            out_dir,
            dem,
            dem_is_refined,
            min_size,
            min_depth,
            topology,
            max_rating_curve_points,
            compress,
            json,
        } => {
            let id_path = out_dir.join("depression_id.tif");
            let lvl_path = out_dir.join("depression_level.tif");
            let csv_path = out_dir.join("depressions_info.csv");
            let nodes_path = out_dir.join("merge_tree_nodes.json");
            let curves_path = out_dir.join("rating_curves.csv");
            for cand in [&id_path, &lvl_path, &csv_path, &nodes_path, &curves_path] {
                ensure_no_cli_path_collision(&input, cand)?;
                if let Some(ref d) = dem {
                    ensure_no_cli_path_collision(d, cand)?;
                }
            }
            let control = make_cli_control(verbosity, max_runtime_secs)?;
            let sink_arr = load_raster::<f64>(&input, None)?;
            control.check_cancelled()?;
            let opts = MergeTreeOptions {
                min_size,
                min_depth,
                topology: topology.into(),
                dem_is_refined,
                max_rating_curve_points,
            };
            let res = match &dem {
                Some(dem_path) => {
                    let dem_arr = load_raster::<f64>(dem_path, None)?;
                    control.check_cancelled()?;
                    delineate_depressions_merge_tree_with_dem_in_memory_with_control(
                        &sink_arr, &dem_arr, &opts, &control,
                    )?
                }
                None => delineate_depressions_merge_tree_in_memory_with_control(
                    &sink_arr, &opts, &control,
                )?,
            };
            control.check_cancelled()?;
            std::fs::create_dir_all(&out_dir)?;
            for cand in [&id_path, &lvl_path, &csv_path, &nodes_path, &curves_path] {
                ensure_no_cli_path_collision(&input, cand)?;
                if let Some(ref d) = dem {
                    ensure_no_cli_path_collision(d, cand)?;
                }
            }
            save_raster(
                &res.depressions.depression_id,
                &id_path,
                Some("merge_tree: depression_id"),
                compress,
            )?;
            control.check_cancelled()?;
            save_raster(
                &res.depressions.depression_level,
                &lvl_path,
                Some("merge_tree: depression_level"),
                compress,
            )?;
            control.check_cancelled()?;
            write_depressions_csv(&res.depressions.depressions, &csv_path)?;
            control.check_cancelled()?;
            let nodes_json = serde_json::to_string_pretty(&res.nodes)
                .map_err(|e| lidar::Error::Algorithm(e.to_string()))?;
            std::fs::write(&nodes_path, nodes_json)?;
            control.check_cancelled()?;
            let wrote_curves = if !res.rating_curves.is_empty() {
                write_rating_curves_csv(&res.rating_curves, &curves_path)?;
                Some(curves_path)
            } else {
                None
            };
            control.check_cancelled()?;
            if json {
                print_json(&json!({
                    "out_dir": out_dir,
                    "num_nodes": res.nodes.len(),
                    "num_regions": res.depressions.num_regions,
                    "max_level": res.depressions.max_level,
                    "num_rating_curve_points": res.rating_curves.len(),
                    "depression_id_path": id_path,
                    "depression_level_path": lvl_path,
                    "csv_path": csv_path,
                    "nodes_json_path": nodes_path,
                    "rating_curves_csv_path": wrote_curves,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Merge-tree delineation complete: {} node(s) across {} region(s) (max level = {})",
                    res.nodes.len(),
                    res.depressions.num_regions,
                    res.depressions.max_level
                );
                println!("  nodes JSON: {}", nodes_path.display());
                println!("  csv:        {}", csv_path.display());
            }
        }
        Commands::ExtractSinks {
            input,
            out_dir,
            min_size,
            filled_dem,
            topology,
            drop_intermediates,
            compress,
            json,
        } => {
            let opts = ExtractSinksOptions {
                min_size,
                filled_dem,
                topology: topology.into(),
                keep_files: !drop_intermediates,
                compress,
            };
            let res = extract_sinks(&input, &out_dir, &opts)?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!("Extracted {} sink region(s)", res.depressions.len());
                if let Some(ref sink_path) = res.sink_path {
                    println!("  sink: {}", sink_path.display());
                }
                println!("  gpkg: {}", res.gpkg_path.display());
            }
        }
        Commands::DelineateDepressions {
            in_sink,
            out_dir,
            min_size,
            min_depth,
            interval,
            level_shp,
            comb_tif,
            gpkg,
            compress,
            json,
        } => {
            let opts = DelineateOptions {
                min_size,
                min_depth,
                interval,
                bool_level_shp: level_shp,
                bool_comb_tif: comb_tif,
                export_gpkg: gpkg,
                compress,
                ..Default::default()
            };
            let res = delineate_depressions(&in_sink, &out_dir, &opts)?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Delineated {} nested depression(s) across {} region(s) (max level = {})",
                    res.depressions.len(),
                    res.num_regions,
                    res.max_level
                );
                println!("  depression_id:    {}", res.depression_id_path.display());
                println!(
                    "  depression_level: {}",
                    res.depression_level_path.display()
                );
                println!("  shapefile:        {}", res.shapefile_path.display());
                if let Some(ref gp) = res.gpkg_path {
                    println!("  gpkg:             {}", gp.display());
                }
                println!("  csv:              {}", res.csv_path.display());
            }
        }
        Commands::DelineateMounts {
            input,
            out_dir,
            min_size,
            min_height,
            interval,
            level_shp,
            comb_tif,
            gpkg,
            compress,
            json,
        } => {
            let opts = DelineateOptions {
                min_size,
                min_depth: min_height,
                interval,
                bool_level_shp: level_shp,
                bool_comb_tif: comb_tif,
                export_gpkg: gpkg,
                compress,
                ..Default::default()
            };
            let res = delineate_mounts(&input, &out_dir, &opts)?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Delineated {} nested mount(s) across {} region(s) (max level = {})",
                    res.mounts.depressions.len(),
                    res.mounts.num_regions,
                    res.mounts.max_level
                );
                println!(
                    "  depression_id:    {}",
                    res.mounts.depression_id_path.display()
                );
                println!(
                    "  depression_level: {}",
                    res.mounts.depression_level_path.display()
                );
                println!(
                    "  shapefile:        {}",
                    res.mounts.shapefile_path.display()
                );
                if let Some(ref gp) = res.mounts.gpkg_path {
                    println!("  gpkg:             {}", gp.display());
                }
                println!("  csv:              {}", res.mounts.csv_path.display());
            }
        }
        Commands::Pipeline(args) => {
            let PipelineArgs {
                input,
                out_dir,
                config,
                kernel,
                min_size,
                min_depth,
                interval,
                delineation_method,
                rain_intensity,
                duration,
                time_step,
                breach_mode,
                breach_max_depth,
                breach_max_length,
                breach_fill_remaining,
                culverts,
                runoff_coeff,
                curve_number,
                cn,
                infiltration,
                antecedent_depth,
                scs_type2_mm,
                hyetograph_csv,
                routing,
                green_ampt_ks,
                green_ampt_psi,
                green_ampt_dtheta,
                hazard_dir,
                recession_et_cm_h,
                recession_seepage_cm_h,
                recession_max_h,
                attenuate_travel_time_h,
                attenuate_dt_h,
                attenuate_reservoirs,
                streams,
                use_f32,
                no_rasters,
                no_vectors,
                no_graph,
                compress,
                dry_run,
                json,
            } = *args;
            if config.is_some() && std::env::var_os("LIDAR_MCP_TOOL").is_some() {
                return Err(lidar::Error::InvalidArgument(
                    "--config is disabled inside MCP tool invocations; pass explicit validated CLI flags instead"
                        .into(),
                ));
            }
            let control = make_cli_control(verbosity, max_runtime_secs)?;
            let cfg = match config {
                Some(ref p) => load_pipeline_config(p)?,
                None => PipelineConfig::default(),
            };
            control.check_cancelled()?;
            let input = input.or(cfg.input).ok_or_else(|| {
                lidar::Error::InvalidArgument(
                    "pipeline requires an input DEM path (pass positional INPUT or set `input` in --config)"
                        .into(),
                )
            })?;
            let out_dir = out_dir.or(cfg.out_dir).ok_or_else(|| {
                lidar::Error::InvalidArgument(
                    "pipeline requires an output directory (pass positional OUT_DIR or set `out_dir` in --config)"
                        .into(),
                )
            })?;
            let kernel = kernel.or(cfg.kernel).unwrap_or(DEFAULT_KERNEL_SIZE);
            let min_size = min_size.or(cfg.min_size).unwrap_or(DEFAULT_MIN_SIZE);
            let min_depth = min_depth.or(cfg.min_depth).unwrap_or(DEFAULT_MIN_DEPTH);
            let interval = interval.or(cfg.interval).unwrap_or(DEFAULT_INTERVAL);
            let rain_intensity = rain_intensity
                .or(cfg.rain_intensity)
                .unwrap_or(DEFAULT_RAIN_INTENSITY_CM_H);
            // Resolve mutually exclusive storm controls (CLI overrides config as one choice;
            // conflicting combinations within the same source are rejected).
            let (scs_type2_mm, hyetograph_csv) = match (scs_type2_mm, hyetograph_csv) {
                (Some(_), Some(_)) => {
                    return Err(lidar::Error::InvalidArgument(
                        "cannot specify both --scs-type2-mm and --hyetograph-csv".into(),
                    ));
                }
                (Some(mm), None) => (Some(mm), None),
                (None, Some(csv)) => (None, Some(csv)),
                (None, None) => match (cfg.scs_type2_mm, cfg.hyetograph_csv) {
                    (Some(_), Some(_)) => {
                        return Err(lidar::Error::InvalidArgument(
                            "pipeline config cannot specify both `scs_type2_mm` and `hyetograph_csv`"
                                .into(),
                        ));
                    }
                    other => other,
                },
            };
            let custom_hyetograph = hyetograph_csv
                .as_deref()
                .map(load_hyetograph_csv)
                .transpose()?;
            control.check_cancelled()?;
            let custom_hyetograph_duration = custom_hyetograph
                .as_ref()
                .map(|steps| hyetograph_totals(steps, None).0);
            let duration = duration.or(cfg.duration).unwrap_or_else(|| {
                if let Some(hd) = custom_hyetograph_duration {
                    hd
                } else if scs_type2_mm.is_some() {
                    24.0
                } else {
                    50.0
                }
            });
            let time_step = time_step.or(cfg.time_step).unwrap_or(DEFAULT_TIME_STEP_H);
            let breach_mode = match breach_mode {
                Some(m) => Some(m),
                None => cfg
                    .breach_mode
                    .as_deref()
                    .map(parse_breach_mode_str)
                    .transpose()?,
            };
            let breach_max_depth = breach_max_depth.or(cfg.breach_max_depth);
            let breach_max_length = breach_max_length.or(cfg.breach_max_length);
            let breach_fill_remaining = breach_fill_remaining
                .or(cfg.breach_fill_remaining)
                .unwrap_or(false);
            let culverts = culverts.or(cfg.culverts);
            let infiltration = infiltration.or(cfg.infiltration);
            let antecedent_depth = antecedent_depth.or(cfg.antecedent_depth);
            let streams = streams.or(cfg.streams);
            let routing = match routing {
                Some(r) => r,
                None => cfg
                    .routing
                    .as_deref()
                    .map(parse_routing_mode_str)
                    .transpose()?
                    .unwrap_or(CliRoutingMode::Static),
            };
            let delineation_method = match delineation_method {
                Some(m) => m,
                None => cfg
                    .delineation_method
                    .as_deref()
                    .map(parse_delineation_method_str)
                    .transpose()?
                    .unwrap_or(CliDelineationMethod::LevelSet),
            };
            let ga_ks = green_ampt_ks.or(cfg.green_ampt_ks);
            let ga_psi = green_ampt_psi.or(cfg.green_ampt_psi);
            let ga_dtheta = green_ampt_dtheta.or(cfg.green_ampt_dtheta);
            let green_ampt = match (ga_ks, ga_psi, ga_dtheta) {
                (None, None, None) => None,
                (Some(ks_cm_h), Some(psi_cm), Some(delta_theta)) => {
                    let ga = GreenAmptParams {
                        ks_cm_h,
                        psi_cm,
                        delta_theta,
                    };
                    ga.validate()?;
                    Some(ga)
                }
                _ => {
                    return Err(lidar::Error::InvalidArgument(
                        "Green-Ampt infiltration requires all three of --green-ampt-ks, --green-ampt-psi, and --green-ampt-dtheta"
                            .into(),
                    ));
                }
            };
            let hazard_dir = hazard_dir.or(cfg.hazard_dir);
            let recession_et_cm_h = recession_et_cm_h.or(cfg.recession_et_cm_h);
            let recession_seepage_cm_h = recession_seepage_cm_h.or(cfg.recession_seepage_cm_h);
            let recession_max_h = recession_max_h.or(cfg.recession_max_h);
            let attenuate_travel_time_h = attenuate_travel_time_h.or(cfg.attenuate_travel_time_h);
            let att_defaults = SpillAttenuationOptions::default();
            let attenuate_dt_h = attenuate_dt_h
                .or(cfg.attenuate_dt_h)
                .unwrap_or(att_defaults.dt_h);
            let attenuate_reservoirs = attenuate_reservoirs
                .or(cfg.attenuate_reservoirs)
                .unwrap_or(att_defaults.num_reservoirs);
            let want_recession = recession_et_cm_h.is_some()
                || recession_seepage_cm_h.is_some()
                || recession_max_h.is_some();
            let want_post_fsm =
                hazard_dir.is_some() || want_recession || attenuate_travel_time_h.is_some();
            if want_post_fsm && !matches!(routing, CliRoutingMode::Fsm) {
                return Err(lidar::Error::InvalidArgument(
                    "--hazard-dir, --recession-*, and --attenuate-travel-time-h require --routing fsm"
                        .into(),
                ));
            }
            let fsm_recession = if want_recession {
                let defaults = RecessionOptions::default();
                Some(RecessionOptions {
                    et_cm_h: recession_et_cm_h.unwrap_or(defaults.et_cm_h),
                    seepage_cm_h: recession_seepage_cm_h.unwrap_or(defaults.seepage_cm_h),
                    max_recession_h: recession_max_h.unwrap_or(defaults.max_recession_h),
                })
            } else {
                None
            };
            let fsm_attenuation = attenuate_travel_time_h.map(|tt_h| SpillAttenuationOptions {
                mean_travel_time_h: tt_h,
                dt_h: attenuate_dt_h,
                num_reservoirs: attenuate_reservoirs,
                tail_duration_h: None,
            });
            let use_f32 = use_f32.or(cfg.use_f32).unwrap_or(false);
            let no_rasters = no_rasters.or(cfg.no_rasters).unwrap_or(false);
            let no_vectors = no_vectors.or(cfg.no_vectors).unwrap_or(false);
            let no_graph = no_graph.or(cfg.no_graph).unwrap_or(false);
            let compress = compress.or(cfg.compress).unwrap_or(false);

            // Resolve mutually exclusive runoff controls (CLI overrides config when a CLI flag
            // is supplied; conflicting combinations inside config are rejected).
            let cli_runoff_count = usize::from(runoff_coeff.is_some())
                + usize::from(curve_number.is_some())
                + usize::from(cn.is_some());
            let (runoff_coeff, curve_number, cn) = if cli_runoff_count > 0 {
                (runoff_coeff, curve_number, cn)
            } else {
                let cfg_count = usize::from(cfg.runoff_coeff.is_some())
                    + usize::from(cfg.curve_number.is_some())
                    + usize::from(cfg.cn.is_some());
                if cfg_count > 1 {
                    return Err(lidar::Error::InvalidArgument(
                        "pipeline config cannot specify more than one of `runoff_coeff`, `curve_number`, and `cn`"
                            .into(),
                    ));
                }
                (cfg.runoff_coeff, cfg.curve_number, cfg.cn)
            };

            if breach_max_length.is_some() && breach_max_depth.is_none() && breach_mode.is_none() {
                return Err(lidar::Error::InvalidArgument(
                    "--breach-max-length requires --breach-max-depth or --breach-mode".into(),
                ));
            }
            if !duration.is_finite() || duration <= 0.0 {
                return Err(lidar::Error::InvalidArgument(format!(
                    "--duration must be finite and > 0, got {duration}"
                )));
            }
            let hyetograph = if let Some(steps) = custom_hyetograph {
                Some(clip_hyetograph(&steps, duration))
            } else {
                scs_type2_mm
                    .map(|mm| scs_type2_hyetograph(mm, duration, time_step))
                    .transpose()?
            };
            let breach = if breach_mode.is_some() || breach_max_depth.is_some() {
                let mode: BreachMode = breach_mode.map(Into::into).unwrap_or(BreachMode::Selective);
                let md_arg = breach_max_depth.filter(|&md| md != 0.0);
                let mut opts = BreachOptions::for_mode(mode, md_arg, breach_max_length);
                if breach_max_depth == Some(0.0) {
                    opts.max_depth = None;
                }
                if breach_max_length == Some(0) {
                    opts.max_length = None;
                }
                opts.fill_remaining = breach_fill_remaining;
                Some(opts)
            } else if breach_fill_remaining {
                return Err(lidar::Error::InvalidArgument(
                    "--breach-fill-remaining requires --breach-mode or --breach-max-depth".into(),
                ));
            } else {
                None
            };
            let routing_mode: RoutingMode = routing.into();
            let mut candidate_outputs = vec![
                out_dir.join("depressions.csv"),
                out_dir.join("catchments.csv"),
                out_dir.join("inundation_curve.csv"),
                out_dir.join("summary.json"),
            ];
            if !no_rasters {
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
            if !no_vectors {
                candidate_outputs.push(out_dir.join("depressions.gpkg"));
                candidate_outputs.push(out_dir.join("spill_paths.gpkg"));
            }
            if !no_graph {
                candidate_outputs.push(out_dir.join("rating_curves.csv"));
                candidate_outputs.push(out_dir.join("connectivity_graph.graphml"));
                candidate_outputs.push(out_dir.join("connectivity_graph.json"));
            }
            if routing_mode == RoutingMode::FillSpillMerge {
                candidate_outputs.push(out_dir.join("fsm_basins.csv"));
                candidate_outputs.push(out_dir.join("fsm_hydrograph.csv"));
            }
            if let Some(ref hdir) = hazard_dir {
                candidate_outputs.push(hdir.join("max_depth.tif"));
                candidate_outputs.push(hdir.join("wse.tif"));
                candidate_outputs.push(hdir.join("duration_h.tif"));
            }
            if fsm_recession.is_some() {
                candidate_outputs.push(out_dir.join("fsm_recession_drain_time.tif"));
                candidate_outputs.push(out_dir.join("fsm_recession_curve.csv"));
            }
            if fsm_attenuation.is_some() {
                candidate_outputs.push(out_dir.join("fsm_hydrograph_attenuated.csv"));
            }
            if let Some(ref cfg_path) = config {
                for cand in &candidate_outputs {
                    ensure_no_cli_path_collision(cfg_path, cand)?;
                }
            }
            if let Some(ref hyeto_path) = hyetograph_csv {
                for cand in &candidate_outputs {
                    ensure_no_cli_path_collision(hyeto_path, cand)?;
                }
            }
            for cand in &candidate_outputs {
                ensure_no_cli_path_collision(&input, cand)?;
                if let Some(ref p) = culverts {
                    ensure_no_cli_path_collision(p, cand)?;
                }
                if let Some(ref p) = runoff_coeff {
                    ensure_no_cli_path_collision(p, cand)?;
                }
                if let Some(ref p) = curve_number {
                    ensure_no_cli_path_collision(p, cand)?;
                }
                if let Some(ref p) = infiltration {
                    ensure_no_cli_path_collision(p, cand)?;
                }
                if let Some(ref p) = antecedent_depth {
                    ensure_no_cli_path_collision(p, cand)?;
                }
                if let Some(ref p) = streams {
                    ensure_no_cli_path_collision(p, cand)?;
                }
            }
            let hyetograph_precip_mm = hyetograph
                .as_ref()
                .map(|steps| hyetograph_totals(steps, None).1);
            let cn_precip_mm = scs_type2_mm
                .or(hyetograph_precip_mm)
                .unwrap_or(rain_intensity * duration * 10.0);
            if (cn.is_some() || curve_number.is_some())
                && (!cn_precip_mm.is_finite() || cn_precip_mm <= 0.0)
            {
                return Err(lidar::Error::InvalidArgument(format!(
                    "Curve Number runoff requires positive total storm precipitation, got {cn_precip_mm} mm"
                )));
            }
            if dry_run {
                if !input.exists() {
                    return Err(lidar::Error::InvalidArgument(format!(
                        "input DEM does not exist: '{}'",
                        input.display()
                    )));
                }
                if out_dir.is_file() {
                    return Err(lidar::Error::InvalidArgument(format!(
                        "output directory path is an existing file: '{}'",
                        out_dir.display()
                    )));
                }
                if let Some(ref hdir) = hazard_dir
                    && hdir.is_file()
                {
                    return Err(lidar::Error::InvalidArgument(format!(
                        "--hazard-dir path is an existing file: '{}'",
                        hdir.display()
                    )));
                }
                for i in 0..candidate_outputs.len() {
                    for j in (i + 1)..candidate_outputs.len() {
                        ensure_no_cli_path_collision(&candidate_outputs[i], &candidate_outputs[j])?;
                    }
                }
                for (flag, opt_path) in [
                    ("--culverts", culverts.as_ref()),
                    ("--runoff-coeff", runoff_coeff.as_ref()),
                    ("--curve-number", curve_number.as_ref()),
                    ("--infiltration", infiltration.as_ref()),
                    ("--antecedent-depth", antecedent_depth.as_ref()),
                    ("--streams", streams.as_ref()),
                ] {
                    if let Some(p) = opt_path
                        && !p.exists()
                    {
                        return Err(lidar::Error::InvalidArgument(format!(
                            "{flag} path does not exist: '{}'",
                            p.display()
                        )));
                    }
                }
                if let Some(cn_val) = cn
                    && (!cn_val.is_finite() || cn_val <= 0.0 || cn_val > 100.0)
                {
                    return Err(lidar::Error::InvalidArgument(format!(
                        "--cn must be finite and in (0, 100], got {cn_val}"
                    )));
                }
                let dry_opts = RunPipelineOptions {
                    kernel_size: kernel,
                    breach,
                    culverts_vector: culverts,
                    delineation_method: delineation_method.into(),
                    simulation: SimulateInundationOptions {
                        min_size,
                        min_depth,
                        interval,
                        rain_intensity_cm_h: rain_intensity,
                        rain_duration_h: duration,
                        time_step_h: time_step,
                        compress,
                    },
                    routing: routing_mode,
                    runoff_coeff_path: runoff_coeff,
                    infiltration_path: infiltration,
                    antecedent_depth_path: antecedent_depth,
                    hyetograph: hyetograph.clone(),
                    green_ampt,
                    fsm_hazard_dir: hazard_dir,
                    fsm_recession,
                    fsm_attenuation,
                    stream_vector: streams,
                    use_f32,
                    save_rasters: !no_rasters,
                    export_vectors: !no_vectors,
                    export_graph: !no_graph,
                    ..Default::default()
                };
                validate_pipeline_options(&dry_opts)?;
                let delin_str = match delineation_method {
                    CliDelineationMethod::LevelSet => "level-set",
                    CliDelineationMethod::MergeTree => "merge-tree",
                };
                let routing_str = match routing_mode {
                    RoutingMode::Static => "static",
                    RoutingMode::FillSpillMerge => "fsm",
                };
                let plan = json!({
                    "dry_run": true,
                    "input": input,
                    "out_dir": out_dir,
                    "kernel": kernel,
                    "min_size": min_size,
                    "min_depth": min_depth,
                    "interval": interval,
                    "delineation_method": delin_str,
                    "routing": routing_str,
                    "rain_intensity_cm_h": rain_intensity,
                    "duration_h": duration,
                    "time_step_h": time_step,
                    "scs_type2_mm": scs_type2_mm,
                    "hyetograph_csv": hyetograph_csv,
                    "hyetograph_steps": hyetograph.as_ref().map(Vec::len),
                    "save_rasters": !no_rasters,
                    "export_vectors": !no_vectors,
                    "export_graph": !no_graph,
                    "compress": compress,
                    "planned_outputs": candidate_outputs,
                });
                if json {
                    print_json(&plan)?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Pipeline dry-run OK: {} -> {} (method={delin_str}, routing={routing_str}, {} planned output(s))",
                        input.display(),
                        out_dir.display(),
                        candidate_outputs.len()
                    );
                }
                return Ok(());
            }
            let _cn_tmp_file;
            let resolved_runoff_coeff = if let Some(cn_path) = curve_number {
                for cand in &candidate_outputs {
                    ensure_no_cli_path_collision(&cn_path, cand)?;
                }
                let cn_arr = load_raster::<f64>(&cn_path, None)?;
                control.check_cancelled()?;
                let rc_arr = scs_curve_number_runoff(&cn_arr, cn_precip_mm)?;
                control.check_cancelled()?;
                let tmp = tempfile::Builder::new()
                    .prefix("lidar-cn-runoff-")
                    .suffix(".tif")
                    .tempfile()?;
                save_raster(&rc_arr, tmp.path(), Some("scs_curve_number_runoff"), false)?;
                let tmp_path = tmp.path().to_path_buf();
                _cn_tmp_file = Some(tmp);
                Some(tmp_path)
            } else if let Some(cn_val) = cn {
                let rc_arr = uniform_runoff_coeff_raster_for_cn(&input, cn_val, cn_precip_mm)?;
                control.check_cancelled()?;
                let tmp = tempfile::Builder::new()
                    .prefix("lidar-cn-scalar-")
                    .suffix(".tif")
                    .tempfile()?;
                save_raster(&rc_arr, tmp.path(), Some("scs_curve_number_runoff"), false)?;
                let tmp_path = tmp.path().to_path_buf();
                _cn_tmp_file = Some(tmp);
                Some(tmp_path)
            } else {
                _cn_tmp_file = None;
                runoff_coeff
            };
            let opts = RunPipelineOptions {
                kernel_size: kernel,
                breach,
                culverts_vector: culverts,
                delineation_method: delineation_method.into(),
                simulation: SimulateInundationOptions {
                    min_size,
                    min_depth,
                    interval,
                    rain_intensity_cm_h: rain_intensity,
                    rain_duration_h: duration,
                    time_step_h: time_step,
                    compress,
                },
                routing: routing_mode,
                runoff_coeff_path: resolved_runoff_coeff,
                infiltration_path: infiltration,
                antecedent_depth_path: antecedent_depth,
                hyetograph,
                green_ampt,
                fsm_hazard_dir: hazard_dir,
                fsm_recession,
                fsm_attenuation,
                stream_vector: streams,
                use_f32,
                save_rasters: !no_rasters,
                export_vectors: !no_vectors,
                export_graph: !no_graph,
                ..Default::default()
            };
            control.check_cancelled()?;
            let res = run_pipeline_with_control(&input, &out_dir, &opts, &control)?;
            if json {
                let mut val = serde_json::to_value(&res)
                    .map_err(|e| lidar::Error::Algorithm(e.to_string()))?;
                if let Some(obj) = val.as_object_mut() {
                    if let (Some(md), Some(wse), Some(dur)) = (
                        res.fsm_hazard_max_depth_tif.as_ref(),
                        res.fsm_hazard_wse_tif.as_ref(),
                        res.fsm_hazard_duration_tif.as_ref(),
                    ) {
                        obj.insert(
                            "fsm_hazard_rasters".into(),
                            json!({
                                "max_depth": md,
                                "wse": wse,
                                "duration_h": dur,
                            }),
                        );
                    }
                    if let (Some(dt), Some(rc)) = (
                        res.fsm_recession_drain_time_tif.as_ref(),
                        res.fsm_recession_curve_csv.as_ref(),
                    ) {
                        obj.insert(
                            "fsm_recession".into(),
                            json!({
                                "drain_time_tif": dt,
                                "recession_curve_csv": rc,
                            }),
                        );
                    }
                }
                print_json(&val)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Pipeline complete: {} nested depression(s) across {} sink region(s) (max level = {}), {} spill path(s)",
                    res.num_depressions, res.num_sink_regions, res.max_level, res.num_spill_paths
                );
                println!("  depressions CSV:  {}", res.depressions_csv.display());
                if let Some(ref p) = res.depressions_gpkg {
                    println!("  depressions GPKG: {}", p.display());
                }
                if let Some(ref p) = res.spill_paths_gpkg {
                    println!("  spill paths GPKG: {}", p.display());
                }
                if let Some(ref p) = res.rating_curves_csv {
                    println!("  rating curves:    {}", p.display());
                }
                if let Some(ref p) = res.connectivity_graph_json {
                    println!("  graph JSON:       {}", p.display());
                }
                if let Some(ref p) = res.connectivity_graphml {
                    println!("  graph GraphML:    {}", p.display());
                }
                println!("  inundation curve: {}", res.inundation_csv.display());
                if let Some(ref p) = res.fsm_basins_csv {
                    println!("  FSM basins CSV:   {}", p.display());
                }
                if let (Some(md), Some(wse), Some(dur)) = (
                    res.fsm_hazard_max_depth_tif.as_ref(),
                    res.fsm_hazard_wse_tif.as_ref(),
                    res.fsm_hazard_duration_tif.as_ref(),
                ) {
                    println!("  FSM max depth:    {}", md.display());
                    println!("  FSM WSE:          {}", wse.display());
                    println!("  FSM duration:     {}", dur.display());
                }
                if let (Some(dt), Some(rc)) = (
                    res.fsm_recession_drain_time_tif.as_ref(),
                    res.fsm_recession_curve_csv.as_ref(),
                ) {
                    println!("  FSM drain time:   {}", dt.display());
                    println!("  FSM recession:    {}", rc.display());
                }
                if let Some(ref att) = res.fsm_hydrograph_attenuated_csv {
                    println!("  FSM attenuated:   {}", att.display());
                }
                if let Some(ref mb) = res.fsm_mass_balance {
                    println!(
                        "  FSM mass balance ({:.2} h): runoff={:.2} m³, stored={:.2} m³, infil={:.2} m³, outflow={:.2} m³, err={:.2e} m³",
                        mb.duration_h,
                        mb.total_runoff_m3,
                        mb.total_stored_m3,
                        mb.total_infiltration_m3,
                        mb.total_boundary_outflow_m3,
                        mb.mass_balance_error_m3,
                    );
                }
                println!("  summary JSON:     {}", res.summary_json.display());
            }
        }
        Commands::TiledDepressions(args) => {
            let TiledDepressionsArgs {
                input,
                out_dir,
                tile_size,
                overlap,
                kernel,
                min_size,
                min_depth,
                interval,
                topology,
                delineation_method,
                write_rasters,
                write_gpkg,
                breach_mode,
                breach_max_depth,
                breach_max_length,
                breach_fill_remaining,
                compress,
                use_f64,
                use_f32: _,
                json,
            } = *args;
            if breach_max_length.is_some() && breach_max_depth.is_none() && breach_mode.is_none() {
                return Err(lidar::Error::InvalidArgument(
                    "--breach-max-length requires --breach-max-depth or --breach-mode".into(),
                ));
            }
            let breach = if breach_mode.is_some() || breach_max_depth.is_some() {
                let mode: BreachMode = breach_mode.map(Into::into).unwrap_or(BreachMode::Selective);
                let md_arg = breach_max_depth.filter(|&md| md != 0.0);
                let mut b_opts = BreachOptions::for_mode(mode, md_arg, breach_max_length);
                if breach_max_depth == Some(0.0) {
                    b_opts.max_depth = None;
                }
                if breach_max_length == Some(0) {
                    b_opts.max_length = None;
                }
                b_opts.fill_remaining = breach_fill_remaining;
                Some(b_opts)
            } else if breach_fill_remaining {
                return Err(lidar::Error::InvalidArgument(
                    "--breach-fill-remaining requires --breach-mode or --breach-max-depth".into(),
                ));
            } else {
                None
            };
            let opts = TiledDelineationOptions {
                tile_size,
                overlap,
                kernel_size: kernel,
                min_size,
                min_depth,
                interval,
                topology: topology.into(),
                use_f32: !use_f64,
                delineation_method: delineation_method.into(),
            };
            let out_opts = TiledOutputOptions {
                write_rasters,
                write_gpkg,
                breach,
                compress,
                ..Default::default()
            };
            let control = make_cli_control(verbosity, max_runtime_secs)?;
            let res = delineate_depressions_tiled_with_control(
                &input, &out_dir, &opts, &out_opts, &control,
            )?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Tiled delineation complete across {} tile(s): {} nested depression(s), max level = {}",
                    res.num_tiles,
                    res.depressions.len(),
                    res.max_level
                );
                println!("  csv: {}", res.csv_path.display());
            }
        }
        Commands::ExportFrames(args) => {
            let ExportFramesArgs {
                dem,
                fill_time,
                out_dir,
                num_steps,
                time_step,
                rain_intensity,
                water_alpha,
                max_dim,
                scale_bar,
                legend,
                azimuth,
                elevation,
                json,
            } = *args;
            let dem_arr = load_raster::<f64>(&dem, None)?;
            let ft_arr = load_raster::<f64>(&fill_time, None)?;
            let opts = AnimateInundationOptions {
                water_alpha,
                max_dimension: max_dim,
                time_step_h: Some(time_step),
                rain_intensity_cm_h: rain_intensity,
                show_scale_bar: scale_bar,
                show_legend: legend,
                hillshade: HillshadeOptions {
                    azimuth_deg: azimuth,
                    elevation_deg: elevation,
                    ..Default::default()
                },
                ..Default::default()
            };
            let paths = export_inundation_frames_png(
                &dem_arr,
                &ft_arr,
                num_steps,
                time_step,
                &[],
                &out_dir,
                &opts,
            )?;
            if json {
                print_json(&json!({
                    "out_dir": out_dir,
                    "frame_count": paths.len(),
                    "frames": paths,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Exported {} PNG frame(s) to {}",
                    paths.len(),
                    out_dir.display()
                );
            }
        }
        Commands::DelineateCatchments {
            dem,
            sink,
            out_dir,
            compress,
            json,
        } => {
            let res = delineate_catchments(
                &dem,
                &sink,
                &out_dir,
                &DelineateCatchmentsOptions { compress },
            )?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Delineated {} catchment(s):\n  watershed: {}\n  vector:    {}\n  csv:       {}",
                    res.records.len(),
                    res.watershed_path.display(),
                    res.vector_path.display(),
                    res.csv_path.display(),
                );
            }
        }
        Commands::DelineateFlowPaths {
            dem_filled,
            sink,
            output,
            rain_intensity,
            refined_dem,
            json,
        } => {
            let res = delineate_flow_paths(
                &dem_filled,
                &sink,
                &output,
                &DelineateFlowPathsOptions {
                    rain_intensity_cm_h: rain_intensity,
                    refined_dem,
                },
            )?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Delineated {} flow path(s):\n  vector: {}\n  csv:    {}",
                    res.records.len(),
                    res.flowpath_vector_path.display(),
                    res.csv_path.display(),
                );
            }
        }
        Commands::CatchmentHierarchy {
            dem,
            level_dir,
            output,
            compress,
            json,
        } => {
            let res = delineate_catchment_hierarchy(
                &dem,
                &level_dir,
                &output,
                &CatchmentHierarchyOptions { compress },
            )?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Delineated catchment hierarchy ({} feature(s) across {} level(s)):\n  raster: {}\n  merged: {}\n  csv:    {}",
                    res.records.len(),
                    res.level_shapefiles.len(),
                    res.catchment_raster_path.display(),
                    res.merged_shapefile_path.display(),
                    res.csv_path.display(),
                );
            }
        }
        Commands::SimulateInundation(args) => {
            let SimulateInundationArgs {
                sink,
                catchment,
                out_dir,
                min_size,
                min_depth,
                interval,
                rain_intensity,
                duration,
                time_step,
                routing,
                dem,
                scs_type2_mm,
                hyetograph_csv,
                runoff_coeff,
                infiltration,
                antecedent_depth,
                compress,
                json,
            } = *args;
            if scs_type2_mm.is_some() && hyetograph_csv.is_some() {
                return Err(lidar::Error::InvalidArgument(
                    "cannot specify both --scs-type2-mm and --hyetograph-csv".into(),
                ));
            }
            let custom_hyetograph = hyetograph_csv
                .as_deref()
                .map(load_hyetograph_csv)
                .transpose()?;
            let custom_hyetograph_duration = custom_hyetograph
                .as_ref()
                .map(|steps| hyetograph_totals(steps, None).0);
            let duration = duration.unwrap_or_else(|| {
                if let Some(hd) = custom_hyetograph_duration {
                    hd
                } else if scs_type2_mm.is_some() {
                    24.0
                } else {
                    50.0
                }
            });
            if !duration.is_finite() || duration <= 0.0 {
                return Err(lidar::Error::InvalidArgument(format!(
                    "--duration must be finite and > 0, got {duration}"
                )));
            }
            let custom_hyetograph =
                custom_hyetograph.map(|steps| clip_hyetograph(&steps, duration));
            if let Some(ref hyeto_path) = hyetograph_csv {
                for cand in [
                    out_dir.join("fill_time.tif"),
                    out_dir.join("inundation_summary.csv"),
                    out_dir.join("fsm_basins.csv"),
                ] {
                    ensure_no_cli_path_collision(hyeto_path, &cand)?;
                }
                if let Ok(entries) = std::fs::read_dir(&out_dir) {
                    for entry in entries.flatten() {
                        let name = entry.file_name();
                        let lower = name.to_string_lossy().to_ascii_lowercase();
                        if lower.starts_with("flood_")
                            && (lower.ends_with(".tif") || lower.ends_with(".tiff"))
                        {
                            ensure_no_cli_path_collision(hyeto_path, &entry.path())?;
                        }
                    }
                }
            }
            let routing_mode: RoutingMode = routing.into();
            let opts = SimulateInundationOptions {
                min_size,
                min_depth,
                interval,
                rain_intensity_cm_h: rain_intensity,
                rain_duration_h: duration,
                time_step_h: time_step,
                compress,
            };
            let has_advanced = routing_mode == RoutingMode::FillSpillMerge
                || scs_type2_mm.is_some()
                || custom_hyetograph.is_some()
                || runoff_coeff.is_some()
                || infiltration.is_some()
                || antecedent_depth.is_some()
                || dem.is_some();

            if !has_advanced {
                let res = simulate_inundation(&sink, &catchment, &out_dir, &opts)?;
                if json {
                    let adv = lidar::SimulateInundationAdvancedResult {
                        simulation: res,
                        routing: RoutingMode::Static,
                        fsm_basins_csv: None,
                        fsm_mass_balance: None,
                    };
                    print_json(&adv)?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Simulated {} timestep(s) across {} region(s):\n  fill_time: {}\n  summary:   {}",
                        res.steps.len(),
                        res.num_regions,
                        res.fill_time_path.display(),
                        res.summary_csv_path.display(),
                    );
                }
            } else {
                let adv_opts = SimulateInundationAdvancedOptions {
                    simulation: opts,
                    routing: routing_mode,
                    dem_path: dem,
                    scs_type2_mm,
                    hyetograph: custom_hyetograph,
                    runoff_coeff: runoff_coeff
                        .as_deref()
                        .map(ForcingInput::parse_spec)
                        .transpose()?,
                    infiltration_cm_h: infiltration
                        .as_deref()
                        .map(ForcingInput::parse_spec)
                        .transpose()?,
                    antecedent_depth: antecedent_depth
                        .as_deref()
                        .map(ForcingInput::parse_spec)
                        .transpose()?,
                };
                let adv = simulate_inundation_advanced(&sink, &catchment, &out_dir, &adv_opts)?;
                if json {
                    print_json(&adv)?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Simulated {} timestep(s) across {} region(s):\n  fill_time: {}\n  summary:   {}",
                        adv.simulation.steps.len(),
                        adv.simulation.num_regions,
                        adv.simulation.fill_time_path.display(),
                        adv.simulation.summary_csv_path.display(),
                    );
                    if let Some(ref p) = adv.fsm_basins_csv {
                        println!("  fsm_csv:   {}", p.display());
                    }
                    if let Some(ref mb) = adv.fsm_mass_balance {
                        println!(
                            "  FSM mass balance ({:.2} h): runoff={:.2} m³, stored={:.2} m³, infil={:.2} m³, outflow={:.2} m³, err={:.2e} m³",
                            mb.duration_h,
                            mb.total_runoff_m3,
                            mb.total_stored_m3,
                            mb.total_infiltration_m3,
                            mb.total_boundary_outflow_m3,
                            mb.mass_balance_error_m3,
                        );
                    }
                }
            }
        }
        Commands::AnimateInundation(args) => {
            let AnimateInundationArgs {
                dem,
                flood_dir,
                output,
                delay_ms,
                no_ping_pong,
                loops,
                water_alpha,
                max_dim,
                time_step,
                rain_intensity,
                azimuth,
                elevation,
                scale_bar,
                legend,
                json,
            } = *args;
            let opts = AnimateInundationOptions {
                frame_delay_ms: delay_ms,
                ping_pong: !no_ping_pong,
                loops,
                water_alpha,
                max_dimension: max_dim,
                time_step_h: Some(time_step),
                rain_intensity_cm_h: rain_intensity,
                show_scale_bar: scale_bar,
                show_legend: legend,
                hillshade: HillshadeOptions {
                    azimuth_deg: azimuth,
                    elevation_deg: elevation,
                    ..Default::default()
                },
                ..Default::default()
            };
            let res = animate_inundation(&dem, &flood_dir, &output, &opts)?;
            if json {
                print_json(&res)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Rendered {} frame(s) ({}x{}) to {}",
                    res.frame_count,
                    res.width,
                    res.height,
                    res.gif_path.display(),
                );
            }
        }
        Commands::CnToRunoff {
            cn,
            cn_raster,
            precip_mm,
            ia_ratio,
            output,
            json,
        } => {
            if let Some(cn_val) = cn {
                if output.is_some() {
                    return Err(lidar::Error::InvalidArgument(
                        "--output is only supported with --cn-raster (scalar --cn prints to stdout)"
                            .into(),
                    ));
                }
                let (runoff_mm, runoff_coeff) =
                    scs_curve_number_runoff_scalar(cn_val, precip_mm, ia_ratio)?;
                let s_mm = 25_400.0 / cn_val - 254.0;
                let ia_mm = ia_ratio * s_mm;
                if json {
                    print_json(&json!({
                        "cn": cn_val,
                        "precip_mm": precip_mm,
                        "ia_ratio": ia_ratio,
                        "retention_s_mm": s_mm,
                        "initial_abstraction_mm": ia_mm,
                        "runoff_mm": runoff_mm,
                        "runoff_coeff": runoff_coeff,
                    }))?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "CN={cn_val:.2}, P={precip_mm:.2} mm (Ia/S={ia_ratio:.2}): S={s_mm:.2} mm, Ia={ia_mm:.2} mm, Q={runoff_mm:.4} mm, C={runoff_coeff:.6}"
                    );
                }
            } else if let Some(cn_path) = cn_raster {
                let out_path = output.ok_or_else(|| {
                    lidar::Error::InvalidArgument(
                        "--output is required when --cn-raster is provided".into(),
                    )
                })?;
                ensure_no_cli_path_collision(&cn_path, &out_path)?;
                let cn_arr = load_raster::<f64>(&cn_path, None)?;
                let rc_arr = scs_curve_number_runoff_with_ia(&cn_arr, precip_mm, ia_ratio)?;
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                save_raster(&rc_arr, &out_path, Some("scs_curve_number_runoff"), false)?;
                let nd = rc_arr.no_data();
                let mut sum = 0.0f64;
                let mut valid_cells = 0usize;
                for &v in rc_arr.data() {
                    if v.is_finite() && !v.rd_eq(nd) {
                        sum += v;
                        valid_cells += 1;
                    }
                }
                let mean_rc = if valid_cells > 0 {
                    sum / valid_cells as f64
                } else {
                    0.0
                };
                if json {
                    print_json(&json!({
                        "input": cn_path,
                        "output": out_path,
                        "precip_mm": precip_mm,
                        "ia_ratio": ia_ratio,
                        "valid_cells": valid_cells,
                        "mean_runoff_coeff": mean_rc,
                    }))?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Saved runoff-coefficient raster to {} ({valid_cells} valid cells, mean C={mean_rc:.4})",
                        out_path.display()
                    );
                }
            }
        }
        Commands::RatingCurves {
            input,
            output,
            is_sink,
            kernel,
            min_size,
            min_depth,
            interval,
            curve_interval,
            topology,
            delineation_method,
            json,
        } => {
            if let Some(ref out_path) = output {
                ensure_no_cli_path_collision(&input, out_path)?;
            }
            let (num_depressions, points) = compute_rating_curves_from_dem(
                &input,
                &RatingCurvesFromDemOptions {
                    is_sink,
                    kernel_size: kernel,
                    min_size,
                    min_depth,
                    interval,
                    curve_interval,
                    topology: topology.into(),
                    delineation_method: delineation_method.into(),
                },
            )?;
            if let Some(out_path) = output {
                write_rating_curves_csv(&points, &out_path)?;
                if json {
                    print_json(&json!({
                        "output": out_path,
                        "num_depressions": num_depressions,
                        "num_points": points.len(),
                    }))?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Wrote {} rating curve sample(s) across {} depression(s) to {}",
                        points.len(),
                        num_depressions,
                        out_path.display()
                    );
                }
            } else if json {
                print_json(&json!({
                    "num_depressions": num_depressions,
                    "num_points": points.len(),
                    "points": points,
                }))?;
            } else {
                print!("{}", rating_curves_to_csv_string(&points));
            }
        }
        Commands::ConnectivityGraph(args) => {
            let ConnectivityGraphArgs {
                input,
                output,
                format,
                kernel,
                min_size,
                min_depth,
                interval,
                delineation_method,
                rain_intensity,
                duration,
                time_step,
                routing,
                streams,
                json,
            } = *args;
            if let Some(ref out_path) = output {
                ensure_no_cli_path_collision(&input, out_path)?;
                if let Some(ref streams_path) = streams {
                    ensure_no_cli_path_collision(streams_path, out_path)?;
                }
            }
            let control = make_cli_control(verbosity, max_runtime_secs)?;
            let dem = load_raster::<f64>(&input, None)?;
            control.check_cancelled()?;
            let pipe = run_full_pipeline_in_memory_with_control(
                &dem,
                &InMemoryFullPipelineOptions {
                    kernel_size: kernel,
                    delineation_method: delineation_method.into(),
                    simulation: SimulateInundationOptions {
                        min_size,
                        min_depth,
                        interval,
                        rain_intensity_cm_h: rain_intensity,
                        rain_duration_h: duration,
                        time_step_h: time_step,
                        compress: false,
                    },
                    routing: routing.into(),
                    stream_vector: streams.as_deref(),
                    ..Default::default()
                },
                &control,
            )?;
            control.check_cancelled()?;
            let graph = pipe.connectivity_graph;
            if let Some(out_path) = output {
                let fmt = format.unwrap_or_else(|| CliGraphFormat::infer_from_path(&out_path));
                match fmt {
                    CliGraphFormat::Json => write_connectivity_graph_json(&graph, &out_path)?,
                    CliGraphFormat::Graphml => write_connectivity_graphml(&graph, &out_path)?,
                    CliGraphFormat::Csv => write_connectivity_graph_edges_csv(&graph, &out_path)?,
                }
                control.check_cancelled()?;
                if json {
                    print_json(&json!({
                        "output": out_path,
                        "format": fmt.as_str(),
                        "num_nodes": graph.nodes.len(),
                        "num_edges": graph.edges.len(),
                    }))?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Wrote connectivity graph ({} node(s), {} edge(s), {}) to {}",
                        graph.nodes.len(),
                        graph.edges.len(),
                        fmt.as_str(),
                        out_path.display()
                    );
                }
            } else {
                if json && matches!(format, Some(CliGraphFormat::Graphml | CliGraphFormat::Csv)) {
                    return Err(lidar::Error::InvalidArgument(
                        "--json conflicts with --format graphml/csv when writing to stdout; pass -o FILE to write that format and emit a JSON summary"
                            .into(),
                    ));
                }
                let fmt = if json {
                    CliGraphFormat::Json
                } else {
                    format.unwrap_or(CliGraphFormat::Json)
                };
                match fmt {
                    CliGraphFormat::Json => print_json(&graph)?,
                    CliGraphFormat::Graphml => {
                        print!("{}", connectivity_graph_to_graphml_string(&graph));
                    }
                    CliGraphFormat::Csv => {
                        print!("{}", graph.to_edge_csv());
                    }
                }
            }
        }
        Commands::ClassifyArtifacts(args) => {
            let ClassifyArtifactsArgs {
                input,
                out_csv,
                out_json,
                kernel,
                min_size,
                min_depth,
                interval,
                delineation_method,
                max_barrier_width,
                min_exit_drop,
                score_threshold,
                all_levels,
                json,
            } = *args;
            if let Some(ref p) = out_csv {
                ensure_no_cli_path_collision(&input, p)?;
            }
            if let Some(ref p) = out_json {
                ensure_no_cli_path_collision(&input, p)?;
            }
            if let (Some(c), Some(j)) = (out_csv.as_ref(), out_json.as_ref()) {
                ensure_no_cli_path_collision(c, j)?;
            }
            let control = make_cli_control(verbosity, max_runtime_secs)?;
            let mut dem = load_raster::<f64>(&input, None)?;
            control.check_cancelled()?;
            if kernel > 1 {
                dem = median_filter(&dem, kernel)?;
                control.check_cancelled()?;
            }
            let sinks = extract_sinks_in_memory(&dem, min_size, Topology::D8)?;
            control.check_cancelled()?;
            let deps = match delineation_method {
                CliDelineationMethod::LevelSet => {
                    lidar::delineate_depressions_in_memory_with_control(
                        &sinks.sink,
                        min_size,
                        min_depth,
                        interval,
                        &control,
                    )?
                }
                CliDelineationMethod::MergeTree => {
                    let mt = delineate_depressions_merge_tree_with_dem_in_memory_with_control(
                        &sinks.sink,
                        &sinks.dem_refined,
                        &MergeTreeOptions {
                            min_size,
                            min_depth,
                            topology: Topology::D8,
                            dem_is_refined: true,
                            max_rating_curve_points: Some(0),
                        },
                        &control,
                    )?;
                    mt.depressions
                }
            };
            control.check_cancelled()?;
            let opts = ArtifactClassifierOptions {
                max_barrier_width_m: max_barrier_width,
                min_exit_drop,
                score_threshold,
                leaves_only: !all_levels,
            };
            let candidates = classify_embankment_artifacts(&sinks.dem_refined, &deps, &opts)?;
            control.check_cancelled()?;
            let likely_count = candidates.iter().filter(|c| c.is_likely_artifact).count();
            if let Some(ref csv_path) = out_csv {
                ensure_parent_dir(csv_path)?;
                ensure_no_cli_path_collision(&input, csv_path)?;
                if let Some(ref j) = out_json {
                    ensure_no_cli_path_collision(csv_path, j)?;
                }
                write_embankment_artifacts_csv(&candidates, csv_path)?;
                control.check_cancelled()?;
            }
            if let Some(ref json_path) = out_json {
                ensure_parent_dir(json_path)?;
                ensure_no_cli_path_collision(&input, json_path)?;
                if let Some(ref c) = out_csv {
                    ensure_no_cli_path_collision(c, json_path)?;
                }
                let body = serde_json::to_string_pretty(&candidates)
                    .map_err(|e| lidar::Error::Algorithm(e.to_string()))?;
                std::fs::write(json_path, body)?;
                control.check_cancelled()?;
            }
            if json {
                print_json(&json!({
                    "num_candidates": candidates.len(),
                    "likely_artifacts": likely_count,
                    "out_csv": out_csv,
                    "out_json": out_json,
                    "candidates": candidates,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Evaluated {} depression(s): {} likely embankment artifact(s) (threshold = {:.2})",
                    candidates.len(),
                    likely_count,
                    score_threshold
                );
            }
        }
        _ => unreachable!("dispatched to wrong command module"),
    }
    Ok(())
}
