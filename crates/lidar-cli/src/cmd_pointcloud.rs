//! LiDAR point-cloud conversion, ground classification, gridding, and remote streaming handlers.

use lidar::pointcloud::{
    GridMethod, GridStat, GroundClassifyOptions, LidarToDsmOptions, LidarToDtmOptions,
    PitFreeChmOptions, PointWriteOptions, TiledPointCloudOptions, classify_ground_with_options,
    convert_lidar, filter_outliers_ror, filter_outliers_statistical, lidar_to_chm,
    lidar_to_chm_pit_free, lidar_to_chm_tiled_with_control, lidar_to_dsm, lidar_to_dtm,
    lidar_to_dtm_tiled_with_control, read_lidar, write_lidar,
};
use serde_json::json;

#[cfg(feature = "download")]
use crate::StreamLidarArgs;
use crate::helpers::{
    Verbosity, ensure_no_cli_path_collision, make_cli_control, parse_f64_list, parse_return_kinds,
    parse_u8_list, print_json,
};
#[cfg(feature = "download")]
use crate::helpers::{ensure_parent_dir, parse_bbox4};
use crate::{Commands, DEFAULT_GROUND_CLASS, LidarToChmArgs, LidarToDsmArgs, LidarToDtmArgs};

pub(crate) fn run(
    command: Commands,
    verbosity: Verbosity,
    timeout_secs: Option<f64>,
) -> lidar::Result<()> {
    let _ = (verbosity, timeout_secs);
    match command {
        Commands::ConvertLidar {
            input,
            output,
            point_format,
            minor_version,
            json,
        } => {
            let n = convert_lidar(&input, &output, point_format, minor_version)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "point_count": n,
                    "point_format": point_format,
                    "minor_version": minor_version,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Converted {n} point(s) to {}", output.display());
            }
        }
        Commands::ClassifyGround {
            input,
            output,
            method,
            ground_filter,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            let mut cloud = read_lidar(&input)?;
            if let Some(radius) = ground_filter.ror_radius {
                cloud = filter_outliers_ror(&cloud, radius, ground_filter.ror_min_neighbors)?;
            }
            if let Some(k) = ground_filter.sor_k {
                cloud = filter_outliers_statistical(&cloud, k, ground_filter.sor_sigma, true)?;
            }
            let opts = GroundClassifyOptions {
                method: method.into(),
                csf: ground_filter.build_csf(DEFAULT_GROUND_CLASS),
                pmf: ground_filter.build_pmf(DEFAULT_GROUND_CLASS),
                smrf: ground_filter.build_smrf(DEFAULT_GROUND_CLASS),
            };
            let classified = classify_ground_with_options(&cloud, &opts)?;
            write_lidar(&classified, &output, &PointWriteOptions::default())?;
            let point_count = classified.len();
            let ground_count = classified
                .classification_counts()
                .into_iter()
                .find(|&(c, _)| c == DEFAULT_GROUND_CLASS)
                .map_or(0, |(_, n)| n);
            if json {
                print_json(&json!({
                    "input": input,
                    "output": output,
                    "method": method.as_str(),
                    "point_count": point_count,
                    "ground_count": ground_count,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Classified {ground_count}/{point_count} ground point(s) ({}) to {}",
                    method.as_str(),
                    output.display()
                );
            }
        }
        Commands::LidarToDsm(args) => {
            let LidarToDsmArgs {
                input,
                output,
                resolution,
                radius,
                min_z,
                max_z,
                classification,
                return_kind,
                stat,
                method,
                window_size,
                compress,
                cog,
                json,
            } = *args;
            let classifications = classification.as_deref().map(parse_u8_list).transpose()?;
            let return_kinds = return_kind.as_deref().map(parse_return_kinds).transpose()?;
            let opts = LidarToDsmOptions {
                resolution,
                radius,
                min_z,
                max_z,
                classifications,
                return_kinds,
                stat: GridStat::parse(&stat)?,
                method: GridMethod::parse(&method)?,
                window_size,
                compress,
                cog,
                ..Default::default()
            };
            let (cols, rows) = lidar_to_dsm(&input, &output, &opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "width": cols,
                    "height": rows,
                    "resolution": resolution,
                    "compress": compress,
                    "cog": cog,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Generated {cols}x{rows} DSM at {}", output.display());
            }
        }
        Commands::LidarToDtm(args) => {
            let LidarToDtmArgs {
                input,
                output,
                ground_method,
                ground_class,
                resolution,
                radius,
                method,
                stat,
                window_size,
                remove_outliers,
                outlier_cell,
                outlier_threshold,
                compress,
                cog,
                tiled,
                tile_size,
                overlap,
                ground_filter,
                json,
            } = *args;
            let mut opts = LidarToDtmOptions {
                resolution,
                ground_method: ground_method.into(),
                ground_class,
                radius,
                method: GridMethod::parse(&method)?,
                stat: GridStat::parse(&stat)?,
                window_size,
                remove_outliers,
                outlier_cell,
                outlier_threshold,
                compress,
                cog,
                ..Default::default()
            };
            ground_filter.apply_to_dtm(&mut opts);
            let (cols, rows) = if tiled {
                let control = make_cli_control(verbosity, timeout_secs)?;
                let tiled_opts = TiledPointCloudOptions {
                    tile_size,
                    overlap,
                    dtm: opts,
                    ..Default::default()
                };
                lidar_to_dtm_tiled_with_control(&input, &output, &tiled_opts, &control)?
            } else {
                lidar_to_dtm(&input, &output, &opts)?
            };
            if json {
                print_json(&json!({
                    "output": output,
                    "width": cols,
                    "height": rows,
                    "resolution": resolution,
                    "remove_outliers": remove_outliers,
                    "compress": compress,
                    "cog": cog,
                    "tiled": tiled,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Generated {cols}x{rows} DTM at {}", output.display());
            }
        }
        Commands::LidarToChm(args) => {
            let LidarToChmArgs {
                input,
                output,
                ground_method,
                ground_class,
                resolution,
                radius,
                window_size,
                remove_outliers,
                outlier_cell,
                outlier_threshold,
                pit_free,
                height_thresholds,
                max_triangle_edge,
                compress,
                cog,
                tiled,
                tile_size,
                overlap,
                ground_filter,
                json,
            } = *args;
            let mut opts = LidarToDtmOptions {
                resolution,
                ground_method: ground_method.into(),
                ground_class,
                radius,
                window_size,
                remove_outliers,
                outlier_cell,
                outlier_threshold,
                compress,
                cog,
                ..Default::default()
            };
            ground_filter.apply_to_dtm(&mut opts);
            let (cols, rows) = if pit_free {
                let thresholds = match height_thresholds.as_deref() {
                    Some(s) => parse_f64_list(s)?,
                    None => PitFreeChmOptions::default().height_thresholds,
                };
                let pf_opts = PitFreeChmOptions {
                    resolution,
                    height_thresholds: thresholds,
                    max_triangle_edge,
                    dtm: opts,
                    compress,
                    cog,
                };
                let arr = lidar_to_chm_pit_free(&input, &output, &pf_opts)?;
                (arr.width(), arr.height())
            } else if tiled {
                let control = make_cli_control(verbosity, timeout_secs)?;
                let tiled_opts = TiledPointCloudOptions {
                    tile_size,
                    overlap,
                    dtm: opts,
                    ..Default::default()
                };
                lidar_to_chm_tiled_with_control(&input, &output, &tiled_opts, &control)?
            } else {
                lidar_to_chm(&input, &output, &opts)?
            };
            if json {
                print_json(&json!({
                    "output": output,
                    "width": cols,
                    "height": rows,
                    "resolution": resolution,
                    "remove_outliers": remove_outliers,
                    "pit_free": pit_free,
                    "compress": compress,
                    "cog": cog,
                    "tiled": tiled,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Generated {cols}x{rows} CHM at {}", output.display());
            }
        }
        Commands::StreamLidar(args) => {
            #[cfg(feature = "download")]
            {
                let StreamLidarArgs {
                    source_url,
                    output,
                    bbox_wgs84,
                    bbox_native,
                    classifications,
                    return_kinds,
                    max_level,
                    resolution,
                    max_points,
                    json,
                } = *args;
                let bounds_wgs84 = bbox_wgs84
                    .as_deref()
                    .map(|s| {
                        let [a, b, c, d] = parse_bbox4(s, "--bbox-wgs84")?;
                        lidar::Bbox::new(a, b, c, d)
                    })
                    .transpose()?;
                let bounds_native = bbox_native
                    .as_deref()
                    .map(|s| parse_bbox4(s, "--bbox-native"))
                    .transpose()?;
                let cls_list = classifications
                    .as_deref()
                    .map(parse_u8_list)
                    .transpose()?
                    .unwrap_or_default();
                let rk_list = return_kinds
                    .as_deref()
                    .map(parse_return_kinds)
                    .transpose()?
                    .unwrap_or_default();
                let opts = lidar::EptStreamOptions {
                    source_url: source_url.clone(),
                    bounds_wgs84,
                    bounds_native,
                    classifications: cls_list,
                    return_kinds: rk_list,
                    max_level,
                    resolution,
                    max_points,
                };
                ensure_parent_dir(&output)?;
                let num_points = lidar::stream_remote_pointcloud_to_file(&opts, &output)?;
                if json {
                    print_json(&json!({
                        "source_url": source_url,
                        "output": output,
                        "num_points": num_points,
                    }))?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Streamed {num_points} point(s) from {source_url} to {}",
                        output.display()
                    );
                }
            }
            #[cfg(not(feature = "download"))]
            {
                let _ = args;
                return Err(lidar::Error::InvalidArgument(
                    "stream-lidar requires building lidar-cli with the `download` feature".into(),
                ));
            }
        }
        _ => unreachable!("dispatched to wrong command module"),
    }
    Ok(())
}
