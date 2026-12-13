//! Raster/vector utility, preview, and dataset inspection CLI command handlers.

use lidar::{
    AnimateInundationOptions, HillshadeOptions, RasterOutputOptions, add_crs,
    clip_image_with_options, csv_points_to_vector, image_to_cog, join_csv_to_vector,
    load_dem_for_preview, load_raster, mosaic_with_options, parse_resampling, polygonize,
    render_dem_preview_png_bytes, render_inundation_frame_png_bytes, reproject_image_with_options,
    resample_with_options,
};
use richdem::DemNum;
use serde_json::json;

use crate::helpers::{Verbosity, ensure_no_cli_path_collision, print_json};
use crate::{Commands, PreviewArgs};

pub(crate) fn run(
    command: Commands,
    verbosity: Verbosity,
    timeout_secs: Option<f64>,
) -> lidar::Result<()> {
    let _ = (verbosity, timeout_secs);
    match command {
        Commands::Polygonize {
            input,
            output,
            field_name,
            json,
        } => {
            let count = polygonize(&input, &output, &field_name)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "field_name": field_name,
                    "feature_count": count,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Polygonized {count} feature(s) to {}", output.display());
            }
        }
        Commands::Mosaic {
            inputs,
            output,
            resampling,
            compress,
            cog,
            json,
        } => {
            let r = parse_resampling(&resampling)?;
            let out_opts = RasterOutputOptions { compress, cog };
            mosaic_with_options(&inputs, &output, r, &out_opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "input_count": inputs.len(),
                    "resampling": resampling,
                    "compress": compress,
                    "cog": cog,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Mosaicked {} raster(s) to {}",
                    inputs.len(),
                    output.display()
                );
            }
        }
        Commands::Reproject {
            input,
            output,
            crs,
            resampling,
            resolution,
            compress,
            cog,
            json,
        } => {
            let r = parse_resampling(&resampling)?;
            let res_pair = resolution.map(|v| (v, v));
            let out_opts = RasterOutputOptions { compress, cog };
            reproject_image_with_options(&input, &output, &crs, r, res_pair, &out_opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "crs": crs,
                    "resampling": resampling,
                    "resolution": resolution,
                    "compress": compress,
                    "cog": cog,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Reprojected to {} ({crs})", output.display());
            }
        }
        Commands::Resample {
            input,
            output,
            resolution,
            resampling,
            compress,
            cog,
            json,
        } => {
            let r = parse_resampling(&resampling)?;
            let out_opts = RasterOutputOptions { compress, cog };
            resample_with_options(&input, &output, resolution, r, &out_opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "resolution": resolution,
                    "resampling": resampling,
                    "compress": compress,
                    "cog": cog,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Resampled to {} (resolution={resolution})",
                    output.display()
                );
            }
        }
        Commands::Clip {
            input,
            mask,
            output,
            compress,
            cog,
            json,
        } => {
            let out_opts = RasterOutputOptions { compress, cog };
            clip_image_with_options(&input, &mask, &output, &out_opts)?;
            if json {
                print_json(&json!({
                    "input": input,
                    "mask": mask,
                    "output": output,
                    "compress": compress,
                    "cog": cog,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Clipped raster saved to {}", output.display());
            }
        }
        Commands::ToCog {
            input,
            output,
            compression,
            json,
        } => {
            image_to_cog(&input, &output, Some(&compression))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "compression": compression,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved COG to {}", output.display());
            }
        }
        Commands::AddCrs {
            input,
            crs,
            output,
            json,
        } => {
            add_crs(&input, &crs, output.as_deref())?;
            let target = output.as_deref().unwrap_or(&input);
            if json {
                print_json(&json!({
                    "output": target,
                    "crs": crs,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Assigned CRS {crs} to {}", target.display());
            }
        }
        Commands::JoinTables {
            in_vector,
            in_csv,
            out_vector,
            vec_col,
            csv_col,
            json,
        } => {
            let count = join_csv_to_vector(&in_vector, &in_csv, &out_vector, &vec_col, &csv_col)?;
            if json {
                print_json(&json!({
                    "output": out_vector,
                    "feature_count": count,
                    "vec_col": vec_col,
                    "csv_col": csv_col,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Joined {count} feature(s) to {}", out_vector.display());
            }
        }
        Commands::CsvToVector {
            in_csv,
            out_vector,
            latitude,
            longitude,
            json,
        } => {
            let count = csv_points_to_vector(&in_csv, &out_vector, &latitude, &longitude)?;
            if json {
                print_json(&json!({
                    "output": out_vector,
                    "point_count": count,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Converted {count} point(s) to {}", out_vector.display());
            }
        }
        Commands::Preview(args) => {
            let PreviewArgs {
                dem,
                output,
                fill_time,
                hour,
                depth,
                max_dim,
                water_alpha,
                scale_bar,
                legend,
                azimuth,
                elevation,
                json,
            } = *args;
            let out_path = output.ok_or_else(|| {
                lidar::Error::InvalidArgument(
                    "output path (-o / --output) is required on the command line (in MCP mode, omit -o to receive inline image content)"
                        .into(),
                )
            })?;
            for input_path in [Some(dem.as_path()), fill_time.as_deref(), depth.as_deref()]
                .into_iter()
                .flatten()
            {
                ensure_no_cli_path_collision(input_path, &out_path)?;
            }
            if let Some(h) = hour
                && (!h.is_finite() || h < 0.0)
            {
                return Err(lidar::Error::InvalidArgument(format!(
                    "--hour must be finite and >= 0, got {h}"
                )));
            }
            let allow_overview = max_dim > 0 && fill_time.is_none() && depth.is_none();
            let dem_arr = load_dem_for_preview(&dem, max_dim, allow_overview)?;
            let opts = AnimateInundationOptions {
                water_alpha,
                max_dimension: if max_dim == 0 { None } else { Some(max_dim) },
                show_scale_bar: scale_bar,
                show_legend: legend,
                hillshade: HillshadeOptions {
                    azimuth_deg: azimuth,
                    elevation_deg: elevation,
                    ..Default::default()
                },
                ..Default::default()
            };
            let png_bytes = if let Some(ft_path) = fill_time {
                let ft_arr = load_raster::<f64>(&ft_path, None)?;
                let ft_nd = ft_arr.no_data();
                let max_ft = ft_arr
                    .data()
                    .iter()
                    .copied()
                    .filter(|&v| v.is_finite() && v >= 0.0 && !v.rd_eq(ft_nd))
                    .fold(0.0f64, f64::max);
                let t_hours = hour.unwrap_or(if max_ft > 0.0 { max_ft } else { 1.0 });
                let progress = if max_ft > 0.0 {
                    (t_hours / max_ft).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                render_inundation_frame_png_bytes(&dem_arr, &ft_arr, t_hours, progress, &[], &opts)?
            } else if let Some(depth_path) = depth {
                let depth_arr = load_raster::<f64>(&depth_path, None)?;
                render_dem_preview_png_bytes(&dem_arr, Some(&depth_arr), &opts)?
            } else {
                render_dem_preview_png_bytes(&dem_arr, None, &opts)?
            };
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&out_path, &png_bytes)?;
            if json {
                print_json(&json!({
                    "output": out_path,
                    "bytes": png_bytes.len(),
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Rendered preview PNG ({} bytes) to {}",
                    png_bytes.len(),
                    out_path.display()
                );
            }
        }
        Commands::Info { input, stats, json } => {
            let p_str = input.to_str().ok_or_else(|| {
                lidar::Error::InvalidArgument(format!("non-UTF-8 path: {}", input.display()))
            })?;
            let opts = terrio::info::InfoOptions {
                statistics: stats,
                ..Default::default()
            };
            let report = terrio::info::info_path(p_str, &opts)?;
            if json {
                print_json(&report)?;
            } else {
                println!("{}", report.to_text());
            }
        }
        _ => unreachable!("dispatched to wrong command module"),
    }
    Ok(())
}
