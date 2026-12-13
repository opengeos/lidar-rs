//! DEM filtering, terrain derivatives, and hydro-conditioning CLI command handlers.

use lidar::{
    BreachMode, BreachOptions, BurnCulvertsOptions, BurnStreamsOptions, FeaturePreservingOptions,
    SynthesizeCulvertsOptions, bilateral_filter_file, breach_depressions_file, burn_culverts_file,
    burn_streams_file, compute_hand, compute_hand_from_threshold, compute_twi,
    dinf_flow_accumulation, dinf_flow_direction, feature_preserving_smoothing_file, flip_dem_file,
    gaussian_filter_file, load_raster, mean_filter_file, median_filter_file, mfd_flow_accumulation,
    save_raster, synthesize_culverts,
};
use richdem::DemNum;
use serde_json::json;

use crate::Commands;
use crate::helpers::{Verbosity, ensure_no_cli_path_collision, ensure_parent_dir, print_json};

pub(crate) fn run(
    command: Commands,
    verbosity: Verbosity,
    timeout_secs: Option<f64>,
) -> lidar::Result<()> {
    let _ = (verbosity, timeout_secs);
    match command {
        Commands::MeanFilter {
            input,
            output,
            kernel_size,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            mean_filter_file(&input, kernel_size, Some(&output))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "kernel_size": kernel_size,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved mean-filtered raster to {}", output.display());
            }
        }
        Commands::MedianFilter {
            input,
            output,
            kernel_size,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            median_filter_file(&input, kernel_size, Some(&output))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "kernel_size": kernel_size,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved median-filtered raster to {}", output.display());
            }
        }
        Commands::GaussianFilter {
            input,
            output,
            sigma,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            gaussian_filter_file(&input, sigma, Some(&output))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "sigma": sigma,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved Gaussian-filtered raster to {}", output.display());
            }
        }
        Commands::BilateralFilter {
            input,
            output,
            spatial_sigma,
            range_sigma,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            bilateral_filter_file(&input, spatial_sigma, range_sigma, Some(&output))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "spatial_sigma": spatial_sigma,
                    "range_sigma": range_sigma,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved bilateral-filtered raster to {}", output.display());
            }
        }
        Commands::FeaturePreservingSmoothing {
            input,
            output,
            filter_size,
            norm_diff,
            num_iter,
            max_z_change,
            compress,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            let opts = FeaturePreservingOptions {
                filter_size,
                norm_diff_deg: norm_diff,
                num_iter,
                max_z_change,
                compress,
            };
            feature_preserving_smoothing_file(&input, &opts, Some(&output))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "filter_size": filter_size,
                    "norm_diff": norm_diff,
                    "num_iter": num_iter,
                    "max_z_change": max_z_change,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Saved feature-preserving smoothed raster to {}",
                    output.display()
                );
            }
        }
        Commands::Dinf {
            input,
            direction,
            accumulation,
            compress,
            json,
        } => {
            if let Some(ref dir_path) = direction {
                ensure_parent_dir(dir_path)?;
                ensure_no_cli_path_collision(&input, dir_path)?;
            }
            if let Some(ref acc_path) = accumulation {
                ensure_parent_dir(acc_path)?;
                ensure_no_cli_path_collision(&input, acc_path)?;
            }
            if let (Some(dir_p), Some(acc_p)) = (&direction, &accumulation) {
                ensure_no_cli_path_collision(dir_p, acc_p)?;
            }
            let dem = load_raster::<f64>(&input, None)?;
            if let Some(ref dir_path) = direction {
                let dir = dinf_flow_direction(&dem)?;
                save_raster(&dir, dir_path, Some("dinf_flow_direction"), compress)?;
            }
            if let Some(ref acc_path) = accumulation {
                let acc = dinf_flow_accumulation(&dem)?;
                save_raster(&acc, acc_path, Some("dinf_flow_accumulation"), compress)?;
            }
            if json {
                print_json(&json!({
                    "input": input,
                    "direction": direction,
                    "accumulation": accumulation,
                    "width": dem.width(),
                    "height": dem.height(),
                }))?;
            } else if !verbosity.is_quiet() {
                if let Some(ref p) = direction {
                    println!("Saved D-infinity flow direction to {}", p.display());
                }
                if let Some(ref p) = accumulation {
                    println!("Saved D-infinity flow accumulation to {}", p.display());
                }
            }
        }
        Commands::Mfd {
            input,
            output,
            exponent,
            compress,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            let dem = load_raster::<f64>(&input, None)?;
            let acc = mfd_flow_accumulation(&dem, exponent)?;
            ensure_parent_dir(&output)?;
            ensure_no_cli_path_collision(&input, &output)?;
            save_raster(&acc, &output, Some("mfd_flow_accumulation"), compress)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "exponent": exponent,
                    "width": acc.width(),
                    "height": acc.height(),
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved MFD flow accumulation to {}", output.display());
            }
        }
        Commands::Twi {
            input,
            output,
            flow_acc,
            compress,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            if let Some(ref fa_path) = flow_acc {
                ensure_no_cli_path_collision(fa_path, &output)?;
            }
            let dem = load_raster::<f64>(&input, None)?;
            let fa = match &flow_acc {
                Some(p) => Some(load_raster::<f64>(p, None)?),
                None => None,
            };
            let twi = compute_twi(&dem, fa.as_ref())?;
            ensure_parent_dir(&output)?;
            ensure_no_cli_path_collision(&input, &output)?;
            if let Some(ref fa_path) = flow_acc {
                ensure_no_cli_path_collision(fa_path, &output)?;
            }
            save_raster(&twi, &output, Some("twi"), compress)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "width": twi.width(),
                    "height": twi.height(),
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved TWI raster to {}", output.display());
            }
        }
        Commands::Hand {
            input,
            output,
            stream_mask,
            stream_threshold,
            compress,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            if let Some(ref mask_path) = stream_mask {
                ensure_no_cli_path_collision(mask_path, &output)?;
            }
            let dem = load_raster::<f64>(&input, None)?;
            let hand = if let Some(ref mask_path) = stream_mask {
                let raw_mask = load_raster::<f64>(mask_path, None)?;
                let nd = raw_mask.no_data();
                let u8_data: Vec<u8> = raw_mask
                    .data()
                    .iter()
                    .map(|&v| u8::from(v.is_finite() && !v.rd_eq(nd) && v > 0.0))
                    .collect();
                let mut mask =
                    lidar::Array2D::from_vec(raw_mask.width(), raw_mask.height(), u8_data)?;
                mask.copy_metadata_from(&raw_mask);
                mask.set_no_data(0);
                compute_hand(&dem, &mask)?
            } else {
                let thresh = stream_threshold.unwrap_or(100.0);
                compute_hand_from_threshold(&dem, thresh)?
            };
            ensure_parent_dir(&output)?;
            ensure_no_cli_path_collision(&input, &output)?;
            if let Some(ref mask_path) = stream_mask {
                ensure_no_cli_path_collision(mask_path, &output)?;
            }
            save_raster(&hand, &output, Some("hand"), compress)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "width": hand.width(),
                    "height": hand.height(),
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved HAND raster to {}", output.display());
            }
        }
        Commands::BurnStreams {
            input,
            streams,
            output,
            depth,
            width,
            buffer_cells,
            smooth_drop,
            compress,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            ensure_no_cli_path_collision(&streams, &output)?;
            let opts = BurnStreamsOptions {
                burn_depth: depth,
                stream_width_cells: width,
                buffer_cells,
                smooth_drop,
                compress,
            };
            let (_dem, burned_cells) = burn_streams_file(&input, &streams, &output, &opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "cells_burned": burned_cells,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Burned streams ({burned_cells} cells modified) to {}",
                    output.display()
                );
            }
        }
        Commands::FlipDem {
            input,
            output,
            delta,
            json,
        } => {
            ensure_no_cli_path_collision(&input, &output)?;
            flip_dem_file(&input, delta, Some(&output))?;
            if json {
                print_json(&json!({
                    "output": output,
                    "delta": delta,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved flipped DEM to {}", output.display());
            }
        }
        Commands::BreachDepressions {
            input,
            output,
            mode,
            max_depth,
            max_length,
            fill_remaining,
            compress,
            json,
        } => {
            let breach_mode: BreachMode = mode.into();
            let mut opts = BreachOptions::for_mode(breach_mode, max_depth, max_length);
            if max_depth == Some(0.0) {
                opts.max_depth = None;
            }
            if max_length == Some(0) {
                opts.max_length = None;
            }
            opts.fill_remaining = fill_remaining;
            opts.compress = compress;
            breach_depressions_file(&input, &output, &opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "mode": format!("{breach_mode:?}").to_ascii_lowercase(),
                    "max_depth": opts.max_depth,
                    "max_length": opts.max_length,
                    "fill_remaining": fill_remaining,
                }))?;
            } else if !verbosity.is_quiet() {
                println!("Saved breached DEM to {}", output.display());
            }
        }
        Commands::BurnCulverts {
            input,
            culverts,
            output,
            half_width,
            depth_offset,
            point_radius,
            compress,
            json,
        } => {
            let opts = BurnCulvertsOptions {
                half_width_cells: half_width,
                depth_offset,
                point_radius_cells: point_radius,
                compress,
            };
            let (_out, carved) = burn_culverts_file(&input, &culverts, &output, &opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "cells_lowered": carved,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Burned culverts ({carved} cells lowered) to {}",
                    output.display()
                );
            }
        }
        Commands::SynthesizeCulverts {
            streams,
            roads,
            output,
            half_length,
            snap_distance,
            crs,
            json,
        } => {
            let opts = SynthesizeCulvertsOptions {
                half_length_m: half_length,
                snap_distance_m: snap_distance,
                target_crs: crs,
                ..Default::default()
            };
            let n = synthesize_culverts(&streams, &roads, &output, &opts)?;
            if json {
                print_json(&json!({
                    "output": output,
                    "crossing_count": n,
                }))?;
            } else if !verbosity.is_quiet() {
                println!(
                    "Synthesized {n} culvert crossing(s) to {}",
                    output.display()
                );
            }
        }
        _ => unreachable!("dispatched to wrong command module"),
    }
    Ok(())
}
