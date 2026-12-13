//! U.S. federal data download (USGS 3DEP/WBD/NHD/NWI/Roads) and NOAA Atlas 14 CLI handlers.

use crate::helpers::Verbosity;
#[cfg(feature = "download")]
use crate::helpers::{parse_u32_list, print_json};
use crate::{Commands, DownloadArgs};
#[cfg(feature = "download")]
use lidar::{
    Bbox, DemProduct, DownloadOptions, FederalBundleOptions, Region, WbdLevel,
    download_federal_data, fetch_noaa_atlas14, parse_dataset_list, query_3dep_products,
};

pub(crate) fn run(
    command: Commands,
    verbosity: Verbosity,
    timeout_secs: Option<f64>,
) -> lidar::Result<()> {
    let _ = (verbosity, timeout_secs);
    match command {
        Commands::Download(args) => {
            let DownloadArgs {
                out_dir,
                bbox,
                huc,
                region,
                datasets,
                dem_product,
                wbd_level,
                tile_cache,
                no_deduplicate,
                no_mosaic,
                no_clip,
                culvert_half_length,
                culvert_snap_distance,
                max_products,
                transportation_layers,
                timeout_secs,
                max_retries,
                oid_chunk_size,
                overwrite,
                dry_run,
                json,
            } = *args;
            let reg = match (bbox, huc, region) {
                (Some(bb), None, None) => Region::Bbox(bb.parse::<Bbox>()?),
                (None, Some(code), None) => Region::Huc(Region::validate_huc(&code)?),
                (None, None, Some(path)) => Region::VectorFile(path),
                _ => {
                    return Err(lidar::Error::InvalidArgument(
                        "specify exactly one region selector: --bbox, --huc, or --region".into(),
                    ));
                }
            };
            let defaults = DownloadOptions::default();
            let parsed_layers = transportation_layers
                .as_deref()
                .map(parse_u32_list)
                .transpose()?;
            let dl_opts = DownloadOptions {
                timeout_secs: timeout_secs.unwrap_or(defaults.timeout_secs),
                max_retries: max_retries.unwrap_or(defaults.max_retries),
                oid_chunk_size: oid_chunk_size.unwrap_or(defaults.oid_chunk_size),
                overwrite,
                tile_cache_dir: tile_cache,
                dem_product: dem_product.parse::<DemProduct>()?,
                wbd_level: wbd_level.parse::<WbdLevel>()?,
                deduplicate_tiles: !no_deduplicate,
                mosaic_dem: !no_mosaic,
                clip_to_region: !no_clip,
                max_products: max_products.unwrap_or(defaults.max_products),
                culvert_half_length_m: culvert_half_length,
                culvert_snap_distance_m: culvert_snap_distance,
                transportation_layers: parsed_layers.unwrap_or(defaults.transportation_layers),
            };
            if dry_run {
                let items = query_3dep_products(&reg, &dl_opts)?;
                if json {
                    print_json(&items)?;
                } else if !verbosity.is_quiet() {
                    let total_mb: f64 =
                        items.iter().filter_map(|i| i.size_bytes).sum::<u64>() as f64 / 1e6;
                    println!(
                        "Found {} USGS 3DEP '{}' product(s) (~{total_mb:.1} MB total):",
                        items.len(),
                        dl_opts.dem_product.tnm_dataset_name()
                    );
                    for it in &items {
                        let mb = it.size_bytes.map_or(0.0, |b| b as f64 / 1e6);
                        println!(
                            "  {} | {} | {:.1} MB | {}",
                            it.grid_key, it.publication_date, mb, it.title
                        );
                    }
                }
            } else {
                let ds_list = parse_dataset_list(&datasets)?;
                let bundle_opts = FederalBundleOptions {
                    datasets: ds_list,
                    download: dl_opts,
                };
                let res = download_federal_data(&reg, &out_dir, &bundle_opts)?;
                if json {
                    print_json(&res)?;
                } else if !verbosity.is_quiet() {
                    println!(
                        "Downloaded federal data into {} (bbox: {}):",
                        out_dir.display(),
                        res.region_bbox.to_csv_string()
                    );
                    if let Some(ref p) = res.wbd_path {
                        println!("  WBD:      {} ({} feature(s))", p.display(), res.wbd_count);
                    }
                    if !res.dem_tiles.is_empty() {
                        println!("  3DEP:     {} tile(s)", res.dem_tiles.len());
                    }
                    if let Some(ref p) = res.dem_mosaic_path {
                        println!("  DEM:      {}", p.display());
                    }
                    if let Some(ref p) = res.nhd_path {
                        println!(
                            "  NHD:      {} ({} flowline(s))",
                            p.display(),
                            res.nhd_count
                        );
                    }
                    if let Some(ref p) = res.nwi_path {
                        println!("  NWI:      {} ({} polygon(s))", p.display(), res.nwi_count);
                    }
                    if let Some(ref p) = res.roads_path {
                        println!(
                            "  Roads:    {} ({} segment(s))",
                            p.display(),
                            res.roads_count
                        );
                    }
                    if let Some(ref p) = res.culverts_path {
                        println!(
                            "  Culverts: {} ({} crossing(s))",
                            p.display(),
                            res.culverts_count
                        );
                    }
                    if let Some(ref p) = res.noaa_atlas14_path {
                        let d100 = res
                            .noaa_atlas14
                            .as_ref()
                            .and_then(|t| t.depth_mm("24-hr", 100))
                            .map_or_else(|| "n/a".into(), |v| format!("{v:.1} mm"));
                        println!("  NOAA 14:  {} (24-hr 100-yr = {d100})", p.display());
                    }
                    println!("  Manifest: {}", res.manifest_path.display());
                }
            }
        }
        #[cfg(feature = "download")]
        Commands::NoaaAtlas14 {
            lat,
            lon,
            output,
            timeout_secs,
            max_retries,
            overwrite,
            json,
        } => {
            let defaults = DownloadOptions::default();
            let dl_opts = DownloadOptions {
                timeout_secs: timeout_secs.unwrap_or(defaults.timeout_secs),
                max_retries: max_retries.unwrap_or(defaults.max_retries),
                overwrite,
                ..defaults
            };
            let table = fetch_noaa_atlas14(lat, lon, output.as_deref(), &dl_opts)?;
            if json {
                print_json(&table)?;
            } else if !verbosity.is_quiet() {
                println!(
                    "NOAA Atlas 14 PDS precipitation depths ({}) at lat={:.4}, lon={:.4}:",
                    table.units, table.lat, table.lon
                );
                for ari in [2u32, 10, 25, 100] {
                    if let Some(mm) = table.depth_mm("24-hr", ari) {
                        println!("  24-hr {ari:>3}-yr: {mm:.1} mm");
                    }
                }
                if let Some(ref p) = output {
                    println!("  saved: {}", p.display());
                }
            }
        }
        _ => unreachable!("dispatched to wrong command module"),
    }
    Ok(())
}
