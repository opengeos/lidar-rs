//! Integration tests for cloud-native tiled outputs (COG, GeoParquet, FlatGeobuf)
//! and remote COG/COPC SSRF validation.

use std::path::Path;

use lidar::{
    Error, TiledDelineationOptions, TiledOutputOptions, delineate_depressions_tiled_with_outputs,
};

fn dem_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("test_data/dem.tif")
}

#[test]
fn tiled_cog_outputs_produce_valid_cogs() {
    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("cog_out");
    let opts = TiledDelineationOptions {
        tile_size: 256,
        overlap: 32,
        min_size: 1000,
        ..Default::default()
    };
    let out_opts = TiledOutputOptions {
        write_rasters: true,
        cog: true,
        compress: true,
        ..Default::default()
    };
    let res =
        delineate_depressions_tiled_with_outputs(dem_path(), &out_dir, &opts, &out_opts).unwrap();
    assert!(!res.depressions.is_empty());
    for p in [
        res.depression_id_tif.as_ref().unwrap(),
        res.depression_level_tif.as_ref().unwrap(),
        res.depth_tif.as_ref().unwrap(),
    ] {
        assert!(p.exists(), "expected COG output at {}", p.display());
        let ds = terrio::open_raster(p.to_str().unwrap()).unwrap();
        assert_eq!(ds.raster.cols, 400);
        assert_eq!(ds.raster.rows, 400);
    }
    // No temporary stage files should remain in out_dir.
    for entry in std::fs::read_dir(&out_dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.contains(".stage-"),
            "stale COG stage file left behind: {name}"
        );
    }
}

#[cfg(feature = "parquet")]
#[test]
fn tiled_geoparquet_output_writes_valid_parquet() {
    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("pq_out");
    let opts = TiledDelineationOptions {
        tile_size: 256,
        overlap: 32,
        min_size: 1000,
        ..Default::default()
    };
    let out_opts = TiledOutputOptions {
        write_parquet: true,
        ..Default::default()
    };
    let res =
        delineate_depressions_tiled_with_outputs(dem_path(), &out_dir, &opts, &out_opts).unwrap();
    let pq = res.parquet_path.as_ref().expect("expected parquet_path");
    assert!(pq.exists());
    let vds =
        terrio::open_vector(pq.to_str().unwrap(), &terrio::VectorOpenOptions::default()).unwrap();
    assert!(!vds.layers.is_empty());
    assert_eq!(vds.layers[0].features.len(), res.depressions.len());
}

#[cfg(not(feature = "parquet"))]
#[test]
fn tiled_geoparquet_requires_parquet_feature() {
    let tmp = tempfile::tempdir().unwrap();
    let err = delineate_depressions_tiled_with_outputs(
        dem_path(),
        tmp.path().join("out"),
        &TiledDelineationOptions::default(),
        &TiledOutputOptions {
            write_parquet: true,
            ..Default::default()
        },
    );
    assert!(matches!(err, Err(Error::InvalidArgument(_))));
}

#[cfg(feature = "flatgeobuf")]
#[test]
fn tiled_flatgeobuf_output_writes_valid_fgb() {
    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("fgb_out");
    let opts = TiledDelineationOptions {
        tile_size: 256,
        overlap: 32,
        min_size: 1000,
        ..Default::default()
    };
    let out_opts = TiledOutputOptions {
        write_fgb: true,
        ..Default::default()
    };
    let res =
        delineate_depressions_tiled_with_outputs(dem_path(), &out_dir, &opts, &out_opts).unwrap();
    let fgb = res.fgb_path.as_ref().expect("expected fgb_path");
    assert!(fgb.exists());
    let vds =
        terrio::open_vector(fgb.to_str().unwrap(), &terrio::VectorOpenOptions::default()).unwrap();
    assert!(!vds.layers.is_empty());
    assert_eq!(vds.layers[0].features.len(), res.depressions.len());
}

#[cfg(not(feature = "flatgeobuf"))]
#[test]
fn tiled_flatgeobuf_requires_flatgeobuf_feature() {
    let tmp = tempfile::tempdir().unwrap();
    let err = delineate_depressions_tiled_with_outputs(
        dem_path(),
        tmp.path().join("out"),
        &TiledDelineationOptions::default(),
        &TiledOutputOptions {
            write_fgb: true,
            ..Default::default()
        },
    );
    assert!(matches!(err, Err(Error::InvalidArgument(_))));
}

#[test]
fn tiled_remote_cog_rejects_http_and_private_urls() {
    let tmp = tempfile::tempdir().unwrap();
    for bad_url in [
        "http://example.com/dem.tif",
        "HTTP://example.com/dem.tif",
        "https://127.0.0.1/dem.tif",
        "HTTPS://169.254.169.254/dem.tif",
    ] {
        let err = delineate_depressions_tiled_with_outputs(
            bad_url,
            tmp.path().join("out"),
            &TiledDelineationOptions::default(),
            &TiledOutputOptions::default(),
        );
        assert!(
            matches!(err, Err(Error::InvalidArgument(_))),
            "expected InvalidArgument for {bad_url}, got {err:?}"
        );
    }
}

#[cfg(feature = "download")]
#[test]
fn tiled_remote_cog_wrapper_enforces_case_insensitive_https_and_ssrf() {
    use lidar::{ExecutionControl, delineate_depressions_tiled_remote_cog_with_control};

    let tmp = tempfile::tempdir().unwrap();
    for bad_url in [
        "http://example.com/dem.tif",
        "HTTP://example.com/dem.tif",
        "https://127.0.0.1/dem.tif",
        "HTTPS://169.254.169.254/dem.tif",
    ] {
        let err = delineate_depressions_tiled_remote_cog_with_control(
            bad_url,
            tmp.path().join("out"),
            &TiledDelineationOptions::default(),
            &TiledOutputOptions::default(),
            &ExecutionControl::default(),
        );
        match err {
            Err(Error::InvalidArgument(msg)) => {
                assert!(
                    msg.contains("https://") || msg.contains("public"),
                    "expected SSRF/https error for {bad_url}, got {msg}"
                );
            }
            other => panic!("expected InvalidArgument for {bad_url}, got {other:?}"),
        }
    }
}

#[cfg(all(feature = "download", feature = "pointcloud"))]
#[test]
fn remote_copc_tiled_dtm_and_chm_reject_unsafe_urls() {
    use lidar::{
        EptStreamOptions, TiledPointCloudOptions, lidar_to_chm_tiled_remote_aoi,
        lidar_to_dtm_tiled_remote_aoi,
    };

    let tmp = tempfile::tempdir().unwrap();
    let opts = EptStreamOptions {
        source_url: "http://127.0.0.1/test.copc.laz".into(),
        ..Default::default()
    };
    assert!(matches!(
        lidar_to_dtm_tiled_remote_aoi(
            &opts,
            tmp.path().join("dtm.tif"),
            &TiledPointCloudOptions::default()
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        lidar_to_chm_tiled_remote_aoi(
            &opts,
            tmp.path().join("chm.tif"),
            &TiledPointCloudOptions::default()
        ),
        Err(Error::InvalidArgument(_))
    ));
}
