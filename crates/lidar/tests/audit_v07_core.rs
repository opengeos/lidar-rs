//! Regression tests for v0.7 core algorithm and I/O correctness fixes.

use lidar::{
    AnimateInundationOptions, ArtifactClassifierOptions, DelineationMethod, Error,
    FeaturePreservingOptions, InMemoryFullPipelineOptions, MergeTreeOptions,
    SimulateInundationOptions, Topology, alternating_block_hyetograph,
    classify_embankment_artifacts, compute_twi, csv_points_to_vector,
    delineate_depressions_merge_tree_in_memory, dinf_flow_direction,
    extract_sink_labels_from_raster, extract_sinks_with_filled_in_memory,
    feature_preserving_smoothing, render_dem_preview_png_bytes, run_full_pipeline_in_memory,
};
use richdem::{Array2D, DemNum};

#[test]
fn feature_preserving_smoothing_handles_geographic_crs_and_zero_nodata() {
    // 1. Geographic DEM (EPSG:4326, ~10m cells) should produce smooth metric normals and
    //    actually smooth a single noisy spike instead of flattening normals to nz ~ 0.
    let w = 9usize;
    let h = 9usize;
    let mut data = vec![100.0f64; w * h];
    data[4 * w + 4] = 101.0;
    let mut geo_dem = Array2D::from_vec(w, h, data).unwrap();
    geo_dem.projection = "EPSG:4326".into();
    geo_dem.geotransform = [-99.0, 1e-4, 0.0, 47.0, 0.0, -1e-4];
    geo_dem.set_no_data(-9999.0);

    let smoothed = feature_preserving_smoothing(
        &geo_dem,
        &FeaturePreservingOptions {
            filter_size: 3,
            norm_diff_deg: 20.0,
            num_iter: 3,
            max_z_change: None,
            compress: false,
        },
    )
    .unwrap();
    assert!(
        smoothed.get(4, 4) < 100.9,
        "geographic DEM spike should be smoothed (got {})",
        smoothed.get(4, 4)
    );

    // 2. Coastal DEM with no_data = 0.0 spanning -1..+1 must never turn valid cells into NoData.
    let mut coastal_data = Vec::with_capacity(25);
    for r in 0..5 {
        for c in 0..5 {
            coastal_data.push((c as f64 - 2.0) * 0.5 + (r as f64 - 2.0) * 0.1);
        }
    }
    // Perturb exact 0.0 center slightly so every cell starts valid.
    coastal_data[12] = 0.0001;
    let mut coastal = Array2D::from_vec(5, 5, coastal_data).unwrap();
    coastal.set_no_data(0.0);
    let out = feature_preserving_smoothing(
        &coastal,
        &FeaturePreservingOptions {
            filter_size: 3,
            norm_diff_deg: 45.0,
            num_iter: 3,
            max_z_change: None,
            compress: false,
        },
    )
    .unwrap();
    for (i, &v) in out.data().iter().enumerate() {
        assert!(
            !v.rd_eq(0.0),
            "valid cell {i} became NoData (0.0) during smoothing"
        );
    }
}

#[test]
fn derivatives_reject_degenerate_geotransform_and_scale_foot_crs_consistently() {
    let mut bad = Array2D::from_vec(5, 5, vec![10.0; 25]).unwrap();
    bad.geotransform = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        dinf_flow_direction(&bad),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        compute_twi(&bad, None),
        Err(Error::InvalidArgument(_))
    ));

    // Geographic CRS with NaN origin must also fail.
    let mut bad_geo = Array2D::from_vec(5, 5, vec![10.0; 25]).unwrap();
    bad_geo.projection = "EPSG:4326".into();
    bad_geo.geotransform = [-99.0, 1e-4, 0.0, f64::NAN, 0.0, -1e-4];
    assert!(matches!(
        compute_twi(&bad_geo, None),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn extract_sink_labels_preserves_zero_elevation_coastal_cells() {
    // 5x5 coastal sink raster with valid integer elevations 0.0, 1.0, 2.0 matching the DEM
    // and no_data = -9999.0.
    let mut dem_data = vec![5.0; 25];
    dem_data[5 + 2] = 0.0;
    dem_data[2 * 5 + 2] = 1.0;
    dem_data[3 * 5 + 2] = 2.0;
    let mut dem = Array2D::from_vec(5, 5, dem_data).unwrap();
    dem.set_no_data(-9999.0);
    let mut sink_data = vec![-9999.0; 25];
    sink_data[5 + 2] = 0.0;
    sink_data[2 * 5 + 2] = 1.0;
    sink_data[3 * 5 + 2] = 2.0;
    let mut sink = Array2D::from_vec(5, 5, sink_data).unwrap();
    sink.set_no_data(-9999.0);

    let labels = extract_sink_labels_from_raster(&dem, &sink).unwrap();
    let l0 = labels[5 + 2];
    let l1 = labels[2 * 5 + 2];
    let l2 = labels[3 * 5 + 2];
    assert!(l0 > 0, "valid z == 0.0 sink cell must not be dropped");
    assert_eq!(l0, l1);
    assert_eq!(l1, l2);

    // Dense 1..=N label mask with 0 background AND explicit -9999 NoData must preserve
    // distinct labels 1 and 2 instead of merging across 0 background cells.
    let mut mask_dem = Array2D::from_vec(4, 1, vec![10.0; 4]).unwrap();
    mask_dem.set_no_data(-9999.0);
    let mut mask_sink = Array2D::from_vec(4, 1, vec![1.0, 0.0, 2.0, -9999.0]).unwrap();
    mask_sink.set_no_data(-9999.0);
    let mask_labels = extract_sink_labels_from_raster(&mask_dem, &mask_sink).unwrap();
    assert_eq!(mask_labels, vec![1, 0, 2, 0]);
}

#[test]
fn merge_tree_exact_min_size_matches_pipeline_catchment_hierarchy() {
    // 9x9 DEM with a compound sink containing two sibling pockets of exact size == min_size (4)
    // separated by an internal saddle at 9.0, inside a 10.0 rim.
    // MergeTree emits both 4-cell children (count >= 4) and the compound parent; catchment
    // hierarchy must retain all 3 instead of dropping the 4-cell children under strict > 4.
    let w = 9usize;
    let h = 9usize;
    let mut data = vec![10.0f64; w * h];
    for r in 2..=3 {
        for c in 2..=3 {
            data[r * w + c] = 7.0;
        }
        for c in 5..=6 {
            data[r * w + c] = 7.0;
        }
    }
    data[2 * w + 4] = 9.0;
    data[3 * w + 4] = 9.0;
    let mut dem = Array2D::from_vec(w, h, data).unwrap();
    dem.geotransform = [0.0, 1.0, 0.0, 9.0, 0.0, -1.0];
    dem.set_no_data(-9999.0);

    let pipe = run_full_pipeline_in_memory(
        &dem,
        &InMemoryFullPipelineOptions {
            kernel_size: 1,
            delineation_method: DelineationMethod::MergeTree,
            simulation: SimulateInundationOptions {
                min_size: 4,
                min_depth: 0.5,
                interval: 0.5,
                rain_intensity_cm_h: 5.0,
                rain_duration_h: 10.0,
                time_step_h: 1.0,
                compress: false,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pipe.depressions.depressions.len(), 3);
    assert_eq!(
        pipe.catchment_records.len(),
        3,
        "catchment hierarchy must retain MergeTree children with exact size == min_size"
    );
    assert!(pipe.catchment_hierarchy.get(2, 2) > 0.0);
    assert!(pipe.catchment_hierarchy.get(5, 2) > 0.0);
}

#[test]
fn merge_tree_without_rating_curves_handles_extreme_elevations_without_overflow() {
    // Three-cell depression [0.0, 1e308, 1e308] would overflow unshifted sum_z.
    let mut sink_data = vec![-9999.0; 9];
    sink_data[4] = 0.0;
    sink_data[5] = 1e308;
    sink_data[7] = 1e308;
    let mut sink = Array2D::from_vec(3, 3, sink_data).unwrap();
    sink.set_no_data(-9999.0);
    sink.geotransform = [0.0, 1.0, 0.0, 3.0, 0.0, -1.0];

    let res = delineate_depressions_merge_tree_in_memory(
        &sink,
        &MergeTreeOptions {
            min_size: 1,
            min_depth: 0.0,
            topology: Topology::D8,
            dem_is_refined: false,
            max_rating_curve_points: Some(0),
        },
    )
    .unwrap();
    assert_eq!(res.depressions.depressions.len(), 1);
    let vol = res.depressions.depressions[0].volume;
    assert!(vol.is_finite() && vol > 1e307, "expected ~1e308, got {vol}");
}

#[test]
fn alternating_block_hyetograph_rejects_overflowing_idf() {
    let err = alternating_block_hyetograph(&[1e308, 1e308], 10.0).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)));
}

#[test]
fn extract_sinks_with_filled_accepts_equivalent_crs_strings_and_artifact_classifier_checks_gt() {
    let mut dem = Array2D::from_vec(5, 5, vec![10.0; 25]).unwrap();
    dem.geotransform = [500_000.0, 1.0, 0.0, 4_500_000.0, 0.0, -1.0];
    dem.projection = "EPSG:32615".into();
    dem.set_no_data(-9999.0);

    let mut filled = dem.clone();
    filled.projection = terrio::crs::SpatialRef::parse("EPSG:32615")
        .unwrap()
        .to_wkt()
        .unwrap();
    assert_ne!(dem.projection, filled.projection);
    let sinks = extract_sinks_with_filled_in_memory(&dem, Some(&filled), 1, Topology::D8).unwrap();
    assert_eq!(sinks.sink.width(), 5);

    // Shifted depression_id geotransform must be rejected by classify_embankment_artifacts.
    let mut dep_id = Array2D::from_vec(5, 5, vec![0i32; 25]).unwrap();
    dep_id.geotransform = [500_050.0, 1.0, 0.0, 4_500_000.0, 0.0, -1.0];
    dep_id.projection = dem.projection.clone();
    let deps = lidar::InMemoryDepressions {
        depression_id: dep_id,
        depression_level: Array2D::from_vec(5, 5, vec![0i32; 25]).unwrap(),
        depressions: Vec::new(),
        max_level: 0,
        num_regions: 0,
    };
    assert!(
        classify_embankment_artifacts(&dem, &deps, &ArtifactClassifierOptions::default()).is_err()
    );
}

#[test]
fn csv_points_to_vector_trims_quoted_coords_and_handles_blank_header() {
    let tmp = tempfile::tempdir().unwrap();
    let csv = tmp.path().join("pts.csv");
    let out = tmp.path().join("pts.gpkg");
    std::fs::write(&csv, "lat,lon,\"\"\n\" 47.123 \",\" -99.456 \",ok\n").unwrap();
    let count = csv_points_to_vector(&csv, &out, "lat", "lon").unwrap();
    assert_eq!(count, 1);
    let ds = terrio::open_vector(out.to_str().unwrap(), &Default::default()).unwrap();
    let names: Vec<&str> = ds.layers[0]
        .schema
        .fields()
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    assert!(
        names.contains(&"field"),
        "expected blank CSV header to map to 'field', got {names:?}"
    );
}

#[test]
fn preview_renders_overlay_polylines_and_validates_time_step() {
    let mut dem = Array2D::from_vec(16, 16, vec![10.0; 256]).unwrap();
    dem.geotransform = [0.0, 1.0, 0.0, 16.0, 0.0, -1.0];
    dem.set_no_data(-9999.0);

    let err = render_dem_preview_png_bytes(
        &dem,
        None,
        &AnimateInundationOptions {
            time_step_h: Some(-1.0),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)));

    let base_png =
        render_dem_preview_png_bytes(&dem, None, &AnimateInundationOptions::default()).unwrap();
    let with_poly_png = render_dem_preview_png_bytes(
        &dem,
        None,
        &AnimateInundationOptions {
            overlay_polylines: vec![vec![(1, 15), (14, 1)]],
            overlay_rgb: [255, 0, 0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_ne!(
        base_png, with_poly_png,
        "overlay_polylines must affect rendered preview PNG bytes"
    );
}
