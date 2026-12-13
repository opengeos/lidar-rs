//! Integration tests for Batch 5D & 5H hydrology and physics enhancements:
//! - MergeTree integration in `delineate_depressions` + `write_pour_points_vector`
//! - MergeTree-accelerated FSM outlet discovery (`simulate_fill_spill_merge_with_merge_tree_in_memory`)
//! - Spatially distributed Green-Ampt soil parameter rasters (`SpatialGreenAmpt`)
//! - Spatially varying post-storm recession (`RecessionForcing`) and hierarchical pool splitting

use std::path::PathBuf;

use lidar::{
    Array2D, DelineateOptions, DelineationMethod, FsmForcing, InundationForcing, MergeTreeOptions,
    RecessionForcing, RecessionOptions, SimulateInundationOptions, SpatialGreenAmpt, Topology,
    delineate_depressions, delineate_depressions_merge_tree_with_dem_in_memory,
    extract_sinks_in_memory, load_raster, simulate_fill_spill_merge_in_memory,
    simulate_fill_spill_merge_with_green_ampt_in_memory,
    simulate_fill_spill_merge_with_merge_tree_in_memory, simulate_post_storm_recession,
    simulate_post_storm_recession_with_forcing, write_pour_points_vector,
};

fn test_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("test_data")
}

/// Build a synthetic 24x24 DEM with two distinct depressions separated by a divide:
/// - Left depression (cols 3..9, rows 6..18): floor 1.0 m
/// - Right depression (cols 15..21, rows 6..18): floor 1.0 m
///
/// Surrounding plateau at 5.0 m, outer border at 0.0 m so spill exits cleanly.
fn twin_basin_dem() -> Array2D<f64> {
    let w = 24;
    let h = 24;
    let mut dem = Array2D::new(w, h, 5.0);
    dem.geotransform = [0.0, 1.0, 0.0, h as f64, 0.0, -1.0];
    dem.set_no_data(-9999.0);
    for r in 0..h {
        for c in 0..w {
            if r == 0 || r == h - 1 || c == 0 || c == w - 1 {
                dem.set(c, r, 0.0);
            } else if (6..18).contains(&r) && (3..9).contains(&c) {
                let d = ((r as f64 - 11.5).abs().max((c as f64 - 5.5).abs())) / 6.0;
                dem.set(c, r, 1.0 + 2.5 * d);
            } else if (6..18).contains(&r) && (15..21).contains(&c) {
                let d = ((r as f64 - 11.5).abs().max((c as f64 - 17.5).abs())) / 6.0;
                dem.set(c, r, 1.0 + 2.5 * d);
            }
        }
    }
    dem
}

/// Build a compound nested basin DEM with two sub-depressions of unequal depth
/// separated by an internal saddle at 4.0 m and enclosed by an outer rim at 7.0 m:
/// - Deep left sub-basin (floor 1.0 m)
/// - Shallow right sub-basin (floor 2.5 m)
fn compound_split_dem() -> Array2D<f64> {
    let w = 30;
    let h = 20;
    let mut dem = Array2D::new(w, h, 7.0);
    dem.geotransform = [0.0, 1.0, 0.0, h as f64, 0.0, -1.0];
    dem.set_no_data(-9999.0);
    for r in 0..h {
        for c in 0..w {
            if r == 0 || r == h - 1 || c == 0 || c == w - 1 {
                dem.set(c, r, 0.0);
            } else if (3..17).contains(&r) && (3..27).contains(&c) {
                // Compound bowl floor at 5.0 m
                let mut z: f64 = 5.0;
                // Internal saddle ridge at cols 14..16 (elevation 4.0 m)
                if (5..15).contains(&r) && (4..14).contains(&c) {
                    // Deep left sub-basin: floor 1.0 m
                    let dr = (r as f64 - 9.5).abs() / 5.0;
                    let dc = (c as f64 - 8.5).abs() / 5.0;
                    z = 1.0 + 2.5 * dr.max(dc);
                } else if (5..15).contains(&r) && (16..26).contains(&c) {
                    // Shallow right sub-basin: floor 2.5 m
                    let dr = (r as f64 - 9.5).abs() / 5.0;
                    let dc = (c as f64 - 20.5).abs() / 5.0;
                    z = 2.5 + 1.2 * dr.max(dc);
                } else if (6..14).contains(&r) && (14..16).contains(&c) {
                    // Saddle between left and right sub-basins at 4.0 m
                    z = 4.0;
                }
                dem.set(c, r, z);
            }
        }
    }
    dem
}

#[test]
fn delineate_depressions_merge_tree_and_pour_points_export() {
    let sink_path = test_data_dir().join("sink.tif");
    let tmp = tempfile::tempdir().unwrap();

    let opts = DelineateOptions {
        min_size: 500,
        min_depth: 0.3,
        interval: 0.3,
        method: DelineationMethod::MergeTree,
        export_pour_points: true,
        export_gpkg: true,
        ..Default::default()
    };
    let res = delineate_depressions(&sink_path, tmp.path(), &opts).unwrap();
    assert!(!res.depressions.is_empty());
    assert!(res.depression_id_path.exists());
    assert!(res.depression_level_path.exists());
    assert!(res.csv_path.exists());
    let pp_path = res
        .pour_points_path
        .as_ref()
        .expect("expected pour_points_path when export_pour_points = true");
    assert!(pp_path.exists());

    let vds = terrio::open_vector(
        pp_path.to_str().unwrap(),
        &terrio::VectorOpenOptions::default(),
    )
    .unwrap();
    assert!(!vds.layers.is_empty());
    assert!(
        !vds.layers[0].features.is_empty(),
        "pour_points.gpkg should contain pour-point features"
    );

    // Direct write_pour_points_vector also succeeds with GeoJSON output.
    let dem = load_raster::<f64>(test_data_dir().join("dem.tif"), None).unwrap();
    let sinks = extract_sinks_in_memory(&dem, 500, Topology::D8).unwrap();
    let mt = delineate_depressions_merge_tree_with_dem_in_memory(
        &sinks.sink,
        &sinks.dem_refined,
        &MergeTreeOptions {
            min_size: 500,
            min_depth: 0.3,
            ..Default::default()
        },
    )
    .unwrap();
    let geojson_pp = tmp.path().join("pour_points.geojson");
    write_pour_points_vector(&mt.nodes, &dem.projection, &geojson_pp).unwrap();
    assert!(geojson_pp.exists());
}

#[test]
fn merge_tree_accelerated_fsm_matches_standard_fsm_and_conserves_mass() {
    let dem = load_raster::<f64>(test_data_dir().join("dem.tif"), None).unwrap();
    let sinks = extract_sinks_in_memory(&dem, 500, Topology::D8).unwrap();
    let mt = delineate_depressions_merge_tree_with_dem_in_memory(
        &sinks.sink,
        &sinks.dem_refined,
        &MergeTreeOptions {
            min_size: 500,
            min_depth: 0.3,
            topology: Topology::D8,
            dem_is_refined: true,
            max_rating_curve_points: Some(0),
        },
    )
    .unwrap();

    let sim_opts = SimulateInundationOptions {
        min_size: 500,
        min_depth: 0.3,
        interval: 0.3,
        rain_intensity_cm_h: 5.0,
        rain_duration_h: 4.0,
        time_step_h: 0.5,
        ..Default::default()
    };
    let forcing = FsmForcing::default();

    let std_fsm = simulate_fill_spill_merge_in_memory(
        &sinks.dem_refined,
        &sinks.sink,
        &mt.depressions,
        &sim_opts,
        &forcing.base,
    )
    .unwrap();
    let mt_fsm = simulate_fill_spill_merge_with_merge_tree_in_memory(
        &sinks.dem_refined,
        &sinks.sink,
        &mt.depressions,
        &mt.nodes,
        &sim_opts,
        &forcing,
    )
    .unwrap();

    assert!(
        mt_fsm.mass_balance.mass_balance_error_m3.abs() < 1e-3,
        "MergeTree FSM mass balance error too high: {:?}",
        mt_fsm.mass_balance
    );
    assert_eq!(mt_fsm.basins.len(), std_fsm.basins.len());
    let rel_diff = (mt_fsm.mass_balance.total_boundary_outflow_m3
        - std_fsm.mass_balance.total_boundary_outflow_m3)
        .abs()
        / std_fsm.mass_balance.total_runoff_m3.max(1.0);
    assert!(
        rel_diff < 0.05,
        "MergeTree FSM outflow ({}) diverged from standard FSM ({})",
        mt_fsm.mass_balance.total_boundary_outflow_m3,
        std_fsm.mass_balance.total_boundary_outflow_m3
    );
}

#[test]
fn spatial_green_ampt_differentiates_clay_vs_sand_depressions() {
    let dem = twin_basin_dem();
    let sinks = extract_sinks_in_memory(&dem, 10, Topology::D8).unwrap();
    let mt = delineate_depressions_merge_tree_with_dem_in_memory(
        &sinks.sink,
        &sinks.dem_refined,
        &MergeTreeOptions {
            min_size: 10,
            min_depth: 0.2,
            topology: Topology::D8,
            dem_is_refined: true,
            max_rating_curve_points: Some(0),
        },
    )
    .unwrap();
    assert_eq!(mt.depressions.depressions.len(), 2);

    // Left half: low-permeability clay (ksat = 0.05 cm/h)
    // Right half: high-permeability sand (ksat = 8.0 cm/h)
    let w = dem.width();
    let h = dem.height();
    let mut ksat = Array2D::new(w, h, 0.05);
    let mut psi = Array2D::new(w, h, 25.0);
    let mut dtheta = Array2D::new(w, h, 0.25);
    for a in [&mut ksat, &mut psi, &mut dtheta] {
        a.geotransform = dem.geotransform;
        a.set_no_data(-9999.0);
    }
    for r in 0..h {
        for c in (w / 2)..w {
            ksat.set(c, r, 8.0);
            psi.set(c, r, 5.0);
            dtheta.set(c, r, 0.35);
        }
    }

    let sim_opts = SimulateInundationOptions {
        min_size: 10,
        min_depth: 0.2,
        interval: 0.2,
        rain_intensity_cm_h: 6.0,
        rain_duration_h: 10.0,
        time_step_h: 0.5,
        ..Default::default()
    };
    let forcing = FsmForcing {
        base: InundationForcing::default(),
        green_ampt: None,
        spatial_green_ampt: Some(SpatialGreenAmpt {
            ks_cm_h: &ksat,
            psi_cm: &psi,
            delta_theta: &dtheta,
        }),
        green_ampt_substep_h: Some(0.25),
    };

    let res = simulate_fill_spill_merge_with_green_ampt_in_memory(
        &sinks.dem_refined,
        &sinks.sink,
        &mt.depressions,
        &sim_opts,
        &forcing,
    )
    .unwrap();

    assert!(
        res.mass_balance.mass_balance_error_m3.abs() < 1e-4,
        "Spatial Green-Ampt mass balance error: {:?}",
        res.mass_balance
    );
    assert!(res.mass_balance.total_infiltration_m3 > 0.0);

    // Compare clay (left) vs sand (right) basins:
    // Under 6 cm/h rain, sand (Ks = 8 cm/h) infiltrates all rainfall (stays dry or minimal),
    // while clay (Ks = 0.05 cm/h) produces substantial runoff and floods well up its slopes.
    let clay_id = mt.depressions.depression_id.get(5, 11) as u32;
    let sand_id = mt.depressions.depression_id.get(17, 11) as u32;
    assert_ne!(clay_id, sand_id);
    let clay_basin = res.basins.iter().find(|b| b.dep_id == clay_id).unwrap();
    let sand_basin = res.basins.iter().find(|b| b.dep_id == sand_id).unwrap();
    assert!(
        clay_basin.final_volume_m3 > sand_basin.final_volume_m3 + 1.0,
        "clay basin must store far more runoff than sand basin: clay={:.3} m^3, sand={:.3} m^3",
        clay_basin.final_volume_m3,
        sand_basin.final_volume_m3
    );
    // Mid-slope cell on clay side is inundated (fill_time >= 0), while matching sand cell is dry or later.
    let ft_clay_mid = res.fill_time.get(4, 11);
    let ft_sand_mid = res.fill_time.get(16, 11);
    assert!(
        ft_clay_mid >= 0.0 && ft_clay_mid.is_finite(),
        "clay mid-slope cell should inundate under 6 cm/h rain, got {ft_clay_mid}"
    );
    assert!(
        ft_sand_mid < 0.0 || !ft_sand_mid.is_finite() || ft_clay_mid < ft_sand_mid,
        "clay mid-slope ({ft_clay_mid} h) must inundate earlier than sand mid-slope ({ft_sand_mid} h)"
    );
}

#[test]
fn post_storm_recession_spatial_forcing_and_hierarchical_pool_splitting() {
    let dem = compound_split_dem();
    let sinks = extract_sinks_in_memory(&dem, 10, Topology::D8).unwrap();
    let mt = delineate_depressions_merge_tree_with_dem_in_memory(
        &sinks.sink,
        &sinks.dem_refined,
        &MergeTreeOptions {
            min_size: 10,
            min_depth: 0.2,
            topology: Topology::D8,
            dem_is_refined: true,
            max_rating_curve_points: Some(0),
        },
    )
    .unwrap();
    // Compound basin should have level >= 2 (parent + 2 children).
    assert!(
        mt.depressions.max_level >= 2,
        "expected nested compound basin with max_level >= 2, got {}",
        mt.depressions.max_level
    );

    // Flood the compound basin heavily so both sub-basins merge into 1 compound lake.
    let sim_opts = SimulateInundationOptions {
        min_size: 10,
        min_depth: 0.2,
        interval: 0.2,
        rain_intensity_cm_h: 50.0,
        rain_duration_h: 12.0,
        time_step_h: 1.0,
        ..Default::default()
    };
    let fsm = simulate_fill_spill_merge_with_merge_tree_in_memory(
        &sinks.dem_refined,
        &sinks.sink,
        &mt.depressions,
        &mt.nodes,
        &sim_opts,
        &FsmForcing::default(),
    )
    .unwrap();

    // Uniform recession: watch the compound lake split into 2 independent pools at saddle z=4.0!
    let rec_opts = RecessionOptions {
        et_cm_h: 5.0,
        seepage_cm_h: 5.0,
        max_recession_h: 100.0,
    };
    let rec = simulate_post_storm_recession(&sinks.dem_refined, &mt.depressions, &fsm, &rec_opts)
        .unwrap();

    assert!(!rec.curve.is_empty());
    let initial_wet = rec.curve[0].wet_basin_count;
    let peak_wet = rec
        .curve
        .iter()
        .map(|p| p.wet_basin_count)
        .max()
        .unwrap_or(0);
    assert!(
        peak_wet > initial_wet,
        "expected compound pool to split into >= 2 child pools during recession: initial_wet={initial_wet}, peak_wet={peak_wet}"
    );
    // Independently integrated drained volume + remaining volume must conserve initial storm-end volume.
    let initial_vol = rec.curve[0].stored_vol_m3;
    let vol_err = (rec.total_drained_m3 + rec.remaining_volume_m3 - initial_vol).abs();
    assert!(
        vol_err < 1e-3,
        "recession volume conservation failed: drained={} + rem={} != init={} (err={})",
        rec.total_drained_m3,
        rec.remaining_volume_m3,
        initial_vol,
        vol_err
    );
    // Remaining volume must be monotonically non-increasing across the split event.
    for w in rec.curve.windows(2) {
        assert!(
            w[1].stored_vol_m3 <= w[0].stored_vol_m3 + 1e-6,
            "volume increased across recession step: {} -> {}",
            w[0].stored_vol_m3,
            w[1].stored_vol_m3
        );
    }
    // Deep left sub-basin (col 8, row 9, floor 1.0) must take longer to drain than
    // shallow right sub-basin (col 20, row 9, floor 2.5).
    let drain_deep = rec.drain_time_h.get(8, 9);
    let drain_shallow = rec.drain_time_h.get(20, 9);
    assert!(
        drain_deep > drain_shallow + 1.0,
        "deep sub-basin drain time ({drain_deep} h) should exceed shallow sub-basin ({drain_shallow} h)"
    );

    // Spatially varying ET/seepage: higher ET on the left half accelerates deep basin drainage.
    let mut et_grid = Array2D::new(dem.width(), dem.height(), 5.0);
    let mut seep_grid = Array2D::new(dem.width(), dem.height(), 5.0);
    et_grid.geotransform = dem.geotransform;
    seep_grid.geotransform = dem.geotransform;
    et_grid.set_no_data(-9999.0);
    seep_grid.set_no_data(-9999.0);
    for r in 0..dem.height() {
        for c in 0..15 {
            et_grid.set(c, r, 25.0);
            seep_grid.set(c, r, 15.0);
        }
    }
    let rec_spatial = simulate_post_storm_recession_with_forcing(
        &sinks.dem_refined,
        &mt.depressions,
        &fsm,
        &rec_opts,
        &RecessionForcing {
            et_cm_h: Some(&et_grid),
            seepage_cm_h: Some(&seep_grid),
        },
    )
    .unwrap();
    let drain_deep_fast = rec_spatial.drain_time_h.get(8, 9);
    assert!(
        drain_deep_fast < drain_deep,
        "higher local ET/seepage should drain deep sub-basin faster ({drain_deep_fast} h < {drain_deep} h)"
    );
}
