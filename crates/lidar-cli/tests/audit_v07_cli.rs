//! Regression tests for v0.7 CLI and MCP correctness fixes.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

fn lidar_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lidar")
}

fn test_data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("test_data")
}

#[test]
fn pipeline_config_post_fsm_fields_and_summary_json_sync() {
    let dem = test_data_dir().join("dem.tif");
    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("pipe_out");
    let hazard_dir = tmp.path().join("hazards");
    let cfg_path = tmp.path().join("run.toml");

    let cfg = format!(
        "input = {:?}\nout_dir = {:?}\nkernel = 3\nmin_size = 1000\nmin_depth = 0.3\ninterval = 0.3\n\
         rain_intensity = 5.0\nduration = 20.0\ntime_step = 5.0\nrouting = \"fsm\"\nuse_f32 = true\n\
         no_vectors = true\nno_graph = true\nhazard_dir = {:?}\nrecession_et_cm_h = 0.2\n\
         recession_seepage_cm_h = 0.1\nrecession_max_h = 24.0\nattenuate_travel_time_h = 2.0\n\
         attenuate_dt_h = 0.5\nattenuate_reservoirs = 2\n",
        dem, out_dir, hazard_dir
    );
    std::fs::write(&cfg_path, cfg).unwrap();

    let out = Command::new(lidar_bin())
        .args(["pipeline", "--config"])
        .arg(&cfg_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pipeline --config failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_val: Value = serde_json::from_slice(&out.stdout).unwrap();
    let summary_val: Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("summary.json")).unwrap())
            .unwrap();

    for key in [
        "fsm_hazard_max_depth_tif",
        "fsm_hazard_wse_tif",
        "fsm_hazard_duration_tif",
        "fsm_recession_drain_time_tif",
        "fsm_recession_curve_csv",
        "fsm_hydrograph_attenuated_csv",
    ] {
        assert!(
            summary_val[key].is_string(),
            "summary.json missing {key}: {summary_val}"
        );
        assert_eq!(stdout_val[key], summary_val[key]);
        assert!(Path::new(summary_val[key].as_str().unwrap()).exists());
    }
    let att_csv = std::fs::read_to_string(
        summary_val["fsm_hydrograph_attenuated_csv"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let times: Vec<f64> = att_csv
        .lines()
        .skip(1)
        .take(2)
        .filter_map(|l| l.split(',').next()?.parse::<f64>().ok())
        .collect();
    assert_eq!(
        times.len(),
        2,
        "expected at least 2 attenuated rows: {att_csv}"
    );
    assert!(
        ((times[1] - times[0]) - 0.5).abs() < 1e-6,
        "expected configured attenuate_dt_h=0.5, got {:?}",
        times
    );
}

#[test]
fn dinf_mfd_twi_hand_create_parent_dirs_and_guard_collisions() {
    let dem = test_data_dir().join("dem.tif");
    let tmp = tempfile::tempdir().unwrap();

    // dinf rejects direction == accumulation aliasing.
    let same = tmp.path().join("same.tif");
    let alias = Command::new(lidar_bin())
        .args(["dinf"])
        .arg(&dem)
        .args(["--direction"])
        .arg(&same)
        .args(["--accumulation"])
        .arg(&same)
        .output()
        .unwrap();
    assert!(!alias.status.success());

    // dinf, mfd, twi, and hand create missing nested parent directories.
    let nested_dir = tmp.path().join("nested/sub/dinf_dir.tif");
    let nested_mfd = tmp.path().join("nested_mfd/sub/mfd.tif");
    let nested_twi = tmp.path().join("nested2/sub/twi.tif");
    let nested_hand = tmp.path().join("nested_hand/sub/hand.tif");
    let ok1 = Command::new(lidar_bin())
        .args(["dinf"])
        .arg(&dem)
        .args(["--direction"])
        .arg(&nested_dir)
        .output()
        .unwrap();
    assert!(
        ok1.status.success(),
        "dinf nested dir failed: {}",
        String::from_utf8_lossy(&ok1.stderr)
    );
    assert!(nested_dir.exists());

    let ok_mfd = Command::new(lidar_bin())
        .args(["mfd"])
        .arg(&dem)
        .arg(&nested_mfd)
        .output()
        .unwrap();
    assert!(
        ok_mfd.status.success(),
        "mfd nested dir failed: {}",
        String::from_utf8_lossy(&ok_mfd.stderr)
    );
    assert!(nested_mfd.exists());

    let ok2 = Command::new(lidar_bin())
        .args(["twi"])
        .arg(&dem)
        .arg(&nested_twi)
        .output()
        .unwrap();
    assert!(
        ok2.status.success(),
        "twi nested dir failed: {}",
        String::from_utf8_lossy(&ok2.stderr)
    );
    assert!(nested_twi.exists());

    let ok_hand = Command::new(lidar_bin())
        .args(["hand"])
        .arg(&dem)
        .arg(&nested_hand)
        .output()
        .unwrap();
    assert!(
        ok_hand.status.success(),
        "hand nested dir failed: {}",
        String::from_utf8_lossy(&ok_hand.stderr)
    );
    assert!(nested_hand.exists());

    // mean-filter and flip-dem reject in-place input == output overwrite.
    let dem_copy = tmp.path().join("dem_copy.tif");
    std::fs::copy(&dem, &dem_copy).unwrap();
    for sub in ["mean-filter", "flip-dem"] {
        let res = Command::new(lidar_bin())
            .args([sub])
            .arg(&dem_copy)
            .arg(&dem_copy)
            .output()
            .unwrap();
        assert!(
            !res.status.success(),
            "{sub} should reject in-place overwrite"
        );
    }
}

#[test]
fn mcp_preview_verbose_json_scrubs_temp_output_path() {
    let dem = test_data_dir().join("dem.tif");
    let mut child = Command::new(lidar_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "preview",
            "arguments": {
                "args": ["-v", dem.to_str().unwrap(), "--max-dim", "128", "--json"]
            }
        }
    });
    writeln!(stdin, "{req}").unwrap();
    stdin.flush().unwrap();

    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    drop(stdin);
    let _ = child.wait();

    let resp: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(resp["result"]["isError"], Value::Bool(false));
    let content = resp["result"]["content"].as_array().unwrap();
    assert!(
        content.iter().any(|c| c["type"] == "image"),
        "expected inline image block in MCP preview response"
    );
    let text = content[0]["text"].as_str().unwrap();
    let mut de = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let parsed = de.next().unwrap().unwrap();
    let suffix = &text[de.byte_offset()..];
    assert!(
        parsed["output"].is_null(),
        "temporary path leaked in preview -v --json: {text}"
    );
    assert_eq!(parsed["inline_image"], Value::Bool(true));
    assert!(
        suffix.contains("completed in"),
        "expected verbose diagnostic suffix to survive JSON rewrite, got: {suffix:?}"
    );
}
