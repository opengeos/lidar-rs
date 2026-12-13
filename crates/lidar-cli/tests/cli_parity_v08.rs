//! Integration tests for Batch 5B/5F CLI & MCP parity additions:
//! - `classify-artifacts` CLI subcommand
//! - `stream-lidar` CLI subcommand
//! - `pipeline --dry-run` (validation & plan output without side effects)
//! - Custom `--hyetograph-csv` on `pipeline` and `simulate-inundation`
//! - Global `--max-runtime-secs` validation
//! - MCP `structuredContent` and `--tool-timeout-secs`

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::Value;

fn lidar_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_lidar"))
}

fn test_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("test_data")
}

#[test]
fn classify_artifacts_cli_outputs_json_and_files() {
    let dem = test_data_dir().join("dem.tif");
    let tmp = tempfile::tempdir().unwrap();
    let out_csv = tmp.path().join("artifacts.csv");
    let out_json = tmp.path().join("artifacts.json");

    let out = Command::new(lidar_bin())
        .args([
            "classify-artifacts",
            dem.to_str().unwrap(),
            "--min-size",
            "500",
            "--min-depth",
            "0.3",
            "--out-csv",
            out_csv.to_str().unwrap(),
            "--out-json",
            out_json.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "classify-artifacts failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(parsed["num_candidates"].as_u64().unwrap() >= 1);
    assert!(parsed["candidates"].is_array());
    assert!(out_csv.exists());
    assert!(out_json.exists());
    let csv_text = std::fs::read_to_string(&out_csv).unwrap();
    assert!(csv_text.starts_with("dep_id,level,area_m2,max_depth,"));
}

#[test]
fn pipeline_dry_run_validates_without_creating_outputs() {
    let dem = test_data_dir().join("dem.tif");
    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("should_not_be_created");

    let out = Command::new(lidar_bin())
        .args([
            "pipeline",
            dem.to_str().unwrap(),
            out_dir.to_str().unwrap(),
            "--routing",
            "fsm",
            "--delineation-method",
            "merge-tree",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pipeline --dry-run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out_dir.exists(),
        "--dry-run must not create out_dir on disk"
    );
    let plan: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(plan["dry_run"], Value::Bool(true));
    assert_eq!(plan["routing"], Value::String("fsm".into()));
    assert_eq!(
        plan["delineation_method"],
        Value::String("merge-tree".into())
    );
    assert!(plan["planned_outputs"].as_array().unwrap().len() >= 6);
}

#[test]
fn pipeline_and_simulate_inundation_accept_custom_hyetograph_csv() {
    let dem = test_data_dir().join("dem.tif");
    let tmp = tempfile::tempdir().unwrap();
    let hyeto_csv = tmp.path().join("storm.csv");
    std::fs::write(
        &hyeto_csv,
        "dt_h,intensity_cm_h\n0.5,2.0\n0.5,8.0\n0.5,4.0\n0.5,1.0\n",
    )
    .unwrap();

    let pipe_dir = tmp.path().join("pipe_hyeto");
    let out = Command::new(lidar_bin())
        .args([
            "pipeline",
            dem.to_str().unwrap(),
            pipe_dir.to_str().unwrap(),
            "--min-size",
            "500",
            "--min-depth",
            "0.3",
            "--duration",
            "2.0",
            "--time-step",
            "0.5",
            "--delineation-method",
            "merge-tree",
            "--routing",
            "fsm",
            "--hyetograph-csv",
            hyeto_csv.to_str().unwrap(),
            "--no-vectors",
            "--no-graph",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pipeline --hyetograph-csv failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(pipe_dir.join("fsm_hydrograph.csv").exists());

    // Standalone `simulate-inundation --hyetograph-csv` executes cleanly too.
    let sim_dir = tmp.path().join("sim_hyeto");
    let sink_path = test_data_dir().join("sink.tif");
    let cat_path = pipe_dir.join("catchment_hir.tif");
    let sim_out = Command::new(lidar_bin())
        .args([
            "simulate-inundation",
            sink_path.to_str().unwrap(),
            cat_path.to_str().unwrap(),
            sim_dir.to_str().unwrap(),
            "--min-size",
            "500",
            "--min-depth",
            "0.3",
            "--time-step",
            "0.5",
            "--hyetograph-csv",
            hyeto_csv.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        sim_out.status.success(),
        "simulate-inundation --hyetograph-csv failed: {}",
        String::from_utf8_lossy(&sim_out.stderr)
    );
    let sim_json: Value = serde_json::from_slice(&sim_out.stdout).unwrap();
    let sim_csv = PathBuf::from(sim_json["summary_csv_path"].as_str().unwrap());
    let sim_ft = PathBuf::from(sim_json["fill_time_path"].as_str().unwrap());
    assert!(
        sim_csv.exists(),
        "missing summary CSV: {}",
        sim_csv.display()
    );
    assert!(
        sim_ft.exists(),
        "missing fill_time raster: {}",
        sim_ft.display()
    );

    // Mutual exclusion with --scs-type2-mm must fail.
    let conflict = Command::new(lidar_bin())
        .args([
            "pipeline",
            dem.to_str().unwrap(),
            tmp.path().join("bad").to_str().unwrap(),
            "--scs-type2-mm",
            "100",
            "--hyetograph-csv",
            hyeto_csv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!conflict.status.success());

    // Global --max-runtime-secs validation rejects non-positive and overflowing durations cleanly.
    for bad in ["0", "1e300"] {
        let bad_timeout = Command::new(lidar_bin())
            .args([
                "--max-runtime-secs",
                bad,
                "pipeline",
                dem.to_str().unwrap(),
                tmp.path().join("bad_to").to_str().unwrap(),
                "--min-size",
                "500",
                "--no-rasters",
                "--no-vectors",
                "--no-graph",
            ])
            .output()
            .unwrap();
        assert!(
            !bad_timeout.status.success(),
            "expected --max-runtime-secs {bad} to fail cleanly"
        );
    }

    // A >50h custom hyetograph derives its full duration automatically instead of truncating to 50h.
    let long_hyeto = tmp.path().join("long_hyeto.csv");
    std::fs::write(&long_hyeto, "dt_h,intensity_cm_h\n30.0,1.0\n30.0,2.0\n").unwrap();
    let dry_long = Command::new(lidar_bin())
        .args([
            "pipeline",
            dem.to_str().unwrap(),
            tmp.path().join("dry_long_out").to_str().unwrap(),
            "--hyetograph-csv",
            long_hyeto.to_str().unwrap(),
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        dry_long.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dry_long.stderr)
    );
    let long_plan: Value = serde_json::from_slice(&dry_long.stdout).unwrap();
    assert_eq!(long_plan["duration_h"].as_f64(), Some(60.0));
}

#[test]
fn stream_lidar_cli_rejects_unsafe_url_or_missing_feature() {
    let tmp = tempfile::tempdir().unwrap();
    let out_laz = tmp.path().join("out.laz");
    let out = Command::new(lidar_bin())
        .args([
            "stream-lidar",
            "http://127.0.0.1/test.copc.laz",
            out_laz.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!out_laz.exists());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("https://") || stderr.contains("download"),
        "expected https:// or download-feature diagnostic, got: {stderr}"
    );
}

#[test]
fn mcp_populates_structured_content_and_honors_tool_timeout() {
    use std::io::{BufRead, BufReader};

    let dem = test_data_dir().join("dem.tif");
    let mut child = Command::new(lidar_bin())
        .args(["mcp", "--tool-timeout-secs", "30"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2025-06-18"}}}}"#
    )
    .unwrap();
    let req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "info",
            "arguments": {
                "args": [dem.to_str().unwrap(), "--json"]
            }
        }
    });
    writeln!(stdin, "{req}").unwrap();
    stdin.flush().unwrap();

    let mut info_reply: Option<Value> = None;
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let v: Value = serde_json::from_str(trimmed).unwrap();
            if v["id"] == 2 {
                info_reply = Some(v);
                break;
            }
        }
        line.clear();
    }
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "mcp server exited abnormally: {status}");

    let info_reply = info_reply.expect("missing tools/call reply for id=2");
    assert_eq!(info_reply["result"]["isError"], Value::Bool(false));
    let sc = &info_reply["result"]["structuredContent"];
    assert!(
        sc.is_object(),
        "expected structuredContent JSON object for `info --json`, got: {info_reply}"
    );
    assert_eq!(sc["type"], Value::String("raster".into()));
    assert_eq!(sc["size"], serde_json::json!([400, 400]));

    // Invalid --tool-timeout-secs (<= 0 or overflowing) must be rejected cleanly without panicking.
    for bad in ["0", "1e300"] {
        let bad_mcp = Command::new(lidar_bin())
            .args(["mcp", "--tool-timeout-secs", bad])
            .output()
            .unwrap();
        assert!(
            !bad_mcp.status.success(),
            "expected mcp --tool-timeout-secs {bad} to fail cleanly"
        );
    }

    // A tiny --tool-timeout-secs must terminate an in-flight tool subprocess and return isError=true.
    let tmp = tempfile::tempdir().unwrap();
    let mut timed_child = Command::new(lidar_bin())
        .args(["mcp", "--tool-timeout-secs", "0.001"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut t_stdin = timed_child.stdin.take().unwrap();
    let t_stdout = timed_child.stdout.take().unwrap();
    let mut t_reader = BufReader::new(t_stdout);
    writeln!(
        t_stdin,
        r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2025-06-18"}}}}"#
    )
    .unwrap();
    let slow_req = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "pipeline",
            "arguments": {
                "args": [
                    dem.to_str().unwrap(),
                    tmp.path().join("timed_out").to_str().unwrap(),
                    "--min-size", "500",
                    "--routing", "fsm",
                    "--json"
                ]
            }
        }
    });
    writeln!(t_stdin, "{slow_req}").unwrap();
    t_stdin.flush().unwrap();

    let mut timeout_reply: Option<Value> = None;
    let mut t_line = String::new();
    while t_reader.read_line(&mut t_line).unwrap() > 0 {
        let trimmed = t_line.trim();
        if !trimmed.is_empty() {
            let v: Value = serde_json::from_str(trimmed).unwrap();
            if v["id"] == 2 {
                timeout_reply = Some(v);
                break;
            }
        }
        t_line.clear();
    }
    drop(t_stdin);
    let t_status = timed_child.wait().unwrap();
    assert!(
        t_status.success(),
        "mcp server exited abnormally after tool timeout: {t_status}"
    );
    let timeout_reply = timeout_reply.expect("missing tools/call reply for timed-out id=2");
    assert_eq!(timeout_reply["result"]["isError"], Value::Bool(true));
    let err_text = timeout_reply["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        err_text.contains("timed out"),
        "expected timeout diagnostic, got: {timeout_reply}"
    );
}
