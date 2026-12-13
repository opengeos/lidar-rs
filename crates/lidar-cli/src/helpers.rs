//! Shared CLI helpers: verbosity, cooperative progress & timeout control, path collision guards,
//! JSON serialization, and list/bounding-box parsers.

use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use lidar::pointcloud::ReturnKind;
use lidar::{CancellationToken, ExecutionControl};
use serde_json::json;

use crate::mcp;

/// Output verbosity controlled by `-v/--verbose` and `-q/--quiet`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Verbosity {
    Quiet,
    #[default]
    Normal,
    Verbose,
}

impl Verbosity {
    pub(crate) fn from_flags(verbose: bool, quiet: bool) -> Self {
        if verbose {
            Self::Verbose
        } else if quiet {
            Self::Quiet
        } else {
            Self::Normal
        }
    }

    pub(crate) fn is_verbose(self) -> bool {
        self == Self::Verbose
    }

    pub(crate) fn is_quiet(self) -> bool {
        self == Self::Quiet
    }
}

pub(crate) fn parse_f64_list(s: &str) -> lidar::Result<Vec<f64>> {
    let parsed: Vec<f64> = s
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim().parse::<f64>().map_err(|_| {
                lidar::Error::InvalidArgument(format!("invalid numeric value: '{part}'"))
            })
        })
        .collect::<lidar::Result<Vec<_>>>()?;
    if parsed.is_empty() {
        return Err(lidar::Error::InvalidArgument(
            "numeric list cannot be empty".into(),
        ));
    }
    Ok(parsed)
}

#[cfg(feature = "download")]
pub(crate) fn parse_bbox4(s: &str, flag: &str) -> lidar::Result<[f64; 4]> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(lidar::Error::InvalidArgument(format!(
            "{flag} expects 4 comma-separated numbers (min_x,min_y,max_x,max_y), got {}",
            parts.len()
        )));
    }
    let mut vals = [0.0f64; 4];
    for (slot, part) in vals.iter_mut().zip(parts.iter()) {
        if part.is_empty() {
            return Err(lidar::Error::InvalidArgument(format!(
                "{flag} contains an empty coordinate field in '{s}'"
            )));
        }
        let v = part.parse::<f64>().map_err(|_| {
            lidar::Error::InvalidArgument(format!("{flag} has invalid numeric value: '{part}'"))
        })?;
        if !v.is_finite() {
            return Err(lidar::Error::InvalidArgument(format!(
                "{flag} coordinates must be finite"
            )));
        }
        *slot = v;
    }
    if vals[0] >= vals[2] || vals[1] >= vals[3] {
        return Err(lidar::Error::InvalidArgument(format!(
            "{flag} requires min_x < max_x and min_y < max_y, got [{}, {}, {}, {}]",
            vals[0], vals[1], vals[2], vals[3]
        )));
    }
    Ok(vals)
}

/// Parses a positive finite timeout in seconds into a [`Duration`] without overflowing.
pub(crate) fn parse_positive_duration(flag: &str, secs: f64) -> lidar::Result<Duration> {
    if !secs.is_finite() || secs <= 0.0 {
        return Err(lidar::Error::InvalidArgument(format!(
            "{flag} must be finite and > 0, got {secs}"
        )));
    }
    Duration::try_from_secs_f64(secs).map_err(|_| {
        lidar::Error::InvalidArgument(format!(
            "{flag} exceeds maximum representable duration: {secs}"
        ))
    })
}

/// RAII guard holding an [`ExecutionControl`] and its optional watchdog shutdown channel.
///
/// Dropping the guard immediately wakes and exits the watchdog thread so repeated in-process
/// invocations (for example via Python `run_as`) do not accumulate sleeping threads.
pub(crate) struct CliControlGuard {
    control: ExecutionControl,
    stop_tx: Option<mpsc::Sender<()>>,
}

impl Deref for CliControlGuard {
    type Target = ExecutionControl;

    fn deref(&self) -> &Self::Target {
        &self.control
    }
}

impl Drop for CliControlGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
    }
}

/// Builds an [`ExecutionControl`] wired for CLI `-v/--verbose` diagnostics, MCP progress
/// forwarding, and optional cooperative wall-clock cancellation via `--max-runtime-secs`.
pub(crate) fn make_cli_control(
    verbosity: Verbosity,
    max_runtime_secs: Option<f64>,
) -> lidar::Result<CliControlGuard> {
    let mut control = make_progress_control(verbosity);
    let mut stop_tx = None;
    if let Some(secs) = max_runtime_secs {
        let deadline = parse_positive_duration("--max-runtime-secs", secs)?;
        let token = CancellationToken::new();
        let bg_token = token.clone();
        let (tx, rx) = mpsc::channel::<()>();
        std::thread::Builder::new()
            .name("lidar-cli-timeout".into())
            .spawn(move || {
                if matches!(
                    rx.recv_timeout(deadline),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    bg_token.cancel();
                }
            })?;
        stop_tx = Some(tx);
        control = control.with_cancel(token);
    }
    Ok(CliControlGuard { control, stop_tx })
}

pub(crate) fn make_progress_control(verbosity: Verbosity) -> ExecutionControl {
    let emit_mcp = std::env::var_os("LIDAR_MCP_PROGRESS").is_some();
    let emit_verbose = verbosity.is_verbose();
    if !emit_verbose && !emit_mcp {
        return ExecutionControl::new();
    }
    let started = Instant::now();
    let last_stage: Mutex<Option<(String, Instant)>> = Mutex::new(None);
    ExecutionControl::new().with_progress_fn(move |ev| {
        if emit_mcp {
            let payload = json!({
                "stage": ev.stage,
                "fraction": ev.fraction,
                "message": ev.message,
            });
            eprintln!("{}{payload}", mcp::MCP_PROGRESS_PREFIX);
        }
        if emit_verbose {
            let now = Instant::now();
            let total_s = now.duration_since(started).as_secs_f64();
            let mut guard = last_stage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((ref prev_name, prev_t)) = *guard
                && prev_name != &ev.stage
            {
                let stage_s = now.duration_since(prev_t).as_secs_f64();
                eprintln!("[lidar +{total_s:>6.3}s] finished {prev_name} ({stage_s:.3}s)");
            }
            let pct = (ev.fraction * 100.0).round() as u32;
            match ev.message.as_deref() {
                Some(msg) => eprintln!("[lidar +{total_s:>6.3}s] {pct:>3}% [{}] {msg}", ev.stage),
                None => eprintln!("[lidar +{total_s:>6.3}s] {pct:>3}% [{}]", ev.stage),
            }
            if ev.stage == "complete" {
                *guard = None;
            } else if guard.as_ref().is_none_or(|(p, _)| p != &ev.stage) {
                *guard = Some((ev.stage.clone(), now));
            }
        }
    })
}

pub(crate) fn print_json(value: &impl serde::Serialize) -> lidar::Result<()> {
    println!(
        "{}",
        serde_json::to_string_pretty(value).map_err(|e| lidar::Error::Algorithm(e.to_string()))?
    );
    Ok(())
}

#[cfg(feature = "download")]
pub(crate) fn parse_u32_list(s: &str) -> lidar::Result<Vec<u32>> {
    let parsed: Vec<u32> = s
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse::<u32>()
                .map_err(|_| lidar::Error::InvalidArgument(format!("invalid layer ID: '{part}'")))
        })
        .collect::<lidar::Result<Vec<_>>>()?;
    if parsed.is_empty() {
        return Err(lidar::Error::InvalidArgument(
            "transportation layer list cannot be empty".into(),
        ));
    }
    Ok(parsed)
}

pub(crate) fn parse_u8_list(s: &str) -> lidar::Result<Vec<u8>> {
    let parsed: Vec<u8> = s
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim().parse::<u8>().map_err(|_| {
                lidar::Error::InvalidArgument(format!(
                    "invalid ASPRS classification code: '{part}'"
                ))
            })
        })
        .collect::<lidar::Result<Vec<_>>>()?;
    if parsed.is_empty() {
        return Err(lidar::Error::InvalidArgument(
            "ASPRS classification code list cannot be empty".into(),
        ));
    }
    Ok(parsed)
}

pub(crate) fn parse_return_kinds(s: &str) -> lidar::Result<Vec<ReturnKind>> {
    lidar::pointcloud::parse_return_kinds(s)
}

pub(crate) fn ensure_parent_dir(path: &Path) -> lidar::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn normalize_prospective_path(path: &Path) -> PathBuf {
    use std::path::Component;

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };

    // Walk component-by-component, canonicalizing any existing prefix BEFORE collapsing `..`
    // so symlinks like `work/link/../new/..` resolve through `link`'s target first.
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if let Ok(canon) = std::fs::canonicalize(&cur) {
                    cur = canon;
                }
                cur.pop();
            }
            Component::Normal(part) => {
                cur.push(part);
                if let Ok(canon) = std::fs::canonicalize(&cur) {
                    cur = canon;
                }
            }
        }
    }
    cur
}

fn same_existing_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return ma.dev() == mb.dev() && ma.ino() == mb.ino();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
    }
    false
}

pub(crate) fn ensure_no_cli_path_collision(input: &Path, output: &Path) -> lidar::Result<()> {
    if same_existing_file(input, output)
        || normalize_prospective_path(input) == normalize_prospective_path(output)
    {
        return Err(lidar::Error::InvalidArgument(format!(
            "output '{}' would overwrite input '{}'",
            output.display(),
            input.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prospective_path_collision_handles_missing_parent_symlink_and_hard_link() {
        let tmp = tempfile::tempdir().unwrap();
        let target = tmp.path().join("summary.json");
        std::fs::write(&target, "{}").unwrap();

        // Missing intermediate directory before `..` still collides with target.
        let via_missing = tmp.path().join("new").join("..").join("summary.json");
        assert!(ensure_no_cli_path_collision(&target, &via_missing).is_err());

        // Distinct file does not collide.
        let other = tmp.path().join("new").join("..").join("other.json");
        assert!(ensure_no_cli_path_collision(&target, &other).is_ok());

        #[cfg(unix)]
        {
            // Hard link collides via (dev, ino) file identity.
            let hard = tmp.path().join("hardlink.json");
            std::fs::hard_link(&target, &hard).unwrap();
            assert!(ensure_no_cli_path_collision(&target, &hard).is_err());

            // Symlink followed by `..` and missing dir resolves symlink before collapsing `..`.
            let ext = tmp.path().join("external");
            let nested = ext.join("nested");
            std::fs::create_dir_all(&nested).unwrap();
            let ext_csv = ext.join("inundation_curve.csv");
            std::fs::write(&ext_csv, "x").unwrap();
            let work = tmp.path().join("work");
            std::fs::create_dir_all(&work).unwrap();
            std::os::unix::fs::symlink(&nested, work.join("link")).unwrap();
            let aliased = work
                .join("link")
                .join("..")
                .join("new")
                .join("..")
                .join("inundation_curve.csv");
            assert!(ensure_no_cli_path_collision(&ext_csv, &aliased).is_err());
        }
    }
}
