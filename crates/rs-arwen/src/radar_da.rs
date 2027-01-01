//! Supervised ArWen Radar DA cycling and archived nowcasts.
//! Poll the case directory with `parse_radar_da_status_dir` and `scan_radar_da_wrfouts`.

use crate::bridge::{ArwenEnvironment, ArwenSupervisedRun, spawn_arwen_run};
use rs_core::{ArwenInitSource, ArwenRunConfig};
use serde_json::Value;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RadarDaProgress {
    pub stage: String,
    pub cycle: u32,
    pub members: u32,
    pub members_done: u32,
    pub last_obs_utc: Option<String>,
    pub free_leg: u32,
    pub message: String,
}

const LIVE: &str = "tools.da_nowcast_auto";
const REPLAY: &str = "tools.da_nowcast";

/// Arguments following the Python executable. Only HRRR and GFS are
/// supported by the nowcast tools. HRRR is their default background.
pub fn build_radar_da_args(cfg: &ArwenRunConfig, out_dir: &Path, live_daemon: bool) -> Vec<String> {
    let (module, mode) = if live_daemon {
        (LIVE, "loop")
    } else {
        (REPLAY, "run")
    };
    let out = out_dir.to_string_lossy();
    let mut args = vec![
        "-m".into(),
        module.into(),
        mode.into(),
        "--site".into(),
        cfg.site_id.trim().to_ascii_uppercase(),
    ];
    if live_daemon {
        args.extend(["--out".into(), out.to_string()]);
    } else {
        args.extend([
            "--window-end".into(),
            cfg.reanalysis_cycle_utc.trim().into(),
        ]);
    }
    let source = match cfg.init_source {
        ArwenInitSource::Gfs => "gfs",
        _ => "hrrr",
    };
    args.extend([
        "--source".into(),
        source.into(),
        "--dx-km".into(),
        (f64::from(cfg.dx_m) / 1000.0).to_string(),
        "--members".into(),
        cfg.rda_members.to_string(),
        "--free-legs".into(),
        cfg.rda_free_legs.to_string(),
    ]);
    if live_daemon {
        args.extend(["--free-leg-seconds".into(), cfg.rda_leg_seconds.to_string()]);
    }
    args.extend(["--physics-profile".into(), cfg.physics.profile_id().into()]);
    if live_daemon {
        args.extend(["--solve-device".into(), "cuda".into()]);
    } else {
        args.extend(["--out".into(), out.into_owned()]);
        if cfg.rda_multi_radar {
            args.push("--discover-sites".into());
        }
    }
    if cfg.rda_dealias {
        args.push("--dealias".into());
    }
    if live_daemon && !cfg.geog_root.trim().is_empty() {
        args.extend(["--geog-root".into(), cfg.geog_root.trim().into()]);
    }
    if !live_daemon {
        // A one-shot replay must not leave a detached verification watcher.
        args.push("--no-verify".into());
    }
    args
}

fn count(value: &Value) -> Option<u32> {
    value.as_u64()?.try_into().ok()
}

fn notice_text(notice: &Value) -> Option<String> {
    let headline = notice["headline"].as_str()?;
    match notice["detail"].as_str() {
        Some(detail) if !detail.is_empty() => Some(format!("{headline}: {detail}")),
        _ => Some(headline.into()),
    }
}

fn read_progress(path: &Path) -> Option<RadarDaProgress> {
    let mut data = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut data)
        .ok()?;
    if data.len() > 1024 * 1024 {
        return None;
    }
    let doc: Value = serde_json::from_slice(&data).ok()?;
    let last = &doc["last_cycle"];
    let verification = &doc["verification"];
    // An early stop records the plan even if no cycles have run.
    let partial = doc["partial"] == true;
    let plan = if partial { &Value::Null } else { &doc["plan"] };
    let stage = doc["state"]
        .as_str()
        .or_else(|| doc["stage"].as_str())
        .or_else(|| {
            if partial {
                Some("partial")
            } else if plan.is_object() {
                // --no-verify disables grading, not the completed forecast.
                Some(match verification["state"].as_str() {
                    None | Some("disabled") => "complete",
                    Some(state) => state,
                })
            } else if doc["headline"].is_string() {
                Some(doc["level"].as_str().unwrap_or("notice"))
            } else {
                None
            }
        })?;
    let message = doc["message"]
        .as_str()
        .or_else(|| doc["verdict"].as_str())
        .or_else(|| verification["verdict"].as_str())
        .or_else(|| doc["receipt_provenance"]["written_by"].as_str())
        .map(String::from)
        .or_else(|| notice_text(&doc["notice"]))
        .or_else(|| notice_text(&doc))
        .unwrap_or_else(|| stage.into());

    let members = count(&doc["members"]).unwrap_or_default();
    let cycle = count(&doc["cycles_completed"])
        .or_else(|| count(&doc["cycle"]))
        .or_else(|| count(&plan["cycles"]))
        .unwrap_or_default();
    // The daemon publishes whole completed cycles, without member telemetry.
    let members_done = count(&doc["members_done"]).unwrap_or_else(|| {
        if plan.is_object() || last.is_object() {
            members
        } else {
            0
        }
    });
    let last_obs_utc = doc["last_obs_utc"]
        .as_str()
        .or_else(|| last["valid"].as_str())
        .or_else(|| plan["window_end"].as_str())
        .map(String::from);
    // Top-level free_legs in auto-status is a target during catch-up.
    let free_leg = count(&doc["free_leg"])
        .or_else(|| count(&last["free_legs"]))
        .or_else(|| count(&plan["free_legs"]))
        .unwrap_or_default();
    Some(RadarDaProgress {
        stage: stage.into(),
        cycle,
        members,
        members_done,
        last_obs_utc,
        free_leg,
        message,
    })
}

/// Prefer the authoritative daemon snapshot. A missing or half-written file
/// never prevents trying the next source, or reading it again on the next poll.
pub fn parse_radar_da_status_dir(out_dir: &Path) -> Option<RadarDaProgress> {
    for name in [
        "auto-status.json",
        "status.json",
        "nowcast-receipt.json",
        "receipt.json",
        "auto-notice.json",
    ] {
        if let Some(progress) = read_progress(&out_dir.join(name)) {
            return Some(progress);
        }
    }
    // Daemon.announce places the gallery banner in the epoch's view.
    let epoch = fs::read_dir(out_dir.join("epochs"))
        .ok()?
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|ty| ty.is_dir()))
        .filter_map(|entry| {
            let n = entry
                .file_name()
                .to_str()?
                .strip_prefix("epoch")?
                .parse::<u32>()
                .ok()?;
            Some((n, entry.path()))
        })
        .max()?;
    read_progress(&epoch.1.join("view/auto-notice.json"))
}

/// Discover regular WRF history files up to six directories below the case.
/// Do not follow directory symlinks or mark temporary/empty outputs as seen.
pub fn scan_radar_da_wrfouts(out_dir: &Path, seen: &mut HashSet<PathBuf>) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![(out_dir.to_owned(), 0)];
    while let Some((dir, depth)) = pending.pop() {
        let Ok(entries) = dir.read_dir() else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() && depth < 6 {
                pending.push((entry.path(), depth + 1));
            } else if kind.is_file() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if !name.starts_with("wrfout_d0")
                    || [".part", ".tmp", ".partial", ".lock", ".json"]
                        .iter()
                        .any(|suffix| name.ends_with(suffix))
                {
                    continue;
                }
                let path = entry.path();
                if !seen.contains(&path) && entry.metadata().is_ok_and(|meta| meta.len() > 0) {
                    seen.insert(path.clone());
                    found.push(path);
                }
            }
        }
    }
    found.sort();
    found
}

fn python_executable(env: &ArwenEnvironment) -> Option<PathBuf> {
    if let Some(python) = &env.python_exe {
        return Some(python.clone());
    }
    let bin = env.gpuwm_cli.as_ref()?.parent()?;
    ["python", "python3"]
        .map(|name| bin.join(format!("{name}{}", env::consts::EXE_SUFFIX)))
        .into_iter()
        .find(|path| path.is_file())
        .or_else(|| {
            let python = bin.parent()?.join("python.exe");
            python.is_file().then_some(python)
        })
}

// The bridge's public spawn function accepts an executable but supplies
// fixed gpuwm arguments. Use a per-run executable that ignores those arguments
// and starts exactly the requested Python module under the same supervisor.
#[cfg(windows)]
fn write_launcher(dir: &Path, python: &Path, args: &[String]) -> io::Result<PathBuf> {
    let launcher = dir.join("radar-da.cmd");
    let mut script = String::from(
        "@echo off\r\nsetlocal DisableDelayedExpansion\r\nset PYTHONDONTWRITEBYTECODE=1\r\nchcp 65001 >nul\r\n",
    );
    let python = python.to_string_lossy();
    for word in std::iter::once(python.as_ref()).chain(args.iter().map(String::as_str)) {
        // Keep cmd metacharacters inside quotes, suppress percent expansion
        // and double trailing backslashes before the Windows argv delimiter.
        if word.contains(['"', '\r', '\n', '\0']) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid Windows argument",
            ));
        }
        script.push('"');
        script.push_str(&word.replace('%', "%%"));
        script.push_str(&word[word.trim_end_matches('\\').len()..]);
        script.push_str("\" ");
    }
    script.push_str("\r\nexit /b %errorlevel%\r\n");
    fs::write(&launcher, script)?;
    Ok(launcher)
}

#[cfg(unix)]
fn write_launcher(dir: &Path, python: &Path, args: &[String]) -> io::Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let launcher = dir.join("radar-da.sh");
    let mut script = String::from("#!/bin/sh\nexport PYTHONDONTWRITEBYTECODE=1\nexec");
    let python = python.to_string_lossy();
    for word in std::iter::once(python.as_ref()).chain(args.iter().map(String::as_str)) {
        script.push_str(" '");
        script.push_str(&word.replace('\'', "'\\''"));
        script.push('\'');
    }
    script.push('\n');
    fs::write(&launcher, script)?;
    fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700))?;
    Ok(launcher)
}

/// Start the foreground loop for an empty or latest cycle, or a single
/// historical run. The bridge owns the child, process tree and log handles.
pub fn spawn_radar_da_run(
    env: &ArwenEnvironment,
    cfg: &ArwenRunConfig,
    out_dir: &Path,
) -> Result<ArwenSupervisedRun, String> {
    if !env.available {
        return Err(format!("ArWen unavailable. {}", env.summary));
    }
    let mut python =
        python_executable(env).ok_or("ArWen Radar DA requires a Python interpreter")?;
    if python.components().count() > 1 {
        if !python.is_file() {
            return Err(format!("Missing Python interpreter {}", python.display()));
        }
        // Preserve virtualenv symlinks when switching to the supervisor directory.
        python = std::path::absolute(&python).map_err(|e| e.to_string())?;
    }
    let cycle = cfg.reanalysis_cycle_utc.trim();
    let live = cycle.is_empty() || cycle.eq_ignore_ascii_case("latest");
    let module = if live { LIVE } else { REPLAY };
    let repo = env
        .arwen_repo
        .as_ref()
        .map(std::path::absolute)
        .transpose()
        .map_err(|e| format!("Resolving ArWen root failed: {e}"))?;
    if let Some(root) = &repo {
        // The auto module also imports the one-shot front door.
        for file in ["tools/da_nowcast.py", "tools/da_nowcast_auto.py"]
            .into_iter()
            .take(if live { 2 } else { 1 })
        {
            let path = root.join(file);
            if !path.is_file() {
                return Err(format!("Missing ArWen Radar DA tool {}", path.display()));
            }
        }
    } else {
        let mut probe = Command::new(&python);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            probe.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let result = probe
            .args(["-B", "-c", &format!("import {module}")])
            .output()
            .map_err(|e| format!("Checking {module} with {} failed: {e}", python.display()))?;
        if !result.status.success() {
            return Err(format!(
                "Cannot import {module}: {}",
                String::from_utf8_lossy(&result.stderr).trim()
            ));
        }
    }

    let out = std::path::absolute(out_dir)
        .map_err(|e| format!("Resolving ArWen Radar DA output failed: {e}"))?;
    let mut cfg = cfg.clone();
    if live && !cfg.geog_root.trim().is_empty() {
        let geog = std::path::absolute(cfg.geog_root.trim())
            .map_err(|e| format!("Resolving WPS geography directory failed: {e}"))?;
        cfg.geog_root = geog.to_string_lossy().into_owned();
    }
    let args = build_radar_da_args(&cfg, &out, live);
    // Isolate the bridge's generated plan and logs from existing case files.
    let dir = out.join(".radar-da");
    fs::create_dir_all(&dir).map_err(|e| format!("Creating {} failed: {e}", dir.display()))?;
    let launcher = write_launcher(&dir, &python, &args)
        .map_err(|e| format!("Writing ArWen Radar DA launcher failed: {e}"))?;
    let launch_env = ArwenEnvironment {
        available: true,
        python_exe: Some(launcher),
        arwen_repo: repo,
        ..Default::default()
    };
    // spawn_arwen_run prepends the checkout to PYTHONPATH, sets
    // GPUWM_WRFOUT_WRITER=rust and PYTHONUNBUFFERED=1, and redirects both logs.
    let mut run = spawn_arwen_run(&launch_env, &cfg, &dir)?;
    run.work_dir = out;
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::{ArwenLaunchMode, ArwenPhysicsSuite};
    use std::time::{Duration, Instant};

    const END: &str = "2026-05-18T23:45:00Z";

    struct Case(PathBuf);

    impl Case {
        fn new(name: &str) -> Self {
            let path = env::temp_dir().join(format!("rs-radar-da-{}-{name}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn write(&self, name: &str, body: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, body).unwrap();
            path
        }
    }

    impl Drop for Case {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn config() -> ArwenRunConfig {
        ArwenRunConfig {
            launch_mode: ArwenLaunchMode::RadarDaLetkf,
            site_id: " koun ".into(),
            dx_m: 750,
            rda_members: 12,
            rda_free_legs: 4,
            rda_leg_seconds: 600,
            geog_root: "WPS GEOG".into(),
            ..Default::default()
        }
    }

    #[test]
    fn live_loop_arguments() {
        let mut cfg = config();
        let out = Path::new("case dir");
        assert_eq!(
            build_radar_da_args(&cfg, out, true),
            [
                "-m",
                "tools.da_nowcast_auto",
                "loop",
                "--site",
                "KOUN",
                "--out",
                "case dir",
                "--source",
                "hrrr",
                "--dx-km",
                "0.75",
                "--members",
                "12",
                "--free-legs",
                "4",
                "--free-leg-seconds",
                "600",
                "--physics-profile",
                cfg.physics.profile_id(),
                "--solve-device",
                "cuda",
                "--dealias",
                "--geog-root",
                "WPS GEOG",
            ]
        );
        cfg.geog_root = " ".into();
        cfg.rda_dealias = false;
        cfg.init_source = ArwenInitSource::Era5;
        let args = build_radar_da_args(&cfg, out, true);
        assert_eq!(args[8], "hrrr");
        assert_eq!(args.last().unwrap(), "cuda");
    }

    #[test]
    fn historical_run_arguments() {
        let mut cfg = ArwenRunConfig {
            init_source: ArwenInitSource::Gfs,
            physics: ArwenPhysicsSuite::Thompson,
            reanalysis_cycle_utc: END.into(),
            ..config()
        };
        let out = Path::new("archive");
        assert_eq!(
            build_radar_da_args(&cfg, out, false),
            [
                "-m",
                "tools.da_nowcast",
                "run",
                "--site",
                "KOUN",
                "--window-end",
                END,
                "--source",
                "gfs",
                "--dx-km",
                "0.75",
                "--members",
                "12",
                "--free-legs",
                "4",
                "--physics-profile",
                cfg.physics.profile_id(),
                "--out",
                "archive",
                "--discover-sites",
                "--dealias",
                "--no-verify",
            ]
        );
        cfg.rda_multi_radar = false;
        cfg.rda_dealias = false;
        let args = build_radar_da_args(&cfg, out, false);
        assert!(
            !args
                .iter()
                .any(|arg| arg == "--discover-sites" || arg == "--dealias")
        );
    }

    fn python() -> Option<PathBuf> {
        let candidates = env::var_os("GPUWM_PYTHON")
            .map(PathBuf::from)
            .into_iter()
            .chain([PathBuf::from("python"), PathBuf::from("python3")]);
        candidates.into_iter().find(|exe| {
            Command::new(exe)
                .arg("--version")
                .output()
                .is_ok_and(|result| result.status.success())
        })
    }

    #[test]
    fn checkout_parsers_accept_generated_arguments() {
        // The standalone Rust crate can also be built without an ArWen checkout.
        let root = env::var_os("ARWEN_ROOT")
            .map(PathBuf::from)
            .or_else(|| env::home_dir().map(|home| home.join("arwen-public")));
        let Some(root) = root.filter(|p| p.join("tools/da_nowcast_auto.py").is_file()) else {
            return;
        };
        let python = python().expect("Python for ArWen parser tests");
        let cfg = ArwenRunConfig {
            reanalysis_cycle_utc: END.into(),
            ..config()
        };
        for live in [true, false] {
            let args = build_radar_da_args(&cfg, Path::new("case dir"), live);
            let result = Command::new(&python).current_dir(&root)
                .args(["-B", "-c", "import importlib, sys; importlib.import_module(sys.argv[1]).build_parser().parse_args(sys.argv[2:])"])
                .args(&args[1..]).output().unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }

    #[test]
    fn daemon_reports_completed_cycles_and_actual_legs() {
        let case = Case::new("auto");
        case.write(
            "auto-status.json",
            r#"{"state":"starting","members":10,"free_legs":6,"last_cycle":null}"#,
        );
        let progress = parse_radar_da_status_dir(&case.0).unwrap();
        assert_eq!((progress.members_done, progress.free_leg), (0, 0));
        case.write(
            "auto-status.json",
            r#"{
            "state":"catching-up","cycles_completed":19,"members":10,"free_legs":6,
            "last_cycle":{"index":1,"valid":"2026-05-18T23:45:00Z","free_legs":0},
            "verdict":"KOUN: catching up"
        }"#,
        );
        let progress = parse_radar_da_status_dir(&case.0).unwrap();
        assert_eq!(
            progress,
            RadarDaProgress {
                stage: "catching-up".into(),
                cycle: 19,
                members: 10,
                members_done: 10,
                last_obs_utc: Some(END.into()),
                free_leg: 0,
                message: "KOUN: catching up".into(),
            }
        );
    }

    #[test]
    fn receipts_and_notices_survive_partial_writes() {
        let case = Case::new("json");
        case.write("auto-status.json", r#"{"state":"wait"#);
        case.write("status.json", "null");
        assert_eq!(parse_radar_da_status_dir(&case.0), None);
        case.write(
            "epochs/epoch0002/view/auto-notice.json",
            r#"{"level":"warn","headline":"Radar late","detail":"waiting"}"#,
        );
        assert_eq!(
            parse_radar_da_status_dir(&case.0).unwrap().message,
            "Radar late: waiting"
        );
        case.write(
            "auto-notice.json",
            r#"{"level":"info","headline":"Restarted"}"#,
        );
        assert_eq!(parse_radar_da_status_dir(&case.0).unwrap().stage, "info");
        case.write(
            "receipt.json",
            r#"{"partial":true,"plan":{"cycles":6,"free_legs":4}}"#,
        );
        let p = parse_radar_da_status_dir(&case.0).unwrap();
        assert_eq!((p.stage.as_str(), p.cycle, p.free_leg), ("partial", 0, 0));
        case.write(
            "nowcast-receipt.json",
            r#"{
            "members":12,"plan":{"cycles":6,"free_legs":4,"window_end":"2026-05-18T23:45:00Z"},
            "verification":{"state":"complete","verdict":"4 frames graded"}
        }"#,
        );
        let p = parse_radar_da_status_dir(&case.0).unwrap();
        assert_eq!((p.cycle, p.members_done, p.free_leg), (6, 12, 4));
        assert_eq!(p.last_obs_utc.as_deref(), Some(END));
        assert_eq!(p.message, "4 frames graded");
        case.write("status.json", r#"{"stage":"solve","cycle":3,"members":12,"members_done":7,"free_leg":1,"message":"working"}"#);
        let p = parse_radar_da_status_dir(&case.0).unwrap();
        assert_eq!(
            (p.stage.as_str(), p.cycle, p.members_done, p.free_leg),
            ("solve", 3, 7, 1)
        );
    }

    #[test]
    fn scans_nested_history_once_with_a_depth_limit() {
        let case = Case::new("wrfout");
        let mut seen = HashSet::new();
        let mut expected = [
            "run/wrfout/wrfout_d01_2026-05-18_23_45_00",
            "epochs/epoch0001/cycles/cycle0000/free/member_000/wrfout_d01_1",
            "free/control/wrfout_d02_1.nc",
            "ensemble_mean/wrfout_d01_2",
            "wrfout_d01_0",
        ]
        .map(|file| case.write(file, "data"));
        expected.sort();
        for name in [
            "a/b/c/d/e/f/g/wrfout_d01_deep",
            "wrfout_d01_1.part",
            "wrfout_d01_1.tmp",
            "wrfout_d01_1.json",
            "obs.nc",
            "wrfinput_d01",
        ] {
            case.write(name, "data");
        }
        case.write("wrfout_d01_pending", "");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&case.0, case.0.join("loop")).unwrap();
        assert_eq!(scan_radar_da_wrfouts(&case.0, &mut seen), expected);
        assert!(scan_radar_da_wrfouts(&case.0, &mut seen).is_empty());
        let new = case.write("wrfout_d01_pending", "ready");
        assert_eq!(scan_radar_da_wrfouts(&case.0, &mut seen), [new]);
    }

    #[test]
    fn refuses_missing_environment_or_tools() {
        let case = Case::new("missing");
        let mut env = ArwenEnvironment::default();
        assert!(spawn_radar_da_run(&env, &config(), &case.0).is_err());
        env.available = true;
        env.arwen_repo = Some(case.0.clone());
        env.python_exe = Some("python".into());
        case.write("tools/da_nowcast.py", "");
        let err = spawn_radar_da_run(&env, &config(), &case.0).err().unwrap();
        assert!(err.contains("da_nowcast_auto.py"));
        assert!(!case.0.join(".radar-da").exists());
    }

    #[test]
    fn supervised_python_receives_arguments_environment_and_logs() {
        let Some(python) = python() else { return };
        let case = Case::new("supervised case");
        case.write("tools/__init__.py", "");
        let fixture = r#"
import json, os, sys
print(json.dumps([__spec__.name, sys.argv[1:], os.environ['PYTHONPATH'].split(os.pathsep)[0],
                  os.environ['GPUWM_WRFOUT_WRITER'], os.environ['PYTHONUNBUFFERED']]))
print('stderr captured', file=sys.stderr)
"#;
        case.write("tools/da_nowcast.py", fixture);
        case.write("tools/da_nowcast_auto.py", fixture);
        let env = ArwenEnvironment {
            available: true,
            python_exe: Some(python),
            arwen_repo: Some(case.0.clone()),
            ..Default::default()
        };
        for (index, cycle) in ["latest", " ", END].iter().enumerate() {
            let out = case.0.join(format!("output {index}"));
            let cfg = ArwenRunConfig {
                reanalysis_cycle_utc: cycle.to_string(),
                geog_root: case
                    .0
                    .join("Radar's & %PATH% !dátá!")
                    .to_string_lossy()
                    .into_owned(),
                ..config()
            };
            let mut run = spawn_radar_da_run(&env, &cfg, &out).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            let status = loop {
                if let Some(status) = run.try_wait().unwrap() {
                    break status;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            };
            let stderr = fs::read_to_string(&run.stderr_log).unwrap();
            assert!(
                status.success() && stderr.contains("stderr captured"),
                "{stderr}"
            );
            let stdout = fs::read_to_string(&run.stdout_log).unwrap();
            let actual: Value = serde_json::from_str(&stdout).unwrap();
            let args = build_radar_da_args(&cfg, &out, *cycle != END);
            assert_eq!(
                actual,
                serde_json::json!([args[1], args[2..], case.0, "rust", "1"])
            );
        }
    }
}
