//! First-run checks and cancellable ArWen installation. Call these on a worker thread.
use crate::bridge::{ArwenEnvironment, detect_arwen_environment};
use rs_core::ArwenBootstrapStatus;
use std::env;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArwenInstallTask {
    InstallGpuwmAndSetup,
    RunGpuwmSetupOnly,
    FetchWpsGeog { target_dir: Option<PathBuf> },
}

fn quiet_command(exe: impl AsRef<Path>) -> Command {
    let mut cmd = Command::new(exe.as_ref());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.stdin(Stdio::null())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("GIT_OPTIONAL_LOCKS", "0");
    cmd
}

// Keep the leader unreaped while reading. Cancellation can then address the
// entire tree even if a subprocess has inherited the output pipe.
struct Running {
    child: Child,
    reaped: bool,
}

impl Drop for Running {
    fn drop(&mut self) {
        if self.reaped {
            return;
        }
        let child = &mut self.child;
        #[cfg(windows)]
        if let Some(root) = env::var_os("SystemRoot") {
            let _ = quiet_command(Path::new(&root).join("System32/taskkill.exe"))
                .args(["/T", "/F", "/PID", &child.id().to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        #[cfg(unix)]
        let _ = quiet_command("/bin/kill")
            .args(["-KILL", "--", &format!("-{}", child.id())])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = child.kill();
        let _ = child.wait();
    }
}

const POLL: Duration = Duration::from_millis(25);

fn run_command(
    mut cmd: Command,
    cancel: &AtomicBool,
    deadline: Option<Instant>,
    mut report: impl FnMut(&str),
) -> io::Result<ExitStatus> {
    let check = || {
        if cancel.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
        }
        if deadline.is_some_and(|end| Instant::now() >= end) {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    };
    check()?;
    // One pipe preserves ordering between stdout and stderr. Drop the
    // parent's write handles immediately, or EOF will never arrive.
    let (reader, writer) = io::pipe()?;
    cmd.stdout(writer.try_clone()?).stderr(writer);
    let mut run = Running {
        child: cmd.spawn()?,
        reaped: false,
    };
    drop(cmd);
    let (tx, rx) = mpsc::sync_channel(128);
    thread::Builder::new()
        .name("arwen-output".into())
        .spawn(move || {
            for line in BufReader::new(reader).split(b'\n') {
                if tx.send(line).is_err() {
                    break;
                }
            }
        })?;
    loop {
        check()?;
        match rx.recv_timeout(POLL) {
            Ok(bytes) => {
                let bytes = bytes?;
                for line in String::from_utf8_lossy(&bytes).split('\r') {
                    if !line.is_empty() {
                        report(line);
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    loop {
        check()?;
        if let Some(status) = run.child.try_wait()? {
            run.reaped = true;
            return Ok(status);
        }
        thread::sleep(POLL);
    }
}

// Include process creation and cleanup in the caller's deadline. In
// particular, Windows can block starting an executable on a network PATH.
fn capture(cmd: Command, end: Instant) -> io::Result<(ExitStatus, String)> {
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name("arwen-diagnostic".into())
        .spawn(move || {
            let mut output = String::new();
            let result = run_command(cmd, &AtomicBool::new(false), Some(end), |line| {
                output.push_str(line);
                output.push('\n');
            });
            let _ = tx.send(result.map(|status| (status, output)));
        })?;
    rx.recv_timeout(end.saturating_duration_since(Instant::now()))
        .map_err(|_| io::Error::from(io::ErrorKind::TimedOut))?
}

fn cuda_major_from(text: &str) -> Option<u32> {
    text.lines().find_map(|line| {
        let (_, version) = line
            .split_once("CUDA Version:")
            .or_else(|| line.split_once("CUDA UMD Version:"))?;
        let (major, minor) = version.trim_start().split_once('.')?;
        if !minor.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        major.parse().ok()
    })
}

/// Driver-supported CUDA major, or zero when nvidia-smi is unavailable.
pub fn detect_cuda_major() -> u32 {
    capture(
        quiet_command("nvidia-smi"),
        Instant::now() + Duration::from_secs(2),
    )
    .ok()
    .filter(|(exit, _)| exit.success())
    .and_then(|(_, text)| cuda_major_from(&text))
    .unwrap_or(0)
}

fn env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn geog_indexed(root: &Path) -> bool {
    root.is_dir()
        && (root.join("geo_em").is_file()
            || root.read_dir().is_ok_and(|entries| {
                entries.flatten().any(|e| {
                    let path = e.path();
                    (e.file_name().to_string_lossy().starts_with("geo_em.") && path.is_file())
                        || path.join("index").is_file()
                })
            }))
}

/// Search in precedence order. An empty directory from an interrupted
/// download must not hide a usable tree later in the search.
pub fn find_wps_geog(custom_hint: &str) -> Option<PathBuf> {
    let hint = custom_hint.trim().trim_matches('"');
    let mut roots = Vec::new();
    if !hint.is_empty() {
        roots.push(PathBuf::from(hint));
    }
    roots.extend(env_path("GPUWM_GEOG_ROOT"));
    roots.extend(env_path("GPUWM_CASE_DATA_ROOT").map(|p| p.join("WPS_GEOG")));
    if let Some(home) = env::home_dir() {
        for sub in ["Downloads/WPS_GEOG", ".gpuwm/WPS_GEOG", "WPS_GEOG"] {
            roots.push(home.join(sub));
        }
        // gpuwm fetch-geog's default on Linux follows XDG.
        #[cfg(unix)]
        roots.push(
            env_path("XDG_DATA_HOME")
                .filter(|p| p.is_absolute())
                .unwrap_or_else(|| home.join(".local/share"))
                .join("gpuwm/WPS_GEOG"),
        );
    }
    #[cfg(windows)]
    roots.push(PathBuf::from(r"C:\WPS_GEOG"));
    roots.into_iter().find(|p| geog_indexed(p))
}

fn python_in(dir: &Path) -> Option<PathBuf> {
    ["python", "python3"]
        .into_iter()
        .map(|name| dir.join(format!("{name}{}", env::consts::EXE_SUFFIX)))
        .find(|p| p.is_file())
}

// The bridge returns just the successful launcher, and neither launcher
// on a fresh install. Prefer the interpreter that owns a discovered CLI.
fn python_for(runtime: &ArwenEnvironment, hint: &str) -> Option<PathBuf> {
    if let Some(py) = &runtime.python_exe {
        return Some(py.clone());
    }
    if let Some(dir) = runtime.gpuwm_cli.as_deref().and_then(Path::parent)
        && let Some(py) = python_in(dir).or_else(|| {
            if dir.ends_with("Scripts") {
                python_in(dir.parent()?)
            } else {
                None
            }
        })
    {
        return Some(py);
    }
    let hint = Path::new(hint.trim().trim_matches('"'));
    if hint.is_dir() {
        for sub in [
            "",
            ".venv/Scripts",
            ".venv/bin",
            "Scripts",
            "bin",
            "venv/Scripts",
            "venv/bin",
        ] {
            if let Some(py) = python_in(&hint.join(sub)) {
                return Some(py);
            }
        }
    } else if hint.is_file()
        && !hint
            .file_stem()
            .is_some_and(|s| s.eq_ignore_ascii_case("gpuwm"))
    {
        return Some(hint.to_owned());
    }
    env_path("GPUWM_PYTHON")
        .filter(|p| p.is_file())
        .or_else(|| {
            env::split_paths(&env::var_os("PATH").unwrap_or_default())
                .filter(|d| d.is_absolute() && !d.ends_with("WindowsApps"))
                .find_map(|dir| python_in(&dir))
        })
}

fn gpuwm_command(runtime: &ArwenEnvironment, action: &str) -> Result<Command, String> {
    let cmd = if let Some(cli) = &runtime.gpuwm_cli {
        let mut cmd = quiet_command(cli);
        cmd.arg(action);
        cmd
    } else {
        let py = python_for(runtime, "").ok_or("Python was not found")?;
        let mut cmd = quiet_command(py);
        cmd.args(["-m", "gpuwm.cli", action]);
        cmd
    };
    with_repo(cmd, runtime)
}

fn with_repo(mut cmd: Command, runtime: &ArwenEnvironment) -> Result<Command, String> {
    if let Some(repo) = &runtime.arwen_repo {
        let existing = env::var_os("PYTHONPATH").unwrap_or_default();
        let paths = std::iter::once(repo.clone())
            .chain(env::split_paths(&existing).filter(|p| !p.as_os_str().is_empty()));
        cmd.env(
            "PYTHONPATH",
            env::join_paths(paths).map_err(|e| e.to_string())?,
        );
    }
    Ok(cmd)
}

fn package(major: u32) -> &'static str {
    if major >= 13 {
        "gpuwm[all-cu13]>=3.1.5"
    } else {
        "gpuwm[all-cu12]>=3.1.5"
    }
}

// Doctor folds adjacent checks with identical outcomes. A later "ok
// bridges (2)" must never erase a failure in an earlier group.
fn parse_doctor(text: &str, status: &mut ArwenBootstrapStatus) -> bool {
    let mut bridges = None;
    let mut reported_geog = None;
    let mut tables = [false; 3];
    let mut seen = false;
    for line in text.lines() {
        let Some((label, rest)) = line.trim().split_once(char::is_whitespace) else {
            continue;
        };
        let (name, detail) = rest.trim().split_once(':').unwrap_or((rest, ""));
        let name = name.split("  ->").next().unwrap_or_default().trim();
        if name == "GPUWM_CASE_DATA_ROOT" {
            reported_geog = match label {
                "present" => Some(Path::new(detail.trim()).join("WPS_GEOG")),
                "info" => detail
                    .split_once("geog_root defaults to ")
                    .map(|(_, p)| PathBuf::from(p.trim())),
                _ => None,
            };
            continue;
        }
        let ok = match label {
            "ok" => true,
            "MISSING" | "UNTESTED" | "present" => false,
            _ => continue,
        };
        match name {
            "python" => {
                status.python_ok = ok;
                if !detail.trim().is_empty() {
                    status.python_info = format!("Python {}", detail.trim());
                }
            }
            "cupy (GPU runtime)" | "cupy" => status.cupy_ok = ok,
            "thompson tables" => tables[0] = ok,
            "p3 table" => tables[1] = ok,
            "noah tables" => tables[2] = ok,
            "WPS_GEOG" => {
                if ok && status.geog_path.is_empty() {
                    let path = detail
                        .split_once(" carries all ")
                        .map(|(p, _)| PathBuf::from(p.trim()))
                        .or_else(|| reported_geog.take());
                    if let Some(path) = path {
                        status.geog_path = path.display().to_string();
                    }
                }
                // A nonstandard custom directory is outside doctor's
                // CASE_DATA_ROOT/WPS_GEOG search. Preserve its local check.
                if status.geog_path.is_empty() || Path::new(&status.geog_path).ends_with("WPS_GEOG")
                {
                    status.geog_ok = ok;
                }
            }
            s if s == "bridges" || s.starts_with("bridges (") || s.starts_with("bridge ") => {
                bridges = Some(bridges.unwrap_or(true) && ok);
            }
            _ => continue,
        }
        seen = true;
    }
    status.bridges_ok = bridges == Some(true);
    status.tables_ok = tables.into_iter().all(|ok| ok);
    seen
}

fn doctor_output(runtime: &ArwenEnvironment, geog: &str) -> Result<(ExitStatus, String), String> {
    // A cold CuPy import plus the solver and package checks can take over
    // six seconds on Windows, especially while initial volumes decode.
    let deadline = Instant::now() + Duration::from_secs(30);
    let run = |mut cmd: Command| {
        cmd.env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .env(
                "GPUWM_DOCTOR_STATE",
                if cfg!(windows) { "NUL" } else { "/dev/null" },
            );
        if !geog.is_empty() {
            let path = Path::new(geog);
            cmd.env("GPUWM_GEOG_ROOT", path);
            if path.ends_with("WPS_GEOG")
                && let Some(parent) = path.parent()
            {
                cmd.env(
                    "GPUWM_CASE_DATA_ROOT",
                    if parent.as_os_str().is_empty() {
                        Path::new(".")
                    } else {
                        parent
                    },
                );
            }
        }
        capture(cmd, deadline).map_err(|e| format!("gpuwm doctor: {e}"))
    };
    if let Some(py) = &runtime.python_exe {
        // Skip heavy CLI imports and unrelated route checks. Older releases
        // import this module silently, so fall back within the same deadline.
        let mut cmd = quiet_command(py);
        // 3.1.5 folds successful bridge and table checks in the short report.
        cmd.args(["-m", "gpuwm.doctor", "--source", "hrrr", "--explain"]);
        let result = run(with_repo(cmd, runtime)?)?;
        if result
            .1
            .lines()
            .any(|line| line == "gpuwm doctor" || line == "gpuwm doctor: runtime estate")
        {
            return Ok(result);
        }
    }
    let mut cmd = gpuwm_command(runtime, "doctor")?;
    cmd.arg("--explain");
    run(cmd)
}

fn doctor(runtime: &ArwenEnvironment, status: &mut ArwenBootstrapStatus) -> Result<(), String> {
    let (exit, output) = doctor_output(runtime, &status.geog_path)?;
    // Exit 1 is a valid report with blocking gaps. Retain every finding.
    if !parse_doctor(&output, status) {
        status.gpuwm_ok = false;
        return Err(format!(
            "gpuwm doctor ({exit}): {}",
            output.lines().last().unwrap_or("no findings")
        ));
    }
    if !exit.success() {
        return Err(output
            .lines()
            .rev()
            .find(|s| s.starts_with("gpuwm doctor:") && s.contains("gap"))
            .map(str::to_owned)
            .unwrap_or_else(|| format!("gpuwm doctor: {exit}")));
    }
    Ok(())
}

/// Probe without installing or downloading anything.
pub fn probe_arwen_bootstrap(
    custom_python_or_dir: &str,
    custom_geog_root: &str,
) -> ArwenBootstrapStatus {
    let runtime = detect_arwen_environment(custom_python_or_dir);
    let cuda_major = detect_cuda_major();
    let geog = find_wps_geog(custom_geog_root);
    let mut status = ArwenBootstrapStatus {
        probed: true,
        cuda_major,
        gpuwm_ok: runtime.available,
        gpuwm_info: runtime.summary.clone(),
        python_ok: runtime.available,
        geog_ok: geog.is_some(),
        geog_path: geog.map(|p| p.display().to_string()).unwrap_or_default(),
        recommended_pip_cmd: format!(
            "python -m pip install --upgrade \"{}\" && gpuwm setup",
            package(cuda_major)
        ),
        ..Default::default()
    };
    if let Some(py) = python_for(&runtime, custom_python_or_dir) {
        status.python_info = py.display().to_string();
        if !runtime.available {
            let mut cmd = quiet_command(&py);
            cmd.arg("--version");
            if let Ok((exit, version)) = capture(cmd, Instant::now() + Duration::from_secs(2)) {
                status.python_ok = exit.success() && version.trim().starts_with("Python 3.");
                status.python_info = format!("{} ({})", version.trim(), py.display());
            }
        }
    } else {
        status.python_info = if runtime.available {
            "Python via gpuwm"
        } else {
            "Python was not found"
        }
        .into();
    }
    if runtime.available {
        status.last_error = doctor(&runtime, &mut status).err();
    }
    status
}

// Check the closest existing ancestor too: a new download directory may
// be reached through a junction or symlink into a checkout.
fn check_destination(path: &Path, runtime: &ArwenEnvironment) -> Result<(), String> {
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    let repo = runtime
        .arwen_repo
        .as_ref()
        .and_then(|p| p.canonicalize().ok());
    let protected = |p: &Path| {
        p.components()
            .any(|c| c.as_os_str().eq_ignore_ascii_case("arwen-public"))
            || repo.as_ref().is_some_and(|root| p.starts_with(root))
    };
    let ancestor = path
        .ancestors()
        .find(|p| p.exists())
        .ok_or_else(|| format!("Cannot resolve {}", path.display()))?;
    if protected(&path) || protected(&ancestor.canonicalize().map_err(|e| e.to_string())?) {
        return Err(format!(
            "Refusing to install into an ArWen checkout ({})",
            path.display()
        ));
    }
    Ok(())
}

/// Keep the selected interpreter even when it does not have gpuwm installed yet.
pub fn install_environment(hint: &str) -> ArwenEnvironment {
    let mut runtime = detect_arwen_environment(hint);
    if !runtime.available {
        runtime.python_exe = python_for(&runtime, hint);
    }
    runtime
}

fn install_commands(
    task: ArwenInstallTask,
    runtime: &ArwenEnvironment,
    major: u32,
) -> Result<Vec<(&'static str, Command)>, String> {
    match task {
        ArwenInstallTask::InstallGpuwmAndSetup => {
            let py = python_for(runtime, "").ok_or("Python was not found")?;
            check_destination(&py, runtime)?;
            let mut pip = quiet_command(&py);
            pip.args(["-m", "pip", "install", "--upgrade", package(major)]);
            // Use the same interpreter even if the newly installed console
            // script isn't on PATH. Don't shadow the wheel with a checkout.
            let mut setup = quiet_command(py);
            setup.args(["-m", "gpuwm.cli", "setup"]);
            for cmd in [&mut pip, &mut setup] {
                cmd.env_remove("PYTHONPATH");
            }
            for key in [
                "PIP_TARGET",
                "PIP_PREFIX",
                "PYTHONUSERBASE",
                "PIP_CACHE_DIR",
            ] {
                if let Some(path) = env_path(key) {
                    check_destination(&path, runtime)?;
                }
            }
            Ok(vec![("pip install", pip), ("gpuwm setup", setup)])
        }
        ArwenInstallTask::RunGpuwmSetupOnly => {
            Ok(vec![("gpuwm setup", gpuwm_command(runtime, "setup")?)])
        }
        ArwenInstallTask::FetchWpsGeog { target_dir } => {
            let mut cmd = gpuwm_command(runtime, "fetch-geog")?;
            if let Some(target) = target_dir.or_else(|| env_path("GPUWM_GEOG_ROOT")) {
                check_destination(&target, runtime)?;
                cmd.arg("--root").arg(target);
            } else if let Some(root) = env_path("GPUWM_CASE_DATA_ROOT") {
                check_destination(&root.join("WPS_GEOG"), runtime)?;
            }
            Ok(vec![("gpuwm fetch-geog", cmd)])
        }
    }
}

/// Run one user-selected task. Progress is stage-based; only successful
/// completion emits 1.0. Static geography is a separate, opt-in download.
pub fn run_install_task<F>(
    task: ArwenInstallTask,
    env: &ArwenEnvironment,
    cuda_major: u32,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<String, String>
where
    F: FnMut(&str, f32),
{
    if cancel.load(Ordering::Relaxed) {
        return Err("Installation cancelled".into());
    }
    if !matches!(task, ArwenInstallTask::FetchWpsGeog { .. })
        && let Some(dir) = env_path("GPUWM_THOMPSON_TABLE_ROOT")
    {
        check_destination(&dir, env)?;
    }
    run_steps(
        install_commands(task, env, cuda_major)?,
        cancel,
        on_progress,
    )
}

fn run_steps(
    steps: Vec<(&str, Command)>,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(&str, f32),
) -> Result<String, String> {
    let count = steps.len() as f32;
    for (index, (stage, mut cmd)) in steps.into_iter().enumerate() {
        let mut fraction = 0.0_f32;
        let mut last = String::new();
        let mut datasets = 0;
        let mut staged = 0;
        on_progress(stage, index as f32 / count);
        cmd.env("PIP_NO_INPUT", "1");
        let exit = run_command(cmd, cancel, None, |line| {
            let line = line.trim_end();
            let milestone = match line.trim_start() {
                s if s.starts_with("Installing collected packages:") => 0.75,
                "ok      bridges" => 0.4,
                "ok      tables" => 0.8,
                s if s.starts_with("fetch-geog: ") && s.contains("need staging") => {
                    datasets = s
                        .split_whitespace()
                        .nth(1)
                        .and_then(|n| n.parse::<u32>().ok())
                        .unwrap_or(0);
                    0.05
                }
                s if datasets > 0 && s.contains(": staged ") => {
                    staged += 1;
                    0.05 + 0.9 * staged as f32 / datasets as f32
                }
                _ => 0.0,
            };
            fraction = fraction.max(milestone.min(0.95));
            on_progress(line, (index as f32 + fraction) / count);
            line.clone_into(&mut last);
        })
        .map_err(|e| format!("{stage}: {e}"))?;
        if !exit.success() {
            return Err(format!("{stage} failed ({exit}): {last}"));
        }
    }
    let message = "ArWen installation task complete";
    on_progress(message, 1.0);
    Ok(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn cuda_headers_and_extras() {
        for (header, expected) in [
            (
                "| NVIDIA-SMI 555.1   Driver Version: 555.1   CUDA Version: 12.5 |",
                Some(12),
            ),
            (
                "header\r\n| KMD Version: 610.88    CUDA UMD Version: 13.3 |",
                Some(13),
            ),
            ("CUDA Version:  11.8", Some(11)),
            ("CUDA Version: N/A", None),
            ("CUDA Version: 12.x", None),
            ("Driver Version: 580.2", None),
        ] {
            assert_eq!(cuda_major_from(header), expected);
        }
        assert_eq!(package(0), "gpuwm[all-cu12]>=3.1.5");
        assert_eq!(package(12), "gpuwm[all-cu12]>=3.1.5");
        assert_eq!(package(14), "gpuwm[all-cu13]>=3.1.5");
    }

    // Findings from the 2.6.1 source checkout. Unrelated gaps and the
    // progress messages on stderr are deliberately included.
    const REPORT: &str = r"gpuwm doctor: checking the GPU runtime (cupy wheel, kernel headers, radar-DA solver)...
gpuwm doctor
  ok      python: 3.13.7 (>= 3.11)
  ok      cupy (GPU runtime): cupy 14.0.1, cuBLAS ok
  MISSING rust engines (2)  -> cd tools\rustwx; cargo build --release --locked --offline; cd ..\..
  ok      bridges (5)
  info    staged bridge estate (the bytes the routes resolve vs this release's pins): no pins to compare against
  ok      bridges (2)
  ok      thompson tables: 4 assets byte-validated
  ok      p3 table: v5.4_2momI byte-validated
  ok      noah tables: VEGPARM/SOILPARM/GENPARM/LANDUSE parsed
  present GPUWM_CASE_DATA_ROOT: C:\Users\drew\Downloads
  MISSING WPS_GEOG: C:\Users\drew\Downloads\WPS_GEOG does not exist  -> gpuwm fetch-geog
gpuwm doctor: 3 gap(s), 0 of them blocking (exit 0) -- 1 degraded, 2 opt-in.";

    #[test]
    fn real_doctor_findings() {
        let mut s = ArwenBootstrapStatus {
            gpuwm_ok: true,
            ..Default::default()
        };
        assert!(parse_doctor(REPORT, &mut s));
        assert!(s.python_ok && s.python_info.contains("3.13.7"));
        assert!(s.cupy_ok && s.bridges_ok && s.tables_ok);
        assert!(!s.geog_ok && !s.ready_for_real_runs());
        let healthy = REPORT
            .replace("MISSING WPS_GEOG", "ok      WPS_GEOG")
            .replace(
                r"C:\Users\drew\Downloads\WPS_GEOG does not exist  -> gpuwm fetch-geog",
                "all 14 WRF datasets indexed",
            );
        assert!(parse_doctor(
            &format!("{healthy}\n  MISSING WPS_GEOG (MPAS static): optional"),
            &mut s
        ));
        assert!(s.ready_for_real_runs());
        assert_eq!(
            Path::new(&s.geog_path),
            Path::new(r"C:\Users\drew\Downloads").join("WPS_GEOG")
        );
    }

    #[test]
    fn partial_doctor_results_are_not_ready() {
        for field in ["thompson tables", "p3 table", "noah tables"] {
            let mut s = ArwenBootstrapStatus::default();
            let partial = REPORT.replace(&format!("ok      {field}"), &format!("MISSING {field}"));
            parse_doctor(&partial, &mut s);
            assert!(!s.tables_ok);
        }
        let mut s = ArwenBootstrapStatus::default();
        assert!(parse_doctor(
            "  present cupy (GPU runtime): cupy 14.0.1, no device
  MISSING bridges (3)  -> gpuwm fetch-bridges
  ok      bridges (2)
  ok      thompson tables: 4 assets byte-validated",
            &mut s
        ));
        assert!(!s.cupy_ok && !s.bridges_ok && !s.tables_ok);
        assert!(!parse_doctor(
            "gpuwm doctor: checking bridges and cupy...",
            &mut s
        ));
    }

    #[test]
    fn wps_geog_requires_a_real_index() {
        let root = env::temp_dir().join(format!("rs-wps-geog-{}", std::process::id()));
        let dataset = root.join("topo_gmted2010_30s");
        let hint = format!(" \"{}\" ", root.display());
        fs::create_dir(&root).unwrap();
        fs::create_dir_all(dataset.join("index")).unwrap();
        assert_ne!(find_wps_geog(&hint).as_ref(), Some(&root));
        fs::remove_dir(dataset.join("index")).unwrap();
        fs::write(dataset.join("index"), b"type=continuous").unwrap();
        assert_eq!(find_wps_geog(&hint).as_ref(), Some(&root));
        fs::rename(&dataset, root.join("alt_landuse")).unwrap();
        assert_eq!(find_wps_geog(&hint).as_ref(), Some(&root));
        fs::remove_file(root.join("alt_landuse/index")).unwrap();
        fs::write(root.join("geo_em"), []).unwrap();
        assert_eq!(find_wps_geog(&hint).as_ref(), Some(&root));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn commands_use_same_interpreter_and_keep_checkout_read_only() {
        use ArwenInstallTask::*;
        let py = env::current_exe().unwrap();
        let repo = env::temp_dir().join("arwen-public");
        let runtime = ArwenEnvironment {
            python_exe: Some(py.clone()),
            arwen_repo: Some(repo.clone()),
            ..Default::default()
        };
        let steps = install_commands(InstallGpuwmAndSetup, &runtime, 13).unwrap();
        assert_eq!(steps.len(), 2);
        assert!(steps.iter().all(|(_, cmd)| cmd.get_program() == py));
        assert!(steps[0].1.get_args().eq([
            "-m",
            "pip",
            "install",
            "--upgrade",
            "gpuwm[all-cu13]>=3.1.5"
        ]));
        assert!(steps[1].1.get_args().eq(["-m", "gpuwm.cli", "setup"]));
        let doctor = gpuwm_command(&runtime, "doctor").unwrap();
        let (_, Some(paths)) = doctor.get_envs().find(|(k, _)| *k == "PYTHONPATH").unwrap() else {
            panic!()
        };
        assert_eq!(env::split_paths(paths).next(), Some(repo.clone()));
        assert!(
            doctor
                .get_envs()
                .any(|(k, v)| k == "PYTHONDONTWRITEBYTECODE" && v == Some("1".as_ref()))
        );
        let fetch = |target_dir| {
            install_commands(
                FetchWpsGeog {
                    target_dir: Some(target_dir),
                },
                &runtime,
                13,
            )
        };
        assert!(fetch(repo.join("data")).is_err());
        let dest = env::temp_dir().join("a path with spaces");
        let steps = fetch(dest.clone()).unwrap();
        let args = steps[0].1.get_args().collect::<Vec<_>>();
        assert!(args.ends_with(&["fetch-geog".as_ref(), "--root".as_ref(), dest.as_os_str()]));
    }

    fn helper(mode: &str) -> Command {
        let mut cmd = quiet_command(env::current_exe().unwrap());
        cmd.args(["--exact", "bootstrap::tests::process_helper", "--nocapture"])
            .env("RS_BOOTSTRAP_HELPER", mode);
        cmd
    }

    #[test]
    fn process_helper() {
        let Ok(mode) = env::var("RS_BOOTSTRAP_HELPER") else {
            let (exit, output) =
                capture(helper("stream"), Instant::now() + Duration::from_secs(5)).unwrap();
            assert!(exit.success());
            assert!(output.contains("ok      bridges") && output.contains("ok      tables"));
            return;
        };
        match mode.as_str() {
            "stream" => {
                println!("  ok      bridges");
                eprintln!("  ok      tables");
            }
            "fail" => std::process::exit(7),
            "tree" => {
                // Inherit the process group like a worker forked by pip.
                Command::new(env::current_exe().unwrap())
                    .args(["--exact", "bootstrap::tests::process_helper", "--nocapture"])
                    .env("RS_BOOTSTRAP_HELPER", "worker")
                    .status()
                    .unwrap();
            }
            "worker" => {
                let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                println!("worker={}", socket.local_addr().unwrap());
                thread::sleep(Duration::from_secs(10));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn live_output_and_progress_stop_on_failure() {
        let cancel = AtomicBool::new(false);
        let mut updates = Vec::new();
        let steps = vec![("gpuwm setup", helper("stream"))];
        run_steps(steps, &cancel, |s, f| updates.push((s.to_owned(), f))).unwrap();
        assert_eq!(updates.first().unwrap().1, 0.);
        assert!(
            updates
                .iter()
                .any(|(s, f)| s.contains("bridges") && *f > 0.)
        );
        assert!(updates.iter().any(|(s, f)| s.contains("tables") && *f < 1.));
        assert!(updates.windows(2).all(|w| w[0].1 <= w[1].1));
        assert_eq!(updates.last().unwrap().1, 1.);
        let steps = vec![
            ("pip install", helper("fail")),
            ("gpuwm setup", helper("stream")),
        ];
        let err = run_steps(steps, &cancel, |s, f| {
            assert_ne!(s, "gpuwm setup");
            assert!(f < 1.);
        })
        .unwrap_err();
        assert!(err.contains("pip install") && err.contains('7'));
    }

    #[test]
    fn cancellation_reaches_workers_and_timeout_is_bounded() {
        let cancel = AtomicBool::new(false);
        let mut worker = None;
        let start = Instant::now();
        let result = run_command(
            helper("tree"),
            &cancel,
            Some(start + Duration::from_secs(5)),
            |line| {
                if let Some((_, addr)) = line.split_once("worker=") {
                    worker = Some(addr.parse::<std::net::SocketAddr>().unwrap());
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
        let addr = worker.unwrap();
        while std::net::TcpListener::bind(addr).is_err() {
            assert!(start.elapsed() < Duration::from_secs(5));
            thread::sleep(POLL);
        }
        assert!(
            run_install_task(
                ArwenInstallTask::RunGpuwmSetupOnly,
                &ArwenEnvironment::default(),
                0,
                &cancel,
                |_, _| panic!("started a cancelled task")
            )
            .is_err()
        );
        let start = Instant::now();
        assert_eq!(
            capture(helper("worker"), start + Duration::from_secs(1))
                .unwrap_err()
                .kind(),
            io::ErrorKind::TimedOut
        );
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn local_bootstrap_smoke() {
        let status = probe_arwen_bootstrap("", "");
        eprintln!("{status:#?}");
        assert!(status.probed);
        assert!(!status.python_info.is_empty() && !status.gpuwm_info.is_empty());
        let extra = if status.cuda_major >= 13 {
            "cu13"
        } else {
            "cu12"
        };
        assert_eq!(
            status.recommended_pip_cmd,
            format!("python -m pip install --upgrade \"gpuwm[all-{extra}]>=3.1.5\" && gpuwm setup")
        );
        if !status.geog_path.is_empty() {
            assert!(geog_indexed(Path::new(&status.geog_path)));
        }
    }
}
