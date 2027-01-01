//! Discovery and supervision for gpuwm's machine interface (run-plan v1).
use crate::tile_plan::{render_experiment, standard_parallels};
use crate::wrfout_reader::scan_new_model_outputs;
use rs_core::ArwenRunConfig;
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct ArwenEnvironment {
    pub available: bool,
    pub python_exe: Option<PathBuf>,
    pub gpuwm_cli: Option<PathBuf>,
    pub arwen_repo: Option<PathBuf>,
    pub summary: String,
}

pub(crate) fn quiet_command(exe: &Path) -> Command {
    let mut cmd = Command::new(exe);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd.stdin(Stdio::null());
    cmd
}

pub(crate) fn python_path(cmd: &mut Command, repo: Option<&Path>) {
    if Path::new(cmd.get_program()).starts_with(managed_arwen_venv_dir()) {
        isolate_python(cmd);
    }
    if let Some(repo) = repo {
        let existing = env::var_os("PYTHONPATH").unwrap_or_default();
        let paths = std::iter::once(repo.to_owned())
            .chain(env::split_paths(&existing).filter(|p| !p.as_os_str().is_empty()));
        if let Ok(value) = env::join_paths(paths) {
            cmd.env("PYTHONPATH", value);
        }
    }
}

fn probe(path: &Path, cli: bool, repo: Option<&Path>, deadline: Instant) -> bool {
    if Instant::now() >= deadline {
        return false;
    }
    let mut cmd = quiet_command(path);
    if cli {
        cmd.arg("--help");
    } else {
        cmd.args(["-B", "-c", "import gpuwm"]);
    }
    python_path(&mut cmd, repo);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1");
    let Ok(mut child) = cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn() else {
        return false;
    };
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    false
}

fn executable(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{}", env::consts::EXE_SUFFIX))
}

/// Per-user wheel environment. Keep venv symlinks intact on Unix.
pub fn managed_arwen_venv_dir() -> PathBuf {
    #[cfg(windows)]
    let (key, fallback) = ("LOCALAPPDATA", "AppData/Local");
    #[cfg(not(windows))]
    let (key, fallback) = ("XDG_DATA_HOME", ".local/share");
    env::var_os(key)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| env::home_dir().map(|home| home.join(fallback)))
        .unwrap_or_else(env::temp_dir)
        .join("VibeRadarIO/arwen-venv")
}

pub(crate) fn managed_bin() -> PathBuf {
    managed_arwen_venv_dir().join(if cfg!(windows) { "Scripts" } else { "bin" })
}

pub(crate) fn isolate_python(cmd: &mut Command) {
    for key in ["PYTHONPATH", "PYTHONHOME", "ARWEN_ROOT", "GPUWM_PYTHON"] {
        cmd.env_remove(key);
    }
    cmd.env("PYTHONNOUSERSITE", "1").env("PYTHONSAFEPATH", "1");
    let path = env::var_os("PATH").unwrap_or_default();
    if let Ok(path) = env::join_paths(std::iter::once(managed_bin()).chain(env::split_paths(&path)))
    {
        cmd.env("PATH", path);
    }
}

fn launchers(dir: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    ["gpuwm", "python", "python3"]
        .into_iter()
        .map(|name| executable(dir, name))
}

fn discover(hint: &str, deadline: Instant) -> ArwenEnvironment {
    let mut checked = HashSet::new();
    let mut try_launcher = |path: &Path, repo: Option<&Path>| {
        if Instant::now() >= deadline || !path.is_file() {
            return None;
        }
        let path = std::path::absolute(path).ok()?;
        let source = repo.map(std::path::absolute).transpose().ok()?;
        let cli = path.file_stem()?.eq_ignore_ascii_case("gpuwm");
        if !checked.insert((path.clone(), source.clone())) || !probe(&path, cli, repo, deadline) {
            return None;
        }
        Some(ArwenEnvironment {
            available: true,
            summary: format!("ArWen gpuwm via {}", path.display()),
            python_exe: (!cli).then(|| path.clone()),
            gpuwm_cli: cli.then_some(path),
            arwen_repo: source,
        })
    };
    let search: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .filter(|d| d.is_absolute() && !d.ends_with("WindowsApps"))
        .collect();
    let system = || {
        ["gpuwm", "python", "python3"]
            .into_iter()
            .flat_map(|name| search.iter().map(move |dir| executable(dir, name)))
    };
    let in_root = |root: &Path| {
        [
            "",
            ".venv/Scripts",
            ".venv/bin",
            "venv/Scripts",
            "venv/bin",
            "Scripts",
            "bin",
        ]
        .into_iter()
        .flat_map(|sub| launchers(&root.join(sub)).collect::<Vec<_>>())
        .collect::<Vec<_>>()
    };
    let hint = Path::new(hint);
    if hint.is_file()
        && let Some(found) = try_launcher(hint, None)
    {
        return found;
    }
    if hint.is_dir() {
        let source = hint.join("gpuwm/cli.py").is_file().then_some(hint);
        let mut candidates = in_root(hint);
        if source.is_some() {
            candidates.extend(system().filter(|p| p.file_stem().is_some_and(|s| s != "gpuwm")));
        }
        if let Some(found) = candidates.iter().find_map(|p| try_launcher(p, source)) {
            return found;
        }
    }
    // Importing with the venv Python is much cheaper than cold-starting the CLI.
    let bin = managed_bin();
    for name in ["python", "python3", "gpuwm"] {
        if let Some(found) = try_launcher(&executable(&bin, name), None) {
            return found;
        }
    }
    let mut roots = Vec::new();
    if let Some(root) = env::var_os("ARWEN_ROOT").filter(|v| !v.is_empty()) {
        roots.push(PathBuf::from(root));
    }
    let explicit = !roots.is_empty();
    if let Some(home) = env::home_dir() {
        roots.extend([home.join("arwen-public"), home.join("arwen")]);
    }
    let repo = roots
        .iter()
        .find(|p| p.join("gpuwm/cli.py").is_file())
        .and_then(|p| std::path::absolute(p).ok());
    let candidates = env::var_os("GPUWM_PYTHON")
        .map(PathBuf::from)
        .into_iter()
        .chain(roots.iter().flat_map(|root| in_root(root)))
        .chain(system());
    for path in candidates {
        if !explicit && let Some(found) = try_launcher(&path, None) {
            return found;
        }
        if let Some(repo) = &repo
            && let Some(found) = try_launcher(&path, Some(repo))
        {
            return found;
        }
        if explicit && let Some(found) = try_launcher(&path, None) {
            return found;
        }
    }
    ArwenEnvironment {
        arwen_repo: repo,
        summary: "No working gpuwm CLI or Python import found within 3 seconds.".into(),
        ..Default::default()
    }
}

/// A shared deadline covers all candidates. Keep filesystem probes and
/// process creation off the caller too (a disconnected PATH share can stall).
pub fn detect_arwen_environment(custom_hint: &str) -> ArwenEnvironment {
    // Leave room for scheduler resolution and reaping on Windows.
    let deadline = Instant::now() + Duration::from_millis(2950);
    let hint = custom_hint.trim().trim_matches('"').to_owned();
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("arwen-probe".into())
        .spawn(move || {
            let _ = tx.send(discover(&hint, deadline - Duration::from_millis(50)));
        });
    rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .unwrap_or_else(|_| ArwenEnvironment {
            summary: "ArWen discovery failed or timed out after 3 seconds.".into(),
            ..Default::default()
        })
}

const CONFIG: &str = "arwen_viberadar.toml";
const WPS: &str = "arwen_viberadar.namelist.wps";
const PLAN: &str = "arwen_viberadar.json";
const SCRIPT: &str = "arwen_viberadar.py";
const LIVE_WRF_SCRIPT: &str = "arwen_viberadar_live_wrf.py";

fn launch_files(cfg: &ArwenRunConfig) -> [(&'static str, String); 3] {
    let config = render_experiment(cfg);
    let (lat, lon) = (cfg.center_lat, cfg.center_lon);
    let (nx, ny, dx) = (cfg.domain_nx, cfg.domain_ny, cfg.dx_m);
    let (lat1, lat2) = standard_parallels(lat);
    let wps = format!(
        r#"&share
 wrf_core = 'ARW',
 max_dom = 1,
 interval_seconds = 3600,
 io_form_geogrid = 2,
/
&geogrid
 parent_id = 1,
 parent_grid_ratio = 1,
 i_parent_start = 1,
 j_parent_start = 1,
 e_we = {},
 e_sn = {},
 geog_data_res = 'default',
 dx = {dx},
 dy = {dx},
 map_proj = 'lambert',
 ref_lat = {lat},
 ref_lon = {lon},
 truelat1 = {lat1},
 truelat2 = {lat2},
 stand_lon = {lon},
/
"#,
        u64::from(nx) + 1,
        u64::from(ny) + 1
    );
    let plan = serde_json::json!({
        "schema":"gpuwm.run-plan.v1", "name":"arwen_viberadar", "route":"prepared",
        "config":{"path":CONFIG}, "output_root":".", "run_options":{"render_products":"none"}
    });
    [(CONFIG, config), (WPS, wps), (PLAN, plan.to_string())]
}

fn script(files: &[(&str, String)], work_dir: &Path) -> String {
    // JSON strings are Python string literals as well. No shell interpolation.
    let dir = serde_json::json!(work_dir.to_string_lossy());
    let contents = files
        .iter()
        .map(|(name, data)| format!("    ({name:?}, {}),\n", serde_json::json!(data)))
        .collect::<String>();
    format!(
        r#"#!/usr/bin/env python3
from pathlib import Path
import os, shutil, sys

root = Path({dir}).resolve()
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)
for name, data in [
{contents}]:
    Path(name).write_bytes(data.encode("utf-8"))
os.environ["GPUWM_WRFOUT_WRITER"] = "rust"
args = ["run-plan", "{PLAN}", *sys.argv[1:]]
python = os.environ.get("GPUWM_PYTHON")
cli = shutil.which("gpuwm")
repo = os.environ.get("ARWEN_ROOT")
if cli and not python and not repo:
    os.execv(cli, [cli, *args])
for source in ([Path(repo)] if repo else [Path.home()/"arwen-public", Path.home()/"arwen"]):
    if (source/"gpuwm"/"cli.py").is_file():
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source.resolve()), os.getenv("PYTHONPATH")]))
        break
python = python or sys.executable
os.execvp(python, [python, "-m", "gpuwm.cli", *args])
"#
    )
}

/// Standalone Python launcher, including the experiment, WPS geometry and
/// run plan. Pass --resolve to check the plan without starting a forecast.
pub fn generate_arwen_launch_script(cfg: &ArwenRunConfig, work_dir: &Path) -> String {
    script(&launch_files(cfg), work_dir)
}

#[derive(Default)]
struct EventTail {
    offset: u64,
    partial: Vec<u8>,
}

impl EventTail {
    fn poll(&mut self, path: &Path) -> io::Result<Vec<String>> {
        let mut file = match File::open(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            result => result?,
        };
        if file.metadata()?.len() < self.offset {
            *self = Self::default();
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut data = Vec::new();
        file.take(1024 * 1024).read_to_end(&mut data)?;
        self.offset += data.len() as u64;
        let mut lines = Vec::new();
        for piece in data.split_inclusive(|b| *b == b'\n') {
            self.partial.extend_from_slice(piece);
            if self.partial.len() > 16 * 1024 * 1024 {
                self.partial.clear();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "oversized events.jsonl line",
                ));
            }
            if piece.ends_with(b"\n") {
                let line = String::from_utf8_lossy(&self.partial);
                let text = line.trim_end_matches(['\r', '\n']);
                if !text.is_empty() {
                    lines.push(text.to_owned());
                }
                self.partial.clear();
            }
        }
        Ok(lines)
    }
}

/// Poll from the live simulation loop. The log handles go directly to files
/// so even a paused consumer cannot block gpuwm on a full stdout pipe.
pub struct ArwenSupervisedRun {
    child: Child,
    pub work_dir: PathBuf,
    pub stdout_log: PathBuf,
    pub stderr_log: PathBuf,
    pub events_path: PathBuf,
    events: EventTail,
    seen: HashSet<PathBuf>,
}

fn outputs(dir: &Path, seen: &mut HashSet<PathBuf>) -> Vec<PathBuf> {
    let mut paths = scan_new_model_outputs(dir, seen);
    paths.extend(scan_new_model_outputs(&dir.join("wrfout"), seen));
    // The prepared route stamps each chain. Avoid crawling downloads or
    // treating its input NetCDFs as history.
    let chain = dir.join("chain");
    paths.extend(scan_new_model_outputs(&chain.join("run/wrfout"), seen));
    if let Ok(entries) = chain.read_dir() {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with("run-") {
                paths.extend(scan_new_model_outputs(
                    &entry.path().join("run/wrfout"),
                    seen,
                ));
            }
        }
    }
    paths
}

impl ArwenSupervisedRun {
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        self.child.try_wait()
    }

    /// Complete JSONL records only. Keep raw lines so unknown event schema
    /// versions and malformed records remain available to the caller.
    pub fn poll_events(&mut self) -> io::Result<Vec<String>> {
        self.events.poll(&self.events_path)
    }

    pub fn poll_outputs(&mut self) -> Vec<PathBuf> {
        outputs(&self.work_dir, &mut self.seen)
    }

    pub fn retry_output(&mut self, path: &Path) {
        self.seen.remove(path);
    }

    pub fn stop(&mut self) -> io::Result<ExitStatus> {
        if let Some(status) = self.child.try_wait()? {
            return Ok(status);
        }
        // gpuwm may have started preparation or forecast workers. Signal
        // the tree first, then always terminate and reap our direct child.
        #[cfg(windows)]
        if let Some(root) = env::var_os("SystemRoot") {
            let _ = quiet_command(&Path::new(&root).join("System32/taskkill.exe"))
                .args(["/T", "/F", "/PID", &self.id().to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        #[cfg(unix)]
        let _ = quiet_command(Path::new("/bin/kill"))
            .args(["-KILL", "--", &format!("-{}", self.id())])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        self.child.kill()?;
        self.child.wait()
    }
}

impl Drop for ArwenSupervisedRun {
    fn drop(&mut self) {
        if self.stop().is_err() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

pub(crate) fn supervise(mut cmd: Command, dir: PathBuf) -> io::Result<ArwenSupervisedRun> {
    let stdout_log = dir.join("gpuwm.stdout.log");
    let stderr_log = dir.join("gpuwm.stderr.log");
    let events_path = dir.join("events.jsonl");
    let events = EventTail {
        offset: fs::metadata(&events_path).map(|m| m.len()).unwrap_or(0),
        ..Default::default()
    };
    let mut seen = HashSet::new();
    outputs(&dir, &mut seen);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let child = cmd
        .current_dir(&dir)
        .env("GPUWM_WRFOUT_WRITER", "rust")
        .env("PYTHONUNBUFFERED", "1")
        .stdout(File::create(&stdout_log)?)
        .stderr(File::create(&stderr_log)?)
        .spawn()?;
    Ok(ArwenSupervisedRun {
        child,
        work_dir: dir,
        stdout_log,
        stderr_log,
        events_path,
        events,
        seen,
    })
}

fn has_wps_geog() -> bool {
    let mut candidates = Vec::new();
    if let Some(root) = env::var_os("GPUWM_GEOG_ROOT").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(root));
    }
    if let Some(root) = env::var_os("GPUWM_CASE_DATA_ROOT").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(root).join("WPS_GEOG"));
    }
    if let Some(home) = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }) {
        candidates.push(Path::new(&home).join("Downloads").join("WPS_GEOG"));
    }
    candidates.into_iter().any(|p| p.is_dir())
}

fn live_wrf_script(cfg: &ArwenRunConfig) -> String {
    let nx = cfg.domain_nx.clamp(128, 224);
    let ny = cfg.domain_ny.clamp(128, 224);
    let scan_s = (cfg.scan_interval_min.clamp(0.5, 10.0) * 60.0).round() as u32;
    let center_lat = cfg.center_lat;
    let center_lon = cfg.center_lon;
    format!(
        r#"#!/usr/bin/env python3
"""Live ArWen CUDA 3D compressible WRF-ARW supercell streamer for VibeRadarIO."""
import json, os, struct, sys, time
from pathlib import Path

def emit(event: str, message: str) -> None:
    rec = {{"schema_version": "gpuwm.viberadar.v1", "event": event, "message": message}}
    line = json.dumps(rec) + "\n"
    with open("events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(line)
    sys.stdout.write(line)
    sys.stdout.flush()

def main() -> int:
    emit("starting", "ArWen CUDA WRF: initializing 3D compressible solver on GPU...")
    import cupy as cp
    import numpy as np
    from gpuwm.config import validate_run_config
    from gpuwm.core.dycore import step
    from gpuwm.core.grid import make_base_state, make_vertical_coord
    from gpuwm.verify.cases import wk82

    base_cfg = wk82.default_config()
    cfg_dict = dict(base_cfg.__dict__)
    cfg_dict["nx"] = {nx}
    cfg_dict["ny"] = {ny}
    cfg_dict["run_seconds"] = 7200.0
    cfg = validate_run_config(type(base_cfg)(**cfg_dict))
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: wk82.wk82_sounding(z)[0], p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = wk82.build(cfg, coord, base)

    z_half = np.asarray(state.height_half(), dtype="<f4")
    rho_z = cp.asarray(1.225 * np.exp(-z_half.astype(np.float32) / 8500.0), dtype=cp.float32)[:, None, None]
    emit("ready", f"ArWen CUDA WRF ready ({{cfg.nx}}x{{cfg.ny}}x{{cfg.nz}}, dx={{int(cfg.dx)}}m) — spinning up storm...")

    dt = float(cfg.dt)
    scan_steps = max(1, int(round({scan_s} / dt)))
    total_steps = int(round(cfg.run_seconds / dt))
    spinup_steps = max(1, int(round(600.0 / dt)))
    t0_unix = int(time.time())
    frame_idx = 0

    def write_arwgrid(sim_s: float, w_max: float, qr_max_gkg: float, ms_per_step: float) -> None:
        nonlocal frame_idx
        frame_idx += 1
        qr = cp.maximum(state.qr.astype(cp.float32), 0.0)
        qc = cp.maximum(state.qc.astype(cp.float32), 0.0)
        # Smith (1975) / WRF Marshall-Palmer rain reflectivity + soft cloud-echo floor
        ze = 3.63e9 * cp.power(rho_z * qr, 1.75) + 1.2e5 * cp.power(rho_z * qc, 2.0)
        refl = cp.where(ze > 1.0, 10.0 * cp.log10(cp.maximum(ze, 1.0)), -30.0).astype(cp.float32)
        u_mass = (0.5 * (state.u[:, :, :-1] + state.u[:, :, 1:])).astype(cp.float32)
        v_mass = (0.5 * (state.v[:, :-1, :] + state.v[:, 1:, :])).astype(cp.float32)
        w_mass = (0.5 * (state.w[:-1, :, :] + state.w[1:, :, :])).astype(cp.float32)
        # Derived dual-pol signatures tied to live rain rate and updraft/vorticity core
        zdr = cp.where(refl > 5.0, cp.clip(0.3 + 0.065 * cp.maximum(refl - 20.0, 0.0) - 0.04 * cp.maximum(w_mass - 18.0, 0.0), -0.5, 4.5), 0.0).astype(cp.float32)
        cc = cp.where(refl > 5.0, cp.clip(0.985 - 0.0025 * cp.maximum(w_mass - 15.0, 0.0) - 0.002 * cp.maximum(refl - 58.0, 0.0), 0.72, 0.995), 0.98).astype(cp.float32)

        refl_h = np.ascontiguousarray(cp.asnumpy(refl), dtype="<f4")
        u_h = np.ascontiguousarray(cp.asnumpy(u_mass), dtype="<f4")
        v_h = np.ascontiguousarray(cp.asnumpy(v_mass), dtype="<f4")
        w_h = np.ascontiguousarray(cp.asnumpy(w_mass), dtype="<f4")
        zdr_h = np.ascontiguousarray(cp.asnumpy(zdr), dtype="<f4")
        cc_h = np.ascontiguousarray(cp.asnumpy(cc), dtype="<f4")

        out = Path(f"step_{{frame_idx:04d}}.arwgrid")
        part = Path(f"step_{{frame_idx:04d}}.arwgrid.part")
        header = struct.pack(
            "<8s4IddfqI",
            b"ARWGRID\x01",
            int(cfg.nx), int(cfg.ny), int(cfg.nz),
            3,  # flags: ZDR (bit 0) + CC (bit 1)
            float({center_lat}), float({center_lon}), float(cfg.dx),
            int(t0_unix + int(round(sim_s))), 0,
        )
        with open(part, "wb") as fh:
            fh.write(header)
            fh.write(z_half.tobytes())
            fh.write(refl_h.tobytes())
            fh.write(u_h.tobytes())
            fh.write(v_h.tobytes())
            fh.write(w_h.tobytes())
            fh.write(zdr_h.tobytes())
            fh.write(cc_h.tobytes())
        os.replace(part, out)
        emit("step", f"ArWen CUDA WRF t=+{{sim_s/60.0:.0f}}m · w_max={{w_max:.1f}} m/s · qr={{qr_max_gkg:.1f}} g/kg · {{ms_per_step:.0f}} ms/step")

    t_chunk = time.perf_counter()
    chunk_steps = 0
    for n in range(1, total_steps + 1):
        step(state, cfg)
        chunk_steps += 1
        sim_s = n * dt
        if n < spinup_steps:
            if n % 25 == 0:
                cp.cuda.Stream.null.synchronize()
                w_max = float(state.w.max())
                emit("spinup", f"ArWen CUDA WRF spin-up t=+{{sim_s/60.0:.1f}}m/{{spinup_steps*dt/60.0:.0f}}m · w_max={{w_max:.1f}} m/s")
            continue
        if n == spinup_steps or (n - spinup_steps) % scan_steps == 0:
            cp.cuda.Stream.null.synchronize()
            elapsed_ms = (time.perf_counter() - t_chunk) * 1000.0 / max(chunk_steps, 1)
            w_max = float(state.w.max())
            qr_gkg = float(state.qr.max()) * 1000.0
            write_arwgrid(sim_s, w_max, qr_gkg, elapsed_ms)
            t_chunk = time.perf_counter()
            chunk_steps = 0

    emit("completed", "ArWen CUDA WRF 2-hour splitting supercell forecast complete.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"#
    )
}

pub fn spawn_arwen_run(
    env: &ArwenEnvironment,
    cfg: &ArwenRunConfig,
    work_dir: &Path,
) -> Result<ArwenSupervisedRun, String> {
    if !env.available {
        return Err(format!("ArWen unavailable. {}", env.summary));
    }
    let use_real_data_plan =
        has_wps_geog() && env::var_os("ARWEN_REAL_DATA").is_some_and(|v| !v.is_empty());

    let mut cmd = if use_real_data_plan {
        let mut c = if let Some(path) = &env.gpuwm_cli {
            quiet_command(path)
        } else if let Some(path) = &env.python_exe {
            let mut c = quiet_command(path);
            c.args(["-m", "gpuwm.cli"]);
            c
        } else {
            return Err("No gpuwm CLI or Python executable".into());
        };
        c.args(["run-plan", PLAN]);
        c
    } else if let Some(path) = &env.python_exe {
        let mut c = quiet_command(path);
        c.arg(LIVE_WRF_SCRIPT);
        c
    } else if let Some(path) = &env.gpuwm_cli {
        // Derive sibling python executable from venv Scripts/bin directory if gpuwm CLI was matched.
        let sibling_py = path.parent().and_then(|dir| {
            ["python", "python3"]
                .into_iter()
                .map(|n| executable(dir, n))
                .find(|p| p.is_file())
        });
        if let Some(py) = sibling_py {
            let mut c = quiet_command(&py);
            c.arg(LIVE_WRF_SCRIPT);
            c
        } else {
            let mut c = quiet_command(path);
            c.args(["run-plan", PLAN]);
            c
        }
    } else {
        return Err("No gpuwm CLI or Python executable".into());
    };
    python_path(&mut cmd, env.arwen_repo.as_deref());
    let launch = || -> io::Result<ArwenSupervisedRun> {
        let dir = std::path::absolute(work_dir)?;
        fs::create_dir_all(&dir)?;
        let files = launch_files(cfg);
        fs::write(dir.join(SCRIPT), script(&files, &dir))?;
        fs::write(dir.join(LIVE_WRF_SCRIPT), live_wrf_script(cfg))?;
        for (name, body) in files {
            fs::write(dir.join(name), body)?;
        }
        supervise(cmd, dir)
    };
    launch().map_err(|e| format!("Launching gpuwm in {} failed: {e}", work_dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn launch_contract() {
        let cfg = ArwenRunConfig::default();
        let [(_, toml), (_, wps), (_, plan)] = launch_files(&cfg);
        assert!(toml.contains("mp_physics = 18"));
        assert!(toml.contains("history_interval_s = 300"));
        assert!(toml.contains("[tiles]\nmode = \"auto\""));
        assert!(toml.contains("REFL_10CM"));
        assert!(toml.contains("nx = 600\nny = 600\n"));
        // WPS includes the extra staggered point on each axis.
        assert!(wps.contains("e_we = 601,\n e_sn = 601,"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&plan).unwrap()["config"]["path"],
            CONFIG
        );
        let launch = generate_arwen_launch_script(&cfg, Path::new("work dir/it's here"));
        assert!(launch.contains("run-plan") && launch.contains("gpuwm.cli"));
        assert!(spawn_arwen_run(&ArwenEnvironment::default(), &cfg, Path::new(".")).is_err());
    }

    #[test]
    fn cli_probe_and_deadline() {
        // libtest supplies a real, portable --help command.
        let exe = env::current_exe().unwrap();
        assert!(probe(
            &exe,
            true,
            None,
            Instant::now() + Duration::from_secs(3)
        ));
        assert!(!probe(&exe, true, None, Instant::now()));
    }

    #[test]
    fn partial_and_truncated_events() {
        let p = env::temp_dir().join(format!("rs-events-{}.jsonl", std::process::id()));
        let mut tail = EventTail::default();
        fs::write(&p, b"{\"sequence\":1}\r\n{\"event\":\"\xc3").unwrap();
        assert_eq!(tail.poll(&p).unwrap(), ["{\"sequence\":1}"]);
        assert!(tail.poll(&p).unwrap().is_empty());
        File::options()
            .append(true)
            .open(&p)
            .unwrap()
            .write_all(b"\xa9\"}\n")
            .unwrap();
        assert_eq!(tail.poll(&p).unwrap(), ["{\"event\":\"\u{e9}\"}"]);
        fs::write(&p, b"{}\n").unwrap();
        assert_eq!(tail.poll(&p).unwrap(), ["{}"]);
        fs::remove_file(p).unwrap();
    }

    fn supervised_child() {
        eprintln!("test stderr");
        println!("test stdout");
        let dir = Path::new("chain/run-stamp/run/wrfout");
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("wrfout_d01_test"), b"test").unwrap();
        fs::write("events.jsonl", b"{\"event\":\"ready\"}\n").unwrap();
        std::thread::sleep(Duration::from_secs(20));
    }

    #[test]
    fn stamped_runs_and_nested_hunts_ignore_sidecars() {
        let root = env::temp_dir().join(format!("rs-arwen-outputs-{}", std::process::id()));
        let mut expected = Vec::new();
        for subdir in [
            "run/run-stamp/chain/run/wrfout",
            "hunt/S1/fine/move/002/wrfout",
        ] {
            let dir = root.join(subdir);
            fs::create_dir_all(&dir).unwrap();
            let name = "wrfout_d01_2027-01-01_07_00_00";
            for suffix in ["", ".json", ".part", ".tmp"] {
                fs::write(dir.join(format!("{name}{suffix}")), b"data").unwrap();
            }
            expected.push(dir.join(name));
        }
        let mut seen = HashSet::new();
        assert_eq!(outputs(&root, &mut seen), expected);
        assert!(outputs(&root, &mut seen).is_empty());
        assert_eq!(seen.len(), 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn supervision_and_logs() {
        if env::var_os("RS_ARWEN_TEST_CHILD").is_some() {
            return supervised_child();
        }
        let dir = env::temp_dir().join(format!("rs-arwen-run-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("old.nc"), b"old").unwrap();
        let mut cmd = quiet_command(&env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "bridge::tests::supervision_and_logs",
            "--nocapture",
        ])
        .env("RS_ARWEN_TEST_CHILD", "1");
        let mut run = supervise(cmd, dir.clone()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let batch = run.poll_events().unwrap();
            if !batch.is_empty() {
                assert_eq!(batch, ["{\"event\":\"ready\"}"]);
                break;
            }
            assert!(Instant::now() < deadline && run.try_wait().unwrap().is_none());
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(run.poll_outputs().len(), 1);
        assert!(run.poll_outputs().is_empty());
        assert!(
            fs::read_to_string(&run.stderr_log)
                .unwrap()
                .contains("test stderr")
        );
        assert!(
            fs::read_to_string(&run.stdout_log)
                .unwrap()
                .contains("test stdout")
        );
        assert!(!run.stop().unwrap().success());
        assert!(run.try_wait().unwrap().is_some());
        drop(run);
        fs::remove_dir_all(dir).unwrap();
    }
}
