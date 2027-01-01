//! Real-data ArWen forecasts and moving storm nests. The Python environment that
//! prepares the domain also owns its physics registry and evidence formats.

use crate::bridge::{python_path, quiet_command, supervise};
use crate::{ArwenEnvironment, ArwenSupervisedRun, render_arwen_tiles_toml};
use rs_core::{ArwenInitSource, ArwenLaunchMode, ArwenRunConfig};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HrrrRunPlanSummary {
    pub source: String,
    pub cycle_utc: String,
    pub duration_hours: f32,
    pub dx_m: u32,
    pub nx: u32,
    pub ny: u32,
    pub physics_profile: String,
    pub history_vars: Vec<String>,
}

pub fn meso_history_vars() -> &'static [&'static str] {
    &[
        "REFL_10CM",
        "U",
        "V",
        "W",
        "T",
        "P",
        "PB",
        "PH",
        "PHB",
        "QVAPOR",
        "QRAIN",
        "QGRAUP",
        "QHAIL",
        "T2",
        "Q2",
        "PSFC",
        "U10",
        "V10",
        "HGT",
        "XLAT",
        "XLONG",
    ]
}

impl From<&ArwenRunConfig> for HrrrRunPlanSummary {
    fn from(cfg: &ArwenRunConfig) -> Self {
        Self {
            source: cfg.init_source.as_cli_str().into(),
            cycle_utc: if matches!(
                cfg.launch_mode,
                ArwenLaunchMode::Hrrr1kmLive | ArwenLaunchMode::FlashDaNowcast
            ) {
                "latest".into()
            } else {
                cfg.reanalysis_cycle_utc.trim().into()
            },
            duration_hours: cfg.duration_hours,
            dx_m: cfg.dx_m,
            nx: cfg.domain_nx,
            ny: cfg.domain_ny,
            physics_profile: cfg.physics.profile_id().into(),
            history_vars: meso_history_vars().iter().map(|&s| s.into()).collect(),
        }
    }
}

const SCRIPT: &str = "arwen_hrrr_meso_runner.py";

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_owned())
}

/// Standalone launcher. Pass --domain-only to validate and write the real
/// ArWen authorities without probing mirrors, downloading or starting CUDA.
pub fn generate_hrrr_orchestrator_script(cfg: &ArwenRunConfig, work_dir: &Path) -> String {
    // The public renderer returns a full example for auto/on, a table for
    // off. Reuse just its table, never its example GFS cycle or physics.
    let rendered = render_arwen_tiles_toml(cfg);
    let (_, tiles) = rendered.rsplit_once("[tiles]").expect("tile_plan schema");
    let hint = cfg.geog_root.trim().trim_matches('"');
    let geog = if hint.is_empty() {
        crate::find_wps_geog("")
            .map(|p| absolute(&p))
            .unwrap_or_default()
    } else {
        absolute(Path::new(hint))
    };
    // Apply the cadence before domain generation so the wizard's namelists
    // and the final forecast use the same clock, including fractional scans.
    let flash = cfg.launch_mode == ArwenLaunchMode::FlashDaNowcast;
    let scan_minutes = if flash {
        cfg.scan_interval_min.clamp(1.0, 5.0)
    } else {
        cfg.scan_interval_min
    };
    let settings = json!({
        "root": absolute(work_dir),
        "plan": HrrrRunPlanSummary::from(cfg),
        "center": [cfg.center_lat, cfg.center_lon],
        "mp": cfg.physics.mp_physics_id(),
        "suite": cfg.physics.physics_suite_toml(),
        "hunt": cfg.launch_mode == ArwenLaunchMode::HuntStorm,
        "hunt_minutes": cfg.hunt_minutes,
        "hunt_storms": cfg.hunt_storms,
        "scan_minutes": scan_minutes,
        "flash": flash,
        "geog": geog,
        "tile_mode": cfg.tiles.mode.as_toml_str(),
        "tiles": format!("[tiles]{tiles}"),
    });
    // A JSON string literal prevents paths or user-entered cycles from
    // becoming Python syntax. Keep the driver runnable outside Studio.
    format!(
        "#!/usr/bin/env python3\nimport json\nCFG = json.loads({})\n{DRIVER}",
        json!(settings.to_string())
    )
}

const DRIVER: &str = r#"
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(CFG["root"])
# The app creates cache/arwen/run-<id>. Standalone scripts share their parent.
CACHE = ROOT.parent.parent if ROOT.parent.name == "arwen" else ROOT.parent
DOWNLOADS = CACHE / "arwen-data"
STORE = CACHE / "arwen-prepared"
DATA = ROOT / "data"
PREPARED = ROOT / "prepared"
OUT = ROOT / "wrfout"
CONFIG = ROOT / "experiment.toml"
FORECAST = ROOT / "forecast.toml"
WPS = ROOT / "namelist.wps"
PLAN = CFG["plan"]
SOURCE = PLAN["source"]
CLI = [sys.executable, "-B", "-u", "-m", "gpuwm.cli"]
PRODUCTS_FLAG = "--products" if CFG["flash"] else "--render-products"
CYCLE_FORMAT = "%Y-%m-%d %H:00Z"


def emit(stage, message, event="stage", **details):
    record = dict(event=event, stage=stage, message=message, **details)
    with (ROOT / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_cycle(seconds, probe):
    request = PLAN["cycle_utc"]
    hours = math.ceil(seconds / 3600)
    if request.lower() != "latest":
        cycle = datetime.strptime(request, CYCLE_FORMAT)
        if cycle.strftime(CYCLE_FORMAT) != request:
            raise ValueError("Use YYYY-MM-DD HH:00Z for the UTC cycle")
        return cycle
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if probe:
        from gpuwm.fetch import resolve_latest_cycle
        if SOURCE == "era5":
            now -= timedelta(hours=hours)
        return resolve_latest_cycle(SOURCE, hours, now=now)
    # Offline domain preview only. Never substitute an estimate for a published cycle.
    cycle = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    if SOURCE == "gfs" or hours > 18:
        cycle -= timedelta(hours=cycle.hour % 6)
    return cycle


def legacy_checkout():
    import gpuwm
    project = Path(gpuwm.__file__).resolve().parents[1] / "pyproject.toml"
    if project.is_file():
        version = tomllib.loads(project.read_text(encoding="utf-8")).get("project", {}).get("version", "")
        major = version.partition(".")[0]
        if major in ("0", "1"):
            raise ValueError("This checkout predates gpuwm prep and sim. Upgrade to ArWen 3.1.5.")
        return major == "2"
    return False


def geography():
    value = CFG["geog"] or os.getenv("GPUWM_GEOG_ROOT") or os.getenv("WPS_GEOG")
    if not value:
        from gpuwm.geog_assets import default_geog_root
        value = default_geog_root()
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        return None
    os.environ.update(GPUWM_GEOG_ROOT=str(path), GPUWM_WPS_GEOG=str(path))
    return path


def hrrr_inputs(exp):
    from dataclasses import replace
    from gpuwm import hrrr_route_inputs as route

    paths = route.route_input_paths(CONFIG)
    refusal = route.coverage_refusal(exp)
    if refusal:
        raise ValueError(refusal)
    run = exp.root.run
    # The shared namelist renderer is for NESTS, which always set cu=0.
    # Single-domain HRRR instead pins the profile's actual d01 switches
    # (including KF for NSSL2/Morrison). Re-import and check the final bytes.
    template = replace(exp, domains=(replace(exp.root, run=replace(run, cu_physics=0)),))
    namelist = route.render_namelist_input(template)
    namelist = re.sub(r"(?m)^ cu_physics\s*=.*$", f" cu_physics = {run.cu_physics},", namelist)
    if run.mp_physics == 10:
        namelist = namelist.replace("&physics\n", f"&physics\n morr_rimed_ice = {run.morr_rimed_ice},\n")
    paths["target_domain"].write_text(route.render_target_domain(exp), encoding="utf-8")
    paths["namelist_input"].write_text(namelist, encoding="utf-8")
    route.verify_round_trip(exp, WPS, paths["namelist_input"])


def patch_forecast(seconds, interval):
    if CFG["hunt"]:
        # Preserve hunt's required five-minute maximum history interval.
        interval = min(interval, 300)
    # Keep the wizard's projection, fetch hints and named-suite physics intact.
    text = FORECAST.read_text(encoding="utf-8")
    values = {"[shared]": {"enable_severe_diagnostics": "true"},
              "[[domain]]": {"history_interval_s": f"{interval}.0"},
              "[experiment]": {"run_seconds": f"{seconds}.0"}}
    if CFG["hunt"]:
        values["[shared]"].update(nwp_diagnostics="1", uh_layers="1")
    if not CFG["suite"]:
        values["[shared]"]["mp_physics"] = str(CFG["mp"])
    lines = []
    section = None
    for line in text.splitlines():
        header = line.partition('#')[0].strip()
        if re.fullmatch(r"\[\[?[\w.-]+\]\]?", header):
            section = header
            if section != "[tiles]":
                lines.append(line)
                for key, value in values.get(section, {}).items():
                    lines.append(f"{key} = {value}")
        elif section != "[tiles]" and line.partition("=")[0].strip() not in values.get(section, {}):
            lines.append(line)
    text = "\n".join(lines).rstrip() + "\n\n" + CFG["tiles"]
    config = tomllib.loads(text)
    if "domain" not in config or "shared" not in config:
        raise ValueError("gpuwm domain did not emit a WRF forecast")
    FORECAST.write_bytes(text.encode("utf-8"))


def point_extent_args():
    extent = max(PLAN["nx"], PLAN["ny"]) * PLAN["dx_m"] / 1000
    return ["--point-extent-km", f"{extent:g}"]


def native_domain(cycle, seconds, interval, preview):
    if CFG["hunt"] and (not 1 <= CFG["hunt_storms"] <= 3 or
                        (CFG["hunt_minutes"] and not 10 <= CFG["hunt_minutes"] <= 180)):
        raise ValueError("Choose 1-3 storms and 10-180 minutes or Full Storm")
    lat, lon = CFG["center"]
    dx = PLAN["dx_m"] / 1000
    args = [*CLI, "domain", "--point", f"{lat},{lon}"]
    if CFG["hunt"]:
        args += point_extent_args()
    else:
        args += ["--grid", f"{PLAN['nx']}x{PLAN['ny']}"]
    args += ["--root-dx", f"{dx:g}", "--source", SOURCE, "--cycle", cycle.strftime("%Y-%m-%dT%H"),
             "--hours", str(math.ceil(seconds / 3600)), "--history-interval", str(interval)]
    if CFG.get("tile_mode", "auto") != "off":
        # Allow streaming without forcing the wizard to tile its smallest trial grids.
        args += ["--tiles", "auto"]
    if CFG["suite"]:
        args += ["--physics-suite", CFG["suite"]]
    else:
        # Size the domain and generate companion namelists for this physics profile.
        args += ["--physics-profile", PLAN["physics_profile"]]
    if preview:
        # Permit offline config validation on hosts without a GPU.
        args += ["--vram-gib", "24"]
    run("domain", [*args, "--out", FORECAST.name])
    patch_forecast(seconds, interval)


def prepare_single(geog, fetch):
    # gpuwm 3.1.5 reserves --prepared-store for ensembles. Its single-run
    # interface seals a bundle with --prepare-only and validates the receipt
    # again on --prepared-root. Separate stamped attempts survive interruption.
    import hashlib
    digest = hashlib.sha256(FORECAST.read_bytes())
    digest.update(str(geog).encode())
    wps = FORECAST.with_suffix(".namelist.wps")
    if wps.is_file():
        digest.update(wps.read_bytes())
    folder = STORE / digest.hexdigest()[:24]

    def lookup():
        for receipt in sorted(folder.glob("run-*/prepare-only.json"), reverse=True):
            try:
                record = json.loads(receipt.read_text(encoding="utf-8"))
                bundle = Path(record["prepared_root"])
                if bundle.is_absolute() and bundle.is_relative_to(receipt.parent) and bundle.is_dir():
                    return bundle
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    bundle = lookup()
    if bundle is None:
        emit("prep", f"Preparing {SOURCE} boundaries")
        run("prep", [*CLI, "go", FORECAST.name, "--prepare-only", "--outdir", folder, *fetch])
        bundle = lookup()
        if bundle is None:
            raise RuntimeError(f"gpuwm did not publish a preparation receipt in {folder}")
    else:
        emit("prep", f"Reusing prepared boundaries in {bundle}")
    return bundle


def native_run(geog):
    import gpuwm
    wheel315 = getattr(gpuwm, "__version__", "") == "3.1.5"
    config_tables = tomllib.loads(FORECAST.read_text(encoding="utf-8"))
    declared_case_data = "case_data" in config_tables
    fetch = ["--data-dir", DOWNLOADS]
    if SOURCE in ("hrrr", "hrrr-prs", "gfs"):
        # The 3.1.5 HRRR and GFS adapters call the AWS host "s3".
        host = "s3" if wheel315 and SOURCE != "hrrr-prs" else "aws"
        fetch += ["--transport", host]
    stream = ["--no-soundings", "--history-compression", "none"]
    geo = ["--geog-root", geog] if geog else []
    shared = [*fetch, "--prepared-store", STORE, *stream]
    parent = FORECAST.name
    if wheel315:
        parent = ROOT / "run"
        if declared_case_data:
            # [case_data] configs (e.g. ERA5 keyless ARCO) prepare inside `gpuwm go`
            # and explicitly refuse --prepare-only and --data-dir.
            run("run", [*CLI, "go", FORECAST.name, "--outdir", parent,
                        *geo, "--products", "none", *stream])
        else:
            bundle = prepare_single(geog, [*fetch, *geo, *stream, "--products", "none"])
            run("run", [*CLI, "go", FORECAST.name, "--outdir", parent,
                        "--prepared-root", bundle, "--products", "none", *stream])
        # 3.1.5 hunt accepts a completed parent and no fetch flags.
        shared = []
    if CFG["hunt"]:
        args = [*CLI, "hunt", parent, "--outdir", ROOT / "hunt"]
        if CFG["hunt_minutes"]:
            args += ["--minutes", str(CFG["hunt_minutes"])]
        args += ["--storms", str(CFG["hunt_storms"])]
        run("hunt", [*args, *shared])
    elif not wheel315:
        go_flags = [*stream] if declared_case_data else shared
        run("run", [*CLI, "go", FORECAST.name, "--outdir", ROOT / "run",
                    *geo, *go_flags, PRODUCTS_FLAG, "none"])


def domain(cycle, seconds, interval):
    from gpuwm import domain_wizard as wizard

    nx, ny, dx = PLAN["nx"], PLAN["ny"], PLAN["dx_m"]
    projection = wizard._projection_entries(
        *CFG["center"], choice="lambert" if SOURCE == "hrrr" else "auto")
    area = wizard.fetch_area_hint(projection, nx, ny, source=SOURCE, root_dx_m=dx)
    fetch = dict(source=SOURCE, cycle=cycle.strftime("%Y-%m-%dT%H"),
                 hours=math.ceil(seconds / 3600), area=area, out="data")
    if SOURCE != "hrrr":
        fetch["cadence"] = 1
    geometry = dict(projection=projection, dims=[(nx, ny)], ratios=(), root_dx_m=dx)
    text = wizard.render_config(
        name="arwen_meso", start_time=cycle, hours=seconds / 3600,
        **geometry, fetch_hints=fetch, case_data=None,
        profile=PLAN["physics_profile"], history_interval_s=interval,
        cumulus_requested=SOURCE == "hrrr")
    # Keep the wizard's stable clock unless a requested whole-second
    # duration or scan would fall between model steps. Only shorten it.
    dt = wizard.root_time_step_s(CFG["center"][0], dx)
    if seconds % dt or interval % dt:
        common = math.gcd(seconds, interval, 60)
        step = next(s for s in range(int(dt), 0, -1) if common % s == 0)
        text = re.sub(r"(?m)^time_step_fract_(num|den) = .*\n", "", text)
        text = re.sub(r"(?m)^time_step = .*$", f"time_step = {step}", text)
    text = re.sub(r"(?m)^run_seconds = .*$", f"run_seconds = {seconds}.0", text)
    text += "\n[output]\nhistory_vars = " + json.dumps(PLAN["history_vars"]) + "\n\n"
    text += "\n" + CFG["tiles"]
    exp = wizard.experiment_from_text(text, source=SOURCE)
    if exp.root.run.mp_physics != CFG["mp"]:
        raise ValueError("ArWen profile disagrees with requested mp_physics")
    wps = wizard.render_wps_namelist(**geometry, source=SOURCE)
    # GFS and ERA5 default to coarser forcing, but we request hourly data.
    wps = re.sub(r"interval_seconds\s*=\s*\d+", "interval_seconds = 3600", wps)
    CONFIG.write_bytes(text.encode("utf-8"))
    WPS.write_bytes(wps.encode("utf-8"))
    if SOURCE == "hrrr":
        hrrr_inputs(exp)
    return fetch


def write_plan(cycle):
    (ROOT / "run_plan.json").write_text(json.dumps(
        dict(PLAN, cycle_utc=cycle.strftime(CYCLE_FORMAT), physics_suite=CFG["suite"],
             hunt=CFG["hunt"], hunt_minutes=CFG["hunt_minutes"], hunt_storms=CFG["hunt_storms"]),
        indent=2), encoding="utf-8")


def run(stage, command):
    # No shell, and drain both streams together so downloader progress
    # (including carriage-return updates) cannot block behind stderr.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        last = ""
        unsupported = set()
        for line in process.stdout:
            if "unrecognized arguments:" in line:
                unsupported.update(line.partition("unrecognized arguments:")[2].split())
            if "argument --transport: invalid choice" in line:
                unsupported.add("--transport")
            print(line, end="", flush=True)
            if line.strip():
                last = line.strip()
                emit(stage, last, "progress")
        if process.wait():
            # Retry only argparse refusals, never a forecast that started.
            if process.returncode == 2 and unsupported:
                retry = list(command)
                for flag in ("--grid", "--tiles", "--transport", "--prepared-store", "--data-dir",
                             "--no-soundings", "--history-compression", PRODUCTS_FLAG):
                    if flag not in unsupported or flag not in retry:
                        continue
                    i = retry.index(flag)
                    if flag == "--grid":
                        retry[i:i + 2] = point_extent_args()
                    elif flag == PRODUCTS_FLAG:
                        retry[i] = "--render-products" if flag == "--products" else "--products"
                    else:
                        del retry[i:i + (1 if flag == "--no-soundings" else 2)]
                if retry != command:
                    return run(stage, retry)
            raise RuntimeError(f"ArWen {stage} exited with status {process.returncode}. {last}")


def acquire(fetch):
    args = [*CLI, "fetch", "--source", SOURCE, "--cycle", fetch["cycle"],
            "--hours", str(fetch["hours"]), "--area=" + fetch["area"]]
    if "cadence" in fetch:
        args += ["--cadence", str(fetch["cadence"])]
    if SOURCE == "gfs" and PLAN["cycle_utc"].lower() != "latest":
        # The operational CGI subsetter has limited retention.
        args += ["--mode", "full-file"]
    run("fetch", [*args, "--out", DATA])
    if SOURCE == "era5":
        # ArWen emits a CDS request and its matching retrieval program.
        grib = DATA / "era5-combined.grib"
        if not grib.exists():
            emit("fetch", "Retrieving ERA5 with cdsapi and your CDS credentials")
            run("fetch", [sys.executable, "-B", "-u", DATA / "era5-cds-retrieve.py"])
        run("fetch", [*args, "--validate", grib])


def prepare(cycle, seconds, interval, geog):
    from gpuwm.fetch import sha256_file

    stamp = cycle.strftime("%Y-%m-%d_%H:%M:%S")
    args = [*CLI, "prep", "--source", SOURCE, "--geog-root", geog,
            "--wps-namelist", WPS, "--output-root", PREPARED]
    if SOURCE == "hrrr":
        from gpuwm.hrrr_route_inputs import route_input_paths
        files = route_input_paths(CONFIG)
        manifest = DATA / "SHA256SUMS"
        args += ["--source-root", DATA, "--domain-spec", files["target_domain"],
                 "--namelist-input", files["namelist_input"], "--valid-time", stamp,
                 "--physics-profile", PLAN["physics_profile"], "--run-seconds", str(seconds),
                 "--history-interval-seconds", str(interval)]
    elif SOURCE == "gfs":
        # Prep binds the GFS manifest itself when both digest flags are omitted.
        args += ["--gfs-series", DATA / "gfs-series.tsv", "--cycle", stamp,
                 "--experiment-config", CONFIG]
    else:
        from gpuwm.bridges import resolve_source_decoder
        from gpuwm.domain_wizard import _PACKAGED_VTABLE
        from gpuwm.era5_direct import INPUT_MANIFEST_SCHEMA
        paths = dict(grib=DATA / "era5-combined.grib", vtable=_PACKAGED_VTABLE,
                     bridge=resolve_source_decoder("era5"), wps_namelist=WPS,
                     experiment_config=CONFIG)
        files = {role: dict(name=path.name, sha256=sha256_file(path))
                 for role, path in paths.items()}
        manifest = ROOT / "era5-input-manifest.json"
        manifest.write_text(json.dumps(dict(schema=INPUT_MANIFEST_SCHEMA, files=files)),
                            encoding="utf-8")
        args += ["--grib", paths["grib"], "--vtable", paths["vtable"],
                 "--bridge", paths["bridge"], "--experiment-config", CONFIG]
    if SOURCE != "gfs":
        args += ["--source-manifest", manifest, "--source-manifest-sha256", sha256_file(manifest)]
    run("prep", args)


def sim_command():
    # HRRR publishes its own hash-bound authority pair. Never edit it.
    config, wps = CONFIG, WPS
    if SOURCE == "hrrr":
        config, wps = PREPARED / "experiment.toml", PREPARED / "namelist.wps"
    args = [*CLI, "sim", PREPARED, "--experiment-config", config, "--wps-namelist", wps,
            "--outdir", OUT, "--run-stamp", "off", "--progress-format", "jsonl"]
    tiles = tomllib.loads(CFG["tiles"])["tiles"]
    if SOURCE != "hrrr" or tiles["mode"] == "off":
        return args
    # Only the prepared single-domain runner exposes the HRRR tile override.
    # Ask sim for its actual command including all three verified digests.
    printed = subprocess.check_output([*args, "--print-command"], encoding="utf-8")
    command = shlex.split(printed.strip().splitlines()[-1])
    if command[:3] != [sys.executable, "-m", "gpuwm.prepared_single_domain_forecast"]:
        raise RuntimeError("Unexpected gpuwm sim runner for single-domain HRRR")
    return [*command, "--tiles", json.dumps(tiles)]


def publish_frames(seen):
    # sim owns an empty --outdir and atomically publishes into its wrfout/
    # child. Expose those same durable files directly to the bridge too.
    if not OUT.is_dir():
        return
    frames = list((OUT / "wrfout").glob("wrfout_d0*"))
    # The bridge already polls chain/run/wrfout and chain/run-*/run/wrfout.
    # Surface deeper layouts without reporting those standard paths twice.
    chain = ROOT / "chain"
    if chain.is_dir():
        for directory in chain.glob("**/wrfout"):
            parts = directory.relative_to(chain).parts
            if parts == ("run", "wrfout") or (len(parts) == 3 and
                    parts[0].startswith("run-") and parts[1] == "run"):
                continue
            frames.extend(directory.glob("wrfout_d0*"))
    for frame in sorted(frames):
        if frame.name in seen or not re.fullmatch(r"wrfout_d0\d_\d{4}-\d\d-\d\d_\d\d_\d\d_\d\d", frame.name):
            continue
        target = OUT / frame.name
        try:
            os.link(frame, target)
        except FileExistsError:
            raise
        except OSError:
            part = target.with_suffix(".part")
            shutil.copyfile(frame, part)
            part.replace(target)
        seen.add(frame.name)
        emit("sim", frame.name, "frame", path=str(target))


def progress(offset):
    path = OUT / "progress.jsonl"
    if not path.is_file():
        return offset
    with path.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            record = json.loads(line)
            emit("sim", record.get("text", ""), "progress", progress=record)
    return offset


def simulate():
    seen = set()
    offset = 0
    with subprocess.Popen(sim_command()) as process:
        try:
            while process.poll() is None:
                offset = progress(offset)
                publish_frames(seen)
                time.sleep(0.25)
            progress(offset)
            publish_frames(seen)
        finally:
            if process.poll() is None:
                process.terminate()
        if process.returncode or not seen:
            raise RuntimeError(f"ArWen sim exited {process.returncode}, {len(seen)} frames")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ.update(GPUWM_WRFOUT_WRITER="rust", GPUWM_HISTORY_COMPRESSION="none", PYTHONUNBUFFERED="1",
                      PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    stage = "resolve"
    try:
        domain_only = sys.argv[1:] == ["--domain-only"]
        if sys.argv[1:] and not domain_only:
            raise ValueError("Only --domain-only is supported")
        if SOURCE not in ("hrrr", "hrrr-prs", "gfs", "era5"):
            raise ValueError("Select HRRR, GFS or ERA5")
        if not 0.5 <= PLAN["duration_hours"] <= 48 or not 1 <= CFG["scan_minutes"] <= 60:
            raise ValueError("Use 0.5–48 hours and a 1–60 minute history interval")
        legacy = legacy_checkout()
        seconds = round(PLAN["duration_hours"] * 3600)
        interval = round(CFG["scan_minutes"] * 60)
        emit(stage, f"Resolving {SOURCE} {PLAN['cycle_utc']}")
        cycle = resolve_cycle(seconds, probe=not domain_only)
        write_plan(cycle)
        geog = geography()
        if CFG["geog"] and geog is None:
            stage = "geog_missing"
            raise ValueError("WPS_GEOG missing — click Download WRF Geog in ArWen Studio")
        stage = "domain"
        emit(stage, f"{SOURCE} {cycle:{CYCLE_FORMAT}}")
        if not legacy:
            native_domain(cycle, seconds, interval, domain_only)
            if not domain_only:
                stage = "hunt" if CFG["hunt"] else "run"
                emit(stage, "Tracking rotating storms" if CFG["hunt"] else "Running forecast")
                native_run(geog)
            emit("done", "Domain validated" if domain_only else "Forecast complete")
            return 0

        # Older source trees refuse native HRRR domain/go. Their prepared route
        # cannot produce moving nests or preserve named-suite overrides.
        if CFG["hunt"] or CFG["suite"]:
            raise ValueError("Upgrade to ArWen 3.1.5 for Hunt or HRRR-Next")
        emit(stage, "Legacy checkout: using staged fetch, prep and sim")
        fetch = domain(cycle, seconds, interval)
        if domain_only:
            emit("done", "Domain validated")
            return 0
        if geog is None:
            stage = "geog_missing"
            raise ValueError("WPS_GEOG missing — click Download WRF Geog in ArWen Studio")
        if PREPARED.exists() or (OUT.exists() and any(OUT.iterdir())):
            raise FileExistsError("Choose a fresh work directory for this forecast")
        stage = "fetch"
        emit(stage, f"Downloading {SOURCE} {fetch['cycle']} through f{fetch['hours']:03d}")
        acquire(fetch)
        stage = "prep"
        emit(stage, f"Preparing {SOURCE} with {geog}")
        prepare(cycle, seconds, interval, geog)
        stage = "sim"
        emit(stage, f"Running {PLAN['physics_profile']}")
        simulate()
        emit("done", "Forecast complete")
        return 0
    except Exception as error:
        traceback.print_exc()
        emit(stage, str(error), "error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
"#;

/// Poll only the run's output subtree. Group by valid time, not by
/// directory or domain name. A finer nest arriving later upgrades the frame
/// in the chronological ring, even after the forecast has finished.
pub(crate) fn scan_forecast_outputs(root: &Path, seen: &mut HashSet<PathBuf>) -> Vec<PathBuf> {
    let mut pending = vec![root.to_owned()];
    let mut frames = BTreeMap::new();
    while let Some(dir) = pending.pop() {
        let Ok(entries) = dir.read_dir() else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if kind.is_dir() {
                if !name.starts_with('.') && !matches!(name, "downloads" | "log" | "png") {
                    pending.push(entry.path());
                }
                continue;
            }
            let Some(frame) = name.strip_prefix("wrfout_d0").filter(|_| kind.is_file()) else {
                continue;
            };
            if !crate::is_wrfout_path(&entry.path()) {
                continue;
            }
            let stem = frame.split('.').next().unwrap_or_default();
            let Some((domain, stamp)) = stem.split_once('_') else {
                continue;
            };
            if domain.len() != 1 || !domain.as_bytes()[0].is_ascii_digit() || stamp.is_empty() {
                continue;
            }
            let path = entry.path();
            if !seen.contains(&path) && !entry.metadata().is_ok_and(|m| m.len() > 0) {
                continue;
            }
            let storm = storm_id(&path).unwrap_or_default();
            let at_time = frames
                .entry(stamp.replace(['T', ':'], "_"))
                .or_insert_with(BTreeMap::new);
            let best = at_time
                .entry(storm.to_owned())
                .or_insert_with(|| (0, PathBuf::new()));
            if domain.as_bytes()[0] > best.0 {
                *best = (domain.as_bytes()[0], path);
            }
        }
    }
    let mut paths = Vec::new();
    for mut choices in frames.into_values() {
        // Prefer the storm-following domains over the parent for this time.
        if choices.len() > 1 {
            choices.remove("");
        }
        for (_, path) in choices.into_values() {
            if seen.insert(path.clone()) {
                paths.push(path);
            }
        }
    }
    paths
}

/// Multiple hunts can have the same valid time. Give each storm its own
/// source in the frame ring while keeping its outer and fine nest together.
pub fn storm_id(path: &Path) -> Option<&str> {
    path.ancestors()
        .filter_map(|p| p.file_name()?.to_str())
        .find(|name| {
            name.strip_prefix('S')
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
        })
}

fn python_for(env: &ArwenEnvironment) -> Result<PathBuf, String> {
    if let Some(py) = &env.python_exe {
        return Ok(py.clone());
    }
    if let Some(bin) = env.gpuwm_cli.as_deref().and_then(Path::parent) {
        for directory in bin.ancestors().take(2) {
            for name in ["python", "python3"] {
                let py = directory.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
                if py.is_file() {
                    return Ok(py);
                }
            }
        }
    }
    Err("Select the Python interpreter with gpuwm installed in ArWen Studio".into())
}

/// Start a forecast in a dedicated work directory. The bridge owns process
/// tree cancellation, log handles, live event tailing and output polling.
pub fn spawn_hrrr_or_reanalysis_run(
    env: &ArwenEnvironment,
    cfg: &ArwenRunConfig,
    work_dir: &Path,
) -> Result<ArwenSupervisedRun, String> {
    if !env.available {
        return Err(format!("ArWen unavailable. {}", env.summary));
    }
    if !matches!(
        cfg.launch_mode,
        ArwenLaunchMode::Hrrr1kmLive
            | ArwenLaunchMode::FlashDaNowcast
            | ArwenLaunchMode::ReanalysisHistorical
            | ArwenLaunchMode::HuntStorm
    ) || !matches!(
        cfg.init_source,
        ArwenInitSource::Hrrr
            | ArwenInitSource::HrrrPrs
            | ArwenInitSource::Gfs
            | ArwenInitSource::Era5
    ) {
        return Err(
            "Select HRRR, HRRR-PRS, GFS or ERA5 for a live, FlashDA or historical run".into(),
        );
    }
    if cfg.launch_mode == ArwenLaunchMode::HuntStorm && cfg.init_source == ArwenInitSource::Era5 {
        return Err("Hunt requires HRRR or GFS".into());
    }
    let python = python_for(env)?;
    let root = std::path::absolute(work_dir).map_err(|e| e.to_string())?;
    let launch = || -> std::io::Result<ArwenSupervisedRun> {
        fs::create_dir_all(&root)?;
        fs::write(
            root.join(SCRIPT),
            generate_hrrr_orchestrator_script(cfg, &root),
        )?;
        fs::write(
            root.join("run_plan.json"),
            serde_json::to_vec_pretty(&HrrrRunPlanSummary::from(cfg))?,
        )?;
        let mut cmd = quiet_command(&python);
        python_path(&mut cmd, env.arwen_repo.as_deref());
        cmd.args(["-B", "-u", SCRIPT]);
        supervise(cmd, root.clone())
    };
    launch().map_err(|e| format!("Starting forecast in {} failed: {e}", root.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::{ArwenTileMode, ArwenTileStore, ArwenTileWriteMode};
    use serde_json::Value;
    use std::process::Command;
    use std::time::{Duration, Instant};

    struct Work(PathBuf);

    impl Work {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "arwen meso's {} {name} {:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, cfg: &ArwenRunConfig) -> PathBuf {
            let path = self.0.join(SCRIPT);
            fs::write(&path, generate_hrrr_orchestrator_script(cfg, &self.0)).unwrap();
            path
        }

        fn domain(&self, cfg: &ArwenRunConfig, env: &ArwenEnvironment) -> String {
            let mut py = Command::new(env.python_exe.as_ref().unwrap());
            if let Some(repo) = &env.arwen_repo {
                py.env("PYTHONPATH", repo);
            }
            let output = py
                .args(["-B", "-X", "utf8"])
                .arg(self.write(cfg))
                .arg("--domain-only")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let file = if self.0.join("forecast.toml").exists() {
                "forecast.toml"
            } else {
                "experiment.toml"
            };
            fs::read_to_string(self.0.join(file)).unwrap()
        }
    }

    impl Drop for Work {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn python() -> PathBuf {
        if let Some(path) = std::env::var_os("GPUWM_PYTHON") {
            return path.into();
        }
        let output = ["python", "python3"]
            .into_iter()
            .find_map(|py| {
                Command::new(py)
                    .args(["-B", "-c", "import sys; print(sys.executable)"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
            })
            .expect("Python is required for the launcher tests");
        PathBuf::from(String::from_utf8(output.stdout).unwrap().trim())
    }

    // Offline validation against the real package when installed. The
    // portable syntax and plan tests below need only Python and Rust.
    fn arwen() -> Option<ArwenEnvironment> {
        let py = python();
        let env = crate::detect_arwen_environment(py.to_str().unwrap());
        if !env.available {
            eprintln!("ArWen integration unavailable: {}", env.summary);
            return None;
        }
        // The real domain tests require either the staged CLI or the wheel.
        if let Some(root) = &env.arwen_repo
            && let Ok(project) = fs::read_to_string(root.join("pyproject.toml"))
            && project
                .lines()
                .any(|l| l.starts_with("version = \"1.") || l.starts_with("version = \"0."))
        {
            let work = Work::new("pre-staged");
            let result = Command::new(python_for(&env).unwrap())
                .env("PYTHONPATH", root)
                .arg("-B")
                .arg(work.write(&ArwenRunConfig::default()))
                .arg("--domain-only")
                .output()
                .unwrap();
            assert!(!result.status.success());
            assert!(String::from_utf8_lossy(&result.stderr).contains("Upgrade to ArWen 3.1.5"));
            return None;
        }
        Some(ArwenEnvironment {
            python_exe: Some(python_for(&env).unwrap()),
            ..env
        })
    }

    #[test]
    fn python_compiles_and_config_is_data() {
        let work = Work::new("compile");
        let cfg = ArwenRunConfig {
            launch_mode: ArwenLaunchMode::ReanalysisHistorical,
            reanalysis_cycle_utc: "2024-05-21 18:00Z".into(),
            geog_root: "a path with spaces and 'quotes'".into(),
            ..Default::default()
        };
        let path = work.write(&cfg);
        let output = Command::new(python())
            .args(["-m", "py_compile"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let output = Command::new(python())
            .args([
                "-B",
                "-c",
                "import json,runpy,sys; print(json.dumps(runpy.run_path(sys.argv[1])['CFG']))",
            ])
            .arg(path)
            .output()
            .unwrap();
        let settings: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(settings["plan"]["cycle_utc"], cfg.reanalysis_cycle_utc);
        assert_eq!(
            settings["plan"]["history_vars"],
            json!([
                "REFL_10CM",
                "U",
                "V",
                "W",
                "T",
                "P",
                "PB",
                "PH",
                "PHB",
                "QVAPOR",
                "QRAIN",
                "QGRAUP",
                "QHAIL",
                "T2",
                "Q2",
                "PSFC",
                "U10",
                "V10",
                "HGT",
                "XLAT",
                "XLONG"
            ])
        );
        assert_eq!(settings["mp"], 18);
        assert_eq!(settings["plan"]["dx_m"], 1000);
        assert_eq!(settings["plan"]["nx"], 600);
        assert_eq!(settings["plan"]["ny"], 600);
        assert_eq!(settings["tile_mode"], "auto");
        assert_eq!(
            settings["tiles"],
            "[tiles]\nmode = \"auto\"\nstore = \"host\"\nwrite_mode = \"ring\"\n"
        );
    }

    #[test]
    fn native_domain_preserves_large_tiled_grid_and_requested_tile_mode() {
        let work = Work::new("tiled grid");
        let package = work.0.join("gpuwm");
        fs::create_dir(&package).unwrap();
        fs::write(package.join("__init__.py"), "__version__ = '3.1.5'").unwrap();
        fs::write(
            package.join("cli.py"),
            r#"
import sys
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "domain" and "--point-extent-km" not in args
assert args[args.index("--root-dx") + 1] == "1"
nx, ny = args[args.index("--grid") + 1].split("x")
tiles = args[args.index("--tiles") + 1] if "--tiles" in args else "omitted"
Path("forecast.toml").write_text(
    f"[shared]\ndomain_tiles = '{tiles}'\n[[domain]]\nnx = {nx}\nny = {ny}\n"
)
"#,
        )
        .unwrap();
        let env = ArwenEnvironment {
            python_exe: Some(python()),
            ..Default::default()
        };
        for (mode, ny, expected) in [
            (ArwenTileMode::Auto, 600, "auto"),
            (ArwenTileMode::On, 512, "auto"),
            (ArwenTileMode::Off, 512, "omitted"),
        ] {
            let mut cfg = ArwenRunConfig {
                domain_ny: ny,
                geog_root: work.0.display().to_string(),
                ..Default::default()
            };
            cfg.tiles.mode = mode;
            let toml = work.domain(&cfg, &env);
            assert!(toml.contains(&format!("nx = 600\nny = {ny}\n")));
            assert!(toml.contains(&format!("domain_tiles = '{expected}'")));
            assert!(toml.contains(&format!("[tiles]\nmode = \"{}\"", mode.as_toml_str())));
        }
    }

    #[test]
    fn hunt_driver_uses_named_suite_and_optional_duration() {
        let work = Work::new("hunt");
        let cfg = ArwenRunConfig {
            launch_mode: ArwenLaunchMode::HuntStorm,
            init_source: ArwenInitSource::Gfs,
            physics: rs_core::ArwenPhysicsSuite::HrrrNext,
            reanalysis_cycle_utc: "2024-05-21 18:00Z".into(),
            hunt_storms: 3,
            geog_root: work.0.display().to_string(),
            ..Default::default()
        };
        // Exercise the generated driver and both subprocess boundaries offline.
        let package = work.0.join("gpuwm");
        fs::create_dir(&package).unwrap();
        fs::write(package.join("__init__.py"), "").unwrap();
        fs::write(
            package.join("fetch.py"),
            "parse_cycle = lambda *args: None\nresolve_latest_cycle = None\n",
        )
        .unwrap();
        fs::write(
            package.join("hrrr_forecast.py"),
            "hrrr_cycle_horizon = None\n",
        )
        .unwrap();
        fs::write(
            package.join("cli.py"),
            r#"
import sys, tomllib
from pathlib import Path
args = sys.argv[1:]
if args[0] == "domain":
    assert args == ["domain", "--point", "35.3331,-97.2778", "--point-extent-km", "600",
                    "--root-dx", "1", "--source", "gfs", "--cycle", "2024-05-21T18",
                    "--hours", "3", "--history-interval", "300", "--tiles", "auto",
                    "--physics-suite", "hrrr_next",
                    "--out", "forecast.toml"], args
    Path("forecast.toml").write_text('[shared]\nphysics_suite = "hrrr_next"\nmp_physics = 900\n[[domain]]\n')
else:
    config = tomllib.loads(Path("forecast.toml").read_text())
    assert config["shared"]["enable_severe_diagnostics"] and config["shared"]["mp_physics"] == 900
    assert args[:4] == ["hunt", "forecast.toml", "--outdir", str(Path.cwd() / "hunt")]
    start = args.index("--data-dir")
    assert args[start:] == ["--data-dir", str(Path.cwd().parent / "arwen-data"),
                            "--transport", "aws", "--prepared-store", str(Path.cwd().parent / "arwen-prepared"),
                            "--no-soundings", "--history-compression", "none"]
    Path("flags").write_text(" ".join(args[4:start]))
print("started")
"#,
        )
        .unwrap();
        for (hunt_minutes, expected) in [(30, "--minutes 30 --storms 3"), (0, "--storms 3")] {
            let path = work.write(&ArwenRunConfig {
                hunt_minutes,
                ..cfg.clone()
            });
            let output = Command::new(python()).arg("-B").arg(path).output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(fs::read_to_string(work.0.join("flags")).unwrap(), expected);
        }
        let lines = fs::read_to_string(work.0.join("events.jsonl")).unwrap();
        let events: Vec<Value> = lines
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert!(
            events
                .iter()
                .any(|e| e["stage"] == "hunt" && e["event"] == "progress")
        );
        assert_eq!(events.last().unwrap()["stage"], "done");
    }

    #[test]
    fn wheel_315_reuses_sealed_boundaries_and_hunts_the_parent() {
        let work = Work::new("prepared");
        let package = work.0.join("gpuwm");
        fs::create_dir(&package).unwrap();
        fs::write(package.join("__init__.py"), "__version__ = '3.1.5'").unwrap();
        fs::write(
            package.join("cli.py"),
            r#"
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index("--outdir") + 1]) if "--outdir" in args else None
root = Path.cwd().parent.parent
assert os.environ["GPUWM_HISTORY_COMPRESSION"] == "none"
if args[0] == "domain":
    assert args[args.index("--source")+1] == "hrrr-prs"
    Path("forecast.toml").write_text("[shared]\n[[domain]]\n")
elif args[0] == "go":
    assert "--no-soundings" in args and "--prepared-store" not in args
    assert args[args.index("--history-compression")+1] == "none"
    if "--prepare-only" in args:
        assert args[args.index("--data-dir")+1] == str(root / "arwen-data")
        assert args[args.index("--transport")+1] == "aws"
        assert out.parent == root / "arwen-prepared"
        bundle = out / "run-stamp" / "bundle"
        bundle.mkdir(parents=True)
        (bundle.parent / "prepare-only.json").write_text(json.dumps({"prepared_root": str(bundle)}))
    else:
        assert Path(args[args.index("--prepared-root")+1]).is_dir()
        out.mkdir()
else:
    assert args[:2] == ["hunt", str(Path.cwd() / "run")]
    assert Path(args[1]).is_dir() and "--transport" not in args
    out.mkdir()
"#,
        )
        .unwrap();
        let cfg = ArwenRunConfig {
            launch_mode: ArwenLaunchMode::HuntStorm,
            init_source: ArwenInitSource::HrrrPrs,
            reanalysis_cycle_utc: "2024-05-21 18:00Z".into(),
            geog_root: work.0.display().to_string(),
            ..Default::default()
        };
        for name in ["cold", "repeat"] {
            let dir = work.0.join("arwen").join(name);
            fs::create_dir_all(&dir).unwrap();
            let script = dir.join(SCRIPT);
            fs::write(&script, generate_hrrr_orchestrator_script(&cfg, &dir)).unwrap();
            let output = Command::new(python())
                .env("PYTHONPATH", &work.0)
                .arg("-B")
                .arg(script)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(dir.join("hunt").is_dir());
            let events = fs::read_to_string(dir.join("events.jsonl")).unwrap();
            assert_eq!(events.contains("Reusing prepared"), name == "repeat");
        }
    }

    #[test]
    fn wheel_315_runs_era5_case_data_without_prepare_only_or_data_dir() {
        let work = Work::new("era5-case-data");
        let package = work.0.join("gpuwm");
        fs::create_dir(&package).unwrap();
        fs::write(package.join("__init__.py"), "__version__ = '3.1.5'").unwrap();
        fs::write(
            package.join("cli.py"),
            r#"
import sys
from pathlib import Path
args = sys.argv[1:]
if args[0] == "domain":
    assert args[args.index("--source") + 1] == "era5"
    assert args[args.index("--grid") + 1] == "600x600"
    assert args[args.index("--tiles") + 1] == "auto"
    assert "--point-extent-km" not in args
    Path("forecast.toml").write_text(
        "[shared]\n[[domain]]\n[fetch]\nsource = 'era5'\nera5_provider = 'arco'\n"
        "[case_data]\nforcing = ['data/area/era5-combined.nc']\n"
    )
elif args[0] == "go":
    assert "--prepare-only" not in args, args
    assert "--prepared-root" not in args, args
    assert "--data-dir" not in args, args
    assert "--transport" not in args, args
    assert args[args.index("--products") + 1] == "none"
    assert "--no-soundings" in args
    assert args[args.index("--history-compression") + 1] == "none"
    out = Path(args[args.index("--outdir") + 1])
    out.mkdir(parents=True)
else:
    raise AssertionError(f"unexpected subcommand: {args}")
"#,
        )
        .unwrap();
        let cfg = ArwenRunConfig {
            launch_mode: ArwenLaunchMode::ReanalysisHistorical,
            init_source: ArwenInitSource::Era5,
            reanalysis_cycle_utc: "2013-05-20 18:00Z".into(),
            geog_root: work.0.display().to_string(),
            ..Default::default()
        };
        let dir = work.0.join("arwen").join("moore");
        fs::create_dir_all(&dir).unwrap();
        let script = dir.join(SCRIPT);
        fs::write(&script, generate_hrrr_orchestrator_script(&cfg, &dir)).unwrap();
        let output = Command::new(python())
            .env("PYTHONPATH", &work.0)
            .arg("-B")
            .arg(script)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(dir.join("run").is_dir());
    }

    fn assert_run_succeeded(run: &mut ArwenSupervisedRun) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let exit = loop {
            if let Some(exit) = run.try_wait().unwrap() {
                break exit;
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(25));
        };
        assert!(
            exit.success(),
            "{}",
            fs::read_to_string(&run.stderr_log).unwrap()
        );
    }

    #[test]
    fn flash_nowcast_uses_latest_cycle_and_fast_history_on_all_sources() {
        let work = Work::new("flash");
        let package = work.0.join("gpuwm");
        fs::create_dir(&package).unwrap();
        fs::write(package.join("__init__.py"), "__version__ = '3.1.5'").unwrap();
        fs::write(
            package.join("fetch.py"),
            r#"
from datetime import datetime
from pathlib import Path
def resolve_latest_cycle(source, hours, now):
    assert source == Path.cwd().name and hours == 3
    return datetime(2024, 5, 21, 18)
"#,
        )
        .unwrap();
        fs::write(
            package.join("cli.py"),
            r#"
import json, sys, tomllib
from pathlib import Path
args = sys.argv[1:]
source = Path.cwd().name
interval = 150 if source == "hrrr-prs" else 300
forecast = Path("forecast.toml")
if args[0] == "domain":
    assert args[args.index("--source")+1] == source
    assert args[args.index("--cycle")+1] == "2024-05-21T18"
    assert args[args.index("--grid")+1] == "600x600"
    assert args[args.index("--tiles")+1] == "auto"
    assert int(args[args.index("--history-interval")+1]) == interval
    case = "[case_data]\n" if source == "era5" else ""
    forecast.write_text(f"[shared]\n[[domain]]\n[fetch]\nsource = '{source}'\n{case}")
else:
    assert args[0] == "go"
    data = tomllib.loads(forecast.read_text())
    assert data["domain"][0]["history_interval_s"] == interval
    assert data["tiles"]["mode"] == "auto"
    assert "--no-soundings" in args
    assert args[args.index("--history-compression")+1] == "none"
    assert args[args.index("--products")+1] == "none"
    out = Path(args[args.index("--outdir")+1])
    if source == "era5":
        assert "--prepare-only" not in args and "--data-dir" not in args
        assert "--prepared-root" not in args
    elif "--prepare-only" in args:
        bundle = out / "run-stamp" / "bundle"
        bundle.mkdir(parents=True)
        (bundle.parent / "prepare-only.json").write_text(json.dumps({"prepared_root": str(bundle)}))
        sys.exit(0)
    else:
        assert Path(args[args.index("--prepared-root")+1]).is_dir()
    out.mkdir()
"#,
        )
        .unwrap();
        let runtime = ArwenEnvironment {
            available: true,
            python_exe: Some(python()),
            arwen_repo: Some(work.0.clone()),
            ..Default::default()
        };
        for init_source in [
            ArwenInitSource::Hrrr,
            ArwenInitSource::HrrrPrs,
            ArwenInitSource::Gfs,
            ArwenInitSource::Era5,
        ] {
            let cfg = ArwenRunConfig {
                launch_mode: ArwenLaunchMode::FlashDaNowcast,
                init_source,
                reanalysis_cycle_utc: "ignored for nowcasts".into(),
                scan_interval_min: if init_source == ArwenInitSource::HrrrPrs {
                    2.5
                } else {
                    15.0
                },
                geog_root: work.0.display().to_string(),
                ..Default::default()
            };
            let plan = HrrrRunPlanSummary::from(&cfg);
            assert_eq!(plan.cycle_utc, "latest");
            assert_eq!(plan.source, init_source.as_cli_str());
            let dir = work.0.join("arwen").join(plan.source);
            let mut run = spawn_hrrr_or_reanalysis_run(&runtime, &cfg, &dir).unwrap();
            assert_run_succeeded(&mut run);
            assert!(dir.join("run").is_dir());
        }
    }

    #[test]
    fn native_go_resolves_cycles_replaces_settings_and_accepts_the_wheel_flag() {
        for mode in [
            ArwenLaunchMode::Hrrr1kmLive,
            ArwenLaunchMode::ReanalysisHistorical,
        ] {
            let work = Work::new("native go");
            let package = work.0.join("gpuwm");
            fs::create_dir(&package).unwrap();
            fs::write(package.join("__init__.py"), "").unwrap();
            fs::write(
                package.join("fetch.py"),
                r#"
from datetime import datetime
def resolve_latest_cycle(source, hours, now):
    assert source == 'hrrr' and hours == 3
    return datetime(2024, 5, 21, 18)
"#,
            )
            .unwrap();
            fs::write(package.join("cli.py"), r#"
import os, sys, tomllib
from pathlib import Path
args = sys.argv[1:]
assert os.environ["GPUWM_WRFOUT_WRITER"] == "rust"
assert Path(os.environ["GPUWM_GEOG_ROOT"]) == Path.cwd()
config = Path("forecast.toml")
if args[0] == "domain":
    assert args[args.index("--cycle") + 1] == "2024-05-21T18"
    assert args[-2:] == ["--out", config.name]
    if "--tiles" in args:
        assert args[args.index("--grid") + 1] == "600x600"
        assert args[args.index("--tiles") + 1] == "auto"
        print("gpuwm: error: unrecognized arguments: --tiles auto")
        sys.exit(2)
    if "--grid" in args:
        print("gpuwm: error: unrecognized arguments: --grid 600x600")
        sys.exit(2)
    assert args[args.index("--point-extent-km") + 1] == "600"
    assert "auto" not in args and "600x600" not in args
    config.write_text("[experiment]\nrun_seconds = 10800.0\n[shared]\n mp_physics=8\nenable_severe_diagnostics=false\n[tiles]\nmode='off'\n[[domain]]\nhistory_interval_s=3600\n")
else:
    assert args[:6] == ["go", config.name, "--outdir", str(Path.cwd() / "run"), "--geog-root", str(Path.cwd())]
    assert args[6:8] == ["--data-dir", str(Path.cwd().parent / "arwen-data")]
    if "--transport" in args:
        assert args[8:10] == ["--transport", "aws"]
        print("gpuwm: error: unrecognized arguments: --transport aws")
        sys.exit(2)
    assert args[8:13] == ["--prepared-store", str(Path.cwd().parent / "arwen-prepared"),
                          "--no-soundings", "--history-compression", "none"]
    if args[13:] == ["--render-products", "none"]:
        Path("attempt").touch()
        print("gpuwm: error: unrecognized arguments: --render-products none")
        sys.exit(2)
    assert Path("attempt").exists() and args[13:] == ["--products", "none"]
    data = tomllib.loads(config.read_text())
    assert data["shared"] == {"mp_physics":18, "enable_severe_diagnostics":True}
    assert data["tiles"]["mode"] == "auto" and data["domain"][0]["history_interval_s"] == 150
    path = Path("run/run-stamp/chain/run/wrfout/wrfout_d01_2024-05-21_18_00_00")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"frame")
"#).unwrap();
            let cfg = ArwenRunConfig {
                launch_mode: mode,
                reanalysis_cycle_utc: "2024-05-21 18:00Z".into(),
                scan_interval_min: 2.5,
                geog_root: work.0.display().to_string(),
                ..Default::default()
            };
            let runtime = ArwenEnvironment {
                available: true,
                python_exe: Some(python()),
                arwen_repo: Some(work.0.clone()),
                ..Default::default()
            };
            let mut run = spawn_hrrr_or_reanalysis_run(&runtime, &cfg, &work.0).unwrap();
            assert_run_succeeded(&mut run);
            assert_eq!(run.poll_outputs().len(), 1);
            assert!(run.poll_outputs().is_empty());
        }
    }

    #[test]
    fn hunt_orders_frames_and_upgrades_each_storm_independently() {
        let work = Work::new("nests");
        let root = work.0.join("hunt");
        let write = |name: &str| {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, b"frame").unwrap();
            path
        };
        let mut seen = HashSet::new();
        let early = write("forecast/run/wrfout/wrfout_d01_2024-05-21_18_00_00");
        write("forecast/run/wrfout/wrfout_d01_2024-05-21_18_10_00");
        let outer = write("S1/outer/move/001/wrfout_d02_2024-05-21_18_10_00");
        let other = write("S2/fine/wrfout_d03_2024-05-21_18_05_00.nc");
        write("S1/fine/wrfout_d03_2024-05-21_18_10_00.part");
        assert_eq!(
            scan_forecast_outputs(&root, &mut seen),
            [early, other, outer]
        );
        let fine = write("S1/fine/wrfout_d03_2024-05-21_18_10_00");
        let second = write("S2/outer/wrfout_d02_2024-05-21_18_10_00");
        assert_eq!(scan_forecast_outputs(&root, &mut seen), [fine, second]);
        assert!(scan_forecast_outputs(&root, &mut seen).is_empty());
    }

    #[test]
    fn live_hrrr_defaults_and_native_domain() {
        let cfg = ArwenRunConfig {
            reanalysis_cycle_utc: "ignored for live".into(),
            duration_hours: 0.5,
            ..Default::default()
        };
        let summary = HrrrRunPlanSummary::from(&cfg);
        assert_eq!(summary.cycle_utc, "latest");
        assert_eq!(summary.source, "hrrr");
        assert!(summary.physics_profile.starts_with("nssl2-mp18-"));
        let Some(env) = arwen() else { return };
        let work = Work::new("live");
        let toml = work.domain(&cfg, &env);
        for line in [
            "mp_physics = 18",
            "dx = 1000.0",
            "nx = 600",
            "ny = 600",
            "run_seconds = 1800.0",
            "history_interval_s = 300.0",
            "hours = 1",
            "[tiles]\nmode = \"auto\"",
            "time_step = ",
        ] {
            assert!(toml.contains(line), "{line}");
        }
        assert!(!toml.contains("tile_nx"));
        if work.0.join("forecast.toml").exists() {
            assert!(toml.contains("enable_severe_diagnostics = true"));
            assert!(work.0.join("forecast.namelist.wps").is_file());
            assert!(work.0.join("forecast.namelist.input").is_file());
            return;
        }
        assert!(toml.contains("[output]\nhistory_vars = "));
        let target: Value =
            serde_json::from_slice(&fs::read(work.0.join("experiment.d01-target.json")).unwrap())
                .unwrap();
        assert_eq!(target["ref_lat"], cfg.center_lat);
        assert_eq!(target["ref_lon"], cfg.center_lon);
        let wps = fs::read_to_string(work.0.join("namelist.wps")).unwrap();
        assert!(wps.contains("e_we") && wps.contains("= 601,"));
        assert!(work.0.join("experiment.namelist.input").is_file());
    }

    #[test]
    fn historical_sources_and_tile_modes() {
        let Some(env) = arwen() else { return };
        for source in [
            ArwenInitSource::Gfs,
            ArwenInitSource::Hrrr,
            ArwenInitSource::HrrrPrs,
            ArwenInitSource::Era5,
        ] {
            let mut cfg = ArwenRunConfig {
                launch_mode: ArwenLaunchMode::ReanalysisHistorical,
                reanalysis_cycle_utc: "2024-05-21 18:00Z".into(),
                init_source: source,
                duration_hours: 12.0,
                scan_interval_min: 2.5,
                ..Default::default()
            };
            cfg.tiles.mode = if source == ArwenInitSource::Era5 {
                ArwenTileMode::Off
            } else {
                ArwenTileMode::On
            };
            cfg.tiles.store = ArwenTileStore::Device;
            cfg.tiles.write_mode = ArwenTileWriteMode::Shadow;
            let work = Work::new(source.as_cli_str());
            let toml = work.domain(&cfg, &env);
            assert!(toml.contains(&format!("source = \"{}\"", source.as_cli_str())));
            assert!(toml.contains("start_time = 2024-05-21T18:00:00"));
            assert!(toml.contains("cycle = \"2024-05-21T18\""));
            assert!(toml.contains("run_seconds = 43200.0"));
            assert!(toml.contains("hours = 12"));
            assert!(toml.contains("history_interval_s = 150.0"));
            let tiles = toml.split_once("[tiles]").unwrap().1.trim();
            if cfg.tiles.mode == ArwenTileMode::Off {
                assert_eq!(tiles, "mode = \"off\"");
            } else {
                assert_eq!(
                    tiles,
                    "mode = \"on\"\ntile_nx = 128\ntile_ny = 128\nnbuffers = 1\nstore = \"device\"\nwrite_mode = \"shadow\""
                );
            }
        }
    }

    #[test]
    fn extended_cycle_and_fractional_clocks() {
        let Some(env) = arwen() else { return };
        for (hours, minutes, seconds, interval, leads) in
            [(48.0, 5.0, 172800, 300, 48), (1.33, 2.1, 4788, 126, 2)]
        {
            let cfg = ArwenRunConfig {
                launch_mode: ArwenLaunchMode::ReanalysisHistorical,
                reanalysis_cycle_utc: "2024-05-21 18:00Z".into(),
                duration_hours: hours,
                scan_interval_min: minutes,
                ..Default::default()
            };
            let work = Work::new(&format!("clock-{seconds}"));
            let toml = work.domain(&cfg, &env);
            assert!(toml.contains(&format!("history_interval_s = {interval}.0")));
            assert!(toml.contains(&format!("run_seconds = {seconds}.0")));
            assert!(toml.contains(&format!("hours = {leads}\n")));
            let prefix = if work.0.join("forecast.toml").exists() {
                "forecast"
            } else {
                "experiment"
            };
            let namelist =
                fs::read_to_string(work.0.join(format!("{prefix}.namelist.input"))).unwrap();
            assert!(
                namelist
                    .split_whitespace()
                    .collect::<String>()
                    .contains("cu_physics=1,")
            );
        }
    }

    #[test]
    fn supervised_errors_before_download() {
        let Some(env) = arwen() else { return };
        for (name, cycle, stage) in [
            ("invalid", "2024-05-21 18:30Z", "resolve"),
            ("missing", "2024-05-21 18:00Z", "geog_missing"),
        ] {
            let work = Work::new(name);
            let cfg = ArwenRunConfig {
                launch_mode: ArwenLaunchMode::ReanalysisHistorical,
                reanalysis_cycle_utc: cycle.into(),
                geog_root: work.0.join("absent").to_string_lossy().into_owned(),
                ..Default::default()
            };
            let mut run = spawn_hrrr_or_reanalysis_run(&env, &cfg, &work.0).unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            let status = loop {
                if let Some(status) = run.try_wait().unwrap() {
                    break status;
                }
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(25));
            };
            assert!(!status.success());
            let lines = run.poll_events().unwrap();
            let stderr = fs::read_to_string(&run.stderr_log).unwrap();
            assert!(!lines.is_empty(), "{stderr}");
            let last: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
            assert_eq!(last["event"], "error");
            assert_eq!(last["stage"], stage, "{stderr}");
            if stage == "geog_missing" {
                assert_eq!(
                    last["message"],
                    "WPS_GEOG missing — click Download WRF Geog in ArWen Studio"
                );
            }
            assert!(!work.0.join("data").exists());
            assert!(run.poll_outputs().is_empty());
        }
    }
}
