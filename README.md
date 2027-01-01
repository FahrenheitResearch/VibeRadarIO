# VibeRadarIO v0.2.5

*Vibe-coded name. Hand-written CUDA PTX.*

Follow a supercell from its first radar echo to a one-hour nowcast. VibeRadarIO brings live and archived radar, 3D storm structure, atmospheric soundings and local forecast verification to one map on **Windows and Linux**.

[Download x64 builds](https://github.com/FahrenheitResearch/VibeRadarIO/releases) · [Quick start](#quick-start) · [FlashDA](#flashda-and-4denvar) · [Shortcuts](#keyboard-shortcuts) · [RTX 3080 benchmarks](#rtx-3080-benchmarks) · [Build from source](#build-from-source)

## Quick start

Download the binary and `SHA256SUMS` from the same release. On **Windows x64**, run `Get-FileHash .\VibeRadarIO.exe -Algorithm SHA256` in PowerShell. Compare the hash with the `VibeRadarIO.exe` entry, then open the executable. On **Linux x64**, run the following in the download directory.

```bash
sha256sum --check --ignore-missing SHA256SUMS &&
chmod +x VibeRadarIO-linux-x64 &&
./VibeRadarIO-linux-x64
```

The radar viewer runs on the CPU with Rayon. On NVIDIA systems it loads the CUDA driver dynamically, so the viewer needs no CUDA toolkit. Press `G` to switch renderers when CUDA is available.

1. **Replay Moore.** The opening KTLX archive covers the May 20, 2013 Moore, Oklahoma EF5. Press `Space` to pause and `4` for four synchronized products. For current observations, open `Ctrl+K` and choose **Switch to live radar**.
2. **Inspect the storm.** Hover over the hook echo and follow the crosshairs across panes. Press `X` and drag a line through the core to see its vertical structure.
3. **Check a nowcast.** With reflectivity loaded, press `F` and choose **Launch 5-Min FlashDA Sim**. Once simulated frames arrive, open **OBS | SIM** with `C` and select **Swipe**.

## Next-Gen Obsidian Frosted-Glass Weather OS

The full-bleed map canvas fills **100% of the window**, edge to edge. Floating obsidian-glass HUD islands have specular rims one physical pixel wide. On Windows, `Segoe UI Variable` and `Cascadia Mono` keep labels and tabular telemetry numerals aligned as values change.

All 20 canvas and glass token pairs pass [WCAG 2.1 AA contrast checks](crates/rs-app/src/theme.rs). **19 pairs measure ≥ 5.32:1**. Crimson on glass measures 5.30:1.

### Find and follow a cell

- **Command Palette** · Press `Ctrl+K` for Raycast-style search across **467 radar sites**, **26 SOTA mesoanalysis fields**, **15 presets**, **70 NWS RAOB stations** and **8 tactical raster layers**. Instant actions launch a forecast, refresh surface observations or export the active view.
- **Active Storm Threats Banner** · Click a threat once for a smooth fly-to. Synchronized hover crosshairs mark the same geographic point in **Dual**, **Quad** and **OBS | SIM** side-by-side views.
- **Floating Cursor Telemetry Probe** · Press `I` to toggle the probe. Its zero-allocation sampling path takes **202 ns**. Live dual-pol callouts flag nearby 3D tornado debris signature (TDS) candidates and differential reflectivity (ZDR) columns.
- **Cinema Timeline Scrubber** · Source-tinted keyframe ticks distinguish observed and simulated scans. Drag through the sequence, then use `←` and `→` to inspect individual volumes.

### OBS | SIM Swipe Curtain

Press `C` and choose **Swipe**. Use **Match NEXRAD** to load observations for the simulation window. Drag the curtain across the storm to reveal observed radar on the left and simulated radar on the right. Both sides keep the same map scale. Switch products inline to check another signature without moving the curtain.

For matched scans, the live verification strip reports the critical success index (**CSI**), probability of detection (**POD**) and false alarm ratio (**FAR**) for 35 dBZ echoes. Compare the fractions skill score (**FSS**) at **10, 25 and 50 km** to see how agreement changes with neighborhood size.

### Explore a storm in 3D

**3D Volumetric Supercell Viewer** · Press `3` to cycle through 2D, split view and 3D. Drag to orbit, scroll to zoom and use the Orbit Compass to stay oriented. Jump to `Hook`, `Vault`, `Top-Down` or `Side`. Move the **BWER Cutaway** sliders along X and Y and lower the Z-cap to expose a bounded weak echo region inside the storm.

**Interactive RHI Cross-Section** · Press `X` and drag an A→B transect. Hover over a pixel to read its value, height and distance. Switch among `REF`, `VEL`, `CC` and `ZDR` without redrawing the line. The **0 °C** freezing level follows the live SHARPpyRS sounding when available. The `STD` label marks the fallback height.

### Export and recovery

- **Lossless, pure-Rust export** · `Ctrl+P` saves a branded PNG snapshot of the active pane at up to **4K** (3,840 px on the long edge). In `Ctrl+K`, choose **Export 5-Min Nowcast APNG Loop** for up to 12 frames at the current playback rate, capped at 1,920 px on the long edge. Captions include the site, product and UTC time.
- **Adaptive anti-collision HUD layout** · The [layout solver](crates/rs-app/src/layout_engine.rs) positions floating controls as the window and display scale change. Validation covered **9,600 resolution × DPI combinations** and **500,000 fractional-scale stress cases**.
- **Crash-Guard** · Guarded UI passes can recover from panics. Windows diagnostics go to `%LOCALAPPDATA%\VibeRadarIO\crash.log`. Atomic writes to `prefs.json` preserve the last complete set of preferences.

## FlashDA and 4DEnVar

**FlashDA + 4DEnVar targets a 7-second analysis cycle on consumer NVIDIA GPUs with 8–10 GB of VRAM.** The radar-only nowcast can start from loaded reflectivity without installing ArWen. Full assimilation uses a 3D WRF background.

1. **Stage 1 · 3D Cressman radar analysis.** Hand-written CUDA PTX maps radar observations onto the model grid in **7.85–9.46 ms** on an RTX 3080. Physical cloud analysis adjusts hydrometeors, heating and moisture and suppresses spurious echoes in clear air.
2. **Stage 2 · Localized 4DEnVar.** The ensemble refines the analysis across the observation window. Keeping the ensemble in host memory leaves GPU space for the radar volumes.
3. **Five-minute rapid refresh.** Press `D` to monitor cycles and toggle auto-cycling. Two-pass Barnes objective analysis blends ASOS/METAR surface observations into the model. Press `B` for a manual surface refresh. Nowcast frames extend to **+60 minutes** at five-minute intervals.

### Frontier severe weather science

Press `M` to combine shaded fields, contours and wind barbs. Use the Command Palette to add tactical rasters for analysis increments, ensemble spread, exceedance probabilities and vorticity.

| Question | Diagnostics |
| --- | --- |
| Where can storms initiate? | Moisture flux convergence (MFC), frontogenesis, dryline and outflow boundary detection |
| How much energy is available? | Entraining CAPE (ECAPE), surface and mixed-layer CAPE, inhibition and downdraft CAPE (DCAPE) |
| What feeds the updraft? | 0–500 m storm-relative helicity (SRH), Streamwise %, effective inflow layer (EIL), effective SRH (ESRH), STP-Eff and SCP |
| Where is rotation developing? | 3D non-hydrostatic vertical perturbation pressure gradient force (VPPGF) for dynamic suction, 3D vorticity tilting and stretching, and TPI |
| How deep are the signatures? | Dual-pol ZDR column height above freezing and 3D TDS lofting depth |
| Where is the cell headed? | WSR-88D SCIT-style storm tracking with forecast cones at +15, +30, +45 and +60 minutes |

**SHARPpyRS Sounding Studio** · Press `S` to open the Skew-T and hodograph. The sounding physics engine was written from the ground up in Rust and runs in **0.168 ms**. Fetch live radiosonde observations from **70 NWS RAOB stations** without an API key or inspect a model profile.

### ArWen forecasts and storage

Press `A` and choose **One-Click Setup ArWen 3.1.5 + WRF Geog (~1.3 GB)**. Local model runs need an NVIDIA GPU, a CUDA 12 or 13 compatible driver and Python 3.11+ with `venv` and pip on PATH. The installer creates a private [gpuwm](https://pypi.org/project/gpuwm/3.1.5/) environment. Allow about **18 GB** for expanded geography, plus space for Python packages and model output.

| Mode | Workflow |
| --- | --- |
| **HRRR 1 km** | Start from a recent cycle and set the domain, grid spacing, duration and output interval. Use **Auto** tiling to stream large grids through VRAM from host RAM. |
| **Hunt Storm** | Follow up to three rotating storms with 300 m or 100 m moving nests. |
| **Reanalysis** | Replay an archived UTC cycle from HRRR, HRRR Pressure, GFS or ERA5. ERA5 requires CDS credentials. |
| **Watch Dir** | Follow existing NetCDF-3 or NetCDF-4/HDF5 WRF history, or play radar-only `.arwgrid` and `.vrio` files. |

**C: drive auto-prune** removes generated `wrfout_d0*` scratch files after decoding into RAM/VRAM. Hunt runs can retain files until completion. Watched files and explicit exports are preserved. Enable **Export radar volumes** to keep CfRadial `.nc` and lossless `.vrio` copies in a separate directory.

## Radar products and data

| Group | Products |
| --- | --- |
| Reflectivity and motion | `REF` reflectivity · `VEL` base velocity · `SRV` storm-relative velocity · `SW` spectrum width |
| Dual polarization | `CC` correlation coefficient · `ZDR` differential reflectivity · `PHI` differential phase |
| Rotation | `AZS` azimuthal shear |
| Multi-tilt | `CREF` composite reflectivity · `ET` 18 dBZ echo tops · `VIL` vertically integrated liquid · `MESH` maximum expected size of hail |

- **Feeds and archives** · [recast-radar-tools](https://github.com/recastsystems/recast-radar-tools) supplies WSR-88D, TDWR, research and international feeds. Stream live NEXRAD Level II data, replay cached archives or open local Level II, Level III, ODIM_H5, CfRadial, DORADE, BUFR and JMA files.
- **Maps and reports** · Radar and OpenFreeMap vector tiles need no API key. Click an NWS warning polygon to read the bulletin. For authorized mPING storm reports, set `MPING_API_KEY`.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Ctrl+K` | Open the Command Palette |
| `Space` · `←` / `→` | Play or pause · step backward or forward one volume |
| `↑` / `↓` | Raise or lower the elevation tilt |
| `1` / `2` / `4` | Select Single, Dual or Quad panes |
| `C` | Toggle OBS / SIM comparison, then select **Split** or **Swipe** |
| `3` | Cycle 2D → split 2D/3D → 3D |
| `X` | Draw or redraw an A→B range-height cross-section |
| `I` · `Tab` | Toggle the cursor probe · toggle the inspector drawer |
| `T` · `R` | Toggle storm cones and boundaries · toggle the distance and bearing ruler |
| `Shift+C` · `Home` | Recenter on the radar · reset zoom |
| `F` · `A` | Open FlashDA setup · open or close ArWen Studio |
| `D` · `B` | Toggle the assimilation telemetry card · refresh Barnes surface analysis |
| `M` · `S` | Toggle mesoanalysis · open SHARPpyRS Sounding Studio |
| `Ctrl+P` | Export the active pane as a branded PNG |
| `G` | Switch between CUDA PTX and CPU Rayon when CUDA is available |
| `Esc` | Dismiss a dialog or exit the active map tool |

## RTX 3080 benchmarks

**NVIDIA RTX 3080 (10 GB) · Nsight Systems PTX benchmarks · v0.2.5**

The scrub benchmark renders 100 frames from a ring of 2,000 VRAM-resident sweeps. FPS describes render throughput. Kernel timings cover individual operations within the analysis and rendering pipelines.

| Benchmark or release check | Verified result |
| --- | ---: |
| 1280×720 VRAM scrub | **2,695 FPS** · **371 µs** median |
| 2,000-sweep VRAM preload | **626 ms** |
| FlashDA Cressman 3D | **7.85 ms** |
| 2-pass Barnes OI | **259 µs** |
| 3D ray march | **40.3 µs** |
| RHI cross-section | **8.8 µs** |
| 3D vorticity tilting and stretching | **37.9 µs** |
| PTX kernels verified | **19/19** |
| Workspace tests passing | **762** |
| Clippy warnings | **0** |

## Build from source

Use **Rust 1.94+** (edition 2024). On Ubuntu 24.04, install the native dependencies first.

```bash
sudo apt-get update
sudo apt-get install -y libxkbcommon-dev libwayland-dev libgtk-3-dev \
  libxcb-shape0-dev libxcb-xfixes0-dev pkg-config
```

From the workspace root on Windows or Linux, build and run the release binary.

```sh
cargo build --release --bin VibeRadarIO
cargo run --release --bin VibeRadarIO
```

[CI](.github/workflows/ci-release.yml) builds Windows and Linux x64 releases, runs the CPU suite and compiles the CUDA tests. To run the workspace suite and additional GPU checks on an NVIDIA system, use the following commands.

```sh
cargo test --workspace --release -- --test-threads=1
cargo test -p rs-cuda --release -- --include-ignored --test-threads=1
```

## License

[MIT](LICENSE)
