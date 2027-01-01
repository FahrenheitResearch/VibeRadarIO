# VibeRadarIO v0.2.2

Compare live and archived radar, inspect storms in 3D, or run ArWen forecasts on Windows and Linux. The workstation supports 467 radar sites, synchronized maps, vertical cross-sections and GPU-accelerated rendering.

[Download for Windows or Linux](https://github.com/FahrenheitResearch/VibeRadarIO/releases) · [Keyboard shortcuts](#keyboard-shortcuts) · [RTX 3080 benchmarks](#rtx-3080-benchmarks) · [Build from source](#build-from-source)

## Quick start

Download the x64 binary for your platform and `SHA256SUMS` from the same release.

- **Windows x64** — Run `Get-FileHash .\VibeRadarIO.exe -Algorithm SHA256` in PowerShell. Compare the hash with the `VibeRadarIO.exe` entry in `SHA256SUMS`, then double-click the executable.
- **Linux x64** — From the download directory, verify the checksum and launch the app.

```bash
sha256sum --check --ignore-missing SHA256SUMS &&
chmod +x VibeRadarIO-linux-x64 &&
./VibeRadarIO-linux-x64
```

VibeRadarIO starts on the CPU with Rayon and decodes the first cached KTLX volume while the window opens. On NVIDIA systems it loads the CUDA driver dynamically (`nvcuda.dll` or `libcuda.so.1`). The radar renderer needs no CUDA toolkit. Press **`G`** to compare the two renderers.

On launch, the app streams up to 180 archived KTLX volumes from the **May 20, 2013 Moore, Oklahoma EF5 outbreak**. Press **`Space`** to pause, **`4`** to compare four products, or **`Ctrl+K`** to pick a live radar.

For a local forecast, press **A** and choose **One-Click Setup ArWen 3.1.5 + WRF Geog (~1.3 GB)**. You’ll need an NVIDIA GPU, a CUDA 12 or 13 compatible driver and Python 3.11+ on your PATH with `venv` and pip available. On Debian or Ubuntu, install `python3-venv` if needed.

## Explore a storm in 3D

**3D volumetric CUDA PTX ray-marching.** Press **`3`** to cycle through **2D → split view → 3D**. Drag to orbit, scroll to zoom, and double-click to reset the camera. Gradient lighting reveals the shape of the storm. In **3D Controls**, move **Slice X**, **Slice Y**, or **Ceiling Z** to cut away the outer echoes and inspect the core.

**Vertical cross-sections (RHI).** Press **`X`** and drag an **A→B** line across a storm on the map. The range-height indicator plots height against distance along that line. Switch between `REF`, `VEL`, `CC`, and `ZDR` without redrawing it. The **0°C** freezing line (~3.5 km) and **-20°C** hail-growth line (~6.5 km) are approximate height guides.

## 12 radar products

Use synchronized panes to compare products at the same time and location. The first eight products use the selected tilt. The four **multi-tilt severe weather products** combine all available reflectivity tilts using CUDA PTX or CPU Rayon.

| Group | Products |
| --- | --- |
| Reflectivity and motion | `REF` Super-resolution reflectivity · `VEL` Base velocity · `SRV` Storm-relative velocity · `SW` Spectrum width |
| Dual polarization | `CC` Correlation coefficient · `ZDR` Differential reflectivity · `PHI` Differential phase |
| Rotation | `AZS` Azimuthal shear |
| Multi-tilt | `CREF` Composite reflectivity (dBZ) · `ET` Echo Tops at 18 dBZ (kft) · `VIL` Vertically integrated liquid (kg/m²) · `MESH` Maximum expected size of hail (in) |

**Rotation Tracks** follow peaks in azimuthal shear across up to 240 sampled frames. Compare the track with dealiased Doppler velocity and the tornado debris signature (TDS), mesocyclone, and hail detection badges.

## ArWen forecasts and radar assimilation

Press **A** to open **ArWen Studio**. The runtime card shows the detected [gpuwm version](https://pypi.org/project/gpuwm/3.1.5/), Python, CuPy, CUDA, physics bridges, tables and geography. Choose **Probe ArWen** after changing a path.

### One-click setup

Choose **One-Click Setup ArWen 3.1.5 + WRF Geog (~1.3 GB)**. Studio creates a private Python environment, installs `gpuwm[all-cu12]==3.1.5` or `gpuwm[all-cu13]==3.1.5` for the detected driver and runs `gpuwm setup` for prebuilt bridges and Thompson, P3 and Noah tables. Then `gpuwm fetch-geog --datasets wrf` downloads only regional WRF geography. The ~1.3 GB download expands to about 18 GB of geography. Allow additional space for Python wheels and forecast output.

- **Windows** uses `%LOCALAPPDATA%\VibeRadarIO\arwen-venv`.
- **Linux** uses `$XDG_DATA_HOME/VibeRadarIO/arwen-venv` or `$HOME/.local/share/VibeRadarIO/arwen-venv`.

Leave the gpuwm path blank to prefer this environment over PATH and local source trees. An explicit path takes priority. **Upgrade to ArWen 3.1.5** installs into the managed environment and leaves system Python and existing checkouts alone. **Run gpuwm setup** and **Download WRF Geog** are available separately. Studio shows progress, supports cancellation and checks readiness again after each task.

For HRRR, reanalysis and Hunt, Studio resolves the cycle and calls `gpuwm domain` to write `forecast.toml` with your physics, output cadence and tile settings. It runs `gpuwm go` for the parent forecast and `gpuwm hunt` for moving nests, then reads nested WRF history as it arrives. The public forecast modes need no MPAS static archive.

Downloads are shared under `cache/arwen-data`. gpuwm 3.1.5 reserves `--prepared-store` for ensembles, so Studio uses `--prepare-only` and `--prepared-root` to reuse matching boundaries under `cache/arwen-prepared`. Uncompressed history trades disk space for faster streaming. The runtime check runs when you first open Studio.

| Mode | Inputs and output |
| --- | --- |
| **HRRR 1 km** | Start from the latest native HRRR or HRRR Pressure cycle. Choose the radar site, domain, grid spacing, forecast duration and output interval. The default uses a 1 km grid and NSSL two-moment microphysics. |
| **Hunt Storm (300 m / 100 m moving nests)** | With `gpuwm 3.1.5`, track up to three rotating storms from an HRRR or GFS forecast for a set duration or their full lifetime. |
| **Reanalysis** | Select HRRR, HRRR Pressure, GFS or ERA5 and enter an archived UTC cycle as `YYYY-MM-DD HH:00Z`. Presets include Moore, Mayfield, Rolling Fork and Greenfield. ERA5 requires CDS credentials. |
| **Radar DA** | Optional WOOF-RDA 4D-Var or the LETKF tools from a selected ArWen checkout. Launch stays disabled when neither is available. |
| **Watch Dir** | Follow an existing output folder without running a forecast. NetCDF-3 and NetCDF-4/HDF5 `wrfout_d0*` history supplies radar and thermodynamic fields. Use `.arwgrid` or `.vrio` for radar-only playback. |

Choose **HRRR-Next (TEMPO wet hail)** in the Physics suite dropdown to use experimental TEMPO microphysics with MYNN-EDMF, RUC and RRTMG.

### Optional Radar DA

**WOOF-RDA** is a separate proprietary 4D-Var package for `gpuwm-hex` targeting GPUs with 32–96 GB of VRAM. Set `WOOF_RDA_CLI` to the executable or put `woof-rda` on PATH. Studio shows the detected path. Supply the mesh receipt, observations directory, analysis time in UTC and HRRR or RRFS background for a cycle. A selected checkout with `tools/da_nowcast_auto.py` and `tools/da_nowcast.py` also supports LETKF cycling when the standalone CLI is absent. For consumer NVIDIA GPUs, start with **HRRR 1 km** or **Hunt 300m/100m**.

### Real-time SPC-style mesoanalysis and soundings

Each new WRF history file produces a 14-tilt dual-polarization radar volume and a georeferenced analysis of the same model state. The first analysis opens the **MESO** toolbar. Choose a preset or combine shaded fields beneath the echoes with contours and 10 m wind barbs above them. The fields are computed locally from ArWen output.

| Group | Fields |
| --- | --- |
| Instability | Surface-based CAPE, 100 hPa mixed-layer CAPE, surface-based CIN |
| Wind and rotation | 0–1 km and 0–3 km storm-relative helicity, 0–6 km bulk shear, 2–5 km updraft helicity |
| Composite | Significant tornado parameter |
| Surface | 2 m temperature and dewpoint, mean sea-level pressure, 10 m wind speed |

Press **S** and click within the model domain in any map pane to open the **Skew-T and hodograph**. Inspect the temperature, dewpoint, parcel ascent, wind profile and derived parameters. The app retains the latest full WRF volume and hides its map layers on scans with a different valid time.

### Out-of-core tile streaming

For large **500 m or 1 km** domains on **8–24 GB NVIDIA GPUs**, start with **Auto**. When the full grid exceeds the VRAM budget, ArWen can keep the domain in pinned host RAM and stream smaller tiles through the GPU. Check the memory estimate against available VRAM and host RAM. **Force On** exposes tile dimensions, buffering, and storage controls.

Use **Copy [tiles]** to reuse the settings in an ArWen configuration. For automatic tile selection, use this block.

```toml
[tiles]
mode = "auto"
```

### Radar export

Enable **Export radar volumes** and choose an output folder separate from the watched directory. New model volumes are written as NetCDF-3 CfRadial (`.nc`) and lossless `.vrio` snapshots. To save just the current scan, use **Export Scan (.nc)** in the drawer.

Use **Return to live radar** in Studio or choose **Live radar** in the feed menu to stop the model and resume observations.

## Live radar, maps, and reports

- **467 global sites.** [recast-radar-tools](https://github.com/recastsystems/recast-radar-tools) supplies US WSR-88D, 45 TDWR, research feeds, and 240 international radars. Stream live NEXRAD Level II chunks or download historical volumes from AWS S3 over 32 parallel streams with local disk caching.
- **Archives and local files.** Replay Moore, El Reno, Mayfield, Rolling Fork, Greenfield, Bridge Creek–Moore, Joplin, or the 24-hour KTLX marathon. Load local folders in parallel for Level II, Level III, ODIM_H5, CfRadial, DORADE, BUFR, and JMA data.
- **Zero-API-key OpenFreeMap native vector map.** A Rust decoder reads vector tiles directly. Water and roads sit beneath radar echoes. County and state boundaries, highway shields, and city labels stay visible above them. Offline coverage includes 51,437 US state boundary segments and 121 cities. Other basemaps include Esri Dark Gray, Esri Satellite, and OpenStreetMap Dark.
- **Live NWS warnings and mPING storm reports.** Click a warning polygon to read the NWS bulletin. Compare radar signatures with crowdsourced reports of hail, wind damage, flooding, and tornadoes. For authorized mPING API access, set `MPING_API_KEY`. Radar and OpenFreeMap need no key.
- **Measurements.** Use range rings, the great-circle distance and bearing ruler, and the multi-product cursor inspector with 4/3-Earth beam geometry.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `3` | Cycle 2D → split view → 3D |
| `A` | Open or close ArWen Studio |
| `M` | Toggle mesoanalysis controls or the overlay when a grid is loaded |
| `S` | Toggle sounding selection on the map |
| `Tab` | Toggle the inspector drawer |
| `X` | Draw or redraw an A→B RHI slice |
| `G` | Switch CUDA PTX ↔ CPU Rayon when CUDA is available |
| `Ctrl+K` | Open the 467-site picker |
| `1` / `2` / `4` | Show one, two, or four synchronized panes |
| `↑` / `↓` | Move up or down one elevation tilt |
| `Space` | Play or pause the timeline |
| `←` / `→` | Step to the previous or next volume |
| `R` | Toggle the distance and bearing ruler |
| `C` / `Home` | Recenter on the active radar / reset zoom |
| `Esc` | Close a dialog or exit the active map tool |

## RTX 3080 benchmarks

Verified on an **NVIDIA GeForce RTX 3080 10 GB** and **AMD Ryzen 9 9950X3D**. The 3D renderer builds the volume once and reuses it as the camera moves. Orbit and scrub rates measure rendering throughput.

| Operation | Result |
| --- | --- |
| CUDA PTX volume build, 256×256×96 | **0.35 ms** |
| CUDA PTX ray-march, 960×600 | **1.03 ms** · **~850 FPS** orbiting |
| Vertical RHI cross-section | **0.024 ms** (24 µs) |
| Multi-tilt PTX products, 1280×720 | **0.90 ms** · **3,686,400/3,686,400 pixels bit-exact** across CREF, Echo Tops, VIL, and MESH |
| 2,000 Super-Res sweeps, 720×1200 | **1,653 MB** VRAM · **505 ms** preload (3.20 GB/s) |
| 100 bilinear VRAM scrubs, 1280×720, PTX + readback | **0.539 ms** median (1,857 FPS) · 0.363 ms minimum |
| Single-sweep PTX render | **0.178 ms** |
| PTX TDS, mesocyclone, and hail detection | **0.108 ms** (107.5 µs) |
| PTX Doppler velocity dealiasing | **0.410 ms** |
| CPU Rayon render, 1280×720 | **0.572 ms** nearest · **0.710 ms** bilinear |
| Parallel local load of 16 Level II storms | **66.7 ms** |

The VRAM ring stores quantized `u8` polar sweeps (~0.5–1.3 MB each). At the measured sweep size, estimated capacity is **~8,252 sweeps**. Scrubbing reuses resident data without uploading each sweep again.

## Build from source

Use **Rust 1.94+** (edition 2024). On Ubuntu 24.04, install the native dependencies for `eframe` and `egui` first.

```bash
sudo apt-get update
sudo apt-get install -y libxkbcommon-dev libwayland-dev libgtk-3-dev \
  libxcb-shape0-dev libxcb-xfixes0-dev pkg-config
```

Build the `VibeRadarIO` binary from the `rs-app` crate on either platform.

```bash
cargo build --locked --release --bin VibeRadarIO
```

[CI](.github/workflows/ci-release.yml) builds on Windows x64 and Ubuntu 24.04 x64 with Rust 1.94.0. Pushing a `v*` tag publishes both binaries and `SHA256SUMS` after both builds pass. Hosted runners compile the CUDA tests and run the rest of the workspace suite.

```bash
cargo test --locked --release --workspace --exclude rs-cuda -- --test-threads=1
cargo test --locked --release -p rs-cuda --no-run
```

On a CUDA-capable NVIDIA system, run the workspace suite and the additional GPU tests.

```bash
cargo test --workspace --release -- --test-threads=1
cargo test -p rs-cuda --release -- --include-ignored --test-threads=1
```

To time decoding, mesoanalysis and radar simulation on one local WRF file, run `cargo run --release -p rs-arwen --example verify_wrfout -- "path/to/wrfout_d01_file"`.

## License

MIT — see [LICENSE](LICENSE).
