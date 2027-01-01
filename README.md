# VibeRadarIO v0.2.0

> **Vibe-coded name. Hand-written CUDA PTX.** *467 global radars, 3D volumetric ray-marching, vertical RHI cross-sections, live ArWen GPU WRF weather simulation with out-of-core tile streaming, and 8,000+ sweeps in VRAM — zero API keys, Windows & Linux.*

[Download for Windows or Linux](https://github.com/FahrenheitResearch/VibeRadarIO/releases) · [Keyboard shortcuts](#keyboard-shortcuts) · [RTX 3080 benchmarks](#rtx-3080-benchmarks) · [Build from source](#build-from-source)

**Source build status.** This guide covers v0.2.0. The current workspace still reports v0.1.0. Its desktop app has yet to connect the 3D, RHI, and ArWen panels, the `3` and `X` shortcuts, Rotation Tracks, and mPING reports.

## Quick start

Download the x64 binary for your platform and `SHA256SUMS` from the same release.

- **Windows x64** — Run `Get-FileHash .\VibeRadarIO.exe -Algorithm SHA256` in PowerShell. Compare the hash with the `VibeRadarIO.exe` entry in `SHA256SUMS`, then double-click the executable.
- **Linux x64** — From the download directory, verify the checksum and launch the app.

```bash
sha256sum --check --ignore-missing SHA256SUMS &&
chmod +x VibeRadarIO-linux-x64 &&
./VibeRadarIO-linux-x64
```

VibeRadarIO runs on the CPU with Rayon. On NVIDIA systems it loads the CUDA driver dynamically (`nvcuda.dll` or `libcuda.so.1`). The radar renderer needs no CUDA toolkit. Press **`G`** to compare the two renderers.

On launch, the app streams up to 180 archived KTLX volumes from the **May 20, 2013 Moore, Oklahoma EF5 outbreak**. Press **`Space`** to pause, **`4`** to compare four products, or **`Ctrl+K`** to pick a live radar.

## Explore a storm in 3D

**3D volumetric CUDA PTX ray-marching.** Press **`3`** to cycle through **2D → 3D → 2D+3D split view**. Drag to orbit, scroll to zoom, and double-click to reset the camera. Gradient lighting reveals the shape of the storm. In **3D Controls**, move **Slice X**, **Slice Y**, or **Ceiling Z** to cut away the outer echoes and inspect the core.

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

## ArWen GPU WRF live simulator

On Windows and Linux, **ArWen GPU WRF Live Simulator & Radar Forge** offers three ways to feed simulated radar volumes into the workstation.

| Mode | How to use it |
| --- | --- |
| **Live 3D Storm Sim** | Choose a classic EF5 supercell with a hook and debris signature, a splitting supercell pair, or a derecho bow echo with bookend vortices. This zero-install, built-in convective simulator takes **7.2–9.9 ms** to generate a 12-tilt dual-pol volume. Set the scan interval and playback cadence independently. |
| **Real ArWen GPU WRF** | Install [ArWen (`gpuwm`)](https://github.com/FahrenheitResearch/arwen) separately for CUDA WRF-ARW forecasts. Select the `gpuwm` or Python executable, click **Probe ArWen**, then choose the model domain, grid spacing, and physics. The bridge converts model reflectivity and winds into radar scans. |
| **Watch wrfout Dir** | Point the app at an existing forecast's output directory to follow new `wrfout_d0*` files as they arrive. |

### Out-of-core tile streaming

For large **500 m or 1 km** domains on **8–24 GB NVIDIA GPUs**, start with **Auto**. When the full grid exceeds the VRAM budget, ArWen can keep the domain in pinned host RAM and stream smaller tiles through the GPU. Check the memory estimate against available VRAM and host RAM. **Force On** exposes tile dimensions, buffering, and storage controls.

Use **Copy [tiles]** to reuse the settings in an ArWen configuration. For automatic tile selection, use this block.

```toml
[tiles]
mode = "auto"
```

### Write real radar files as you go

Enable **Export simulated radar volumes to disk** and choose an output directory. Each scan produces two files.

- **`.nc`** — A pure-Rust NetCDF-3 CfRadial writer produces files verified readable in Py-ART, xradar, GURT, RURT, and VibeRadarIO.
- **`.vrio`** — A lossless snapshot preserves the simulated radar volume for replay.

Click **Switch Back to Live NEXRAD (467 Sites)** to return to **467 live global radars** in one step.

## Live radar, maps, and reports

- **467 global sites.** [recast-radar-tools](https://github.com/recastsystems/recast-radar-tools) supplies US WSR-88D, 45 TDWR, research feeds, and 240 international radars. Stream live NEXRAD Level II chunks or download historical volumes from AWS S3 over 32 parallel streams with local disk caching.
- **Archives and local files.** Replay Moore, El Reno, Mayfield, Rolling Fork, Greenfield, Bridge Creek–Moore, Joplin, or the 24-hour KTLX marathon. Load local folders in parallel for Level II, Level III, ODIM_H5, CfRadial, DORADE, BUFR, and JMA data.
- **Zero-API-key OpenFreeMap native vector map.** A Rust decoder reads vector tiles directly. Water and roads sit beneath radar echoes. County and state boundaries, highway shields, and city labels stay visible above them. Offline coverage includes 51,437 US state boundary segments and 121 cities. Other basemaps include Esri Dark Gray, Esri Satellite, and OpenStreetMap Dark.
- **Live NWS warnings and mPING storm reports.** Click a warning polygon to read the NWS bulletin. Compare radar signatures with crowdsourced reports of hail, wind damage, flooding, and tornadoes. For authorized mPING API access, set `MPING_API_KEY`. Radar and OpenFreeMap need no key.
- **Measurements.** Use range rings, the great-circle distance and bearing ruler, and the multi-product cursor inspector with 4/3-Earth beam geometry.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `3` | Cycle 2D → 3D → 2D+3D split view |
| `X` | Draw or redraw an A→B RHI slice |
| `G` | Switch CUDA PTX ↔ CPU Rayon when CUDA is available |
| `Ctrl+K` | Open the 467-site picker |
| `1` / `2` / `4` | Show one, two, or four synchronized panes |
| `↑` / `↓` | Move up or down one elevation tilt |
| `Space` | Play or pause the timeline |
| `←` / `→` | Step to the previous or next volume |
| `R` | Toggle the distance and bearing ruler |
| `C` / `Home` | Recenter on the active radar / reset zoom |
| `Esc` | Close a dialog or clear the ruler |

## RTX 3080 benchmarks

Verified on an **NVIDIA GeForce RTX 3080 10 GB** and **AMD Ryzen 9 9950X3D**. The 3D renderer builds the volume once and reuses it as the camera moves. Orbit and scrub rates measure rendering throughput.

| Operation | Result |
| --- | --- |
| CUDA PTX volume build, 256×256×96 | **0.35 ms** |
| CUDA PTX ray-march, 960×600 | **1.03 ms** · **~850 FPS** orbiting |
| Vertical RHI cross-section | **0.024 ms** (24 µs) |
| Multi-tilt PTX products, 1280×720 | **0.90 ms** · **3,686,400/3,686,400 pixels bit-exact** across CREF, Echo Tops, VIL, and MESH |
| Built-in storm simulator, 12-tilt dual-pol volume | **7.2–9.9 ms** per volume |
| 2,000 Super-Res sweeps, 720×1200 | **1,653 MB** VRAM · **505 ms** preload (3.20 GB/s) |
| 100 bilinear VRAM scrubs, 1280×720, PTX + readback | **0.539 ms** median (1,857 FPS) · 0.363 ms minimum |
| Single-sweep PTX render | **0.178 ms** |
| PTX TDS, mesocyclone, and hail detection | **0.108 ms** (107.5 µs) |
| PTX Doppler velocity dealiasing | **0.410 ms** |
| CPU Rayon render, 1280×720 | **0.572 ms** nearest · **0.710 ms** bilinear |
| 2,000-frame, four-product storm synthesis | **0.240 s** (~999 MB RAM) |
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

On a CUDA-capable NVIDIA system, run the workspace suite including GPU tests with `cargo test --locked --release --workspace -- --test-threads=1`.

## License

MIT — see [LICENSE](LICENSE).
