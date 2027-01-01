# VibeRadarIO v0.2.5

*Vibe-coded name. Hand-written CUDA PTX.*

Click a storm in the **Active Storm Threats** banner to fly to its location. Press `C` and drag the **OBS | SIM Swipe Curtain** across the core to see where the forecast and radar diverge. Switch products on either side without moving the map.

## Headline highlights

### Obsidian frosted-glass Weather OS

The map fills the window edge to edge. Floating glass HUD islands use specular highlights and native Windows typography in **Segoe UI Variable** and **Cascadia Mono**. Press `Ctrl+K` to open the Command Palette.

- **Probe the same point across products.** Hover crosshairs stay synchronized across panes. Press `I` for the Cursor Telemetry Probe, which samples in **202 ns** with zero allocations.
- **Look inside the storm.** Press `3` to orient the view with the 3D Orbit Compass and use the BWER cutaway to expose a bounded weak echo region. Press `X` to draw an interactive RHI cross-section with the live SHARPpyRS freezing level.
- **Share a scan or a loop.** The pure-Rust exporter produces branded PNG snapshots up to 4K (`Ctrl+P`) and animated APNG loops up to 1,920 pixels on the long edge.
- **Keep your setup.** Preferences save atomically to `prefs.json`. Crash-Guard catches and logs panics in protected UI passes so the session can continue.

### FlashDA and localized 4DEnVar on consumer GPUs

Press `F` to launch FlashDA. It targets **under 7 seconds per analysis** on 8 GB and 10 GB NVIDIA cards, including the RTX 3080. Rapid refresh automatically cycles every **5 minutes**.

The 3D Cressman PTX kernel ran in **7.85 ms** on the RTX 3080. Barnes analysis blends live ASOS/METAR surface observations, while localized 4DEnVar adapts to convective cores.

Press `D` for the floating **FlashDA Telemetry Card**. Choose from **eight real-time tactical raster overlays** to inspect each cycle.

| Layer group | Overlays |
| --- | --- |
| Analysis changes and spread | Reflectivity change, updraft speed change, reflectivity spread |
| Ensemble probabilities | Reflectivity ≥ 45 dBZ, updraft helicity ≥ 75 m²/s² |
| Rotation | Vorticity tilting, vorticity stretching, tornadogenesis index (TPI) |

### Mesoanalysis and dual-pol microphysics

- **Storm environment.** Compare Peters (2023) ECAPE with Coffer’s 0–500 m storm-relative helicity (SRH) and Streamwise %. Inspect 3D nonhydrostatic dynamic suction (VPPGF) alongside 3D vorticity tilting, stretching and TPI.
- **Boundaries and tracks.** An automated ridge detector traces drylines, outflow boundaries and cold fronts. The WSR-88D SCIT storm tracker projects forecast cones at **+15, +30, +45 and +60 minutes**. Press `T` to toggle both layers.
- **Vertical structure.** Follow ZDR updraft columns above the freezing level and measure debris lofting depth in 3D tornado debris signatures (TDS).

### SHARPpyRS Sounding Studio, built from scratch in Rust

Press `S` to open a model sounding or fetch a live NWS radiosonde observation (RAOB) from **70 stations** without an API key. Parcel and hodograph calculations take **0.168 ms**.

The glowing Skew-T marks **LCL, LFC, EL and FRZ** with altitude pills. A compact hodograph badge pairs Critical Angle with Streamwise %. **Entrainment Efficiency** shows ECAPE as a percentage of SBCAPE.

### Automatic cleanup for forecast files

VibeRadarIO frees space on `C:` by pruning generated `wrfout_d0*` scratch files after ingest and clearing stale runs. Hunt can retain files until the run finishes. Radar exports and files in watched directories stay intact.

## Verified RTX 3080 benchmarks

NVIDIA Nsight Systems verified **19/19 hand-written CUDA PTX kernels** on the GeForce RTX 3080.

| Operation | Measured result |
| --- | ---: |
| Radar timeline scrubbing | **2,695 FPS** |
| FlashDA 3D Cressman analysis | **7.85 ms** |
| Barnes objective interpolation (OI) | **259 µs** |
| 3D ray marching | **40.3 µs** |
| RHI cross-section | **8.8 µs** |

## Quality gates

**762 tests passed** across all seven workspace crates, including unit, integration, visual QA and stress tests.

| Crate | Passed |
| --- | ---: |
| `rs-app` | 402 |
| `rs-arwen` | 241 |
| `rs-cuda` | 34 |
| `rs-cpu` | 31 |
| `rs-ingest` | 27 |
| `rs-map` | 17 |
| `rs-core` | 10 |

- **Visual QA** verified 4K HiDPI scaling from **1.0× to 2.0×** and WCAG 2.1 AA contrast **≥ 5.32:1** for tested color pairs.
- **Stress tests** passed **60/60** interactive UI frames and **108** engine frames with zero leaks.
- **Clippy** reported **0 issues** with `cargo clippy --workspace --all-targets -- -D warnings`.

## Release artifacts

- **`VibeRadarIO.exe`** is the standalone native Windows x64 executable. Radar rendering automatically uses NVIDIA CUDA when available and falls back to Rayon on the CPU.
- **`SHA256SUMS_v025.txt`** contains the release checksum. Run `Get-FileHash .\VibeRadarIO.exe -Algorithm SHA256` in PowerShell and compare the result with the entry for `VibeRadarIO.exe` before launching.
