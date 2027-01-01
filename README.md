# VibeRadarIO

> **Real-time weather radar workstation in pure Rust with optional hand-written CUDA PTX GPU acceleration, zero-API-key OpenFreeMap vector tiles, 467 global radar sites, and a multi-thousand-frame VRAM polar ring.**

![Rust 2024](https://img.shields.io/badge/Rust-1.94%2B-orange) ![CUDA PTX](https://img.shields.io/badge/CUDA-Hand--Written%20PTX-76B900) ![Zero API Key](https://img.shields.io/badge/Basemap-Zero%20API%20Key-22D3EE)

---

## Highlights

- **Zero-API-Key MapLibre-Style Native Vector Map**
  - Pure-Rust Mapbox Vector Tile v2 (`.pbf`) decoder streaming live from **OpenFreeMap** (no API key, no WebView).
  - Split-layer RadarScope-style compositing: water bodies, rivers, and roads render *under* radar sweeps while **US county borders, state borders, Interstate tracelines, highway shields (`I 35`, `I 40`, `I 44`), and haloed city labels** stay razor-sharp *on top* of 70+ dBZ reflectivity.
  - Built-in offline fallback with **51,437 embedded Census US state boundary segments** and 121 major cities, plus **Esri Dark Gray + Labels**, **Esri Satellite + Labels**, and **OpenStreetMap Dark** modes.
- **Optional Hand-Written CUDA PTX Engine + Multi-Thousand-Frame VRAM Ring**
  - Dynamically loads `nvcuda.dll` / `libcuda.so.1` at runtime (zero hard link dependency — runs smoothly on any CPU via 32-thread Rayon, and automatically unlocks CUDA PTX on NVIDIA GPUs).
  - Live one-click **`[⚡ CUDA PTX]` ↔ `[CPU Rayon]`** toggle in the top bar (or press **`G`**).
  - Compact quantized polar `u8` sweeps (~0.5–1.3 MB/sweep) allow **4,000–8,000+ full-resolution NEXRAD sweeps to live simultaneously in 10 GB VRAM** for zero-upload 60–144 FPS timeline scrubbing.
  - Custom hand-written PTX kernels (`crates/rs-cuda/src/kernels.ptx`) for polar-to-Mercator projection, nearest/bilinear interpolation, Storm-Relative Velocity (`SRV`), on-the-fly Azimuthal Shear (`AZS`), Doppler velocity dealiasing, and TDS / Mesocyclone / Hail signature detection.
- **467 Global Radar Sites + 32-Stream Parallel AWS S3 Ingest**
  - Powered by [`recast-radar-tools`](https://github.com/recastsystems/recast-radar-tools): all US WSR-88D, 45 TDWR, research feeds, and **240 international radars** (Europe, Australia, Nordics, Korea, etc.).
  - Real-time NEXRAD Level II chunk streaming (`unidata-nexrad-level2-chunks`), 32-stream parallel AWS S3 historical archive downloading with local disk caching, 8 iconic severe storm presets (Moore EF5, El Reno, Mayfield, Rolling Fork, Greenfield, Bridge Creek-Moore, Joplin, 24h Marathon), and parallel local folder loading (Level II, Level III, ODIM_H5, CfRadial, DORADE, BUFR, JMA).
  - Auto-streams the **2013-05-20 Moore, OK EF5 Tornado Outbreak** (`KTLX`, up to 180 real full-volume NEXRAD Level II files) on launch so you can immediately explore real dual-pol severe radar data at full speed.
- **Full RadarScope-Class Workstation Controls**
  - Synchronized **Single / Dual / Quad-Pane** (`1` / `2` / `4`) with `REF`, `VEL`, `SRV`, `CC`, `ZDR`, `PHI`, `SW`, and `AZS`.
  - Live NWS active warning polygons (`api.weather.gov`) with click-to-read bulletins, TDS / Mesocyclone / Hail badges, geodesic range rings, great-circle distance/bearing ruler (`R`), and live 4/3-Earth multi-product Cursor Inspector.

---

## Verified Benchmarks (RTX 3080 10 GB + Ryzen 9 9950X3D)

| Operation | Result |
|---|---|
| **2,000 Super-Res sweeps (720×1200) resident in VRAM** | **1,653 MB** (`~8,252` sweeps capacity), preloaded in **505 ms** (**3.20 GB/s**) |
| **100× `1280×720` bilinear VRAM scrubs (PTX + readback)** | **0.539 ms median (`1,857 FPS`)**, `0.363 ms` min |
| **Single-sweep PTX render** | **0.178 ms** |
| **GPU PTX TDS / Mesocyclone / Hail detection** | **0.108 ms** (`107.5 µs`) |
| **GPU PTX Doppler velocity dealiasing** | **0.410 ms** |
| **CPU Rayon fallback `1280×720` render** | **0.572 ms** (nearest) / **0.710 ms** (bilinear) |
| **2,000-frame 4-product storm stress synthesis** | **0.240 s** (~999 MB RAM) |
| **16 real Level II storms parallel local load** | **66.7 ms** |

---

## Quick Start

### Windows Prebuilt Binary
Download `VibeRadarIO.exe` from the [Releases](../../releases) page and double-click to run — no installer, no API keys, and no CUDA toolkit installation required (CUDA PTX activates automatically if an NVIDIA driver is present).

### Keyboard Shortcuts
| Key | Action |
|---|---|
| `Ctrl+K` | Global Site Picker (467 US + TDWR + International sites) |
| `1` / `2` / `4` | Single / Dual / Quad synchronized panes |
| `Space` | Play / Pause timeline |
| `←` / `→` | Previous / Next radar volume |
| `↑` / `↓` | Elevation tilt up / down |
| `G` | Live A/B toggle **CUDA PTX** ↔ **CPU Rayon** |
| `R` | Toggle great-circle distance / bearing ruler |
| `C` / `Home` | Recenter on active radar / Reset zoom |
| `Esc` | Close modal / clear ruler |

### Build From Source
Requires Rust `1.94+`:

```bash
cargo build --release --bin VibeRadarIO
```

Run the full test suite (includes live CUDA PTX tests when an NVIDIA GPU is present):

```bash
cargo test --workspace --release -- --test-threads=1
```

---

## License

MIT — see [LICENSE](LICENSE).
