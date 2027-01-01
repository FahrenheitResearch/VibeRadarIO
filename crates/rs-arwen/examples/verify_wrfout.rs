//! Run with cargo run --release -p rs-arwen --example verify_wrfout -- PATH
use rs_arwen::{compute_meso_grid, read_wrfout_full_state, simulate_model_grid};
use rs_core::Product;
use std::{path::PathBuf, time::Instant};

fn main() -> Result<(), String> {
    let path = PathBuf::from(std::env::args_os().nth(1).ok_or("expected a wrfout path")?);
    let start = Instant::now();
    let wrf = read_wrfout_full_state(&path, None)?;
    let decoded = Instant::now();
    let meso = compute_meso_grid(&wrf.as_thermo_view());
    let analyzed = Instant::now();
    let grid = wrf.to_radar_model_grid();
    let frame = simulate_model_grid(
        &grid,
        "TEST",
        grid.center_lat,
        grid.center_lon,
        wrf.hgt_m[wrf.ny / 2 * wrf.nx + wrf.nx / 2],
        &wrf.source_label,
    );
    let simulated = Instant::now();
    assert_eq!(wrf.t_k.len(), wrf.nx * wrf.ny * wrf.nz);
    assert!(wrf.t_k.iter().all(|v| v.is_finite()));
    assert_eq!((meso.nx, meso.ny), (wrf.nx, wrf.ny));
    assert_eq!(meso.sbcape.len(), wrf.nx * wrf.ny);
    assert!(meso.sbcape.iter().any(|v| v.is_finite()));
    assert_eq!(meso.timestamp_utc, frame.timestamp_utc);
    let tilts = frame.available_tilts(Product::Reflectivity);
    assert_eq!(tilts, rs_arwen::DEFAULT_NEXRAD_TILTS);
    assert_eq!(frame.sweeps.len(), 5 * tilts.len());
    let echoes = frame
        .sweeps
        .iter()
        .filter(|s| s.product == Product::Reflectivity)
        .flat_map(|s| &s.gates)
        .filter(|&&v| v >= 2)
        .count();
    println!(
        "{} {} | {}x{}x{} | meso {}x{} | {} tilts, {} sweeps, {echoes} REF gates",
        path.display(),
        wrf.timestamp_utc,
        wrf.nx,
        wrf.ny,
        wrf.nz,
        meso.nx,
        meso.ny,
        tilts.len(),
        frame.sweeps.len()
    );
    println!(
        "decode {:.2?} | mesoanalysis {:.2?} | radar simulation including grid conversion {:.2?}",
        decoded - start,
        analyzed - decoded,
        simulated - analyzed
    );
    Ok(())
}
