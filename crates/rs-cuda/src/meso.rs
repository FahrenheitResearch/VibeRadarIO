//! Mercator shading of a resident ArWen mesoanalysis frame. Keep the owning
//! CUDA context current through construction, rendering and destruction.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{size_of, take};
use std::ptr;
use std::time::Instant;

use rs_core::{MercatorCamera, MesoField, MesoGrid2D, merc_norm_to_lat_lon, sample_meso_color};

use crate::driver::{CUdeviceptr, CUfunction, CUmodule, CudaDriver, CudaError};

// The LUT clamps to its first and last entries. Mask only values that
// rs_core makes transparent, including non-finite samples in every field.
fn visible_range(field: MesoField) -> (f32, f32) {
    if field.saturates_both_ends() {
        (f32::MIN, f32::MAX)
    } else if field == MesoField::SbCin {
        (f32::MIN, -15.0)
    } else {
        (field.range().0, f32::MAX)
    }
}

// Each entry holds the first f32 with this color and its packed RGBA bytes.
// Split at palette stops so each channel is monotone within a search interval.
// This preserves even the narrow dryline transitions without duplicating colors.
fn color_transitions(field: MesoField) -> Vec<[u32; 2]> {
    let (lo, hi) = field.range();
    let hi = hi.min(visible_range(field).1);
    let intervals = match field {
        MesoField::SbCape | MesoField::MlCape => 95, // 50 J/kg
        MesoField::Stp | MesoField::StpEff => ((hi - lo) * 100.0) as u32, // 0.01
        MesoField::Temp2m => 1300,                   // 0.1 F
        MesoField::Dewpoint2m => 190,                // 0.5 F
        MesoField::Rh2m => 200,                      // 0.5 %
        MesoField::RelVort500 | MesoField::StreamwiseFrac => 20, // 5 units
        MesoField::SbCin => 2,
        MesoField::Dcape | MesoField::Mfc => 8, // 200 J/kg or 2 g/kg/hr
        MesoField::Frontogenesis | MesoField::Vppgf => (hi - lo) as u32, // 1 unit
        // Normalized palettes have stops at hundredths, except for winds.
        MesoField::Cape03
        | MesoField::Ecape
        | MesoField::Scp
        | MesoField::Srh01
        | MesoField::Srh03
        | MesoField::Srh05
        | MesoField::EffectiveSrh
        | MesoField::Ehi
        | MesoField::Uh25
        | MesoField::Mslp => 100,
        MesoField::Shear06 | MesoField::Wind10m => 1000,
    };
    let color = |v| u32::from_le_bytes(sample_meso_color(field, v));
    let mut start = lo;
    let mut current = color(lo);
    let mut entries = vec![[lo.to_bits(), current]];
    for i in 1..=intervals {
        let end = lo + (hi - lo) * i as f32 / intervals as f32;
        let last = color(end);
        while current != last {
            let mut next = end;
            while start.next_up() < next {
                let mid = start.midpoint(next);
                if color(mid) == current {
                    start = mid;
                } else {
                    next = mid;
                }
            }
            current = color(next);
            entries.push([next.to_bits(), current]);
            start = next;
        }
        start = end;
    }
    entries
}

// Reuse the geographic inversion and bilinear sampling in meso.ptx. Replace
// its uniform 8-bit lookup with a search over exact f32 color transitions.
fn render_ptx() -> Option<String> {
    let (header, rest) = include_str!("meso.ptx").split_once(".param .f64 p_lo,")?;
    let (_, body) = rest.split_once('{')?;
    let (before_min, _) = body.split_once("[p_visible_min]")?;
    let (sampling, _) = before_min.rsplit_once('\n')?;
    Some(
        [
            header,
            r#".param .f32 p_visible_min,
    .param .f32 p_visible_max,
    .param .u32 p_count,
    .param .f32 p_opacity
)
{"#,
            sampling,
            r#"
    cvt.rn.f32.f64 %s00, %a;
    ld.param.f32   %s01, [p_visible_min];
    ld.param.f32   %s10, [p_visible_max];
    setp.ltu.f32   %p, %s00, %s01;
    setp.gtu.or.f32 %p, %s00, %s10, %p;
    ld.param.f32   %s11, [p_opacity];
    setp.le.or.f32 %p, %s11, 0.0, %p;
    @%p bra STORE;

    // Find the last threshold <= value, saturating at entry zero.
    ld.param.u64   %addr, [p_lut];
    mov.u32        %i, 0;
    ld.param.u32   %j, [p_count];
SEARCH:
    add.u32        %index, %i, %j;
    shr.u32        %index, %index, 1;
    setp.eq.u32    %p, %index, %i;
    @%p bra COLOR;
    mad.wide.u32   %row0, %index, 8, %addr;
    ld.global.f32  %s01, [%row0];
    setp.le.f32    %p, %s01, %s00;
    selp.u32       %i, %index, %i, %p;
    selp.u32       %j, %j, %index, %p;
    bra SEARCH;
COLOR:
    mad.wide.u32   %row0, %i, 8, %addr;
    ld.global.u32  %rgba, [%row0+4];
    // Match Rust's f32 alpha product and round positive ties upward.
    shr.u32        %i, %rgba, 24;
    cvt.rn.f32.u32 %s00, %i;
    mul.rn.f32     %s00, %s00, %s11;
    cvt.f64.f32    %a, %s00;
    add.f64        %a, %a, 0.5;
    cvt.rzi.u32.f64 %i, %a;
    shl.b32        %i, %i, 24;
    and.b32        %rgba, %rgba, 0x00ffffff;
    or.b32         %rgba, %rgba, %i;
STORE:
    st.global.u32  [%out], %rgba;
    ret;
}
"#,
        ]
        .concat(),
    )
}

#[derive(Default)]
struct Buffer {
    ptr: CUdeviceptr,
    capacity: usize,
}

impl Buffer {
    fn reserve(&mut self, driver: &CudaDriver, bytes: usize) -> Result<(), CudaError> {
        if bytes > self.capacity {
            driver.mem_free(self.ptr)?;
            *self = Self::default();
            self.ptr = driver.mem_alloc(bytes)?;
            self.capacity = bytes;
        }
        Ok(())
    }
}

/// Fit the forward affine map using the mean of parallel edges, then
/// invert it about the corner centroid. Newton handles local curvature.
fn inverse_seed(grid: &MesoGrid2D) -> Result<[f64; 6], CudaError> {
    let i = grid.nx - 1;
    let j = grid.ny - 1;
    let fit = |values: &[f32]| {
        let sw = f64::from(values[0]);
        let se = f64::from(values[i]);
        let nw = f64::from(values[j * grid.nx]);
        let ne = f64::from(values[j * grid.nx + i]);
        let center = (sw + se + nw + ne) * 0.25;
        let di = (se - sw + ne - nw) / (2.0 * i as f64);
        let dj = (nw - sw + ne - se) / (2.0 * j as f64);
        (center, di, dj)
    };
    let (lat, lat_i, lat_j) = fit(&grid.lats);
    let (lon, lon_i, lon_j) = fit(&grid.lons);
    let det = lon_i * lat_j - lon_j * lat_i;
    if !det.is_finite() || det == 0.0 {
        return Err(CudaError::InvalidArgument("degenerate meso grid".into()));
    }
    let (a1, a2) = (-lon_j / det, lat_j / det);
    let (b1, b2) = (lon_i / det, -lat_i / det);
    let a0 = i as f64 * 0.5 - a1 * lat - a2 * lon;
    let b0 = j as f64 * 0.5 - b1 * lat - b2 * lon;
    Ok([a0, a1, a2, b0, b1, b2])
}

/// One resident grid and active field. The viewport allocation can grow
/// independently. Call `destroy` before releasing the context.
pub struct MesoGpu {
    module: CUmodule,
    render: CUfunction,
    frame: Buffer,
    cached_grid: Option<(u64, u32, u32)>,
    cached_field: Option<MesoField>,
    seed: [f64; 6],
    palettes: HashMap<MesoField, Vec<[u32; 2]>>,
    lut: Buffer,
    viewport: Buffer,
    cached_camera: Option<(MercatorCamera, u32, u32)>,
    coordinates: Vec<f64>,
}

impl MesoGpu {
    pub fn new(driver: &CudaDriver) -> Result<Self, CudaError> {
        let ptx = render_ptx().ok_or_else(|| {
            CudaError::InvalidArgument("missing meso PTX shading parameters".into())
        })?;
        let module = driver.module_load_ptx(&ptx)?;
        let render = driver
            .module_get_function(module, "rs_render_meso_mercator")
            .inspect_err(|_| {
                let _ = driver.module_unload(module);
            })?;
        Ok(Self {
            module,
            render,
            frame: Buffer::default(),
            cached_grid: None,
            cached_field: None,
            seed: [0.0; 6],
            palettes: HashMap::new(),
            lut: Buffer::default(),
            viewport: Buffer::default(),
            cached_camera: None,
            coordinates: Vec::new(),
        })
    }

    /// Force a fresh upload after editing a snapshot without changing its ID.
    /// Retain the allocations for the next render.
    pub fn invalidate(&mut self) {
        self.cached_grid = None;
        self.cached_field = None;
        self.cached_camera = None;
    }

    fn upload_camera(
        &mut self,
        driver: &CudaDriver,
        camera: MercatorCamera,
        width: u32,
        height: u32,
        output_bytes: usize,
    ) -> Result<(), CudaError> {
        let key = (camera, width, height);
        if self.cached_camera == Some(key) {
            return Ok(());
        }
        self.cached_camera = None;
        let count = height as usize + width as usize;
        self.viewport
            .reserve(driver, count * size_of::<f64>() + output_bytes)?;
        self.coordinates.resize(count, 0.0);
        let (rows, cols) = self.coordinates.split_at_mut(height as usize);
        let b = camera.viewport_bounds(width as f64, height as f64);
        for (y, lat) in rows.iter_mut().enumerate() {
            let my = b.my_min + (y as f64 + 0.5) / b.world_px;
            *lat = merc_norm_to_lat_lon(0.5, my).0;
        }
        for (x, lon) in cols.iter_mut().enumerate() {
            let mx = b.mx_min + (x as f64 + 0.5) / b.world_px;
            *lon = merc_norm_to_lat_lon(mx, 0.5).1;
        }
        driver.memcpy_htod(self.viewport.ptr, &self.coordinates)?;
        self.cached_camera = Some(key);
        Ok(())
    }

    /// Returns (kernel plus synchronous RGBA readback in microseconds, launches).
    /// Each new frame must have a distinct grid ID or be explicitly invalidated.
    #[allow(clippy::too_many_arguments)]
    pub fn render_meso_mercator(
        &mut self,
        driver: &CudaDriver,
        grid: &MesoGrid2D,
        field: MesoField,
        camera: &MercatorCamera,
        width: u32,
        height: u32,
        opacity: f32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<(f64, u64), CudaError> {
        if self.module.is_null() {
            return Err(CudaError::InvalidArgument("meso renderer destroyed".into()));
        }
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| CudaError::InvalidArgument("meso viewport too large".into()))?;
        if pixels == 0 {
            out_rgba.clear();
            return Ok((0.0, 0));
        }
        let values = grid.field_slice(field);
        let count = grid
            .nx
            .checked_mul(grid.ny)
            .filter(|&n| grid.nx >= 2 && grid.ny >= 2 && n <= u32::MAX as usize)
            .ok_or_else(|| CudaError::InvalidArgument("invalid meso dimensions".into()))?;
        if grid.lats.len() != count || grid.lons.len() != count || values.len() != count {
            return Err(CudaError::InvalidArgument(
                "invalid meso array length".into(),
            ));
        }

        let (nx, ny) = (grid.nx as u32, grid.ny as u32);
        let key = (grid.id, nx, ny);
        let plane_bytes = count * size_of::<f32>();
        if self.cached_grid != Some(key) {
            let seed = inverse_seed(grid)?;
            self.cached_grid = None;
            self.cached_field = None;
            self.frame.reserve(driver, 3 * plane_bytes)?;
            driver.memcpy_htod(self.frame.ptr, &grid.lats)?;
            driver.memcpy_htod(self.frame.ptr + plane_bytes as u64, &grid.lons)?;
            self.seed = seed;
            self.cached_grid = Some(key);
        }
        let d_lats = self.frame.ptr;
        let d_lons = d_lats + plane_bytes as u64;
        let d_field = d_lons + plane_bytes as u64;
        let palette = self
            .palettes
            .entry(field)
            .or_insert_with(|| color_transitions(field));
        let palette_len = palette.len() as u32;
        if self.cached_field != Some(field) {
            self.cached_field = None;
            self.lut.reserve(driver, size_of_val(palette.as_slice()))?;
            driver.memcpy_htod(d_field, values)?;
            driver.memcpy_htod(self.lut.ptr, palette)?;
            self.cached_field = Some(field);
        }

        let bytes = pixels as usize * 4;
        self.upload_camera(driver, *camera, width, height, bytes)?;
        let d_rows = self.viewport.ptr;
        let d_cols = d_rows + u64::from(height) * 8;
        let d_out = d_cols + u64::from(width) * 8;
        let [a0, a1, a2, b0, b1, b2] = self.seed;
        let (visible_min, visible_max) = visible_range(field);
        let opacity = if opacity.is_finite() {
            opacity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        fn arg<T>(value: &T) -> *mut c_void {
            ptr::from_ref(value).cast_mut().cast()
        }
        let mut args = [
            arg(&d_field),
            arg(&d_lats),
            arg(&d_lons),
            arg(&self.lut.ptr),
            arg(&d_out),
            arg(&nx),
            arg(&ny),
            arg(&width),
            arg(&height),
            arg(&d_rows),
            arg(&d_cols),
            arg(&grid.lat_min),
            arg(&grid.lat_max),
            arg(&grid.lon_min),
            arg(&grid.lon_max),
            arg(&a0),
            arg(&a1),
            arg(&a2),
            arg(&b0),
            arg(&b1),
            arg(&b2),
            arg(&visible_min),
            arg(&visible_max),
            arg(&palette_len),
            arg(&opacity),
        ];
        let block = (32, 8, 1);
        let blocks = (width.div_ceil(block.0), height.div_ceil(block.1), 1);
        out_rgba.resize(bytes, 0);
        let start = Instant::now();
        // SAFETY: argument order and widths match the PTX entry. The frame
        // and viewport remain allocated through default-stream readback.
        unsafe { driver.launch_kernel(self.render, blocks, block, 0, &mut args)? };
        driver.memcpy_dtoh(out_rgba, d_out)?;
        Ok((start.elapsed().as_secs_f64() * 1e6, 1))
    }

    pub fn destroy(&mut self, driver: &CudaDriver) {
        self.invalidate();
        let _ = driver.mem_free(take(&mut self.frame).ptr);
        let _ = driver.mem_free(take(&mut self.lut).ptr);
        self.palettes.clear();
        let _ = driver.mem_free(take(&mut self.viewport).ptr);
        let _ = driver.module_unload(take(&mut self.module));
        self.render = ptr::null_mut();
        self.coordinates = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_grid(nx: usize, ny: usize) -> MesoGrid2D {
        MesoGrid2D {
            id: 1,
            nx,
            ny,
            dx_m: 3000.0,
            timestamp_utc: chrono::Utc::now(),
            source_label: "Synthetic ArWen".into(),
            lats: vec![],
            lons: vec![],
            lat_min: f64::INFINITY,
            lat_max: f64::NEG_INFINITY,
            lon_min: f64::INFINITY,
            lon_max: f64::NEG_INFINITY,
            u10_mps: vec![],
            v10_mps: vec![],
            u500_mps: vec![],
            v500_mps: vec![],
            refl_comp_dbz: vec![],
            sbcape: vec![],
            mlcape: vec![],
            cape03: vec![],
            sbcin: vec![],
            srh01: vec![],
            srh03: vec![],
            shear06_kt: vec![],
            stp: vec![],
            ehi: vec![],
            uh25: vec![],
            t2_f: vec![],
            td2_f: vec![],
            rh2m: vec![],
            mslp_hpa: vec![],
            wind10_kt: vec![],
            vort500: vec![],
            ecape: vec![],
            srh05: vec![],
            esrh: vec![],
            stp_eff: vec![],
            scp: vec![],
            dcape: vec![],
            mfc: vec![],
            frontogenesis: vec![],
            streamwise_frac: vec![],
            vppgf: vec![],
        }
    }

    fn fill_sota_fields(
        grid: &mut MesoGrid2D,
        values: impl Fn(MesoField) -> Vec<f32>,
    ) -> [MesoField; 10] {
        let fields = [
            (MesoField::Ecape, &mut grid.ecape),
            (MesoField::Srh05, &mut grid.srh05),
            (MesoField::EffectiveSrh, &mut grid.esrh),
            (MesoField::StpEff, &mut grid.stp_eff),
            (MesoField::Scp, &mut grid.scp),
            (MesoField::Dcape, &mut grid.dcape),
            (MesoField::Mfc, &mut grid.mfc),
            (MesoField::Frontogenesis, &mut grid.frontogenesis),
            (MesoField::StreamwiseFrac, &mut grid.streamwise_frac),
            (MesoField::Vppgf, &mut grid.vppgf),
        ];
        fields.map(|(field, dst)| {
            *dst = values(field);
            field
        })
    }

    fn arwen_grid() -> MesoGrid2D {
        let mut grid = empty_grid(240, 240);
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                // Curved rows and diverging columns. All node coordinates
                // are exact binary fractions even after storage in f32.
                let u = (i as f64 - 120.0) / 32.0;
                let v = (j as f64 - 120.0) / 32.0;
                let lat = 35.0 + v + u * u / 128.0;
                let lon = -97.0 + u * (1.0 + v / 128.0);
                grid.lat_min = grid.lat_min.min(lat);
                grid.lat_max = grid.lat_max.max(lat);
                grid.lon_min = grid.lon_min.min(lon);
                grid.lon_max = grid.lon_max.max(lon);
                grid.lats.push(lat as f32);
                grid.lons.push(lon as f32);
                grid.stp
                    .push((5.0 + 4.0 * u.sin() + 2.0 * (u + v).cos()) as f32);
                grid.sbcape
                    .push((2800.0 + 730.0 * v + 520.0 * (u * v).sin()) as f32);
            }
        }
        grid
    }

    // Independently invert the fixture at double precision by eliminating v.
    // Between nodes u^2 is a chord, u^2 + fraction*(1-fraction)/32^2.
    fn reference_pixel(grid: &MesoGrid2D, field: MesoField, lat: f64, lon: f64) -> [u8; 4] {
        let mut u = lon + 97.0;
        let mut v = lat - 35.0;
        for _ in 0..10 {
            let f = (u * 32.0).rem_euclid(1.0);
            v = lat - 35.0 - (u * u + f * (1.0 - f) / 1024.0) / 128.0;
            u = (lon + 97.0) / (1.0 + v / 128.0);
        }
        let fi = 120.0 + u * 32.0;
        let fj = 120.0 + v * 32.0;
        if !(0.0..=239.0).contains(&fi) || !(0.0..=239.0).contains(&fj) {
            return [0; 4];
        }
        let i = (fi as usize).min(238);
        let j = (fj as usize).min(238);
        let x = fi - i as f64;
        let y = fj - j as f64;
        let at = |i, j| f64::from(grid.field_slice(field)[j * grid.nx + i]);
        let value = at(i, j) * (1.0 - x) * (1.0 - y)
            + at(i + 1, j) * x * (1.0 - y)
            + at(i, j + 1) * (1.0 - x) * y
            + at(i + 1, j + 1) * x * y;
        let mut rgba = sample_meso_color(field, value as f32);
        rgba[3] = (rgba[3] as f32 * 0.62).round() as u8;
        rgba
    }

    fn assert_curved_pixels(
        grid: &MesoGrid2D,
        field: MesoField,
        camera: &MercatorCamera,
        out: &[u8],
    ) {
        assert_eq!(out.len(), 1280 * 720 * 4);
        assert!(out.chunks_exact(4).any(|p| p[3] != 0), "{field:?}");
        for (k, pixel) in out.chunks_exact(4).enumerate() {
            let (x, y) = (k % 1280, k / 1280);
            let (lat, lon) =
                camera.screen_to_lat_lon(x as f64 + 0.5, y as f64 + 0.5, 1280.0, 720.0);
            let expected = reference_pixel(grid, field, lat, lon);
            assert_eq!(pixel, expected, "{field:?} at ({x}, {y})");
        }
    }

    #[test]
    fn meso_curvilinear_mercator() -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let device = driver.device_get(0)?;
        let name = driver.device_name(device)?;
        let ctx = driver.ctx_create(device)?;
        let mut gpu = MesoGpu::new(&driver)?;
        let mut grid = arwen_grid();
        let mut camera = MercatorCamera {
            center_lat: 35.0,
            center_lon: -97.0,
            zoom: 6.7,
        };
        let mut out = Vec::new();
        for field in [MesoField::Stp, MesoField::SbCape] {
            let mut times = [0.0; 9];
            for elapsed in &mut times {
                let (us, launches) = gpu.render_meso_mercator(
                    &driver, &grid, field, &camera, 1280, 720, 0.62, &mut out,
                )?;
                assert_eq!(launches, 1);
                *elapsed = us;
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{name} {} 1280x720 median including readback {:.1} us",
                field.code(),
                times[4]
            );
            assert_curved_pixels(&grid, field, &camera, &out);
        }

        // A changed host slice with the same ID must stay invisible across
        // pan, zoom and a larger output allocation until invalidated.
        camera.pan_by_pixels(40.0, -30.0);
        camera.zoom += 1.0;
        let field = MesoField::SbCape;
        let center = reference_pixel(&grid, field, camera.center_lat, camera.center_lon);
        assert_ne!(center[3], 0);
        grid.sbcape.fill(f32::NAN);
        gpu.render_meso_mercator(&driver, &grid, field, &camera, 1301, 731, 0.62, &mut out)?;
        let offset = (731 * 1301 / 2) * 4;
        assert_eq!(out[offset..offset + 4], center);
        gpu.invalidate();
        gpu.render_meso_mercator(&driver, &grid, field, &camera, 1, 1, 1.0, &mut out)?;
        assert_eq!(out, [0; 4]);
        grid.id += 1;
        grid.sbcape.fill(5100.0);
        gpu.render_meso_mercator(&driver, &grid, field, &camera, 1, 1, 1.0, &mut out)?;
        assert_eq!(out, sample_meso_color(field, 5100.0));
        gpu.destroy(&driver);
        driver.ctx_destroy(ctx)
    }

    #[test]
    fn meso_sota_fields_match_curved_grid_on_gpu() -> Result<(), CudaError> {
        let engine = crate::CudaEngine::try_init()?;
        let mut grid = arwen_grid();
        let (nx, ny) = (grid.nx, grid.ny);
        let fields = fill_sota_fields(&mut grid, |field| {
            let (lo, hi) = field.range();
            (0..nx * ny)
                .map(|k| {
                    let x = (k % nx) as f32 / (nx - 1) as f32;
                    let y = (k / nx) as f32 / (ny - 1) as f32;
                    lo + (hi - lo) * (1.5 * x + 0.5 * y - 0.5)
                })
                .collect()
        });
        let camera = MercatorCamera {
            center_lat: 35.0,
            center_lon: -97.0,
            zoom: 6.7,
        };
        let mut out = Vec::new();
        for field in fields {
            let mut times = [0.0; 9];
            for elapsed in &mut times {
                *elapsed = engine
                    .render_meso_mercator(&grid, field, &camera, 1280, 720, 0.62, &mut out)?;
            }
            times.sort_by(f64::total_cmp);
            let telemetry = engine.telemetry();
            assert_eq!(telemetry.last_error, None);
            println!(
                "{} {} 1280x720 median including readback {:.1} us",
                telemetry.cuda_device_name,
                field.code(),
                times[4]
            );
            assert_curved_pixels(&grid, field, &camera, &out);
        }
        assert_eq!(
            engine.telemetry().ptx_kernel_launches,
            fields.len() as u64 * 9
        );
        Ok(())
    }

    #[test]
    fn meso_all_field_ramps_match_sampler_across_cutoffs_and_dryline() -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let ctx = driver.ctx_create(driver.device_get(0)?)?;
        let mut gpu = MesoGpu::new(&driver)?;
        let mut g = empty_grid(2, 2);
        // At zoom 10 the two columns are exactly 4096 pixels apart.
        // Sweep from half a span below lo to half a span above hi.
        let camera = MercatorCamera {
            center_lat: 0.0,
            center_lon: 0.0,
            zoom: 10.0,
        };
        g.lats = vec![-1.0, -1.0, 1.0, 1.0];
        g.lons = vec![-2.8125, 2.8125, -2.8125, 2.8125];
        g.lat_min = -1.0;
        g.lat_max = 1.0;
        g.lon_min = -2.8125;
        g.lon_max = 2.8125;
        let ramp = |field: MesoField| {
            let (lo, hi) = field.range();
            let half = (hi - lo) * 0.5;
            [lo - half, hi + half].repeat(2)
        };
        g.sbcape = ramp(MesoField::SbCape);
        g.mlcape = ramp(MesoField::MlCape);
        g.cape03 = ramp(MesoField::Cape03);
        g.sbcin = ramp(MesoField::SbCin);
        g.srh01 = ramp(MesoField::Srh01);
        g.srh03 = ramp(MesoField::Srh03);
        g.shear06_kt = ramp(MesoField::Shear06);
        g.stp = ramp(MesoField::Stp);
        g.ehi = ramp(MesoField::Ehi);
        g.uh25 = ramp(MesoField::Uh25);
        g.t2_f = ramp(MesoField::Temp2m);
        g.td2_f = ramp(MesoField::Dewpoint2m);
        g.rh2m = ramp(MesoField::Rh2m);
        g.mslp_hpa = ramp(MesoField::Mslp);
        g.wind10_kt = ramp(MesoField::Wind10m);
        g.vort500 = ramp(MesoField::RelVort500);
        fill_sota_fields(&mut g, ramp);
        let mut rgba = Vec::new();
        for &field in MesoField::ALL {
            let (lo, hi) = field.range();
            gpu.render_meso_mercator(&driver, &g, field, &camera, 4095, 1, 1.0, &mut rgba)?;
            assert_eq!(rgba.len(), 4095 * 4);
            for (x, pixel) in rgba.chunks_exact(4).enumerate() {
                let value = lo + (hi - lo) * ((x as f32 - 1023.0) / 2048.0);
                assert_eq!(
                    pixel,
                    sample_meso_color(field, value),
                    "{field:?} at {value}"
                );
                if field == MesoField::Dewpoint2m {
                    assert_ne!(pixel[3], 0, "dryline gap at {value} F");
                }
            }
        }
        gpu.destroy(&driver);
        driver.ctx_destroy(ctx)
    }

    #[test]
    fn meso_visibility_and_validation() -> Result<(), CudaError> {
        let driver = CudaDriver::load()?;
        driver.init()?;
        let ctx = driver.ctx_create(driver.device_get(0)?)?;
        let mut gpu = MesoGpu::new(&driver)?;
        let mut grid = arwen_grid();
        let camera = MercatorCamera::default();
        let mut out = Vec::new();
        let cin = MesoField::SbCin;
        // An absent field must fail before any transfer or launch.
        assert!(matches!(
            gpu.render_meso_mercator(&driver, &grid, cin, &camera, 1, 1, 1.0, &mut out),
            Err(CudaError::InvalidArgument(_))
        ));
        grid.sbcin = vec![-15.0; grid.nx * grid.ny];
        grid.t2_f = vec![0.0; grid.nx * grid.ny];
        gpu.render_meso_mercator(&driver, &grid, cin, &camera, 1, 1, 1.0, &mut out)?;
        assert_eq!(out, sample_meso_color(cin, -15.0));
        grid.id += 1;
        grid.sbcin.fill(-14.99);
        gpu.render_meso_mercator(&driver, &grid, cin, &camera, 1, 1, 1.0, &mut out)?;
        assert_eq!(out, [0; 4]);
        let temp = MesoField::Temp2m;
        gpu.render_meso_mercator(&driver, &grid, temp, &camera, 1, 1, 1.0, &mut out)?;
        assert_eq!(out, sample_meso_color(temp, 0.0));
        let dewpoint = MesoField::Dewpoint2m;
        grid.td2_f = vec![0.0; grid.nx * grid.ny];
        for value in [10.0, 39.5, 40.0] {
            grid.id += 1;
            grid.td2_f.fill(value);
            gpu.render_meso_mercator(&driver, &grid, dewpoint, &camera, 1, 1, 1.0, &mut out)?;
            assert_eq!(out, sample_meso_color(dewpoint, value));
        }
        assert_eq!(
            gpu.render_meso_mercator(&driver, &grid, temp, &camera, 0, 1, 1.0, &mut out)?,
            (0.0, 0)
        );
        assert!(out.is_empty());
        gpu.destroy(&driver);
        driver.ctx_destroy(ctx)
    }
}
