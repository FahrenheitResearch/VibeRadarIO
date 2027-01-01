//! Pure-Rust OpenFreeMap / Mapbox Vector Tile v2 (`.pbf`) decoder and async multi-worker cache.
//!
//! Decodes raw uncompressed MVT v2 Protobuf tiles directly into normalized Web Mercator `(f32, f32)`
//! polylines, water polygons, and place/highway labels so UI rendering requires only linear
//! multiply-add transforms per vertex (zero trig at draw time, zero API keys, zero external
//! protobuf/compression dependencies).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, RwLock};
use rs_core::ViewportBounds;
use serde::Deserialize;

const TILEJSON_URL: &str = "https://tiles.openfreemap.org/planet";
const FALLBACK_TILE_TEMPLATE: &str =
    "https://tiles.openfreemap.org/planet/20261227_080001_pt/{z}/{x}/{y}.pbf";

const WORKER_COUNT: usize = 6;
const MAX_MEMORY_TILES: usize = 256;
const MAX_QUEUE_LEN: usize = 256;
const FAILURE_COOLDOWN: Duration = Duration::from_secs(30);
const USER_AGENT: &str = "VibeRadarIO/0.1";

const DEFAULT_MVT_EXTENT: u32 = 4096;
const MAX_PROTO_GROUP_DEPTH: usize = 16;

/// Minimum signed area in tile-normalized `[0, 1]^2` units for non-intermittent water polygons.
const MIN_WATER_AREA_TILE: f64 = 2.0e-6;
/// Minimum signed area in tile-normalized `[0, 1]^2` units for intermittent water polygons.
const MIN_INTERMITTENT_WATER_AREA_TILE: f64 = 1.5e-4;
/// Minimum tile-normalized squared distance between duplicate highway shields with identical text.
const SHIELD_DEDUP_DIST_SQ_TILE: f64 = 0.25 * 0.25;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Unique slippy-map vector tile identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VectorTileKey {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

/// Semantic category for decoded vector polylines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PolylineKind {
    CountryBorder,
    StateBorder,
    CountyBorder,
    Motorway,
    TrunkPrimary,
    SecondaryRoad,
    Waterway,
}

/// Decoded vector polyline with vertices in global normalized Web Mercator `[0, 1]` coordinates.
#[derive(Clone, Debug)]
pub struct VectorPolyline {
    pub points: Vec<(f32, f32)>,
    pub kind: PolylineKind,
}

/// Decoded outer water polygon ring in global normalized Web Mercator `[0, 1]` coordinates.
#[derive(Clone, Debug)]
pub struct VectorPolygon {
    pub ring: Vec<(f32, f32)>,
}

/// Semantic category for map labels and highway shields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LabelKind {
    Country,
    State,
    City,
    Town,
    HighwayShield,
}

/// Decoded map label anchored at normalized Web Mercator `(mx, my)`.
#[derive(Clone, Debug)]
pub struct VectorLabel {
    pub mx: f32,
    pub my: f32,
    pub text: String,
    pub kind: LabelKind,
    pub rank: u8,
}

/// RadarScope-ready decoded vector tile with pre-projected normalized Web Mercator geometry.
#[derive(Clone, Debug, Default)]
pub struct DecodedVectorTile {
    pub water_polys: Vec<VectorPolygon>,
    pub waterways: Vec<VectorPolyline>,
    pub boundaries: Vec<VectorPolyline>,
    pub roads: Vec<VectorPolyline>,
    pub labels: Vec<VectorLabel>,
}

// ---------------------------------------------------------------------------
// Pure-Rust Protobuf Wire Reader & MVT v2 Decoder
// ---------------------------------------------------------------------------

struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    #[inline]
    fn read_varint(&mut self) -> Result<u64, String> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        while self.pos < self.buf.len() {
            let byte = self.buf[self.pos];
            self.pos += 1;
            if shift == 63 && byte > 1 {
                return Err("protobuf varint overflow".to_string());
            }
            result |= u64::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err("protobuf varint exceeded 10 bytes".to_string());
            }
        }
        Err("unexpected EOF reading protobuf varint".to_string())
    }

    #[inline]
    fn read_tag(&mut self) -> Result<(u32, u8), String> {
        let key = self.read_varint()?;
        let field_number = (key >> 3) as u32;
        let wire_type = (key & 0x7) as u8;
        if field_number == 0 {
            return Err("invalid protobuf field number 0".to_string());
        }
        Ok((field_number, wire_type))
    }

    #[inline]
    fn read_bytes(&mut self) -> Result<&'a [u8], String> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| "protobuf length exceeds platform usize".to_string())?;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "protobuf length overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF reading length-delimited field".to_string());
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'a str, String> {
        let bytes = self.read_bytes()?;
        std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in protobuf string".to_string())
    }

    #[inline]
    fn read_fixed32(&mut self) -> Result<u32, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "protobuf fixed32 overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF reading fixed32".to_string());
        }
        let mut raw = [0u8; 4];
        raw.copy_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        Ok(u32::from_le_bytes(raw))
    }

    #[inline]
    fn read_fixed64(&mut self) -> Result<u64, String> {
        let end = self
            .pos
            .checked_add(8)
            .ok_or_else(|| "protobuf fixed64 overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF reading fixed64".to_string());
        }
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        Ok(u64::from_le_bytes(raw))
    }

    fn skip_field(&mut self, wire_type: u8, depth: usize) -> Result<(), String> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            1 => {
                let _ = self.read_fixed64()?;
                Ok(())
            }
            2 => {
                let _ = self.read_bytes()?;
                Ok(())
            }
            3 => {
                if depth >= MAX_PROTO_GROUP_DEPTH {
                    return Err("protobuf group nesting too deep".to_string());
                }
                while !self.is_eof() {
                    let (_, wt) = self.read_tag()?;
                    if wt == 4 {
                        return Ok(());
                    }
                    self.skip_field(wt, depth + 1)?;
                }
                Err("unterminated protobuf group".to_string())
            }
            4 => Err("unexpected protobuf end-group tag".to_string()),
            5 => {
                let _ = self.read_fixed32()?;
                Ok(())
            }
            _ => Err(format!("invalid protobuf wire type {wire_type}")),
        }
    }
}

#[inline]
fn zigzag_i64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

#[inline]
fn zigzag_i32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

#[derive(Clone, Debug)]
enum MvtValue<'a> {
    Str(&'a str),
    Float(f32),
    Double(f64),
    Int(i64),
    Uint(u64),
    Bool(bool),
    None,
}

impl<'a> MvtValue<'a> {
    #[inline]
    fn as_str(&self) -> Option<&'a str> {
        match *self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Uint(v) => i64::try_from(v).ok(),
            Self::Float(v) if v.is_finite() => Some(v as i64),
            Self::Double(v) if v.is_finite() => Some(v as i64),
            Self::Bool(b) => Some(i64::from(b)),
            _ => None,
        }
    }

    #[inline]
    fn is_truthy(&self) -> bool {
        match *self {
            Self::Bool(b) => b,
            Self::Int(v) => v != 0,
            Self::Uint(v) => v != 0,
            Self::Float(v) => v != 0.0,
            Self::Double(v) => v != 0.0,
            Self::Str(s) => {
                s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes")
            }
            Self::None => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetLayer {
    Water,
    Waterway,
    Boundary,
    Transportation,
    Place,
    TransportationName,
}

impl TargetLayer {
    #[inline]
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "water" => Some(Self::Water),
            "waterway" => Some(Self::Waterway),
            "boundary" => Some(Self::Boundary),
            "transportation" => Some(Self::Transportation),
            "place" => Some(Self::Place),
            "transportation_name" => Some(Self::TransportationName),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GeomType {
    Unknown = 0,
    Point = 1,
    LineString = 2,
    Polygon = 3,
}

impl GeomType {
    #[inline]
    fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Point,
            2 => Self::LineString,
            3 => Self::Polygon,
            _ => Self::Unknown,
        }
    }
}

struct ParsedFeature {
    geom_type: GeomType,
    tags: Vec<u32>,
    geometry: Vec<u32>,
}

fn parse_mvt_value(bytes: &[u8]) -> Result<MvtValue<'_>, String> {
    let mut reader = ProtoReader::new(bytes);
    let mut out = MvtValue::None;
    while !reader.is_eof() {
        let (field, wt) = reader.read_tag()?;
        match (field, wt) {
            (1, 2) => out = MvtValue::Str(reader.read_str()?),
            (2, 5) => out = MvtValue::Float(f32::from_bits(reader.read_fixed32()?)),
            (3, 1) => out = MvtValue::Double(f64::from_bits(reader.read_fixed64()?)),
            (4, 0) => out = MvtValue::Int(reader.read_varint()? as i64),
            (5, 0) => out = MvtValue::Uint(reader.read_varint()?),
            (6, 0) => out = MvtValue::Int(zigzag_i64(reader.read_varint()?)),
            (7, 0) => out = MvtValue::Bool(reader.read_varint()? != 0),
            _ => reader.skip_field(wt, 0)?,
        }
    }
    Ok(out)
}

fn read_packed_u32(bytes: &[u8], out: &mut Vec<u32>) -> Result<(), String> {
    let mut reader = ProtoReader::new(bytes);
    while !reader.is_eof() {
        let v = reader.read_varint()?;
        out.push(v as u32);
    }
    Ok(())
}

fn parse_feature(bytes: &[u8]) -> Result<ParsedFeature, String> {
    let mut reader = ProtoReader::new(bytes);
    let mut geom_type = GeomType::Unknown;
    let mut tags = Vec::new();
    let mut geometry = Vec::new();

    while !reader.is_eof() {
        let (field, wt) = reader.read_tag()?;
        match (field, wt) {
            (1, 0) => {
                // Feature id (unused for rendering)
                let _ = reader.read_varint()?;
            }
            (2, 2) => {
                let packed = reader.read_bytes()?;
                read_packed_u32(packed, &mut tags)?;
            }
            (2, 0) => {
                tags.push(reader.read_varint()? as u32);
            }
            (3, 0) => {
                geom_type = GeomType::from_u64(reader.read_varint()?);
            }
            (4, 2) => {
                let packed = reader.read_bytes()?;
                read_packed_u32(packed, &mut geometry)?;
            }
            (4, 0) => {
                geometry.push(reader.read_varint()? as u32);
            }
            _ => reader.skip_field(wt, 0)?,
        }
    }

    Ok(ParsedFeature {
        geom_type,
        tags,
        geometry,
    })
}

struct TileTransform {
    tile_x: f64,
    tile_y: f64,
    inv_extent: f64,
    inv_n: f64,
}

impl TileTransform {
    #[inline]
    fn new(z: u8, x: u32, y: u32, extent: u32) -> Self {
        let n = (1u64 << u32::from(z.min(30))) as f64;
        let ext = f64::from(extent.max(1));
        Self {
            tile_x: f64::from(x),
            tile_y: f64::from(y),
            inv_extent: 1.0 / ext,
            inv_n: 1.0 / n,
        }
    }

    #[inline]
    fn to_tile_norm(&self, cx: i64, cy: i64) -> (f64, f64) {
        (cx as f64 * self.inv_extent, cy as f64 * self.inv_extent)
    }

    #[inline]
    fn to_mercator(&self, cx: i64, cy: i64) -> (f32, f32) {
        let (tx, ty) = self.to_tile_norm(cx, cy);
        let mx = ((self.tile_x + tx) * self.inv_n) as f32;
        let my = ((self.tile_y + ty) * self.inv_n) as f32;
        (mx, my)
    }
}

/// Decodes MVT Point geometry into tile-coordinate points `(cx, cy)`.
fn decode_points(geometry: &[u32]) -> Vec<(i64, i64)> {
    let mut pts = Vec::new();
    let mut i = 0usize;
    let mut cx: i64 = 0;
    let mut cy: i64 = 0;

    while i < geometry.len() {
        let cmd_int = geometry[i];
        i += 1;
        let cmd_id = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;

        match cmd_id {
            1 => {
                // MoveTo
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                pts.reserve(count);
                for _ in 0..count {
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    pts.push((cx, cy));
                }
            }
            2 => {
                // LineTo (rare in Point features, advance cursor safely)
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                for _ in 0..count {
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                }
            }
            7 => {
                // ClosePath (0 params)
            }
            _ => break,
        }
    }

    pts
}

/// Decodes MVT LineString geometry into one or more polylines in global normalized Web Mercator.
fn decode_linestrings(geometry: &[u32], xform: &TileTransform) -> Vec<Vec<(f32, f32)>> {
    let mut lines: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut current: Vec<(f32, f32)> = Vec::new();
    let mut i = 0usize;
    let mut cx: i64 = 0;
    let mut cy: i64 = 0;

    while i < geometry.len() {
        let cmd_int = geometry[i];
        i += 1;
        let cmd_id = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;

        match cmd_id {
            1 => {
                // MoveTo starts a new line string
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                for _ in 0..count {
                    if current.len() >= 2 {
                        lines.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    current.push(xform.to_mercator(cx, cy));
                }
            }
            2 => {
                // LineTo appends vertices to current line string
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                current.reserve(count);
                for _ in 0..count {
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    current.push(xform.to_mercator(cx, cy));
                }
            }
            7 => {
                // ClosePath (not expected for LineString, close gracefully if present)
                if let Some(&first) = current.first()
                    && current.len() >= 2
                {
                    current.push(first);
                }
            }
            _ => break,
        }
    }

    if current.len() >= 2 {
        lines.push(current);
    }

    lines
}

/// Decodes MVT Polygon geometry into outer rings (positive signed shoelace area in screen coords)
/// that exceed `min_area_tile` in tile-normalized `[0, 1]^2` units.
fn decode_outer_polygons(
    geometry: &[u32],
    xform: &TileTransform,
    min_area_tile: f64,
) -> Vec<VectorPolygon> {
    let mut polys = Vec::new();
    let mut current_raw: Vec<(i64, i64)> = Vec::new();
    let mut i = 0usize;
    let mut cx: i64 = 0;
    let mut cy: i64 = 0;

    let flush_ring = |raw: &mut Vec<(i64, i64)>, out: &mut Vec<VectorPolygon>| {
        // Drop redundant closing vertex if identical to the first vertex
        if raw.len() >= 2 && raw.first() == raw.last() {
            raw.pop();
        }
        if raw.len() < 3 {
            raw.clear();
            return;
        }
        // Shoelace signed area in tile-normalized coordinates (+x right, +y down):
        // MVT v2 exterior rings have clockwise winding -> positive signed area.
        let mut area2 = 0.0f64;
        let len = raw.len();
        for idx in 0..len {
            let (x0, y0) = xform.to_tile_norm(raw[idx].0, raw[idx].1);
            let (x1, y1) = xform.to_tile_norm(raw[(idx + 1) % len].0, raw[(idx + 1) % len].1);
            area2 += x0 * y1 - x1 * y0;
        }
        let signed_area = 0.5 * area2;
        if signed_area >= min_area_tile {
            let ring = raw
                .iter()
                .map(|&(px, py)| xform.to_mercator(px, py))
                .collect();
            out.push(VectorPolygon { ring });
        }
        raw.clear();
    };

    while i < geometry.len() {
        let cmd_int = geometry[i];
        i += 1;
        let cmd_id = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;

        match cmd_id {
            1 => {
                // MoveTo starts a new ring
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                for _ in 0..count {
                    if !current_raw.is_empty() {
                        flush_ring(&mut current_raw, &mut polys);
                    }
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    current_raw.push((cx, cy));
                }
            }
            2 => {
                // LineTo appends ring vertices
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                current_raw.reserve(count);
                for _ in 0..count {
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    current_raw.push((cx, cy));
                }
            }
            7 => {
                // ClosePath finishes current ring
                flush_ring(&mut current_raw, &mut polys);
            }
            _ => break,
        }
    }

    if !current_raw.is_empty() {
        flush_ring(&mut current_raw, &mut polys);
    }

    polys
}

/// Computes the arc-length midpoint of the longest polyline in `lines`, returning both
/// tile-normalized `(tx, ty)` (for deduplication) and global normalized Mercator `(mx, my)`.
fn linestring_label_anchor(
    geometry: &[u32],
    xform: &TileTransform,
) -> Option<((f64, f64), (f32, f32))> {
    let mut best_line: Vec<(i64, i64)> = Vec::new();
    let mut best_len_sq: f64 = -1.0;

    let mut current: Vec<(i64, i64)> = Vec::new();
    let mut i = 0usize;
    let mut cx: i64 = 0;
    let mut cy: i64 = 0;

    let consider = |line: &mut Vec<(i64, i64)>, best: &mut Vec<(i64, i64)>, best_len: &mut f64| {
        if line.is_empty() {
            return;
        }
        let mut total_len = 0.0f64;
        for w in line.windows(2) {
            let dx = (w[1].0 - w[0].0) as f64;
            let dy = (w[1].1 - w[0].1) as f64;
            total_len += (dx * dx + dy * dy).sqrt();
        }
        if total_len > *best_len {
            *best_len = total_len;
            *best = std::mem::take(line);
        } else {
            line.clear();
        }
    };

    while i < geometry.len() {
        let cmd_int = geometry[i];
        i += 1;
        let cmd_id = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;

        match cmd_id {
            1 => {
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                for _ in 0..count {
                    consider(&mut current, &mut best_line, &mut best_len_sq);
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    current.push((cx, cy));
                }
            }
            2 => {
                if count.saturating_mul(2) > geometry.len().saturating_sub(i) {
                    break;
                }
                for _ in 0..count {
                    cx += i64::from(zigzag_i32(geometry[i]));
                    cy += i64::from(zigzag_i32(geometry[i + 1]));
                    i += 2;
                    current.push((cx, cy));
                }
            }
            7 => {}
            _ => break,
        }
    }
    consider(&mut current, &mut best_line, &mut best_len_sq);

    if best_line.is_empty() {
        return None;
    }
    if best_line.len() == 1 {
        let (px, py) = best_line[0];
        return Some((xform.to_tile_norm(px, py), xform.to_mercator(px, py)));
    }

    let half_len = best_len_sq * 0.5;
    let mut accum = 0.0f64;
    for w in best_line.windows(2) {
        let dx = (w[1].0 - w[0].0) as f64;
        let dy = (w[1].1 - w[0].1) as f64;
        let seg = (dx * dx + dy * dy).sqrt();
        if accum + seg >= half_len && seg > 0.0 {
            let t = ((half_len - accum) / seg).clamp(0.0, 1.0);
            let px = w[0].0 as f64 + dx * t;
            let py = w[0].1 as f64 + dy * t;
            let tx = px * xform.inv_extent;
            let ty = py * xform.inv_extent;
            let mx = ((xform.tile_x + tx) * xform.inv_n) as f32;
            let my = ((xform.tile_y + ty) * xform.inv_n) as f32;
            return Some(((tx, ty), (mx, my)));
        }
        accum += seg;
    }

    let mid = best_line[best_line.len() / 2];
    Some((
        xform.to_tile_norm(mid.0, mid.1),
        xform.to_mercator(mid.0, mid.1),
    ))
}

fn format_highway_shield(raw_ref: &str, network: Option<&str>) -> Option<String> {
    let trimmed = raw_ref.trim();
    if trimmed.is_empty() || trimmed.len() > 12 {
        return None;
    }
    // If the ref starts with a digit (OpenMapTiles encodes e.g. ref="35", network="us-interstate"),
    // prefix with the standard highway shield code for crisp RadarScope display.
    let starts_with_digit = trimmed.bytes().next().is_some_and(|b| b.is_ascii_digit());
    if starts_with_digit {
        match network {
            Some("us-interstate") => Some(format!("I {trimmed}")),
            Some("us-highway") => Some(format!("US {trimmed}")),
            Some(net) if net.starts_with("us-state") => Some(format!("SH {trimmed}")),
            _ => Some(trimmed.to_string()),
        }
    } else {
        Some(trimmed.to_string())
    }
}

fn decode_layer(
    layer_bytes: &[u8],
    z: u8,
    x: u32,
    y: u32,
    out: &mut DecodedVectorTile,
    emitted_shields: &mut Vec<(String, f64, f64)>,
) -> Result<(), String> {
    let mut reader = ProtoReader::new(layer_bytes);
    let mut name: &str = "";
    let mut extent: u32 = DEFAULT_MVT_EXTENT;
    let mut raw_features: Vec<&[u8]> = Vec::new();
    let mut keys: Vec<&str> = Vec::new();
    let mut raw_values: Vec<&[u8]> = Vec::new();

    // First pass: zero-copy scan of Layer fields so protobuf field ordering
    // (e.g. keys/values/extent appearing after features) is handled cleanly and
    // irrelevant layers skip feature/value decoding completely.
    while !reader.is_eof() {
        let (field, wt) = reader.read_tag()?;
        match (field, wt) {
            (1, 2) => name = reader.read_str()?,
            (2, 2) => raw_features.push(reader.read_bytes()?),
            (3, 2) => keys.push(reader.read_str()?),
            (4, 2) => raw_values.push(reader.read_bytes()?),
            (5, 0) => extent = reader.read_varint()? as u32,
            (15, 0) => {
                // version (usually 2)
                let _ = reader.read_varint()?;
            }
            _ => reader.skip_field(wt, 0)?,
        }
    }

    let Some(target) = TargetLayer::from_name(name) else {
        return Ok(());
    };
    if raw_features.is_empty() {
        return Ok(());
    }

    let mut values: Vec<MvtValue<'_>> = Vec::with_capacity(raw_values.len());
    for raw_v in raw_values {
        values.push(parse_mvt_value(raw_v)?);
    }

    let xform = TileTransform::new(z, x, y, extent);

    for raw_feat in raw_features {
        let feat = parse_feature(raw_feat)?;
        if feat.geometry.is_empty() {
            continue;
        }

        match target {
            TargetLayer::Water => {
                if feat.geom_type != GeomType::Polygon {
                    continue;
                }
                let mut intermittent = false;
                for pair in feat.tags.chunks_exact(2) {
                    let (ki, vi) = (pair[0] as usize, pair[1] as usize);
                    if let (Some(&k), Some(v)) = (keys.get(ki), values.get(vi))
                        && k == "intermittent"
                        && v.is_truthy()
                    {
                        intermittent = true;
                    }
                }
                let min_area = if intermittent {
                    MIN_INTERMITTENT_WATER_AREA_TILE
                } else {
                    MIN_WATER_AREA_TILE
                };
                out.water_polys
                    .extend(decode_outer_polygons(&feat.geometry, &xform, min_area));
            }

            TargetLayer::Waterway => {
                if feat.geom_type != GeomType::LineString {
                    continue;
                }
                let mut skip = false;
                for pair in feat.tags.chunks_exact(2) {
                    let (ki, vi) = (pair[0] as usize, pair[1] as usize);
                    if let (Some(&k), Some(v)) = (keys.get(ki), values.get(vi))
                        && k == "class"
                        && matches!(v.as_str(), Some("ditch" | "drain"))
                    {
                        skip = true;
                        break;
                    }
                }
                if skip {
                    continue;
                }
                for pts in decode_linestrings(&feat.geometry, &xform) {
                    out.waterways.push(VectorPolyline {
                        points: pts,
                        kind: PolylineKind::Waterway,
                    });
                }
            }

            TargetLayer::Boundary => {
                if feat.geom_type != GeomType::LineString {
                    continue;
                }
                let mut admin_level: Option<i64> = None;
                let mut maritime = false;
                for pair in feat.tags.chunks_exact(2) {
                    let (ki, vi) = (pair[0] as usize, pair[1] as usize);
                    if let (Some(&k), Some(v)) = (keys.get(ki), values.get(vi)) {
                        match k {
                            "admin_level" => admin_level = v.as_i64(),
                            "maritime" if v.is_truthy() => maritime = true,
                            _ => {}
                        }
                    }
                }
                if maritime {
                    continue;
                }
                let kind = match admin_level {
                    Some(lvl) if lvl <= 2 => PolylineKind::CountryBorder,
                    Some(3..=4) => PolylineKind::StateBorder,
                    Some(5..=6) => PolylineKind::CountyBorder,
                    _ => continue,
                };
                for pts in decode_linestrings(&feat.geometry, &xform) {
                    out.boundaries.push(VectorPolyline { points: pts, kind });
                }
            }

            TargetLayer::Transportation => {
                if feat.geom_type != GeomType::LineString {
                    continue;
                }
                let mut class_str: Option<&str> = None;
                for pair in feat.tags.chunks_exact(2) {
                    let (ki, vi) = (pair[0] as usize, pair[1] as usize);
                    if let (Some(&k), Some(v)) = (keys.get(ki), values.get(vi))
                        && k == "class"
                    {
                        class_str = v.as_str();
                        break;
                    }
                }
                let kind = match class_str {
                    Some("motorway") => PolylineKind::Motorway,
                    Some("trunk" | "primary") => PolylineKind::TrunkPrimary,
                    Some("secondary" | "tertiary") => PolylineKind::SecondaryRoad,
                    _ => continue,
                };
                for pts in decode_linestrings(&feat.geometry, &xform) {
                    out.roads.push(VectorPolyline { points: pts, kind });
                }
            }

            TargetLayer::Place => {
                if feat.geom_type != GeomType::Point {
                    continue;
                }
                let mut class_str: Option<&str> = None;
                let mut name_en: Option<&str> = None;
                let mut name_latin: Option<&str> = None;
                let mut name_default: Option<&str> = None;
                let mut rank_opt: Option<u8> = None;

                for pair in feat.tags.chunks_exact(2) {
                    let (ki, vi) = (pair[0] as usize, pair[1] as usize);
                    if let (Some(&k), Some(v)) = (keys.get(ki), values.get(vi)) {
                        match k {
                            "class" => class_str = v.as_str(),
                            "name:en" | "name_en" => {
                                if name_en.is_none() {
                                    name_en = v.as_str();
                                }
                            }
                            "name:latin" => name_latin = v.as_str(),
                            "name" => name_default = v.as_str(),
                            "rank" => {
                                if let Some(r) = v.as_i64() {
                                    rank_opt = Some(r.clamp(0, 255) as u8);
                                }
                            }
                            _ => {}
                        }
                    }
                }

                let (kind, default_rank) = match class_str {
                    Some("country") => (LabelKind::Country, 1u8),
                    Some("state") => (LabelKind::State, 2u8),
                    Some("city") => (LabelKind::City, 5u8),
                    Some("town") => (LabelKind::Town, 10u8),
                    Some("village") => (LabelKind::Town, 15u8),
                    _ => continue,
                };
                let Some(text) = name_en
                    .or(name_latin)
                    .or(name_default)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };

                let pts = decode_points(&feat.geometry);
                if let Some(&(cx, cy)) = pts.first() {
                    // Planetiler/OpenFreeMap includes a wide label buffer on `place` layers
                    // (often >50% outside the tile). Keep only labels whose anchor lies inside
                    // this tile's half-open [0, 1) x [0, 1) domain so adjacent tiles never emit
                    // duplicate city/state labels.
                    let (tx, ty) = xform.to_tile_norm(cx, cy);
                    if !(0.0..1.0).contains(&tx) || !(0.0..1.0).contains(&ty) {
                        continue;
                    }
                    let (mx, my) = xform.to_mercator(cx, cy);
                    out.labels.push(VectorLabel {
                        mx,
                        my,
                        text: text.to_string(),
                        kind,
                        rank: rank_opt.unwrap_or(default_rank),
                    });
                }
            }

            TargetLayer::TransportationName => {
                let mut class_str: Option<&str> = None;
                let mut ref_str: Option<&str> = None;
                let mut route_ref: Option<&str> = None;
                let mut network_str: Option<&str> = None;
                let mut route_network: Option<&str> = None;

                for pair in feat.tags.chunks_exact(2) {
                    let (ki, vi) = (pair[0] as usize, pair[1] as usize);
                    if let (Some(&k), Some(v)) = (keys.get(ki), values.get(vi)) {
                        match k {
                            "class" => class_str = v.as_str(),
                            "ref" => ref_str = v.as_str(),
                            "route_1_ref" => route_ref = v.as_str(),
                            "network" => network_str = v.as_str(),
                            "route_1_network" => route_network = v.as_str(),
                            _ => {}
                        }
                    }
                }

                let rank = match class_str {
                    Some("motorway") => 1u8,
                    Some("trunk") => 2u8,
                    _ => continue,
                };

                let Some(raw_ref) = ref_str.or(route_ref) else {
                    continue;
                };
                let Some(shield_text) =
                    format_highway_shield(raw_ref, network_str.or(route_network))
                else {
                    continue;
                };

                let anchor = match feat.geom_type {
                    GeomType::LineString => linestring_label_anchor(&feat.geometry, &xform),
                    GeomType::Point => {
                        let pts = decode_points(&feat.geometry);
                        pts.first().map(|&(cx, cy)| {
                            (xform.to_tile_norm(cx, cy), xform.to_mercator(cx, cy))
                        })
                    }
                    _ => None,
                };

                let Some(((tx, ty), (mx, my))) = anchor else {
                    continue;
                };

                // Skip shields anchored outside the core tile bounds (in the MVT overlap buffer)
                // so neighboring tiles don't double-label the same highway segment.
                if !(0.0..1.0).contains(&tx) || !(0.0..1.0).contains(&ty) {
                    continue;
                }

                // Deduplicate identical shields close together within the same tile.
                let is_dup = emitted_shields.iter().any(|(existing, ex, ey)| {
                    existing == &shield_text && {
                        let dx = tx - ex;
                        let dy = ty - ey;
                        dx * dx + dy * dy < SHIELD_DEDUP_DIST_SQ_TILE
                    }
                });
                if is_dup {
                    continue;
                }
                emitted_shields.push((shield_text.clone(), tx, ty));

                out.labels.push(VectorLabel {
                    mx,
                    my,
                    text: shield_text,
                    kind: LabelKind::HighwayShield,
                    rank,
                });
            }
        }
    }

    Ok(())
}

/// Decodes a raw uncompressed Mapbox Vector Tile v2 (`.pbf`) payload for tile `(z, x, y)`
/// into RadarScope-ready global normalized Web Mercator geometry and labels.
pub fn decode_mvt_tile(bytes: &[u8], z: u8, x: u32, y: u32) -> Result<DecodedVectorTile, String> {
    if bytes.is_empty() {
        return Ok(DecodedVectorTile::default());
    }
    // Detect gzip magic header (0x1f, 0x8b) cleanly so callers never mistake compressed data
    // for corrupt protobuf.
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        return Err(
            "gzip-compressed MVT tile received; send Accept-Encoding: identity for raw .pbf"
                .to_string(),
        );
    }

    let mut out = DecodedVectorTile::default();
    let mut emitted_shields: Vec<(String, f64, f64)> = Vec::new();
    let mut reader = ProtoReader::new(bytes);

    while !reader.is_eof() {
        let (field, wt) = reader.read_tag()?;
        match (field, wt) {
            (3, 2) => {
                let layer_bytes = reader.read_bytes()?;
                decode_layer(layer_bytes, z, x, y, &mut out, &mut emitted_shields)?;
            }
            _ => reader.skip_field(wt, 0)?,
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Async 6-Worker VectorTileManager + OpenFreeMap TileJSON Discovery + LRU Cache
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TileJsonResponse {
    #[serde(default)]
    tiles: Vec<String>,
}

struct LruCache {
    capacity: usize,
    tick: u64,
    entries: HashMap<VectorTileKey, (Arc<DecodedVectorTile>, u64)>,
}

impl LruCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            tick: 0,
            entries: HashMap::with_capacity(capacity.min(512)),
        }
    }

    fn get(&mut self, key: &VectorTileKey) -> Option<Arc<DecodedVectorTile>> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let entry = self.entries.get_mut(key)?;
        entry.1 = tick;
        Some(Arc::clone(&entry.0))
    }

    fn insert(&mut self, key: VectorTileKey, value: Arc<DecodedVectorTile>) {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.0 = value;
            existing.1 = tick;
            return;
        }
        if self.entries.len() >= self.capacity
            && let Some((&evict_key, _)) = self.entries.iter().min_by_key(|(_, (_, ts))| *ts)
        {
            self.entries.remove(&evict_key);
        }
        self.entries.insert(key, (value, tick));
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

struct QueueState {
    queue: VecDeque<VectorTileKey>,
    pending: HashSet<VectorTileKey>,
    failed: HashMap<VectorTileKey, Instant>,
    shutdown: bool,
}

struct SharedState {
    cache_dir: PathBuf,
    tile_url_template: RwLock<String>,
    lru: Mutex<LruCache>,
    queue_state: Mutex<QueueState>,
    queue_cv: Condvar,
    repaint_cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

/// Non-blocking async OpenFreeMap MVT vector tile engine with dynamic TileJSON discovery,
/// 6 background worker threads, local disk cache (`cache_dir/mvt/{z}/{x}/{y}.pbf`), and a
/// 256-tile in-memory LRU cache.
pub struct VectorTileManager {
    shared: Arc<SharedState>,
}

impl VectorTileManager {
    /// Creates a new `VectorTileManager` backed by `cache_dir`, starts background OpenFreeMap
    /// TileJSON endpoint discovery, and spawns 6 async fetch/decode workers.
    pub fn new(cache_dir: PathBuf) -> Self {
        let shared = Arc::new(SharedState {
            cache_dir,
            tile_url_template: RwLock::new(FALLBACK_TILE_TEMPLATE.to_string()),
            lru: Mutex::new(LruCache::new(MAX_MEMORY_TILES)),
            queue_state: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(MAX_QUEUE_LEN),
                pending: HashSet::with_capacity(MAX_QUEUE_LEN),
                failed: HashMap::new(),
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            repaint_cb: Mutex::new(None),
        });

        // Background TileJSON discovery (never blocks caller)
        {
            let shared_disc = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name("rs-map-mvt-discover".to_string())
                .spawn(move || discover_tile_template(shared_disc));
        }

        // 6 worker threads for disk/HTTPS fetch & pure-Rust MVT decoding
        for idx in 0..WORKER_COUNT {
            let shared_worker = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name(format!("rs-map-mvt-{idx}"))
                .spawn(move || worker_loop(shared_worker));
        }

        Self { shared }
    }

    /// Look up `key` in the in-memory LRU cache. If absent, enqueues an async disk/HTTPS load
    /// with LIFO prioritization and returns `None` immediately without blocking.
    pub fn get_or_request(&self, key: VectorTileKey) -> Option<Arc<DecodedVectorTile>> {
        if key.z > 14 {
            return None;
        }
        let max_coord = 1u32.checked_shl(u32::from(key.z))?;
        if key.x >= max_coord || key.y >= max_coord {
            return None;
        }

        // Fast path: RAM LRU hit
        if let Some(tile) = self.shared.lru.lock().get(&key) {
            return Some(tile);
        }

        // Slow path: queue async fetch unless pending or within 30s failure cooldown
        let mut qs = self.shared.queue_state.lock();
        if qs.shutdown || qs.pending.contains(&key) {
            return None;
        }
        if let Some(&failed_at) = qs.failed.get(&key) {
            if failed_at.elapsed() < FAILURE_COOLDOWN {
                return None;
            }
            qs.failed.remove(&key);
        }

        if qs.queue.len() >= MAX_QUEUE_LEN
            && let Some(evicted) = qs.queue.pop_back()
        {
            qs.pending.remove(&evicted);
        }
        qs.pending.insert(key);
        // LIFO prioritization keeps active viewport crisp during fast pan/zoom
        qs.queue.push_front(key);
        drop(qs);

        self.shared.queue_cv.notify_one();
        None
    }

    /// Computes every `VectorTileKey` covering `bounds` at crisp vector zoom
    /// `z = (zoom.floor() as i32).clamp(2, 12)`.
    pub fn visible_vector_tiles(bounds: &ViewportBounds, zoom: f64) -> Vec<VectorTileKey> {
        if !bounds.mx_min.is_finite()
            || !bounds.mx_max.is_finite()
            || !bounds.my_min.is_finite()
            || !bounds.my_max.is_finite()
            || bounds.mx_max <= bounds.mx_min
            || bounds.my_max <= bounds.my_min
        {
            return Vec::new();
        }

        let z = if zoom.is_finite() {
            (zoom.floor() as i32).clamp(2, 12) as u8
        } else {
            4
        };
        let n = 1u32 << z;
        let n_i64 = i64::from(n);
        let n_f = f64::from(n);

        let y_start = (bounds.my_min * n_f).floor() as i64;
        let y_end = (bounds.my_max * n_f).ceil() as i64 - 1;
        let ty_min = y_start.max(0);
        let ty_max = y_end.min(n_i64 - 1);
        if ty_min > ty_max {
            return Vec::new();
        }

        let x_start = (bounds.mx_min * n_f).floor() as i64;
        let x_end = (bounds.mx_max * n_f).ceil() as i64 - 1;
        if x_start > x_end {
            return Vec::new();
        }

        let (tx_min, tx_max) = if x_end - x_start + 1 >= n_i64 {
            (0, n_i64 - 1)
        } else {
            (x_start, x_end)
        };

        let cols = (tx_max - tx_min + 1) as usize;
        let rows = (ty_max - ty_min + 1) as usize;
        let mut out = Vec::with_capacity(cols.saturating_mul(rows));

        for ty in ty_min..=ty_max {
            let y = ty as u32;
            for tx in tx_min..=tx_max {
                let x = tx.rem_euclid(n_i64) as u32;
                out.push(VectorTileKey { z, x, y });
            }
        }
        out
    }

    /// Number of decoded vector tiles currently resident in the in-memory LRU cache.
    pub fn cached_count(&self) -> usize {
        self.shared.lru.lock().len()
    }

    /// Number of vector tile fetches currently queued or in-flight across workers.
    pub fn pending_count(&self) -> usize {
        self.shared.queue_state.lock().pending.len()
    }

    /// Registers a callback invoked on a worker thread whenever a tile finishes decoding.
    pub fn set_repaint_callback(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        *self.shared.repaint_cb.lock() = Some(cb);
    }

    /// Clears the in-memory decoded vector tile LRU cache (leaves disk `.pbf` cache intact).
    pub fn clear_memory_cache(&self) {
        self.shared.lru.lock().clear();
    }

    /// Returns the currently active OpenFreeMap `.pbf` URL template.
    pub fn tile_url_template(&self) -> String {
        self.shared.tile_url_template.read().clone()
    }
}

impl Drop for VectorTileManager {
    fn drop(&mut self) {
        let mut qs = self.shared.queue_state.lock();
        qs.shutdown = true;
        qs.queue.clear();
        drop(qs);
        self.shared.queue_cv.notify_all();
    }
}

fn tile_disk_path(cache_dir: &Path, key: VectorTileKey) -> PathBuf {
    cache_dir
        .join("mvt")
        .join(key.z.to_string())
        .join(key.x.to_string())
        .join(format!("{}.pbf", key.y))
}

fn expand_tile_url(template: &str, key: VectorTileKey) -> String {
    template
        .replace("{z}", &key.z.to_string())
        .replace("{x}", &key.x.to_string())
        .replace("{y}", &key.y.to_string())
}

fn write_disk_cache_atomic(path: &Path, bytes: &[u8]) {
    let Some(parent) = path.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("tile"),
        seq
    );
    let tmp_path = parent.join(tmp_name);
    if fs::write(&tmp_path, bytes).is_ok() && fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

fn discover_tile_template(shared: Arc<SharedState>) {
    let Ok(client) = reqwest::blocking::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(6))
        .timeout(Duration::from_secs(12))
        .build()
    else {
        return;
    };

    let Ok(resp) = client
        .get(TILEJSON_URL)
        .header(reqwest::header::ACCEPT_ENCODING, "identity")
        .send()
    else {
        return;
    };
    if !resp.status().is_success() {
        return;
    }
    let Ok(parsed) = resp.json::<TileJsonResponse>() else {
        return;
    };
    let Some(template) = parsed.tiles.into_iter().find(|t| {
        t.starts_with("https://") && t.contains("{z}") && t.contains("{x}") && t.contains("{y}")
    }) else {
        return;
    };

    let changed = {
        let mut guard = shared.tile_url_template.write();
        if *guard != template {
            *guard = template;
            true
        } else {
            false
        }
    };

    // If the live endpoint rotated away from the fallback template, clear any cooldown failures
    // so tiles can immediately retry against the newly discovered template.
    if changed {
        shared.queue_state.lock().failed.clear();
    }
}

fn worker_loop(shared: Arc<SharedState>) {
    let client = reqwest::blocking::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(15))
        .build()
        .ok();

    loop {
        let key = {
            let mut qs = shared.queue_state.lock();
            loop {
                if qs.shutdown {
                    return;
                }
                if let Some(k) = qs.queue.pop_front() {
                    break k;
                }
                shared.queue_cv.wait(&mut qs);
            }
        };

        let decoded = load_or_fetch_vector_tile(&shared, client.as_ref(), key);

        match decoded {
            Some(tile) => {
                shared.lru.lock().insert(key, Arc::new(tile));
                {
                    let mut qs = shared.queue_state.lock();
                    qs.pending.remove(&key);
                    qs.failed.remove(&key);
                }
                let cb = shared.repaint_cb.lock().clone();
                if let Some(cb) = cb {
                    cb();
                }
            }
            None => {
                let mut qs = shared.queue_state.lock();
                qs.pending.remove(&key);
                qs.failed.insert(key, Instant::now());
            }
        }
    }
}

fn load_or_fetch_vector_tile(
    shared: &SharedState,
    client: Option<&reqwest::blocking::Client>,
    key: VectorTileKey,
) -> Option<DecodedVectorTile> {
    let path = tile_disk_path(&shared.cache_dir, key);

    // 1. Local disk cache check
    if let Ok(bytes) = fs::read(&path) {
        if let Ok(decoded) = decode_mvt_tile(&bytes, key.z, key.x, key.y) {
            return Some(decoded);
        }
        // Remove corrupt or legacy compressed cache entry so we can re-fetch cleanly
        let _ = fs::remove_file(&path);
    }

    // 2. HTTPS fetch with explicit identity encoding so OpenFreeMap serves raw .pbf
    let client = client?;
    let template = shared.tile_url_template.read().clone();
    let url = expand_tile_url(&template, key);

    let resp = client
        .get(&url)
        .header(reqwest::header::ACCEPT_ENCODING, "identity")
        .send()
        .ok()?;

    // OpenFreeMap may return 204 No Content for empty ocean tiles.
    if resp.status() == reqwest::StatusCode::NO_CONTENT {
        write_disk_cache_atomic(&path, &[]);
        return Some(DecodedVectorTile::default());
    }
    if !resp.status().is_success() {
        return None;
    }

    let bytes = resp.bytes().ok()?;
    let decoded = decode_mvt_tile(&bytes, key.z, key.x, key.y).ok()?;
    write_disk_cache_atomic(&path, &bytes);
    Some(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rs_core::MercatorCamera;
    use std::sync::atomic::AtomicBool;

    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn encode_zigzag_u32(v: i32) -> u32 {
        ((v << 1) ^ (v >> 31)) as u32
    }

    fn encode_len_delim(field: u32, payload: &[u8], out: &mut Vec<u8>) {
        encode_varint((u64::from(field) << 3) | 2, out);
        encode_varint(payload.len() as u64, out);
        out.extend_from_slice(payload);
    }

    fn encode_packed_u32_field(field: u32, vals: &[u32], out: &mut Vec<u8>) {
        let mut buf = Vec::new();
        for &v in vals {
            encode_varint(u64::from(v), &mut buf);
        }
        encode_len_delim(field, &buf, out);
    }

    fn encode_value_str(s: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        encode_len_delim(1, s.as_bytes(), &mut buf);
        buf
    }

    fn encode_value_int(v: i64) -> Vec<u8> {
        let mut buf = Vec::new();
        encode_varint(4 << 3, &mut buf);
        encode_varint(v as u64, &mut buf);
        buf
    }

    #[test]
    fn gzip_magic_is_detected_cleanly() {
        let gzip_bytes = [0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00];
        let err = decode_mvt_tile(&gzip_bytes, 7, 29, 50).unwrap_err();
        assert!(err.contains("gzip"), "unexpected error: {err}");
    }

    #[test]
    fn empty_payload_decodes_to_empty_tile() {
        let tile = decode_mvt_tile(&[], 4, 3, 5).unwrap();
        assert!(tile.water_polys.is_empty());
        assert!(tile.waterways.is_empty());
        assert!(tile.boundaries.is_empty());
        assert!(tile.roads.is_empty());
        assert!(tile.labels.is_empty());
    }

    #[test]
    fn synthetic_mvt_decodes_polygon_line_and_label_with_late_keys() {
        // Build a valid MVT tile where keys/values/extent appear AFTER features (spec edge case)
        let mut tile_bytes = Vec::new();

        // 1. Water layer with 1 outer CW square + 1 inner CCW hole
        let mut water_layer = Vec::new();
        encode_len_delim(1, b"water", &mut water_layer);
        {
            let mut feat = Vec::new();
            encode_varint(3 << 3, &mut feat);
            encode_varint(3, &mut feat); // Polygon
            let geom = vec![
                // Outer ring CW: (0,0) -> (2048,0) -> (2048,2048) -> (0,2048) -> ClosePath
                (1 << 3) | 1,
                encode_zigzag_u32(0),
                encode_zigzag_u32(0),
                (3 << 3) | 2,
                encode_zigzag_u32(2048),
                encode_zigzag_u32(0),
                encode_zigzag_u32(0),
                encode_zigzag_u32(2048),
                encode_zigzag_u32(-2048),
                encode_zigzag_u32(0),
                (1 << 3) | 7,
                // Inner hole CCW: (512,512) -> (512,1024) -> (1024,1024) -> (1024,512) -> ClosePath
                (1 << 3) | 1,
                encode_zigzag_u32(512),
                encode_zigzag_u32(-1536),
                (3 << 3) | 2,
                encode_zigzag_u32(0),
                encode_zigzag_u32(512),
                encode_zigzag_u32(512),
                encode_zigzag_u32(0),
                encode_zigzag_u32(0),
                encode_zigzag_u32(-512),
                (1 << 3) | 7,
            ];
            encode_packed_u32_field(4, &geom, &mut feat);
            encode_len_delim(2, &feat, &mut water_layer);
        }
        encode_varint(5 << 3, &mut water_layer);
        encode_varint(4096, &mut water_layer);
        encode_len_delim(3, &water_layer, &mut tile_bytes);

        // 2. Place layer with keys & values placed AFTER feature
        let mut place_layer = Vec::new();
        encode_len_delim(1, b"place", &mut place_layer);
        {
            let mut feat = Vec::new();
            encode_packed_u32_field(2, &[0, 0, 1, 1, 2, 2], &mut feat);
            encode_varint(3 << 3, &mut feat);
            encode_varint(1, &mut feat); // Point
            let geom = vec![
                (1 << 3) | 1,
                encode_zigzag_u32(2048),
                encode_zigzag_u32(2048),
            ];
            encode_packed_u32_field(4, &geom, &mut feat);
            encode_len_delim(2, &feat, &mut place_layer);
        }
        encode_len_delim(3, b"class", &mut place_layer);
        encode_len_delim(3, b"name:en", &mut place_layer);
        encode_len_delim(3, b"rank", &mut place_layer);
        encode_len_delim(4, &encode_value_str("city"), &mut place_layer);
        encode_len_delim(4, &encode_value_str("Norman"), &mut place_layer);
        encode_len_delim(4, &encode_value_int(4), &mut place_layer);
        encode_len_delim(3, &place_layer, &mut tile_bytes);

        let decoded = decode_mvt_tile(&tile_bytes, 2, 1, 1).unwrap();
        // Hole must be skipped; only outer ring kept
        assert_eq!(decoded.water_polys.len(), 1);
        assert_eq!(decoded.water_polys[0].ring.len(), 4);
        assert!((decoded.water_polys[0].ring[0].0 - 0.25).abs() < 1e-6);
        assert!((decoded.water_polys[0].ring[2].0 - 0.375).abs() < 1e-6);

        assert_eq!(decoded.labels.len(), 1);
        assert_eq!(decoded.labels[0].text, "Norman");
        assert_eq!(decoded.labels[0].kind, LabelKind::City);
        assert_eq!(decoded.labels[0].rank, 4);
        assert!((decoded.labels[0].mx - 0.375).abs() < 1e-6);
        assert!((decoded.labels[0].my - 0.375).abs() < 1e-6);
    }

    #[test]
    fn visible_vector_tiles_clamps_zoom_and_covers_viewport() {
        let cam = MercatorCamera {
            center_lat: 35.3331,
            center_lon: -97.2778,
            zoom: 7.8,
        };
        let bounds = cam.viewport_bounds(1280.0, 720.0);
        let tiles = VectorTileManager::visible_vector_tiles(&bounds, cam.zoom);
        assert!(!tiles.is_empty());
        assert!(tiles.iter().all(|k| k.z == 7));
        assert!(tiles.len() <= 24, "too many tiles at z7: {}", tiles.len());

        let low = VectorTileManager::visible_vector_tiles(&bounds, 0.5);
        assert!(low.iter().all(|k| k.z == 2));
        let high = VectorTileManager::visible_vector_tiles(&bounds, 16.9);
        assert!(high.iter().all(|k| k.z == 12));
    }

    #[test]
    fn disk_cache_async_decode_and_repaint_callback() {
        let temp_dir = std::env::temp_dir().join(format!("rs_map_mvt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);

        let key = VectorTileKey { z: 7, x: 29, y: 50 };
        let path = tile_disk_path(&temp_dir, key);
        fs::create_dir_all(path.parent().unwrap()).unwrap();

        // Build a minimal valid MVT tile with a boundary line
        let mut layer = Vec::new();
        encode_len_delim(1, b"boundary", &mut layer);
        encode_len_delim(3, b"admin_level", &mut layer);
        encode_len_delim(4, &encode_value_int(4), &mut layer);
        let mut feat = Vec::new();
        encode_packed_u32_field(2, &[0, 0], &mut feat);
        encode_varint(3 << 3, &mut feat);
        encode_varint(2, &mut feat); // LineString
        let geom = vec![
            (1 << 3) | 1,
            encode_zigzag_u32(100),
            encode_zigzag_u32(100),
            (1 << 3) | 2,
            encode_zigzag_u32(200),
            encode_zigzag_u32(300),
        ];
        encode_packed_u32_field(4, &geom, &mut feat);
        encode_len_delim(2, &feat, &mut layer);

        let mut tile_bytes = Vec::new();
        encode_len_delim(3, &layer, &mut tile_bytes);
        fs::write(&path, &tile_bytes).unwrap();

        let mgr = VectorTileManager::new(temp_dir.clone());
        let repainted = Arc::new(AtomicBool::new(false));
        let repainted_clone = Arc::clone(&repainted);
        mgr.set_repaint_callback(Arc::new(move || {
            repainted_clone.store(true, Ordering::SeqCst);
        }));

        assert!(mgr.get_or_request(key).is_none());

        let deadline = Instant::now() + Duration::from_secs(3);
        let tile = loop {
            if let Some(t) = mgr.get_or_request(key) {
                break t;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for disk-cached MVT tile"
            );
            thread::sleep(Duration::from_millis(10));
        };

        assert_eq!(tile.boundaries.len(), 1);
        assert_eq!(tile.boundaries[0].kind, PolylineKind::StateBorder);
        assert_eq!(tile.boundaries[0].points.len(), 2);
        assert_eq!(mgr.cached_count(), 1);
        assert_eq!(mgr.pending_count(), 0);
        assert!(repainted.load(Ordering::SeqCst));

        drop(mgr);
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn live_openfreemap_oklahoma_pbf_decode() {
        let client = reqwest::blocking::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(15))
            .build()
            .expect("reqwest client");

        let fetch_and_decode = |z: u8, x: u32, y: u32| -> (usize, Duration, DecodedVectorTile) {
            let url = expand_tile_url(FALLBACK_TILE_TEMPLATE, VectorTileKey { z, x, y });
            let resp = client
                .get(&url)
                .header(reqwest::header::ACCEPT_ENCODING, "identity")
                .send()
                .expect("fetch OpenFreeMap MVT tile");
            assert!(
                resp.status().is_success(),
                "HTTP status for {z}/{x}/{y}: {}",
                resp.status()
            );
            let bytes = resp.bytes().expect("read body");
            assert!(!bytes.is_empty());
            let t0 = Instant::now();
            let decoded = decode_mvt_tile(&bytes, z, x, y).expect("decode MVT tile");
            (bytes.len(), t0.elapsed(), decoded)
        };

        // 1. Central Oklahoma tile: 7/29/50.pbf (interior of Oklahoma)
        let (ok_bytes, ok_elapsed, ok_tile) = fetch_and_decode(7, 29, 50);
        let motorways = ok_tile
            .roads
            .iter()
            .filter(|r| r.kind == PolylineKind::Motorway)
            .count();
        let trunk_primary = ok_tile
            .roads
            .iter()
            .filter(|r| r.kind == PolylineKind::TrunkPrimary)
            .count();
        let cities: Vec<&str> = ok_tile
            .labels
            .iter()
            .filter(|l| l.kind == LabelKind::City)
            .map(|l| l.text.as_str())
            .collect();
        let shields: Vec<&str> = ok_tile
            .labels
            .iter()
            .filter(|l| l.kind == LabelKind::HighwayShield)
            .map(|l| l.text.as_str())
            .collect();

        println!(
            "Oklahoma 7/29/50.pbf ({ok_bytes} bytes) decoded in {ok_elapsed:?}: water_polys={}, waterways={}, roads={} (motorway={motorways}, trunk/primary={trunk_primary}), labels={} (cities={cities:?}, shields={shields:?})",
            ok_tile.water_polys.len(),
            ok_tile.waterways.len(),
            ok_tile.roads.len(),
            ok_tile.labels.len(),
        );

        assert!(
            !ok_tile.water_polys.is_empty(),
            "expected Oklahoma lakes/water polys"
        );
        assert!(
            !ok_tile.waterways.is_empty(),
            "expected Oklahoma rivers/waterways"
        );
        assert!(motorways > 0, "expected interstates/motorways");
        assert!(trunk_primary > 0, "expected trunk/primary highways");
        assert!(
            cities.contains(&"Oklahoma City"),
            "expected Oklahoma City, got: {cities:?}"
        );
        assert!(cities.contains(&"Tulsa"), "expected Tulsa, got: {cities:?}");
        assert!(
            cities.contains(&"Norman"),
            "expected Norman, got: {cities:?}"
        );
        // Buffer-only cities outside tile [0, 1)^2 must be filtered to prevent duplicate labels
        assert!(
            !cities.contains(&"Dallas"),
            "Dallas should not leak from tile buffer"
        );
        assert!(
            !cities.contains(&"Wichita"),
            "Wichita should not leak from tile buffer"
        );
        assert!(
            shields
                .iter()
                .any(|s| *s == "I 35" || *s == "I 40" || *s == "I 44"),
            "expected Oklahoma interstate shields, got: {shields:?}"
        );

        // 2. Southern Plains tile: 6/14/25.pbf (contains OK/TX/KS state borders)
        let (sp_bytes, sp_elapsed, sp_tile) = fetch_and_decode(6, 14, 25);
        let state_borders = sp_tile
            .boundaries
            .iter()
            .filter(|b| b.kind == PolylineKind::StateBorder)
            .count();
        println!(
            "Southern Plains 6/14/25.pbf ({sp_bytes} bytes) decoded in {sp_elapsed:?}: state_borders={state_borders}, water_polys={}, roads={}, labels={}",
            sp_tile.water_polys.len(),
            sp_tile.roads.len(),
            sp_tile.labels.len(),
        );
        assert!(state_borders > 0, "expected state boundaries in 6/14/25");

        // 3. Central Oklahoma zoomed tile: 9/117/200.pbf (contains county borders + secondary roads)
        let (ok9_bytes, ok9_elapsed, ok9_tile) = fetch_and_decode(9, 117, 200);
        let county_borders = ok9_tile
            .boundaries
            .iter()
            .filter(|b| b.kind == PolylineKind::CountyBorder)
            .count();
        let secondary_roads = ok9_tile
            .roads
            .iter()
            .filter(|r| r.kind == PolylineKind::SecondaryRoad)
            .count();
        println!(
            "Central OK 9/117/200.pbf ({ok9_bytes} bytes) decoded in {ok9_elapsed:?}: county_borders={county_borders}, secondary_roads={secondary_roads}, water_polys={}, roads={}, labels={}",
            ok9_tile.water_polys.len(),
            ok9_tile.roads.len(),
            ok9_tile.labels.len(),
        );
        assert!(
            county_borders > 0,
            "expected Oklahoma county borders in 9/117/200"
        );
        assert!(
            secondary_roads > 0,
            "expected secondary/tertiary roads in 9/117/200"
        );
    }
}
