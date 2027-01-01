//! Lossless, native-resolution PNG and APNG exports. Supply tightly packed,
//! top-to-bottom RGBA8 pixels with straight (unpremultiplied) alpha.
//! Stored DEFLATE blocks favor speed over file size. File exports reuse a
//! single frame buffer, even for long, high-resolution nowcasts.
//! Each encoded frame must fit in one PNG data chunk (under 2 GiB).

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug)]
pub struct ExportFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
    /// Optional product/time caption, e.g. "KTLX REF 21:05 UTC".
    /// Leave empty for pixel-exact output. The lower-left HUD uses uppercase
    /// bitmap text, clipped to the available width. Frames below 9×11 omit it.
    pub label: &'a str,
}

pub fn default_export_dir() -> PathBuf {
    env::var_os("USERPROFILE")
        .filter(|home| !home.is_empty())
        .map_or_else(env::temp_dir, |home| PathBuf::from(home).join("Pictures"))
        .join("VibeRadarIO")
}

fn plain(width: u32, height: u32, rgba: &[u8]) -> ExportFrame<'_> {
    ExportFrame {
        width,
        height,
        rgba,
        label: "",
    }
}

/// Save uncaptioned pixels verbatim. For a labeled snapshot use [`ExportFrame::write_png`].
pub fn write_snapshot_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<usize, String> {
    plain(width, height, rgba).write_png(path)
}

impl ExportFrame<'_> {
    /// Save a snapshot including this frame's optional HUD.
    pub fn write_png(&self, path: &Path) -> Result<usize, String> {
        save(path, std::slice::from_ref(self), None)
    }
}

/// Loop the supplied full frames indefinitely. Delay is playback time,
/// independent of the radar timestamps or forecast interval.
pub fn write_nowcast_loop_apng(
    path: &Path,
    frames: &[ExportFrame<'_>],
    frame_delay_ms: u16,
) -> Result<usize, String> {
    save(path, frames, Some(frame_delay_ms))
}

// Validate every frame before opening a destination. Each frame occupies
// one data chunk, with a four-byte sequence prefix on subsequent frames.
fn validate(frames: &[ExportFrame<'_>]) -> Result<usize, String> {
    let first = frames.first().ok_or("export requires at least one frame")?;
    if frames.len() > (u32::MAX / 2 + 1) as usize {
        return Err("too many APNG sequence numbers".into());
    }
    let (w, h) = (u64::from(first.width), u64::from(first.height));
    if w == 0 || h == 0 || w > i32::MAX as u64 || h > i32::MAX as u64 {
        return Err("invalid PNG dimensions".into());
    }
    let stride = w * 4 + 1; // filter byte
    let row_size = stride + 5 * stride.div_ceil(u16::MAX as u64);
    let size = row_size.saturating_mul(h).saturating_add(6); // zlib header and Adler-32
    if size > i32::MAX as u64 - 4 {
        return Err("frame exceeds the PNG data chunk limit".into());
    }
    for (i, frame) in frames.iter().enumerate() {
        if (frame.width, frame.height) != (first.width, first.height) {
            return Err(format!("frame {i} dimensions differ from the first frame"));
        }
        if frame.rgba.len() as u64 != w * h * 4 {
            return Err(format!(
                "frame {i} requires {} RGBA bytes, got {}",
                w * h * 4,
                frame.rgba.len()
            ));
        }
    }
    // Bound includes signature, header, animation controls and end marker.
    Ok(size as usize + 128)
}

fn save(path: &Path, frames: &[ExportFrame<'_>], delay: Option<u16>) -> Result<usize, String> {
    encode(frames, delay, || {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        File::create(path)
    })
    .map_err(|e| format!("{}: {e}", path.display()))
}

// Defer opening the sink until validation and allocation succeed. Stream one
// encoded frame at a time so a long loop never needs a second full copy.
fn encode<W: Write>(
    frames: &[ExportFrame<'_>],
    delay: Option<u16>,
    open: impl FnOnce() -> std::io::Result<W>,
) -> Result<usize, String> {
    let capacity = validate(frames)?;
    capacity
        .checked_mul(frames.len())
        .ok_or("export too large")?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity).map_err(|e| e.to_string())?;
    let mut sink = open().map_err(|e| e.to_string())?;
    let mut written = 0;
    for i in 0..frames.len() {
        out.clear();
        append_frame(&mut out, frames, i, delay);
        sink.write_all(&out).map_err(|e| e.to_string())?;
        written += out.len();
    }
    Ok(written)
}

fn append_frame(out: &mut Vec<u8>, frames: &[ExportFrame<'_>], i: usize, delay: Option<u16>) {
    let frame = &frames[i];
    let dimensions = |buf: &mut Vec<u8>| {
        buf.extend(frame.width.to_be_bytes());
        buf.extend(frame.height.to_be_bytes());
    };
    if i == 0 {
        out.extend(b"\x89PNG\r\n\x1a\n");
        chunk(out, b"IHDR", |buf| {
            dimensions(buf);
            buf.extend([8, 6, 0, 0, 0]); // RGBA8, non-interlaced
        });
        if delay.is_some() {
            chunk(out, b"acTL", |buf| {
                buf.extend((frames.len() as u32).to_be_bytes());
                buf.extend([0; 4]); // infinite plays
            });
        }
    }
    // Only fcTL and fdAT consume sequence numbers. IDAT is also the poster.
    let seq = 2 * i as u32;
    if let Some(ms) = delay {
        chunk(out, b"fcTL", |buf| {
            buf.extend(seq.saturating_sub(1).to_be_bytes());
            dimensions(buf);
            buf.extend([0; 8]); // x, y
            buf.extend(ms.to_be_bytes());
            buf.extend(1000u16.to_be_bytes());
            buf.extend([0, 0]); // dispose NONE, blend SOURCE (replace alpha too)
        });
    }
    chunk(out, if i == 0 { b"IDAT" } else { b"fdAT" }, |buf| {
        if i != 0 {
            buf.extend(seq.to_be_bytes());
        }
        zlib(buf, frame);
    });
    if i + 1 == frames.len() {
        chunk(out, b"IEND", |_| {});
    }
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend([0; 4]);
    out.extend(kind);
    payload(out);
    let len = (out.len() - start - 8) as u32;
    out[start..start + 4].copy_from_slice(&len.to_be_bytes());
    let crc = crc32(&out[start + 4..]);
    out.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut bit = 0;
            while bit < 8 {
                c = (c >> 1) ^ if c & 1 == 1 { 0xedb8_8320 } else { 0 };
                bit += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc = (crc >> 8) ^ TABLE[(crc as u8 ^ byte) as usize];
    }
    !crc
}

fn zlib(out: &mut Vec<u8>, frame: &ExportFrame<'_>) {
    out.extend([0x78, 0x01]);
    let stride = frame.width as usize * 4;
    // Only the bottom strip needs mutable storage. The source is shared with
    // the renderer and may be reused for several animation frames.
    let footer_height = if frame.label.trim().is_empty() || frame.width < 9 || frame.height < 11 {
        0
    } else {
        badge_rows(frame.width, frame.height)
    };
    let (body, footer) = frame
        .rgba
        .split_at((frame.height - footer_height) as usize * stride);
    let mut footer = footer.to_vec();
    if footer_height != 0 {
        stamp_export_badge(&mut footer, frame.width, footer_height, frame.label);
    }
    let mut row = Vec::with_capacity(stride + 1);
    let (mut a, mut b) = (1u64, 0u64);
    let rows = body.chunks_exact(stride).chain(footer.chunks_exact(stride));
    for (y, pixels) in rows.enumerate() {
        row.clear();
        row.push(0); // PNG filter None
        row.extend_from_slice(pixels);
        let blocks = row.chunks(u16::MAX as usize);
        let count = blocks.len();
        for (i, block) in blocks.enumerate() {
            let last = y + 1 == frame.height as usize && i + 1 == count;
            let len = block.len() as u16;
            out.push(u8::from(last));
            out.extend(len.to_le_bytes());
            out.extend((!len).to_le_bytes());
            out.extend_from_slice(block);
            // At most 65535 bytes between reductions, safely within u64.
            for &byte in block {
                a += u64::from(byte);
                b += a;
            }
            a %= 65521;
            b %= 65521;
        }
    }
    out.extend((((b << 16) | a) as u32).to_be_bytes());
}

// Eleven rows of ink and padding, plus a four-row gutter where it fits.
// Keep the scale integral and consistent when working on a cropped footer.
fn badge_rows(width: u32, height: u32) -> u32 {
    if height < 15 {
        11
    } else {
        15 * (width / 640).min(height / 15).max(1)
    }
}

/// Composite a bottom-left metadata pill onto tightly packed, straight RGBA8.
/// Ignore malformed buffers and tiny previews. Clip at whole 5x7 glyphs.
pub fn stamp_export_badge(rgba: &mut [u8], width: u32, height: u32, label: &str) {
    let text = label.trim();
    let (w, h) = (width as usize, height as usize);
    if text.is_empty()
        || w < 9
        || h < 11
        || w.checked_mul(h).and_then(|n| n.checked_mul(4)) != Some(rgba.len())
    {
        return;
    }
    let rows = badge_rows(width, height) as usize;
    let scale = (rows / 15).max(1);
    let (inset, pad) = if w >= 23 * scale { (4, 5) } else { (0, 2) };
    let limit = (w / scale - 2 * (inset + pad) + 1) / 6;
    let chars = text.chars().take(limit).count();
    let pill_width = (6 * chars - 1 + 2 * pad) * scale;
    let top = h - rows;
    let stride = w * 4;
    for y in 0..11 * scale {
        let line = y / scale;
        let start = (top + y) * stride + inset * scale * 4;
        let row = &mut rgba[start..start + pill_width * 4];
        let cut = [3, 2, 1, 0, 0, 0, 0, 0, 1, 2, 3][line] * scale * 4;
        const OPACITY: u32 = 218;
        for pixel in row[cut..pill_width * 4 - cut].chunks_exact_mut(4) {
            // Source-over with straight alpha, including transparent map tiles.
            let dst = u32::from(pixel[3]) * (255 - OPACITY);
            let alpha = OPACITY * 255 + dst;
            for (channel, ink) in pixel[..3].iter_mut().zip([9u32, 13, 22]) {
                *channel =
                    ((ink * OPACITY * 255 + u32::from(*channel) * dst + alpha / 2) / alpha) as u8;
            }
            pixel[3] = ((alpha + 127) / 255) as u8;
        }
        if (2..9).contains(&line) {
            for (i, ch) in text.chars().take(chars).enumerate() {
                for (x, column) in glyph(ch).iter().enumerate() {
                    if column & (1 << (line - 2)) != 0 {
                        let start = (pad + i * 6 + x) * scale * 4;
                        row[start..start + scale * 4].fill(255);
                    }
                }
            }
        }
    }
}

// Five columns, low bit at the top.
fn glyph(ch: char) -> [u8; 5] {
    match ch.to_ascii_uppercase() {
        '0' => [62, 81, 73, 69, 62],
        '1' => [0, 66, 127, 64, 0],
        '2' => [66, 97, 81, 73, 70],
        '3' => [33, 65, 73, 77, 51],
        '4' => [24, 20, 18, 127, 16],
        '5' => [39, 69, 69, 69, 57],
        '6' => [60, 74, 73, 73, 48],
        '7' => [1, 113, 9, 5, 3],
        '8' => [54, 73, 73, 73, 54],
        '9' => [6, 73, 73, 41, 30],
        'A' => [126, 9, 9, 9, 126],
        'B' => [127, 73, 73, 73, 54],
        'C' => [62, 65, 65, 65, 34],
        'D' => [127, 65, 65, 34, 28],
        'E' => [127, 73, 73, 73, 65],
        'F' => [127, 9, 9, 9, 1],
        'G' => [62, 65, 73, 73, 122],
        'H' => [127, 8, 8, 8, 127],
        'I' => [0, 65, 127, 65, 0],
        'J' => [32, 64, 65, 63, 1],
        'K' => [127, 8, 20, 34, 65],
        'L' => [127, 64, 64, 64, 64],
        'M' => [127, 2, 12, 2, 127],
        'N' => [127, 4, 8, 16, 127],
        'O' => [62, 65, 65, 65, 62],
        'P' => [127, 9, 9, 9, 6],
        'Q' => [62, 65, 81, 33, 94],
        'R' => [127, 9, 25, 41, 70],
        'S' => [38, 73, 73, 73, 50],
        'T' => [1, 1, 127, 1, 1],
        'U' => [63, 64, 64, 64, 63],
        'V' => [31, 32, 64, 32, 31],
        'W' => [63, 64, 56, 64, 63],
        'X' => [99, 20, 8, 20, 99],
        'Y' => [3, 4, 120, 4, 3],
        'Z' => [97, 81, 73, 69, 67],
        ' ' => [0; 5],
        ':' => [0, 0, 54, 0, 0],
        '.' => [0, 96, 96, 0, 0],
        '/' => [32, 16, 8, 4, 2],
        '-' => [8; 5],
        '+' => [8, 8, 62, 8, 8],
        '_' => [64; 5],
        '|' => [0, 0, 127, 0, 0],
        '%' => [35, 19, 8, 100, 98],
        '°' => [6, 9, 9, 6, 0],
        _ => [2, 1, 81, 9, 6],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(frames: &[ExportFrame<'_>], delay: Option<u16>) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        let written = encode(frames, delay, || Ok(&mut bytes))?;
        assert_eq!(written, bytes.len());
        Ok(bytes)
    }

    fn be32(bytes: &[u8]) -> u32 {
        u32::from_be_bytes(bytes[..4].try_into().unwrap())
    }

    // Independent bit-at-a-time CRC, covering the type and payload of every chunk.
    fn chunks(mut bytes: &[u8]) -> Vec<(&[u8; 4], &[u8])> {
        bytes = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n").unwrap();
        let mut result = Vec::new();
        while !bytes.is_empty() {
            let end = 8 + be32(bytes) as usize;
            let mut crc = !0u32;
            for &byte in &bytes[4..end] {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
                }
            }
            assert_eq!(!crc, be32(&bytes[end..]));
            result.push((bytes[4..8].try_into().unwrap(), &bytes[8..end]));
            bytes = &bytes[end + 4..];
        }
        result
    }

    fn decode(mut stream: &[u8], width: usize, height: usize) -> Vec<u8> {
        stream = stream.strip_prefix(&[0x78, 0x01]).unwrap();
        let mut raw = Vec::new();
        loop {
            let flag = stream[0];
            assert!(flag <= 1, "expected a byte-aligned stored block");
            let len = u16::from_le_bytes([stream[1], stream[2]]);
            assert_eq!(!len, u16::from_le_bytes([stream[3], stream[4]]));
            let end = 5 + usize::from(len);
            raw.extend_from_slice(&stream[5..end]);
            stream = &stream[end..];
            if flag == 1 {
                break;
            }
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in &raw {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
        assert_eq!(stream, ((b << 16) | a).to_be_bytes());
        let stride = 1 + width * 4;
        assert_eq!(raw.len(), stride * height);
        raw.chunks_exact(stride)
            .flat_map(|row| row.strip_prefix(&[0]).unwrap())
            .copied()
            .collect()
    }

    #[test]
    fn snapshot_round_trips_straight_alpha_and_exact_header() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let pixels = [255, 0, 0, 0, 0, 1, 2, 3, 10, 20, 30, 128, 4, 5, 6, 255];
        let png = encoded(&[plain(2, 2, &pixels)], None).unwrap();
        let parts = chunks(&png);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].0, b"IHDR");
        assert_eq!(parts[0].1, [0, 0, 0, 2, 0, 0, 0, 2, 8, 6, 0, 0, 0]);
        assert_eq!(parts[1].0, b"IDAT");
        assert_eq!(decode(parts[1].1, 2, 2), pixels);
        assert_eq!(parts[2].0, b"IEND");
        assert!(parts[2].1.is_empty());
        assert!(png.ends_with(b"IEND\xae\x42\x60\x82"));
    }

    #[test]
    fn stored_block_boundary_inside_a_scanline() {
        let pixels: Vec<u8> = (0..=255).cycle().take(16384 * 4 * 2).collect();
        let png = encoded(&[plain(16384, 2, &pixels)], None).unwrap();
        assert_eq!(decode(chunks(&png)[1].1, 16384, 2), pixels);
    }

    #[test]
    fn animation_sequences_delays_and_full_frame_replacement() {
        let frames = [
            plain(1, 1, &[10, 20, 30, 255]),
            plain(1, 1, &[40, 50, 60, 0]),
            plain(1, 1, &[70, 80, 90, 127]),
        ];
        let bytes = encoded(&frames, Some(375)).unwrap();
        let parts = chunks(&bytes);
        let kinds: Vec<_> = parts.iter().map(|p| p.0).collect();
        assert_eq!(
            kinds,
            [
                b"IHDR", b"acTL", b"fcTL", b"IDAT", b"fcTL", b"fdAT", b"fcTL", b"fdAT", b"IEND"
            ]
        );
        assert_eq!(parts[1].1, [0, 0, 0, 3, 0, 0, 0, 0]);
        let mut sequence = 0;
        for (i, frame) in frames.iter().enumerate() {
            let control = parts[2 + 2 * i].1;
            assert_eq!(be32(control), sequence);
            sequence += 1;
            assert_eq!(be32(&control[4..]), frame.width);
            assert_eq!(be32(&control[8..]), frame.height);
            assert_eq!(&control[12..20], [0; 8]);
            assert_eq!(&control[20..], [1, 119, 3, 232, 0, 0]);
            let mut data = parts[3 + 2 * i].1;
            if i > 0 {
                assert_eq!(be32(data), sequence);
                sequence += 1;
                data = &data[4..];
            }
            assert_eq!(decode(data, 1, 1), frame.rgba);
        }
    }

    #[test]
    fn optional_hud_is_shared_by_snapshot_and_single_frame_loop() {
        let pixels = [42; 96 * 12 * 4];
        let mut frame = plain(96, 12, &pixels);
        let png = encoded(&[frame], None).unwrap();
        assert_eq!(decode(chunks(&png)[1].1, 96, 12), pixels);
        frame.label = "Ref 14:35Z";
        let png = encoded(&[frame], None).unwrap();
        let stamped = decode(chunks(&png)[1].1, 96, 12);
        assert_eq!(&stamped[..96 * 4], &pixels[..96 * 4]);
        assert!(stamped.chunks_exact(4).any(|p| p == [255; 4]));
        assert_eq!(&stamped[stamped.len() - 4..], [42; 4]);
        let apng = encoded(&[frame], Some(u16::MAX)).unwrap();
        let parts = chunks(&apng);
        assert_eq!(parts.len(), 5);
        assert_eq!(be32(parts[1].1), 1);
        assert_eq!(parts[3].0, b"IDAT");
        assert_eq!(decode(parts[3].1, 96, 12), stamped);
    }

    #[test]
    fn hud_doubles_pixels_at_720p_and_clips_to_whole_characters() {
        let mut pixels = vec![0; 1280 * 720 * 4];
        stamp_export_badge(&mut pixels, 1280, 720, "T");
        for y in [694, 695] {
            let row = &pixels[y * 1280 * 4..];
            assert_eq!(&row[16 * 4..18 * 4], [9, 13, 22, 218].repeat(2));
            assert_eq!(&row[18 * 4..28 * 4], [255; 40]);
            assert_eq!(&row[38 * 4..39 * 4], [0; 4]);
        }
        let mut narrow = [0; 10 * 11 * 4];
        stamp_export_badge(&mut narrow, 10, 11, "T+05");
        let row = &narrow[2 * 40..3 * 40];
        assert_eq!(&row[2 * 4..7 * 4], [255; 20]);
        assert_eq!(&row[9 * 4..], [0; 4]);
    }

    #[test]
    fn badge_blends_straight_alpha_and_ignores_invalid_input() {
        let mut pixels = [255; 9 * 11 * 4];
        for (w, h, label) in [
            (9, 11, "  "),
            (8, 11, "A"),
            (9, 12, "A"),
            (u32::MAX, u32::MAX, "A"),
        ] {
            stamp_export_badge(&mut pixels, w, h, label);
            assert_eq!(pixels, [255; 9 * 11 * 4]);
        }
        stamp_export_badge(&mut pixels, 9, 11, "A");
        assert_eq!(&pixels[..4], [255; 4]); // rounded corner
        assert_eq!(&pixels[16..20], [45, 48, 56, 255]);
    }

    #[test]
    fn rejects_invalid_dimensions_lengths_and_mismatched_frames() {
        for (w, h) in [(0, 1), (1, 0), (u32::MAX, u32::MAX), (1 << 30, 1 << 30)] {
            assert!(encoded(&[plain(w, h, &[])], None).is_err());
        }
        assert!(encoded(&[plain(1, 1, &[0; 3])], None).is_err());
        assert!(encoded(&[plain(1, 1, &[0; 5])], None).is_err());
        assert!(encoded(&[], Some(100)).is_err());
        let first = plain(1, 2, &[0; 8]);
        for bad in [plain(2, 1, &[0; 8]), plain(1, 2, &[])] {
            assert!(encoded(&[first, bad], Some(100)).is_err());
        }
    }

    fn export_test_dir() -> PathBuf {
        env::temp_dir().join(format!(
            "viberadar-export-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "full 4K round trip runs in release mode")]
    fn branded_4k_png_and_apng_round_trip() {
        use std::time::Instant;

        const W: u32 = 3840;
        const H: u32 = 2160;
        let mut pixels = vec![0; (W * H * 4) as usize];
        for (i, pixel) in pixels.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % W as usize, i / W as usize);
            pixel.copy_from_slice(&[x as u8, y as u8, (x ^ y) as u8, (x + y) as u8]);
        }
        let mut next = pixels.clone();
        next.reverse();
        let mut snapshot = plain(W, H, &pixels);
        snapshot.label = "VIBERADARIO | KTLX | REF 0.5 DEG | 2026-12-31 21:05Z";
        let mut frames = [plain(W, H, &pixels), plain(W, H, &next)];
        frames[0].label = "VIBERADARIO | KTLX | REF | 21:05Z | F01/02";
        frames[1].label = "VIBERADARIO | KTLX | REF | 21:10Z | F02/02";

        // Compare the encoder's cropped footer with a full-image stamp.
        let verify = |data: &[u8], frame: ExportFrame<'_>| {
            let decoded = decode(data, W as usize, H as usize);
            let mut expected = frame.rgba.to_vec();
            stamp_export_badge(&mut expected, W, H, frame.label);
            assert!(decoded == expected, "pixel mismatch for {}", frame.label);

            // The leading V starts at (54, 2082), with 6x6 pixels per glyph cell.
            let v = [
                0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
            ];
            for y in 0..42 {
                for x in 0..30 {
                    let offset = ((2082 + y) * W as usize + 54 + x) * 4;
                    let white = decoded[offset..offset + 4] == [255; 4];
                    assert_eq!(white, v[y / 6] & (1 << (x / 6)) != 0);
                }
            }
        };

        let dir = export_test_dir().with_extension("4k");
        let png = dir.join("snapshot.png");
        let apng = dir.join("loop.apng");
        let start = Instant::now();
        let size = snapshot.write_png(&png).unwrap();
        println!("4K PNG: {size} bytes in {:?}", start.elapsed());
        let bytes = fs::read(&png).unwrap();
        assert_eq!(bytes.len(), size);
        let parts = chunks(&bytes);
        assert_eq!(be32(parts[0].1), W);
        assert_eq!(be32(&parts[0].1[4..]), H);
        verify(parts[1].1, snapshot);
        drop(bytes);
        fs::remove_file(png).unwrap();

        let start = Instant::now();
        let size = write_nowcast_loop_apng(&apng, &frames, 200).unwrap();
        println!("4K APNG (2 frames): {size} bytes in {:?}", start.elapsed());
        let bytes = fs::read(&apng).unwrap();
        assert_eq!(bytes.len(), size);
        let parts = chunks(&bytes);
        assert_eq!(be32(parts[0].1), W);
        assert_eq!(be32(&parts[0].1[4..]), H);
        assert_eq!(be32(parts[1].1), 2);
        assert_eq!(parts[3].0, b"IDAT");
        assert_eq!(parts[5].0, b"fdAT");
        verify(parts[3].1, frames[0]);
        verify(&parts[5].1[4..], frames[1]);
        fs::remove_file(apng).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn file_exports_match_memory_and_invalid_input_preserves_existing_file() {
        let dir = export_test_dir();
        let path = dir.join("radar.png");
        let pixels = [0; 160 * 48 * 4];
        let raw = plain(160, 48, &pixels);
        let frames = [
            ExportFrame {
                label: "KTLX REF 21:05 UTC",
                ..raw
            },
            ExportFrame {
                label: "KTLX REF 21:10 UTC",
                ..raw
            },
            raw,
        ];
        let png = encoded(&[raw], None).unwrap();
        assert_eq!(
            write_snapshot_png(&path, raw.width, raw.height, raw.rgba).unwrap(),
            png.len()
        );
        assert_eq!(fs::read(&path).unwrap(), png);
        frames[0].write_png(&path).unwrap();
        let snapshot = fs::read(&path).unwrap();
        assert_eq!(snapshot, encoded(&frames[..1], None).unwrap());
        let stamped = decode(chunks(&snapshot)[1].1, 160, 48);
        assert_eq!(&stamped[..33 * 160 * 4], &pixels[..33 * 160 * 4]);
        assert!(stamped.chunks_exact(4).any(|p| p == [9, 13, 22, 218]));
        assert!(stamped.chunks_exact(4).any(|p| p == [255; 4]));

        let apng = encoded(&frames, Some(200)).unwrap();
        assert_eq!(
            write_nowcast_loop_apng(&path, &frames, 200).unwrap(),
            apng.len()
        );
        let parts = chunks(&apng);
        assert_eq!(decode(parts[3].1, 160, 48), stamped);
        let second = decode(&parts[5].1[4..], 160, 48);
        assert_ne!(second, stamped);
        assert!(second.chunks_exact(4).any(|p| p == [255; 4]));
        assert_eq!(decode(&parts[7].1[4..], 160, 48), pixels);
        assert!(write_nowcast_loop_apng(&path, &[frames[0], plain(1, 1, &[])], 200).is_err());
        assert_eq!(fs::read(&path).unwrap(), apng);
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
