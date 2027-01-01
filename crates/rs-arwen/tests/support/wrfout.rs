//! NetCDF-3 WRF history fixture shared by decoder and workstation tests.

fn words(buf: &mut Vec<u8>, data: &[u32]) {
    for v in data {
        buf.extend(v.to_be_bytes());
    }
}

fn string(buf: &mut Vec<u8>, s: &str) {
    words(buf, &[s.len() as u32]);
    buf.extend(s.as_bytes());
    buf.resize(buf.len().next_multiple_of(4), 0);
}

pub const DATES: [&str; 3] = [
    "2026-05-01_23:59:58",
    "2026-05-02_00:00:01",
    "2026-05-02_03:04:05",
];
const MASS: &[u32] = &[0, 1, 2, 3];
const SURFACE: &[u32] = &[0, 2, 3];

fn sample(key: &str, idx: usize, time: usize) -> f32 {
    let i = idx as f32;
    let t = time as f32;
    match key {
        "HGT" => 300.0 + 50.0 * i,
        "XLAT" => 34.0 + (idx / 3) as f32 + t,
        "XLONG" => -99.0 + (idx % 3) as f32 - t,
        "P" => 1000.0 * t + 100.0 * i,
        "PB" => {
            if idx < 6 {
                100_000.0
            } else {
                80_000.0
            }
        }
        "T" => t + i,
        "QVAPOR" => (i - 1.0 + t) * 0.001,
        "PH" => 981.0 * (1.0 + (idx / 6) as f32 + t),
        "PHB" => 981.0 * (2.0 + (idx % 6) as f32 + [0.0, 1.0, 6.0][idx / 6]),
        "U" => 2.0 * i + 100.0 * t,
        "V" => 2.0 * i + 100.0 * t - 30.0,
        "W" => 2.0 * i + 100.0 * t - 10.0,
        "REFL_10CM" => 40.0 + i + t,
        "T2" => 290.0 + i + t,
        "Q2" => (7.0 + i + t) * 0.001,
        "PSFC" => 98_000.0 + i + t,
        "U10" => 7.0 + i + t,
        "V10" => -8.0 + i + t,
        "QRAIN" => [0.0, 0.001, 0.0, 0.0, 0.001, -0.001][idx % 6],
        "QGRAUP" => {
            if idx % 6 == 2 {
                0.001
            } else {
                0.0
            }
        }
        "QHAIL" => {
            if matches!(idx % 6, 3 | 4) {
                0.001
            } else {
                0.0
            }
        }
        _ => panic!("unexpected fixture variable {key}"),
    }
}

// Three frames, a static terrain field, odd-sized character and byte
// variables, and distinct face dimensions. Fixed Time uses variable-major
// storage, UNLIMITED Time interleaves variables in each record.
pub fn fixture(wide: bool, unlimited: bool, extras: &[&str]) -> Vec<u8> {
    let mut b = if wide {
        b"CDF\x02".to_vec()
    } else {
        b"CDF\x01".to_vec()
    };
    let dims = [
        ("Time", if unlimited { 0 } else { 3 }),
        ("bottom_top", 2),
        ("south_north", 2),
        ("west_east", 3),
        ("DateStrLen", 19),
        ("bottom_top_stag", 3),
        ("south_north_stag", 3),
        ("west_east_stag", 4),
    ];
    words(
        &mut b,
        &[if unlimited { 3 } else { 0 }, 10, dims.len() as u32],
    );
    for (key, size) in dims {
        string(&mut b, key);
        words(&mut b, &[size]);
    }
    words(&mut b, &[12, 2]);
    string(&mut b, "TITLE");
    words(&mut b, &[2, 3]);
    b.extend(b"WRF\0");
    string(&mut b, "DX");
    if wide {
        words(&mut b, &[6, 1]);
        b.extend(750.0_f64.to_be_bytes());
    } else {
        words(&mut b, &[5, 1, 750.0_f32.to_bits()]);
    }
    let mut fields: Vec<(&str, &[u32])> = vec![
        ("HGT", &[2, 3]),
        ("Times", &[0, 4]),
        ("unused", &[0, 2]),
        ("XLAT", SURFACE),
        ("XLONG", SURFACE),
        ("P", MASS),
        ("PB", MASS),
        ("T", MASS),
        ("QVAPOR", MASS),
        ("PH", &[0, 5, 2, 3]),
        ("PHB", &[0, 5, 2, 3]),
        ("U", &[0, 1, 2, 7]),
        ("V", &[0, 1, 6, 3]),
        ("W", &[0, 5, 2, 3]),
    ];
    for &key in extras {
        let ids = match key {
            "T2" | "Q2" | "PSFC" | "U10" | "V10" => SURFACE,
            _ => MASS,
        };
        fields.push((key, ids));
    }
    words(&mut b, &[11, fields.len() as u32]);
    let mut fixed = Vec::new();
    let mut records = [Vec::new(), Vec::new(), Vec::new()];
    let mut offsets = Vec::new();
    for (key, ids) in fields {
        string(&mut b, key);
        words(&mut b, &[ids.len() as u32]);
        words(&mut b, ids);
        words(&mut b, &[12, 1]);
        string(&mut b, "units");
        words(&mut b, &[2, 1]);
        b.extend(b"1\0\0\0");
        let timed = ids[0] == 0;
        let record = unlimited && timed;
        let n = ids
            .iter()
            .filter(|&&d| d != 0)
            .map(|&d| dims[d as usize].1)
            .product::<u32>();
        let (ty, width) = match key {
            "Times" => (2, 1),
            "unused" => (1, 1),
            "XLONG" => (6, 8),
            _ => (5, 4),
        };
        let frames = if timed { 3 } else { 1 };
        let count = if record { n } else { frames * n };
        words(&mut b, &[ty, (width * count).next_multiple_of(4)]);
        let offset = if record {
            fixed.len() + records[0].len()
        } else {
            fixed.len()
        };
        offsets.push((b.len(), offset));
        b.resize(b.len() + if wide { 8 } else { 4 }, 0);
        for time in 0..frames as usize {
            let out = if record {
                &mut records[time]
            } else {
                &mut fixed
            };
            match ty {
                1 => out.extend([1, 2]),
                2 => out.extend(DATES[time].as_bytes()),
                _ => {
                    for i in 0..n {
                        let v = sample(key, i as usize, time);
                        if ty == 6 {
                            out.extend(f64::from(v).to_be_bytes());
                        } else {
                            out.extend(v.to_be_bytes());
                        }
                    }
                }
            }
            if record || time + 1 == frames as usize {
                out.resize(out.len().next_multiple_of(4), 0);
            }
        }
    }
    for (pos, offset) in offsets {
        let begin = b.len() + offset;
        if wide {
            b[pos..pos + 8].copy_from_slice(&(begin as u64).to_be_bytes());
        } else {
            b[pos..pos + 4].copy_from_slice(&(begin as u32).to_be_bytes());
        }
    }
    b.extend(fixed);
    for record in records {
        b.extend(record);
    }
    b
}
