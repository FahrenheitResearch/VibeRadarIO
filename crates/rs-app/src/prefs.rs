//! Per-user UI preferences, published by replacing the complete JSON file.

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const DEFAULT_SITE_ID: &str = "KTLX";
// A normal file is a few hundred bytes. Bound allocations even for a corrupt file.
const MAX_PREFS_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct UserPrefs {
    pub last_site_id: String,
    pub onboarding_dismissed: bool,
    pub show_cursor_probe: bool,
    pub show_storm_cones: bool,
    pub show_boundaries: bool,
    pub show_dualpol_badges: bool,
    pub use_cuda: bool,
}

impl Default for UserPrefs {
    fn default() -> Self {
        Self {
            last_site_id: DEFAULT_SITE_ID.to_owned(),
            onboarding_dismissed: false,
            show_cursor_probe: true,
            show_storm_cones: true,
            show_boundaries: true,
            show_dualpol_badges: true,
            use_cuda: true,
        }
    }
}

impl UserPrefs {
    fn sanitized(mut self) -> Self {
        // International sites have provider-specific IDs with significant casing.
        self.last_site_id = rs_ingest::find_site(&self.last_site_id)
            .map_or(DEFAULT_SITE_ID, |site| site.id.as_str())
            .to_owned();
        self
    }
}

pub fn prefs_path() -> PathBuf {
    let absolute_dir = |key| {
        env::var_os(key)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    #[cfg(windows)]
    let root = absolute_dir("LOCALAPPDATA");
    #[cfg(not(windows))]
    let root = absolute_dir("XDG_CONFIG_HOME")
        .or_else(|| absolute_dir("HOME").map(|home| home.join(".config")));

    root.unwrap_or_else(env::temp_dir)
        .join("VibeRadarIO")
        .join("prefs.json")
}

pub fn load_prefs() -> UserPrefs {
    load_prefs_from(&prefs_path())
}

pub fn load_prefs_from(path: &Path) -> UserPrefs {
    read_prefs_bytes(path)
        .ok()
        .and_then(|bytes| parse_prefs(&bytes))
        .map(UserPrefs::sanitized)
        .unwrap_or_default()
}

fn parse_prefs(bytes: &[u8]) -> Option<UserPrefs> {
    // Serde also accepts structs as positional arrays, which are unsafe
    // across schema changes. Only named JSON fields are preferences.
    if !bytes.trim_ascii_start().starts_with(b"{") {
        return None;
    }
    serde_json::from_slice(bytes).ok()
}

fn read_prefs_bytes(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_PREFS_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    check_prefs_size(&bytes)?;
    Ok(bytes)
}

fn check_prefs_size(bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_PREFS_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "preferences file too large",
        ));
    }
    Ok(())
}

pub fn save_prefs(prefs: &UserPrefs) -> Result<(), String> {
    save_prefs_to(&prefs_path(), prefs)
}

pub fn save_prefs_to(path: &Path, prefs: &UserPrefs) -> Result<(), String> {
    save_merged_prefs(path, prefs)
        .map_err(|err| format!("Could not save preferences to {}: {err}", path.display()))
}

fn save_merged_prefs(path: &Path, prefs: &UserPrefs) -> io::Result<()> {
    // The UI constructs a fresh UserPrefs on every change. Preserve fields
    // from newer versions on disk, and never mistake a read failure for {}.
    let mut fields = match retry_sharing_conflicts(path, || read_prefs_bytes(path)) {
        Ok(bytes) => match serde_json::from_slice::<serde_json::Map<_, _>>(&bytes) {
            Ok(fields) => fields,
            // Loading can skip a future value too deeply nested to reserialize.
            // Refuse to discard it, but allow genuinely corrupt files to recover.
            Err(err) if parse_prefs(&bytes).is_some() => return Err(err.into()),
            Err(_) => serde_json::Map::new(),
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => serde_json::Map::new(),
        Err(err) => return Err(err),
    };
    if let serde_json::Value::Object(current) = serde_json::to_value(prefs.clone().sanitized())? {
        fields.extend(current);
    }
    let bytes = serde_json::to_vec_pretty(&fields)?;
    check_prefs_size(&bytes)?;
    write_atomic(path, &bytes)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut tmp = path.with_added_extension("tmp");
    let mut file = match File::create_new(&tmp) {
        // A previous crash or another writer may have left the usual name occupied.
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            tmp = tmp.with_added_extension(format!("{}.{n}", std::process::id()));
            File::create_new(&tmp)?
        }
        result => result?,
    };

    let written = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    // Windows rename requests replacement. Never delete the previous file first.
    let result = written.and_then(|_| retry_sharing_conflicts(path, || fs::rename(&tmp, path)));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn retry_sharing_conflicts<T>(
    _path: &Path,
    operation: impl Fn() -> io::Result<T>,
) -> io::Result<T> {
    #[cfg(windows)]
    for delay_ms in [5, 15, 30] {
        match operation() {
            Err(err) if matches!(err.raw_os_error(), Some(5 | 32 | 33)) && _path.is_file() => {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            result => return result,
        }
    }
    operation()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!("VibeRadarIO-prefs-{}-{n}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn round_trip_creates_parent_directories() {
        let dir = TestDir::new();
        let path = dir.0.join("nested/prefs.json");
        let prefs = UserPrefs {
            last_site_id: "KFWS".into(),
            onboarding_dismissed: true,
            show_cursor_probe: false,
            show_storm_cones: false,
            show_boundaries: false,
            show_dualpol_badges: false,
            use_cuda: false,
        };
        save_prefs_to(&path, &prefs).unwrap();
        assert_eq!(load_prefs_from(&path), prefs);
    }

    #[test]
    fn international_site_keeps_its_catalog_id() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let site = rs_ingest::all_radar_sites()
            .iter()
            .find(|site| site.id.starts_with("intl:"))
            .unwrap();
        let prefs = UserPrefs {
            last_site_id: site.id.clone(),
            ..UserPrefs::default()
        };
        save_prefs_to(&path, &prefs).unwrap();
        assert_eq!(load_prefs_from(&path), prefs);
    }

    #[test]
    fn missing_unreadable_and_corrupt_files_use_defaults() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        assert_eq!(load_prefs_from(&path), UserPrefs::default());
        assert_eq!(load_prefs_from(&dir.0), UserPrefs::default());
        for data in [
            "",
            "   \r\n",
            "invalid",
            r#"{"use_cuda":false"#,
            r#"{"use_cuda":1}"#,
            r#"{"use_cuda":false} trailing"#,
            r#"{"use_cuda":false,"use_cuda":true}"#,
            r#"["KFWS",true,false,false,false,false,false]"#,
        ] {
            fs::write(&path, data).unwrap();
            assert_eq!(load_prefs_from(&path), UserPrefs::default());
        }
        fs::write(&path, b"{\"last_site_id\":\"\xff\"}").unwrap();
        assert_eq!(load_prefs_from(&path), UserPrefs::default());
        let prefs = UserPrefs {
            use_cuda: false,
            ..UserPrefs::default()
        };
        save_prefs_to(&path, &prefs).unwrap();
        assert_eq!(load_prefs_from(&path), prefs);
    }

    #[test]
    fn oversized_file_is_neither_partially_loaded_nor_overwritten() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let mut data = br#"{"use_cuda":false}"#.to_vec();
        data.resize(MAX_PREFS_BYTES + 1, b' ');
        fs::write(&path, &data).unwrap();
        assert_eq!(load_prefs_from(&path), UserPrefs::default());
        assert!(save_prefs_to(&path, &UserPrefs::default()).is_err());
        assert_eq!(fs::read(&path).unwrap(), data);
    }

    #[test]
    fn deeply_nested_future_value_is_not_silently_discarded() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let nested = format!("{}0{}", "[".repeat(256), "]".repeat(256));
        let data = format!(r#"{{"use_cuda":false,"future":{nested}}}"#);
        fs::write(&path, &data).unwrap();
        assert!(!load_prefs_from(&path).use_cuda);
        assert!(save_prefs_to(&path, &UserPrefs::default()).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), data);
    }

    #[test]
    fn newer_fields_survive_changes_to_known_preferences() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let future = serde_json::json!({"layers": [true, null, "radar"], "zoom": 5});
        let data = serde_json::json!({"future": future, "use_cuda": false});
        fs::write(&path, data.to_string()).unwrap();
        let mut prefs = load_prefs_from(&path);
        assert!(!prefs.use_cuda);
        prefs.use_cuda = true;
        save_prefs_to(&path, &prefs).unwrap();
        assert_eq!(load_prefs_from(&path), prefs);
        let saved: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["future"], future);
    }

    #[test]
    fn legacy_json_keeps_saved_values_and_defaults_missing_fields() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        fs::write(
            &path,
            r#"{"last_site_id":" kfws ","show_boundaries":false}"#,
        )
        .unwrap();
        assert_eq!(
            load_prefs_from(&path),
            UserPrefs {
                last_site_id: "KFWS".into(),
                show_boundaries: false,
                ..UserPrefs::default()
            }
        );
    }

    #[test]
    fn invalid_site_resets_only_the_site() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        for id in ["", "   ", "../bad", "ZZZZ"] {
            fs::write(
                &path,
                format!(r#"{{"last_site_id":"{id}","use_cuda":false}}"#),
            )
            .unwrap();
            let prefs = load_prefs_from(&path);
            assert_eq!(prefs.last_site_id, "KTLX");
            assert!(!prefs.use_cuda);
        }
    }

    #[test]
    fn overwrite_replaces_the_file_and_keeps_open_readers_consistent() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let original = UserPrefs::default();
        save_prefs_to(&path, &original).unwrap();
        let reader = File::open(&path).unwrap();
        let updated = UserPrefs {
            onboarding_dismissed: true,
            ..original.clone()
        };
        save_prefs_to(&path, &updated).unwrap();
        assert_eq!(
            serde_json::from_reader::<_, UserPrefs>(reader).unwrap(),
            original
        );
        assert_eq!(load_prefs_from(&path), updated);
        assert!(!dir.0.join("prefs.json.tmp").exists());
    }

    #[test]
    fn occupied_temp_file_is_never_truncated() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let tmp = dir.0.join("prefs.json.tmp");
        fs::write(&tmp, b"unfinished").unwrap();
        let prefs = UserPrefs {
            use_cuda: false,
            ..UserPrefs::default()
        };
        save_prefs_to(&path, &prefs).unwrap();
        assert_eq!(load_prefs_from(&path), prefs);
        assert_eq!(fs::read(tmp).unwrap(), b"unfinished");
    }

    #[test]
    #[cfg(windows)]
    fn locked_destination_keeps_the_previous_preferences() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let original = UserPrefs {
            use_cuda: false,
            ..UserPrefs::default()
        };
        save_prefs_to(&path, &original).unwrap();
        let lock = File::options()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        assert_eq!(load_prefs_from(&path), UserPrefs::default());
        assert!(save_prefs_to(&path, &UserPrefs::default()).is_err());
        drop(lock);
        assert_eq!(load_prefs_from(&path), original);
        assert!(!dir.0.join("prefs.json.tmp").exists());
    }

    #[test]
    #[cfg(windows)]
    fn reader_without_delete_sharing_blocks_only_replacement() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        let original = br#"{"use_cuda":false}"#;
        fs::write(&path, original).unwrap();
        let reader = File::options()
            .read(true)
            .share_mode(1) // FILE_SHARE_READ
            .open(&path)
            .unwrap();
        assert!(!load_prefs_from(&path).use_cuda);
        assert!(save_prefs_to(&path, &UserPrefs::default()).is_err());
        assert_eq!(fs::read(&path).unwrap(), original);
        assert!(!dir.0.join("prefs.json.tmp").exists());
        drop(reader);
        save_prefs_to(&path, &UserPrefs::default()).unwrap();
        assert!(load_prefs_from(&path).use_cuda);
    }

    #[test]
    fn failed_replace_cleans_up_its_temp_file() {
        let dir = TestDir::new();
        let path = dir.0.join("prefs.json");
        fs::create_dir(&path).unwrap();
        assert!(save_prefs_to(&path, &UserPrefs::default()).is_err());
        assert!(write_atomic(&path, b"{}").is_err());
        assert!(path.is_dir());
        assert!(!dir.0.join("prefs.json.tmp").exists());
    }
}
