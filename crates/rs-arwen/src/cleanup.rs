//! Best-effort cleanup of generated ArWen model data. All sizes are logical file
//! lengths. A locked file is left for the next sweep and earns no reclaimed bytes.
//! Callers must serialize changes to the run tree with cleanup. Path validation
//! and deletion are separate filesystem operations.

use std::path::{Component, Path, PathBuf};
use std::{env, fs};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupPolicy {
    /// Delete each `wrfout_d0*` file once decoded into RAM/VRAM.
    pub delete_wrfout_after_ingest: bool,
    /// Remove finished/stopped `run-*` directories automatically.
    pub remove_finished_run_dirs: bool,
    /// Number of recently modified IC/BC bundles to keep in `arwen-prepared`.
    pub max_prepared_bundles: usize,
    /// Raw HRRR/ERA5 download budget in MiB for `arwen-data`.
    pub max_raw_cache_mb: u64,
}

impl Default for CleanupPolicy {
    fn default() -> Self {
        Self {
            delete_wrfout_after_ingest: true,
            remove_finished_run_dirs: true,
            max_prepared_bundles: 1,
            max_raw_cache_mb: 1536,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub files_removed: usize,
    pub dirs_removed: usize,
    pub bytes_reclaimed: u64,
}

impl CleanupReport {
    pub fn reclaimed_mb(&self) -> f32 {
        self.bytes_reclaimed as f32 / (1024.0 * 1024.0)
    }

    pub fn merge(&mut self, other: Self) {
        self.files_removed += other.files_removed;
        self.dirs_removed += other.dirs_removed;
        self.bytes_reclaimed = self.bytes_reclaimed.saturating_add(other.bytes_reclaimed);
    }
}

const TEMP_PREFIX: &str = "viberadario-arwen-";

fn is_link(meta: &fs::Metadata) -> bool {
    // Junctions and other Windows reparse points can redirect a whole subtree.
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

fn named(path: &Path, name: &str) -> bool {
    path.file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case(name))
}

fn prefixed(path: &Path, prefix: &str) -> bool {
    path.file_name()
        .is_some_and(|n| n.as_encoded_bytes().starts_with(prefix.as_bytes()))
}

fn user_file(path: &Path) -> bool {
    named(path, "prefs.json") || named(path, "crash.log")
}

// A prefix alone also matches sidecars and unrelated names such as wrfout_d0notes.
fn model_file(path: &Path, prefix: &str) -> bool {
    let Some(rest) = path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix(prefix))
    else {
        return false;
    };
    matches!(
        rest.as_bytes(),
        [b'1'..=b'9'] | [b'1'..=b'9', b'_' | b'.', ..]
    ) && rest.split_once('.').is_none_or(|(_, ext)| {
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "nc" | "nc4" | "h5" | "hdf5"
        )
    })
}

// Check the original components too. Canonicalizing alone could turn a link
// under the cache into an apparently legitimate target elsewhere.
fn checked_path(path: &Path) -> Option<PathBuf> {
    if path.components().any(|c| c == Component::ParentDir) {
        return None;
    }
    canonical_without_links(path)
}

fn canonical_without_links(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let absolute = std::path::absolute(path).ok()?;
    // Inspect parents first, before looking up anything through a redirect.
    let ancestors: Vec<_> = absolute.ancestors().collect();
    for part in ancestors.into_iter().rev() {
        if is_link(&fs::symlink_metadata(part).ok()?) {
            return None;
        }
    }
    absolute.canonicalize().ok()
}

struct Guard {
    home: Option<PathBuf>,
    temp: PathBuf,
    active: Option<PathBuf>,
}

impl Guard {
    fn new(temp: &Path, active: Option<&Path>) -> Option<Self> {
        // A link to the live run could itself be inside a stale tree. Protecting
        // only its resolved target would still allow the sweep to unlink it.
        let active = match active {
            Some(path) => Some(canonical_without_links(path).filter(|p| p.is_dir())?),
            None => None,
        };
        let home = env::home_dir().map(fs::canonicalize).transpose().ok()?;
        let temp = temp.canonicalize().ok()?;
        temp.parent()?;
        Some(Self { home, temp, active })
    }

    // Only called on canonical paths or direct children of canonical directories.
    fn permits(&self, path: &Path) -> bool {
        path.parent().is_some()
            && !self.temp.starts_with(path)
            && !self
                .home
                .as_ref()
                .is_some_and(|home| home.starts_with(path))
            && !self
                .active
                .as_ref()
                .is_some_and(|active| active.starts_with(path) || path.starts_with(active))
    }

    fn in_workspace(&self, path: &Path) -> bool {
        let mut marked = path.starts_with(&self.temp);
        for ancestor in path.ancestors() {
            // Prepared bundles can themselves contain stamped run-* directories.
            if named(ancestor, "arwen-prepared") || named(ancestor, "arwen-data") {
                return false;
            }
            marked |= named(ancestor, "arwen")
                || named(ancestor, "viberadario")
                || named(ancestor, "recast-scope");
        }
        marked && self.permits(path)
    }
}

fn children(dir: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
}

// A parent may have been replaced by a junction since it was enumerated.
// All destructive walks start at a canonical path.
fn unchanged_parent(path: &Path) -> bool {
    path.parent().is_some_and(|parent| {
        parent
            .canonicalize()
            .is_ok_and(|resolved| resolved == parent)
    })
}

fn remove_output(path: &Path) -> CleanupReport {
    let mut report = CleanupReport::default();
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.is_file()
        && !is_link(&meta)
        && unchanged_parent(path)
        && fs::remove_file(path).is_ok()
    {
        report.files_removed = 1;
        report.bytes_reclaimed = meta.len();
    }
    report
}

// Postorder deletion is deliberately per-entry. A sharing violation on one
// Windows file must not stop sibling cleanup or inflate the reported savings.
// An explicit stack also bounds call stack use for deeply nested model output.
fn walk(root: &Path, remove: bool) -> CleanupReport {
    let mut report = CleanupReport::default();
    let mut pending = vec![(root.to_owned(), false)];
    while let Some((path, visited)) = pending.pop() {
        if remove && (user_file(&path) || !unchanged_parent(&path)) {
            continue;
        }
        if visited {
            if fs::remove_dir(&path).is_ok() {
                report.dirs_removed += 1;
            }
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_link(&meta) {
            // Never traverse links. Only unlink entries inside an approved tree.
            if remove && path != root {
                #[cfg(windows)]
                {
                    use std::os::windows::fs::MetadataExt;
                    if meta.file_attributes() & 0x10 != 0 {
                        let _ = fs::remove_dir(&path);
                        continue;
                    }
                }
                let _ = fs::remove_file(&path);
            }
        } else if meta.is_dir() {
            if remove {
                pending.push((path.clone(), true));
            }
            pending.extend(children(&path).map(|child| (child, false)));
        } else if meta.is_file() && (!remove || fs::remove_file(&path).is_ok()) {
            report.files_removed += 1;
            report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(meta.len());
        }
    }
    report
}

/// Sum regular file lengths, skipping links and missing or unreadable entries.
pub fn disk_usage_bytes(path: &Path) -> u64 {
    walk(path, false).bytes_reclaimed
}

/// Call after successful ingest when the policy allows it. Hunt still needs
/// its parent output on disk while it is spawning child nests.
pub fn prune_ingested_wrfout(path: &Path, keep_for_hunt: bool) -> u64 {
    if keep_for_hunt {
        return 0;
    }
    let Some(path) = checked_path(path) else {
        return 0;
    };
    let Some(guard) = Guard::new(&env::temp_dir(), None) else {
        return 0;
    };
    let in_run = path
        .ancestors()
        .skip(1)
        .any(|p| prefixed(p, "run-") || prefixed(p, TEMP_PREFIX));
    let history =
        model_file(&path, "wrfout_d0") && (in_run || path.ancestors().any(|p| named(p, "arwen")));
    let temporary_input = in_run && model_file(&path, "wrfinput_d0");
    if (history || temporary_input) && guard.in_workspace(&path) {
        return remove_output(&path).bytes_reclaimed;
    }
    0
}

/// Purge one finished run. Never purge the enclosing cache or a bundle store.
pub fn purge_run_dir(run_dir: &Path) -> CleanupReport {
    let Some(path) = checked_path(run_dir) else {
        return CleanupReport::default();
    };
    let Some(guard) = Guard::new(&env::temp_dir(), None) else {
        return CleanupReport::default();
    };
    if !guard.in_workspace(&path) || !path.is_dir() {
        return CleanupReport::default();
    }
    let temp_run = path.parent() == Some(&guard.temp) && prefixed(&path, TEMP_PREFIX);
    // Standalone launches can use a custom directory name. Require evidence
    // of a generated run before accepting a nonstandard child of arwen/.
    let standalone = path.parent().is_some_and(|p| named(p, "arwen"))
        && ["arwen_hrrr_meso_runner.py", "arwen_viberadar.json"]
            .iter()
            .any(|name| {
                fs::symlink_metadata(path.join(name))
                    .is_ok_and(|meta| meta.is_file() && !is_link(&meta))
            });
    if prefixed(&path, "run-") || temp_run || standalone {
        return walk(&path, true);
    }
    CleanupReport::default()
}

/// Sweep finished runs, loose model output and the two sibling caches.
pub fn sweep_stale_arwen_runs(
    cache_root: &Path,
    active_run_dir: Option<&Path>,
    policy: &CleanupPolicy,
) -> CleanupReport {
    sweep(cache_root, active_run_dir, policy, &env::temp_dir())
}

fn sweep(
    cache_root: &Path,
    active: Option<&Path>,
    policy: &CleanupPolicy,
    temp: &Path,
) -> CleanupReport {
    let mut report = CleanupReport::default();
    let Some(guard) = Guard::new(temp, active) else {
        return report;
    };
    let Some(root) = checked_path(cache_root) else {
        return report;
    };
    let Some(parent) = root.parent() else {
        return report;
    };
    if !root.is_dir() || guard.home.as_ref() == Some(&root) {
        return report;
    }
    let (base, runs) = if named(&root, "arwen") {
        (parent, root.clone())
    } else {
        (root.as_path(), root.join("arwen"))
    };

    if let Some(dir) = checked_path(&runs) {
        for path in children(&dir) {
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if is_link(&meta) || !guard.permits(&path) {
                continue;
            }
            let stale_run =
                meta.is_dir() && policy.remove_finished_run_dirs && prefixed(&path, "run-");
            let loose = meta.is_file()
                && ["wrfout_d0", "wrfrst_d0", "wrfbdy_d0"]
                    .iter()
                    .any(|p| model_file(&path, p));
            if stale_run {
                report.merge(walk(&path, true));
            } else if loose {
                report.merge(remove_output(&path));
            }
        }
    }
    if policy.remove_finished_run_dirs && checked_path(temp).as_ref() == Some(&guard.temp) {
        for path in children(&guard.temp) {
            if prefixed(&path, TEMP_PREFIX)
                && guard.permits(&path)
                && fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir() && !is_link(&m))
            {
                report.merge(walk(&path, true));
            }
        }
    }

    let prepared = oldest_first(&base.join("arwen-prepared"));
    let excess = prepared.len().saturating_sub(policy.max_prepared_bundles);
    for path in prepared.iter().take(excess) {
        if guard.permits(path) {
            report.merge(walk(path, true));
        }
    }

    let raw = oldest_first(&base.join("arwen-data"));
    let mut total = raw
        .iter()
        .fold(0u64, |sum, path| sum.saturating_add(disk_usage_bytes(path)));
    let limit = policy.max_raw_cache_mb.saturating_mul(1024 * 1024);
    for path in raw {
        if total <= limit {
            break;
        }
        if guard.permits(&path) {
            let removed = walk(&path, true);
            total = total.saturating_sub(removed.bytes_reclaimed);
            report.merge(removed);
        }
    }
    report
}

// Treat a top-level directory as one cache entry, preserving bundle integrity.
// Modification times are portable even where access-time updates are disabled.
fn oldest_first(dir: &Path) -> Vec<PathBuf> {
    let Some(dir) = checked_path(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<_> = children(&dir)
        .filter_map(|path| {
            let meta = fs::symlink_metadata(&path).ok()?;
            if user_file(&path) || is_link(&meta) || !(meta.is_file() || meta.is_dir()) {
                return None;
            }
            Some((meta.modified().ok()?, path))
        })
        .collect();
    entries.sort_unstable();
    entries.into_iter().map(|(_, path)| path).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, UNIX_EPOCH};

    struct Sandbox(PathBuf);

    impl Sandbox {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            // Keep ordinary Windows paths so joining ".." exercises validation
            // instead of being normalized away by verbatim PathBuf::push.
            let temp = env::temp_dir();
            #[cfg(not(windows))]
            let temp = temp.canonicalize().unwrap();
            let path = temp.join(format!(
                "cleanup-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn file(&self, relative: &str, len: u64) -> PathBuf {
            let path = self.0.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::File::create(&path).unwrap().set_len(len).unwrap();
            path
        }

        // Never enumerate the machine's real temporary runs in a unit test.
        fn sweep(
            &self,
            root: &Path,
            active: Option<&Path>,
            policy: &CleanupPolicy,
        ) -> CleanupReport {
            sweep(root, active, policy, &self.0)
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn backdate(path: &Path, seconds: u64) {
        fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(1_600_000_000 + seconds))
            .unwrap();
    }

    #[test]
    fn ingest_preserves_hunt_and_unrelated_files() {
        let tmp = Sandbox::new();
        let path = tmp.file("arwen/run-123/wrfout_d01_2026-01-01", 1234);
        assert_eq!(prune_ingested_wrfout(&path, true), 0);
        assert_eq!(disk_usage_bytes(&path), 1234);
        assert_eq!(prune_ingested_wrfout(&path, false), 1234);
        assert!(!path.exists());
        assert_eq!(prune_ingested_wrfout(&path, false), 0);
        assert_eq!(disk_usage_bytes(&path), 0);

        for name in [
            "arwen/run-123/notes",
            "arwen/run-123/wrfout_d0notes",
            "arwen/run-123/wrfout_d01.nc.json",
            "personal/wrfout_d01",
            "wrfout_d10_x",
            "wrfinput_d01",
            "arwen-prepared/bundle/run-1/wrfinput_d01",
            "arwen/run-123/wrfrst_d01",
        ] {
            let keep = tmp.file(name, 42);
            assert_eq!(prune_ingested_wrfout(&keep, false), 0);
            assert!(keep.exists());
        }
        let input = tmp.file("arwen/run-123/nest/wrfinput_d02", 256);
        let outside = tmp.file("arwen/wrfout_d01", 17);
        let traversal = tmp.0.join("arwen/run-123/../wrfout_d01");
        assert_eq!(prune_ingested_wrfout(&traversal, false), 0);
        assert!(outside.exists());
        assert_eq!(prune_ingested_wrfout(&input, false), 256);
        let directory = tmp.file("arwen/run-123/wrfout_d01_dir/keep", 1);
        assert_eq!(prune_ingested_wrfout(directory.parent().unwrap(), false), 0);
        assert!(directory.exists());
    }

    #[test]
    fn purge_requires_a_run_and_counts_nested_contents_once() {
        let tmp = Sandbox::new();
        let keep = tmp.file("personal/notes", 32);
        let prepared = tmp.file("arwen-prepared/key/run-123/data", 4);
        tmp.file("arwen/run-123/sub/one", 17);
        tmp.file("arwen/run-123/two", 39);
        let run = tmp.0.join("arwen/run-123");
        for unsafe_dir in [
            tmp.0.clone(),
            tmp.0.join("personal"),
            tmp.0.join("arwen"),
            run.join("sub/.."),
            prepared.parent().unwrap().to_owned(),
        ] {
            assert_eq!(purge_run_dir(&unsafe_dir), CleanupReport::default());
        }
        assert!(keep.exists() && prepared.exists());
        assert_eq!(disk_usage_bytes(&run), 56);
        assert_eq!(
            purge_run_dir(&run),
            CleanupReport {
                files_removed: 2,
                dirs_removed: 2,
                bytes_reclaimed: 56,
            }
        );
        assert!(!run.exists());
        assert_eq!(purge_run_dir(&run), CleanupReport::default());
    }

    #[test]
    fn guard_rejects_root_home_temp_and_lookalikes() {
        let tmp = Sandbox::new();
        let temp = tmp.0.join("temp");
        fs::create_dir(&temp).unwrap();
        let guard = Guard::new(&temp, None).unwrap();
        assert!(!guard.permits(tmp.0.ancestors().last().unwrap()));
        assert!(!guard.permits(&guard.temp));
        if let Some(home) = &guard.home {
            assert!(!guard.permits(home));
        }
        assert!(!guard.in_workspace(&tmp.0.join("not-arwen/notes")));
        assert!(guard.in_workspace(&tmp.0.join("VibeRadarIO/cache/run-1")));
    }

    #[test]
    fn custom_run_requires_a_generated_marker_inside_arwen() {
        let tmp = Sandbox::new();
        let notes = tmp.file("arwen/notes/notes.txt", 5);
        let other = tmp.file("other/arwen_viberadar.json", 6);
        let plan = tmp.file("arwen/custom/arwen_viberadar.json", 7);
        for path in [&notes, &other] {
            assert_eq!(
                purge_run_dir(path.parent().unwrap()),
                CleanupReport::default()
            );
            assert!(path.exists());
        }
        assert_eq!(purge_run_dir(plan.parent().unwrap()).bytes_reclaimed, 7);
        assert!(!plan.exists());
    }

    #[test]
    fn sweep_counts_only_generated_files_beside_user_state() {
        let tmp = Sandbox::new();
        let root = tmp.0.join("cache");
        let keep = [
            tmp.file("cache/prefs.json", 1),
            tmp.file("cache/arwen/crash.log", 2),
            tmp.file("cache/arwen/run-old/prefs.json", 3),
            tmp.file("cache/arwen/run-old/nested/Crash.LOG", 4),
            tmp.file("cache/arwen-data/crash.log", 5),
            tmp.file("cache/arwen-prepared/prefs.json", 6),
            tmp.file("viberadario-arwen-notes", 7),
            tmp.file("cache/arwen/wrfout_d01_x.json", 8),
        ];
        let stale = tmp.file("cache/arwen/run-old/nested/wrfout_d01", 31);
        let policy = CleanupPolicy {
            max_prepared_bundles: 0,
            max_raw_cache_mb: 0,
            ..Default::default()
        };
        assert_eq!(
            tmp.sweep(&root, None, &policy),
            CleanupReport {
                files_removed: 1,
                dirs_removed: 0,
                bytes_reclaimed: 31,
            }
        );
        assert!(!stale.exists());
        assert!(keep.iter().all(|p| p.exists()));
        assert_eq!(tmp.sweep(&root, None, &policy), CleanupReport::default());
    }

    #[test]
    fn sweep_protects_active_ancestors_and_unresolved_runs() {
        let tmp = Sandbox::new();
        let active = tmp.file("cache/arwen/run-parent/nest/wrfout_d01", 12);
        let stale = tmp.file("cache/arwen/run-other/output", 34);
        let root = tmp.0.join("cache");
        let policy = CleanupPolicy::default();
        let unknown = root.join("arwen/run-missing");
        assert_eq!(
            tmp.sweep(&root, Some(&unknown), &policy),
            CleanupReport::default()
        );
        assert!(active.exists() && stale.exists());
        assert_eq!(
            tmp.sweep(&root, active.parent(), &policy).bytes_reclaimed,
            34
        );
        assert!(active.exists() && !stale.exists());
    }

    #[test]
    fn sweep_preserves_active_and_evicts_oldest_across_sibling_caches() {
        const MIB: u64 = 1024 * 1024;
        let tmp = Sandbox::new();
        let active = tmp.file("cache/arwen/run-live/wrfout_d01", 10);
        let stale = tmp.file("cache/arwen/run-stale/sub/output", 20);
        let keep = tmp.file("cache/arwen/readme", 30);
        let other = tmp.file("cache/arwen/notes/wrfout_d01", 1);
        for name in ["wrfout_d01_x", "wrfrst_d02_x", "wrfbdy_d01"] {
            tmp.file(&format!("cache/arwen/{name}"), 2);
        }
        let old = tmp.file("cache/arwen-prepared/z-old", 7);
        backdate(&old, 0);
        let recent = tmp.file("cache/arwen-prepared/a-new/run-1/wrfinput_d01", 9);
        let oldest = tmp.file("cache/arwen-data/z-old", MIB / 2);
        let middle = tmp.file("cache/arwen-data/b-middle", MIB / 2);
        let newest = tmp.file("cache/arwen-data/a-new/raw", MIB);
        backdate(&oldest, 0);
        backdate(&middle, 30);
        let transient = tmp.file("viberadario-arwen-123/output", 5);
        let unrelated = tmp.file("viberadario-other/output", 11);
        let root = tmp.0.join("cache");
        let policy = CleanupPolicy {
            max_raw_cache_mb: 1,
            ..Default::default()
        };
        let alias = root.join("arwen/run-stale/../run-live");
        let report = tmp.sweep(&root.join("arwen"), Some(&alias), &policy);
        assert_eq!(
            report,
            CleanupReport {
                files_removed: 8,
                dirs_removed: 3,
                bytes_reclaimed: MIB + 38,
            }
        );
        assert!(!stale.exists() && !old.exists() && !transient.exists());
        assert!(!oldest.exists() && !middle.exists());
        assert!(active.exists() && keep.exists() && other.exists() && unrelated.exists());
        assert!(recent.exists() && newest.exists());
        assert_eq!(disk_usage_bytes(&root.join("arwen-data")), MIB);
        assert_eq!(
            tmp.sweep(&root, active.parent(), &policy),
            CleanupReport::default()
        );
    }

    #[test]
    fn disabling_run_cleanup_still_enforces_zero_cache_limits() {
        let tmp = Sandbox::new();
        let run = tmp.file("cache/arwen/run-keep/child", 10);
        let transient = tmp.file("viberadario-arwen-keep/child", 9);
        let prepared = tmp.file("cache/arwen-prepared/bundle/input", 7);
        let raw = tmp.file("cache/arwen-data/raw", 4);
        let policy = CleanupPolicy {
            remove_finished_run_dirs: false,
            max_prepared_bundles: 0,
            max_raw_cache_mb: 0,
            ..Default::default()
        };
        let root = tmp.0.join("cache");
        assert_eq!(tmp.sweep(&root, None, &policy).bytes_reclaimed, 11);
        assert!(run.exists() && transient.exists());
        assert!(!prepared.exists() && !raw.exists());
        let report = tmp.sweep(&root, transient.parent(), &CleanupPolicy::default());
        assert_eq!(report.bytes_reclaimed, 10);
        assert!(!run.exists() && transient.exists());
    }

    #[cfg(windows)]
    #[test]
    fn locked_output_does_not_block_sibling_cleanup_or_get_counted() {
        use std::os::windows::fs::OpenOptionsExt;
        let tmp = Sandbox::new();
        let locked = tmp.file("arwen/run-1/wrfout_d01", 11);
        let sibling = tmp.file("arwen/run-1/other", 17);
        let handle = fs::File::options()
            .read(true)
            .share_mode(0)
            .open(&locked)
            .unwrap();
        assert_eq!(prune_ingested_wrfout(&locked, false), 0);
        let run = locked.parent().unwrap();
        assert_eq!(
            purge_run_dir(run),
            CleanupReport {
                files_removed: 1,
                dirs_removed: 0,
                bytes_reclaimed: 17,
            }
        );
        assert!(!sibling.exists());
        drop(handle);
        assert_eq!(purge_run_dir(run).bytes_reclaimed, 11);
        assert!(!run.exists());
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn links_cannot_redirect_cleanup_or_loop_back() {
        let tmp = Sandbox::new();
        let link_dir = |target: &str, link: &str| {
            #[cfg(unix)]
            std::os::unix::fs::symlink(tmp.0.join(target), tmp.0.join(link)).unwrap();
            #[cfg(windows)]
            if let Err(err) =
                std::os::windows::fs::symlink_dir(tmp.0.join(target), tmp.0.join(link))
            {
                // Junctions exercise reparse-point handling without Developer Mode.
                assert_eq!(err.raw_os_error(), Some(1314), "{err}");
                let result = std::process::Command::new("cmd.exe")
                    .current_dir(&tmp.0)
                    .args(["/d", "/c", "mklink", "/J"])
                    .arg(link.replace('/', "\\"))
                    .arg(target.replace('/', "\\"))
                    .output()
                    .unwrap();
                assert!(result.status.success(), "{result:?}");
            }
        };
        let keep = tmp.file("elsewhere/run-123/wrfout_d01", 101);
        let root = tmp.0.join("cache");
        let run = root.join("arwen/run-1");
        fs::create_dir_all(&run).unwrap();
        link_dir("elsewhere", "cache/arwen-data");
        link_dir("cache/arwen/run-1", "cache/arwen/run-1/loop");
        link_dir("elsewhere/run-123", "cache/arwen/run-1/external");
        link_dir("elsewhere/run-123", "cache/arwen/run-linked");
        let alias = root.join("arwen-data/run-123");
        assert_eq!(prune_ingested_wrfout(&alias.join("wrfout_d01"), false), 0);
        let linked = root.join("arwen/run-linked");
        assert_eq!(prune_ingested_wrfout(&linked.join("wrfout_d01"), false), 0);
        assert_eq!(purge_run_dir(&alias), CleanupReport::default());
        assert_eq!(disk_usage_bytes(&root), 0);
        let policy = CleanupPolicy {
            max_raw_cache_mb: 0,
            ..Default::default()
        };
        let active = run.join("external");
        assert_eq!(
            tmp.sweep(&root, Some(&active), &policy),
            CleanupReport::default()
        );
        assert!(active.exists());
        assert_eq!(
            tmp.sweep(&root, None, &policy),
            CleanupReport {
                dirs_removed: 1,
                ..Default::default()
            }
        );
        assert!(keep.exists() && linked.exists() && !run.exists());
    }
}
