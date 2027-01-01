//! Install the hook once at startup. Only guard UI passes whose state can
//! safely be reused or rebuilt after an unwind.

use std::any::Any;
use std::backtrace::Backtrace;
use std::cell::Cell;
use std::collections::VecDeque;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

// A str reference spans two words. Publish a single atomic index into
// immutable slots so a panic on another thread always sees a complete label.
// The first page is static. Only new labels beyond it need more storage.
const PAGE_SIZE: usize = 128;
struct Labels {
    slots: [OnceLock<&'static str>; PAGE_SIZE],
    next: OnceLock<Box<Labels>>,
}

impl Labels {
    const fn new() -> Self {
        Self {
            slots: [const { OnceLock::new() }; PAGE_SIZE],
            next: OnceLock::new(),
        }
    }
}

static LABELS: Labels = Labels::new();
static ACTIVE: AtomicUsize = AtomicUsize::new(usize::MAX);
thread_local! {
    // A pass can publish a more specific breadcrumb before it unwinds.
    static LOCAL_LABEL: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn label_index(label: &'static str) -> usize {
    let mut page = &LABELS;
    let mut base = 0;
    // Start probing at the same slot on every frame for a given literal.
    let start = label.as_ptr().addr() % PAGE_SIZE;
    loop {
        for offset in 0..PAGE_SIZE {
            let i = (start + offset) % PAGE_SIZE;
            if *page.slots[i].get_or_init(|| label) == label {
                return base + i;
            }
        }
        page = page.next.get_or_init(|| Box::new(Labels::new()));
        base += PAGE_SIZE;
    }
}

pub fn set_ui_breadcrumb(label: &'static str) {
    let index = label_index(label);
    LOCAL_LABEL.set(index);
    ACTIVE.store(index, Ordering::Release);
}

pub fn current_ui_breadcrumb() -> &'static str {
    let mut index = ACTIVE.load(Ordering::Acquire);
    let mut page = &LABELS;
    while index >= PAGE_SIZE {
        let Some(next) = page.next.get() else {
            return "startup";
        };
        page = next;
        index -= PAGE_SIZE;
    }
    page.slots[index].get().copied().unwrap_or("startup")
}

const NOTICE_LIMIT: usize = 32;
static NOTICES: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

pub fn push_runtime_notice(msg: impl Into<String>) {
    let msg = msg.into();
    let mut queue = NOTICES.lock().unwrap_or_else(|err| err.into_inner());
    if queue.len() == NOTICE_LIMIT {
        queue.pop_front();
    }
    queue.push_back(msg);
}

pub fn drain_runtime_notices() -> Vec<String> {
    NOTICES
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .drain(..)
        .collect()
}

static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
const LOG_LIMIT: usize = 2 * 1024 * 1024;

fn fallback_path() -> PathBuf {
    env::temp_dir().join("VibeRadarIO-crash.log")
}

fn open_log(path: &Path) -> io::Result<fs::File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    // Windows needs write access (append alone cannot lock or truncate).
    OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(path)
}

fn log_path() -> &'static Path {
    LOG_PATH.get_or_init(|| {
        if let Some(root) = env::var_os("LOCALAPPDATA").filter(|dir| !dir.is_empty()) {
            let path = PathBuf::from(root).join("VibeRadarIO").join("crash.log");
            if open_log(&path).is_ok() {
                return path;
            }
        }
        let fallback = fallback_path();
        let _ = open_log(&fallback);
        fallback
    })
}

fn append_bounded(path: &Path, entry: &str) -> io::Result<()> {
    const MARKER: &str = "\n[entry truncated]\n";
    let (entry, suffix) = if entry.len() > LOG_LIMIT {
        let end = entry.floor_char_boundary(LOG_LIMIT - MARKER.len());
        (&entry[..end], MARKER)
    } else {
        (entry, "")
    };

    let mut file = open_log(path)?;
    // Serialize the size check and write across processes without waiting in a hook.
    file.try_lock()?;
    let remaining = LOG_LIMIT - entry.len() - suffix.len();
    if file.seek(SeekFrom::End(0))? > remaining as u64 {
        file.set_len(0)?;
        file.rewind()?;
    }
    file.write_all(entry.as_bytes())?;
    file.write_all(suffix.as_bytes())
}

// Never wait for a logging mutex or propagate an I/O error during a panic.
fn append_entry(path: &Path, entry: &str) {
    if append_bounded(path, entry).is_err() {
        let fallback = fallback_path();
        if path != fallback {
            let _ = append_bounded(&fallback, entry);
        }
    }
}

fn utc_timestamp() -> String {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}.{:03}", elapsed.as_secs(), elapsed.subsec_millis())
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(message) = payload.downcast_ref::<&str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message
    } else {
        "<non-string panic payload>"
    }
}

/// Returns the selected log path. Repeated calls do not stack hooks.
pub fn install_crash_hook() -> PathBuf {
    static INSTALL: Once = Once::new();
    let path = log_path();
    INSTALL.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let location = info.location().map_or_else(
                || "<unknown>".to_owned(),
                |loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()),
            );
            let entry = format!(
                "\n--- VibeRadarIO panic ---\n\
                 unix_time_utc={}\nversion={}\nthread={}\nbreadcrumb={}\n\
                 location={}\nmessage={}\nbacktrace:\n{}\n",
                utc_timestamp(),
                env!("CARGO_PKG_VERSION"),
                std::thread::current().name().unwrap_or("<unnamed>"),
                current_ui_breadcrumb(),
                location,
                panic_message(info.payload()),
                Backtrace::force_capture(),
            );
            append_entry(path, &entry);
            previous(info);
        }));
    });
    path.to_owned()
}

// Isolate guarded failures from other tests running in parallel.
#[cfg(test)]
thread_local! {
    pub(crate) static RECOVERED_PANICS: Cell<usize> = const { Cell::new(0) };
}

/// Skips a failed pass and restores the enclosing UI breadcrumb.
/// Recovery requires unwinding and does not roll back mutations made by `f`.
pub fn guard_ui_pass<R, F: FnOnce() -> R>(label: &'static str, f: F) -> Option<R> {
    let index = label_index(label);
    let outer = LOCAL_LABEL.replace(index);
    let previous = ACTIVE.swap(index, Ordering::AcqRel);
    let result = panic::catch_unwind(AssertUnwindSafe(f));
    let last = LOCAL_LABEL.replace(outer);
    // Leave a newer breadcrumb from another thread alone.
    let _ = ACTIVE.compare_exchange(last, previous, Ordering::AcqRel, Ordering::Acquire);
    match result {
        Ok(value) => Some(value),
        Err(payload) => {
            #[cfg(test)]
            RECOVERED_PANICS.set(RECOVERED_PANICS.get() + 1);
            // The hook captures the original stack before unwinding. Record
            // the outcome separately, even if startup hasn't installed it yet.
            let message = panic_message(payload.as_ref());
            let notice = format!("Recovered UI fault in {label}: {message}");
            append_entry(
                log_path(),
                &format!("unix_time_utc={} {notice}\n", utc_timestamp()),
            );
            push_runtime_notice(notice);
            // A custom panic_any payload can itself panic on drop. Avoid
            // propagating that second fault or running another such destructor.
            if let Err(second) = panic::catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                std::mem::forget(second);
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{self, Command};
    use std::thread;

    #[test]
    fn crash_log_truncates_before_overflow_and_bounds_large_entries() {
        let path = env::temp_dir().join(format!(
            "VibeRadarIO-rotation-{}-{}.log",
            process::id(),
            utc_timestamp()
        ));
        let seed = fs::File::create_new(&path).unwrap();
        seed.set_len((LOG_LIMIT - 1) as u64).unwrap();
        drop(seed);

        append_bounded(&path, "x").unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), LOG_LIMIT as u64);
        append_bounded(&path, "new\n").unwrap();
        append_bounded(&path, "next\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "new\nnext\n");

        let oversized = "界".repeat(LOG_LIMIT / 3 + 1);
        append_bounded(&path, &oversized).unwrap();
        let log = fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert!(log.len() <= LOG_LIMIT);
        assert!(log.starts_with('界'));
        assert!(log.ends_with("[entry truncated]\n"));
    }

    #[test]
    fn breadcrumbs_are_visible_across_threads_and_scoped_to_passes() {
        // ACTIVE is process-wide. Parallel engine tests publish their own UI passes.
        const CHILD: &str = "VIBERADARIO_BREADCRUMB_TEST";
        if env::var_os(CHILD).is_none() {
            let output = Command::new(env::current_exe().unwrap())
                .arg("--exact")
                .arg("crash_guard::tests::breadcrumbs_are_visible_across_threads_and_scoped_to_passes")
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        set_ui_breadcrumb("frame");
        assert_eq!(
            thread::spawn(current_ui_breadcrumb).join().unwrap(),
            "frame"
        );
        let result = guard_ui_pass("map", || {
            assert_eq!(current_ui_breadcrumb(), "map");
            assert_eq!(guard_ui_pass("tiles", current_ui_breadcrumb), Some("tiles"));
            current_ui_breadcrumb()
        });
        assert_eq!(result, Some("map"));
        assert_eq!(current_ui_breadcrumb(), "frame");
        set_ui_breadcrumb("legend");
        assert_eq!(current_ui_breadcrumb(), "legend");

        // Force collisions and exercise the transition to another page.
        static TEXT: [u8; PAGE_SIZE + 1] = [b'x'; PAGE_SIZE + 1];
        for len in 1..=TEXT.len() {
            let label = std::str::from_utf8(&TEXT[..len]).unwrap();
            set_ui_breadcrumb(label);
            assert_eq!(current_ui_breadcrumb(), label);
        }
    }

    #[test]
    fn notices_keep_the_newest_32_in_order_and_drain_once() {
        for i in 0..40 {
            push_runtime_notice(i.to_string());
        }
        let expected: Vec<_> = (8..40).map(|i| i.to_string()).collect();
        assert_eq!(drain_runtime_notices(), expected);
        assert!(drain_runtime_notices().is_empty());
    }

    // Isolate process-wide hooks and environment variables from other tests.
    #[test]
    fn crash_guard_logs_and_recovers_in_isolation() {
        const CHILD: &str = "VIBERADARIO_CRASH_GUARD_TEST_DIR";
        if let Some(root) = env::var_os(CHILD) {
            exercise_hook(Path::new(&root));
            return;
        }

        let root = env::temp_dir().join(format!(
            "VibeRadarIO-test-{}-{}",
            process::id(),
            utc_timestamp()
        ));
        fs::create_dir(&root).unwrap();
        let output = Command::new(env::current_exe().unwrap())
            .arg("crash_guard_logs_and_recovers_in_isolation")
            .env(CHILD, &root)
            .env("LOCALAPPDATA", &root)
            .env("TMP", &root)
            .env("TEMP", &root)
            .env("TMPDIR", &root)
            .output()
            .unwrap();
        let logged = root.join("VibeRadarIO/crash.log").is_file();
        fs::remove_dir_all(&root).unwrap();
        assert!(
            output.status.success() && logged,
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn exercise_hook(root: &Path) {
        let expected_path = root.join("VibeRadarIO/crash.log");
        let early: Option<()> = guard_ui_pass("startup", || panic!("early failure"));
        assert_eq!(early, None);
        let notice = "Recovered UI fault in startup: early failure";
        assert_eq!(drain_runtime_notices(), [notice]);
        assert!(fs::read_to_string(&expected_path).unwrap().contains(notice));

        static PRIOR_CALLS: AtomicUsize = AtomicUsize::new(0);
        let prior = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            PRIOR_CALLS.fetch_add(1, Ordering::Relaxed);
            prior(info);
        }));
        let path = install_crash_hook();
        assert_eq!(path, expected_path);
        assert_eq!(install_crash_hook(), path);
        set_ui_breadcrumb("frame");
        let source_line = line!() + 1;
        let result: Option<()> = guard_ui_pass("radar", || panic!("missing tile"));
        assert_eq!(result, None);
        assert_eq!(current_ui_breadcrumb(), "frame");
        assert_eq!(guard_ui_pass("next panel", || 42), Some(42));
        let notice = "Recovered UI fault in radar: missing tile";
        assert_eq!(drain_runtime_notices(), [notice]);

        let worker = thread::Builder::new()
            .name("worker".into())
            .spawn(|| panic::panic_any(String::from("worker failure")))
            .unwrap();
        assert!(worker.join().is_err());
        assert_eq!(PRIOR_CALLS.load(Ordering::Relaxed), 2);

        let log = fs::read_to_string(&path).unwrap();
        assert_eq!(log.matches("--- VibeRadarIO panic ---").count(), 2);
        assert!(log.contains(&format!("version={}", env!("CARGO_PKG_VERSION"))));
        assert!(log.contains("unix_time_utc="));
        assert!(log.contains("breadcrumb=radar\n"));
        assert!(log.contains(&format!("location={}:{}:", file!(), source_line)));
        assert!(log.contains("message=missing tile\n"));
        assert!(log.contains(notice));
        assert!(log.contains("thread=worker\nbreadcrumb=frame\n"));
        assert!(log.contains("message=worker failure\n"));
        assert_eq!(log.matches("backtrace:\n").count(), 2);
        assert!(!log.contains("disabled backtrace"));

        let before = RECOVERED_PANICS.get();
        let outer = guard_ui_pass("map", || {
            let inner: Option<()> = guard_ui_pass("tiles", || {
                set_ui_breadcrumb("decode");
                panic!("bad tile");
            });
            (inner, current_ui_breadcrumb())
        });
        assert_eq!(outer, Some((None, "map")));
        assert_eq!(current_ui_breadcrumb(), "frame");
        assert_eq!(RECOVERED_PANICS.get(), before + 1);
        assert_eq!(PRIOR_CALLS.load(Ordering::Relaxed), 3);
        let notice = "Recovered UI fault in tiles: bad tile";
        assert_eq!(drain_runtime_notices(), [notice]);
        let log = fs::read_to_string(&path).unwrap();
        assert_eq!(log.matches("--- VibeRadarIO panic ---").count(), 3);
        assert_eq!(log.matches("breadcrumb=decode\n").count(), 1);
        assert_eq!(log.matches(notice).count(), 1);

        // Simulate a primary log becoming unwritable after installation.
        fs::rename(&path, root.join("saved.log")).unwrap();
        fs::create_dir(&path).unwrap();
        assert_eq!(fallback_path(), root.join("VibeRadarIO-crash.log"));
        fs::File::create(fallback_path())
            .unwrap()
            .set_len(LOG_LIMIT as u64 + 1)
            .unwrap();
        struct FaultyPayload;
        impl Drop for FaultyPayload {
            fn drop(&mut self) {
                panic!("payload cleanup failed");
            }
        }
        let recovered: Option<()> = guard_ui_pass("overlay", || panic::panic_any(FaultyPayload));
        assert_eq!(recovered, None);
        let fallback = fs::read_to_string(fallback_path()).unwrap();
        assert!(fallback.len() <= LOG_LIMIT);
        assert!(fallback.contains("Recovered UI fault in overlay: <non-string panic payload>"));
        assert!(fallback.contains("message=payload cleanup failed"));
        fs::remove_dir(&path).unwrap();
        fs::rename(root.join("saved.log"), path).unwrap();
    }
}
