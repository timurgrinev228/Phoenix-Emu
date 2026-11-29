//! Resource isolation: cgroups v2 + `sched_setaffinity` (graceful degradation).

use rustix::thread::{sched_setaffinity, CpuSet};
use std::fs;
use std::path::PathBuf;

/// Resource-limit diagnostics are opt-in; a normal guest run must stay quiet
/// on stderr even when cgroups are not delegated to the user.
macro_rules! cgroup_log {
    ($($arg:tt)*) => {
        if std::env::var_os("PHOENIX_DEBUG_CGROUP").is_some() {
            eprintln!($($arg)*);
        }
    };
}

/// `/sys/fs/cgroup/phoenix-emu-<pid>` for a given process.
pub fn cgroup_path(pid: u32) -> PathBuf {
    PathBuf::from(format!("/sys/fs/cgroup/phoenix-emu-{pid}"))
}

/// cgroup v2 `memory.max` accepts a decimal number with an `M` suffix.
pub fn format_memory_limit(mib: usize) -> String {
    format!("{mib}M")
}

/// Compact a CPU id list into cgroup `cpuset.cpus` syntax (`0-3,8`).
pub fn format_cpu_list(cpus: &[usize]) -> String {
    if cpus.is_empty() {
        return String::new();
    }
    let mut sorted = cpus.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut parts = Vec::new();
    let mut start = sorted[0];
    let mut prev = sorted[0];
    for &c in &sorted[1..] {
        if prev.checked_add(1) == Some(c) {
            prev = c;
        } else {
            parts.push(if start == prev {
                format!("{start}")
            } else {
                format!("{start}-{prev}")
            });
            start = c;
            prev = c;
        }
    }
    parts.push(if start == prev {
        format!("{start}")
    } else {
        format!("{start}-{prev}")
    });
    parts.join(",")
}

fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for c in a..=b.min(a.saturating_add(4096)) {
                    out.push(c);
                }
            }
        } else if let Ok(c) = part.parse::<usize>() {
            out.push(c);
        }
    }
    out
}

/// CPUs available to this process (from cpuset or `/sys/devices/system/cpu`).
pub fn available_cpus() -> Vec<usize> {
    for path in [
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/devices/system/cpu/online",
    ] {
        if let Ok(s) = fs::read_to_string(path) {
            let cpus = parse_cpu_list(&s);
            if !cpus.is_empty() {
                return cpus;
            }
        }
    }
    (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect()
}

/// RAII handle for a cgroup v2 directory created by [`apply_resource_limits`].
#[derive(Debug)]
pub struct CgroupGuard {
    pub path: PathBuf,
    pid: u32,
}

impl Drop for CgroupGuard {
    fn drop(&mut self) {
        // Move back to the parent cgroup before removing the directory.
        let parent = self.path.parent().unwrap_or_else(|| std::path::Path::new("/sys/fs/cgroup"));
        let _ = fs::write(parent.join("cgroup.procs"), self.pid.to_string());
        let _ = fs::remove_dir(&self.path);
    }
}

/// Apply `--cores` / `--ram` limits.
///
/// Affinity is applied first (it usually works without privileges). Cgroup v2
/// creation may fail without root/cgroup delegation; in that case a warning is
/// printed and `None` is returned instead of aborting the run.
pub fn apply_resource_limits(cores: usize, ram_mib: usize) -> Option<CgroupGuard> {
    let cpus = available_cpus();
    // `cores == 0` means "no core limit" (see the early return below), so it
    // must not pin the process to a single CPU either.
    let chosen: Vec<usize> = if cores == 0 {
        Vec::new()
    } else {
        cpus.into_iter().take(cores).collect()
    };

    if !chosen.is_empty() {
        let mut set = CpuSet::new();
        for &cpu in &chosen {
            if cpu < CpuSet::MAX_CPU {
                set.set(cpu);
            }
        }
        if let Err(e) = sched_setaffinity(None, &set) {
            cgroup_log!("phoenix-emu: warning: sched_setaffinity failed: {e}");
        }
    }

    if cores == 0 && ram_mib == 0 {
        return None;
    }

    let pid = std::process::id();
    let path = cgroup_path(pid);
    if let Err(e) = fs::create_dir_all(&path) {
        cgroup_log!(
            "phoenix-emu: warning: cannot create cgroup {} (no cgroup v2 delegation?): {e}",
            path.display()
        );
        return None;
    }

    if ram_mib > 0 {
        if let Err(e) = fs::write(path.join("memory.max"), format_memory_limit(ram_mib)) {
            cgroup_log!("phoenix-emu: warning: cannot set memory.max: {e}");
        }
    }
    if !chosen.is_empty() {
        if let Err(e) = fs::write(path.join("cpuset.cpus"), format_cpu_list(&chosen)) {
            cgroup_log!("phoenix-emu: warning: cannot set cpuset.cpus: {e}");
        }
    }
    if let Err(e) = fs::write(path.join("cgroup.procs"), pid.to_string()) {
        cgroup_log!("phoenix-emu: warning: cannot attach pid {pid} to cgroup: {e}");
        let _ = fs::remove_dir(&path);
        return None;
    }

    cgroup_log!(
        "phoenix-emu: resource limits active: cores={}, ram={}MiB, cgroup={}",
        cores,
        ram_mib,
        path.display()
    );
    Some(CgroupGuard { path, pid })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_cgroup_path() {
        assert_eq!(
            cgroup_path(4242),
            PathBuf::from("/sys/fs/cgroup/phoenix-emu-4242")
        );
    }

    #[test]
    fn formats_memory_and_cpu_limits() {
        assert_eq!(format_memory_limit(4096), "4096M");
        assert_eq!(format_cpu_list(&[0, 1, 2, 3]), "0-3");
        assert_eq!(format_cpu_list(&[0, 2, 5, 6]), "0,2,5-6");
        assert_eq!(format_cpu_list(&[]), "");
    }

    #[test]
    fn parses_cpu_ranges() {
        assert_eq!(parse_cpu_list("0-3,8,10-11"), vec![0, 1, 2, 3, 8, 10, 11]);
    }
}
