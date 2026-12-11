//! Virtual GPU: Venus (Vulkan) and virgl/zink (OpenGL) over the
//! `virgl_test_server` vtest socket.
//!
//! The guest never touches the host's render nodes. Its Mesa virtio Vulkan
//! driver serializes Vulkan calls into the Venus ring; the guest virgl driver
//! does the same for Gallium. Both are shipped in the aarch64 rootfs already,
//! and virglrenderer on the host replays them against the real GPU. GL goes
//! through Mesa's zink on top of the same Venus device, so OpenGL 4.6 works
//! without a separate GL transport.
//!
//! The server is started on demand and shared by every phoenix process: the
//! socket lives in the runtime dir, which the rootfs overlay passes through.

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Guest paths of the Mesa virtio ICD and the vtest socket name variable.
const VIRTIO_ICD: &str = "/usr/share/vulkan/icd.d/virtio_icd.json";

fn runtime_dir() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => {
            let uid = unsafe { libc_syscall3(102, 0, 0, 0) };
            PathBuf::from(format!("/run/user/{uid}"))
        }
    }
}

fn socket_path() -> PathBuf {
    runtime_dir().join("phoenix-vgpu-gpu.sock")
}

fn server_socket_alive(path: &Path) -> bool {
    UnixStream::connect(path).is_ok()
}

/// DRM nodes in udev order, which is also the order the host's Vulkan
/// loader reports physical devices in.
fn drm_nodes() -> Vec<(String, PathBuf)> {
    let mut nodes: Vec<(String, PathBuf)> = std::fs::read_dir("/sys/class/drm")
        .map(|d| {
            d.flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    if !name.starts_with("renderD") {
                        return None;
                    }
                    let dev =
                        std::fs::read_link(format!("/sys/class/drm/{name}/device")).ok()?;
                    Some((dev.to_string_lossy().into_owned(), PathBuf::from("/dev/dri").join(&name)))
                })
                .collect()
        })
        .unwrap_or_default();
    nodes.sort();
    nodes
}

fn default_render_node() -> Option<PathBuf> {
    drm_nodes().into_iter().next().map(|(_, n)| n)
}

/// PCI vendor and device of the primary adapter, read from sysfs so the
/// choice follows the host instead of a hard-coded board.
fn primary_gpu_ids(node: &Path) -> Option<(u32, u32)> {
    let name = node.file_name()?.to_str()?;
    let base = format!("/sys/class/drm/{name}/device");
    let read = |f: &str| {
        let text = std::fs::read_to_string(format!("{base}/{f}")).ok()?;
        u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
    };
    Some((read("vendor")?, read("device")?))
}

fn ensure_server() -> Option<PathBuf> {
    if std::env::var_os("PHOENIX_VGPU").map_or(false, |v| v == "0") {
        return None;
    }
    let path = std::env::var_os("PHOENIX_VGPU_SOCKET")
        .map(PathBuf::from)
        .unwrap_or_else(socket_path);
    if server_socket_alive(&path) {
        return Some(path);
    }
    let _ = std::fs::remove_file(&path);
    let server = std::env::var_os("PHOENIX_VIRGL_SERVER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/bin/virgl_test_server"));
    if !server.exists() {
        return None;
    }
    let log = runtime_dir().join("phoenix-vgpu.log");
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .ok();
    let mut cmd = Command::new(&server);
    if std::env::var_os("PHOENIX_VGPU_ALL_GPUS").is_none() {
        if let Some(node) = std::env::var_os("PHOENIX_VGPU_RENDERNODE")
            .map(PathBuf::from)
            .or_else(default_render_node)
        {
            if let Some((vendor, device)) = primary_gpu_ids(&node) {
                // The guest should see one physical adapter. Filter on the
                // server side: virglrenderer builds its Vulkan instance from
                // the host loader, so Venus only ever reports that device.
                cmd.env("VK_LOADER_VENDOR_ID_FILTER", format!("0x{vendor:04x}"));
                cmd.env("VK_LOADER_DEVICE_ID_FILTER", format!("0x{device:04x}"));
            }
        }
    }
    cmd.arg("--venus")
        .arg("--no-fork")
        .arg("--multi-clients")
        .arg("--socket-path")
        .arg(&path)
        .stdin(Stdio::null());
    if let Some(node) = std::env::var_os("PHOENIX_VGPU_RENDERNODE") {
        cmd.arg("--rendernode").arg(node);
    } else if let Some(node) = default_render_node() {
        cmd.arg("--rendernode").arg(node);
    }
    match log {
        Some(f) => {
            let err = f.try_clone().ok();
            cmd.stdout(Stdio::from(f));
            cmd.stderr(err.map(Stdio::from).unwrap_or_else(Stdio::null));
        }
        None => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    if cmd.spawn().is_err() {
        return None;
    }
    // The socket is created before the first client connects; poll briefly so
    // the guest never starts without a usable device.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if server_socket_alive(&path) {
            return Some(path);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    None
}

/// Point the guest Mesa stack at the virtual GPU unless the caller already
/// chose a driver. /dev/dri stays hidden; everything goes through the socket.
pub fn install(rootfs: &Path) {
    let have_icd = rootfs.join(VIRTIO_ICD.trim_start_matches('/')).exists();
    if !have_icd {
        return;
    }
    let Some(socket) = ensure_server() else { return };
    let socket = socket.to_string_lossy().into_owned();
    // The virtual GPU is the only Vulkan provider on purpose. Drop loader
    // filters inherited from an experiment (VK_LOADER_DRIVERS_SELECT=lvp*
    // makes the loader discard virtio_icd.json), and pin the ICD even if a
    // stale VK_DRIVER_FILES points at a host driver.
    std::env::remove_var("VK_LOADER_DRIVERS_SELECT");
    std::env::set_var("VK_ICD_FILENAMES", VIRTIO_ICD);
    std::env::set_var("VK_DRIVER_FILES", VIRTIO_ICD);
    // The desktop session exports its own EGL vendor list (Plasma points it
    // at the host's libEGL_nvidia), which has no aarch64 library inside the
    // rootfs. glvnd then finds no vendor and every eglGetDisplay call returns
    // EGL_BAD_PARAMETER. The same broken directory scan appears under
    // qemu-aarch64, so name the rootfs JSON files explicitly; this also works
    // when the session leaves the variable unset.
    let dir = rootfs.join("usr/share/glvnd/egl_vendor.d");
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name().into_string().ok()?;
                    if !name.ends_with(".json") {
                        return None;
                    }
                    Some(format!("/usr/share/glvnd/egl_vendor.d/{name}"))
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    if files.is_empty() {
        std::env::remove_var("__EGL_VENDOR_LIBRARY_FILENAMES");
    } else {
        std::env::set_var("__EGL_VENDOR_LIBRARY_FILENAMES", files.join(":"));
    }
    if std::env::var_os("VN_DEBUG").is_none() {
        std::env::set_var("VN_DEBUG", "vtest");
    }
    if std::env::var_os("VTEST_SOCKET_NAME").is_none() {
        std::env::set_var("VTEST_SOCKET_NAME", socket);
    }
    if std::env::var_os("GALLIUM_DRIVER").is_none() {
        std::env::set_var("GALLIUM_DRIVER", "zink");
    }
    if std::env::var_os("MESA_LOADER_DRIVER_OVERRIDE").is_none() {
        std::env::set_var("MESA_LOADER_DRIVER_OVERRIDE", "zink");
    }
}

unsafe fn libc_syscall3(nr: u64, a: u64, b: u64, c: u64) -> i64 {
    sys::raw::syscall3(nr, a, b, c)
}
