//! Venus / Virgl virtio-gpu **host backend** — pure Rust, no VFIO.
//!
//! The GPU always stays under the host's Vulkan driver.  Guest frames are
//! DMA-BUF fds ([`crate::mem::DmaBuf`]) imported into Vulkan with
//! `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf` and then
//! handed to the native compositor (Wayland `zwp_linux_dmabuf_v1` or X11
//! DRI3) without any CPU pixel copy.
//!
//! ## Honesty about scope
//!
//! Full Venus command translation is many tens of thousands of lines.  This
//! module implements the **protocol skeleton** (virtqueue ring, command family
//! classification, Vulkan import, Wayland/X11 request encoders) and marks the
//! Virtio-gpu BLOB resources (`VIRTIO_GPU_F_RESOURCE_BLOB`,
//! `RESOURCE_MAP_BLOB`) and zero-copy dmabuf export are not implemented: the
//! host has `/dev/dri` and a Wayland session, but no frame is presented yet.
//!
//! unimplemented opcode families with `TODO`.  It does **not** claim that
//! Vulkan commands from the guest are executed yet.

use crate::mem::DmaBuf;
use crate::{Error, Result};
use ash::khr::external_memory_fd;
use ash::vk;
use std::os::fd::AsRawFd;

// ===========================================================================
// 1. Virtio virtqueue ring
// ===========================================================================

/// Standard virtqueue size for virtio-gpu (the guest chooses; 128 is common).
pub const VIRTQUEUE_SIZE: usize = 128;

pub const VIRTQ_DESC_F_NEXT: u16 = 1;
pub const VIRTQ_DESC_F_WRITE: u16 = 2;
pub const VIRTQ_DESC_F_INDIRECT: u16 = 4;

/// `struct vring_desc` — guest-physical-address based descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VirtqDesc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

/// `struct vring_avail` (ring truncated to [`VIRTQUEUE_SIZE`]).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VirtqAvail {
    pub flags: u16,
    pub idx: u16,
    pub ring: [u16; VIRTQUEUE_SIZE],
    pub used_event: u16,
}

/// `struct vring_used_elem`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VirtqUsedElem {
    pub id: u32,
    pub len: u32,
}

/// `struct vring_used`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VirtqUsed {
    pub flags: u16,
    pub idx: u16,
    pub ring: [VirtqUsedElem; VIRTQUEUE_SIZE],
    pub avail_event: u16,
}

/// A split virtqueue view over guest RAM.
///
/// TODO: submit chains to the host GPU worker thread and wire the `kick()`
/// path to the virtio-gpu MMIO `VIRTIO_GPU_REG_QUEUE_NOTIFY` register.
pub struct VirtQueue {
    desc: *mut VirtqDesc,
    avail: *mut VirtqAvail,
    used: *mut VirtqUsed,
    size: u16,
    free_head: u16,
    last_avail: u16,
    next_desc: u16,
}

// The ring lives in shared guest RAM; all accesses use volatile ops.
unsafe impl Send for VirtQueue {}

impl VirtQueue {
    /// Build a queue view from raw pointers into the guest RAM mapping.
    ///
    /// # Safety
    /// Pointers must point to live, correctly aligned ring structures of at
    /// least `size` descriptors inside the shared mapping.
    pub unsafe fn from_raw(desc: *mut VirtqDesc, avail: *mut VirtqAvail, used: *mut VirtqUsed, size: u16) -> Result<Self> {
        if size == 0 || size as usize > VIRTQUEUE_SIZE || desc.is_null() || avail.is_null() || used.is_null() {
            return Err(Error::InvalidConfig("invalid virtqueue geometry".into()));
        }
        Ok(Self { desc, avail, used, size, free_head: 0, last_avail: 0, next_desc: 0 })
    }

    #[inline]
    pub fn size(&self) -> u16 {
        self.size
    }

    /// Number of descriptors currently free (simplified linear allocator).
    pub fn num_free(&self) -> u16 {
        self.size.saturating_sub(self.next_desc)
    }

    /// Append a descriptor chain to the available ring.
    pub fn push_chain(&mut self, descs: &[VirtqDesc]) -> Result<u16> {
        if descs.is_empty() || descs.len() > self.size as usize {
            return Err(Error::InvalidConfig("bad descriptor chain length".into()));
        }
        if (self.num_free() as usize) < descs.len() {
            return Err(Error::Protocol("virtqueue is full".into()));
        }
        for (i, d) in descs.iter().enumerate() {
            let mut wd = *d;
            if i + 1 < descs.len() {
                wd.flags |= VIRTQ_DESC_F_NEXT;
                wd.next = self.next_desc + 1;
            }
            // Safety: caller guaranteed the ring is live for `size` entries.
            unsafe { core::ptr::write_volatile(self.desc.add(self.next_desc as usize), wd) };
            self.next_desc += 1;
        }
        let head = self.free_head;
        // Safety: available ring is live.
        unsafe {
            core::ptr::write_volatile(
                (*self.avail).ring.as_mut_ptr().add((*self.avail).idx as usize % self.size as usize),
                head,
            );
            core::ptr::write_volatile(&mut (*self.avail).idx, (*self.avail).idx.wrapping_add(1));
        }
        self.free_head = self.next_desc % self.size;
        Ok(head)
    }

    /// Notify the device (normally an MMIO write to the queue-notify register).
    pub fn kick(&mut self) {
        // TODO: write VIRTIO_GPU_REG_QUEUE_NOTIFY in the virtio-gpu MMIO bar.
        // The host callback in `driver::HostCallback::on_mmio` is the hook.
    }

    /// Pop the next completed chain from the used ring, if any.
    pub fn poll_used(&mut self) -> Option<VirtqUsedElem> {
        // Safety: used ring is live and volatile-accessed.
        let idx = unsafe { core::ptr::read_volatile(&(*self.used).idx) };
        if idx == self.last_avail {
            return None;
        }
        let elem = unsafe {
            core::ptr::read_volatile((*self.used).ring.as_ptr().add(self.last_avail as usize % self.size as usize))
        };
        self.last_avail = self.last_avail.wrapping_add(1);
        Some(elem)
    }
}

// ===========================================================================
// 2. Venus / Virgl command stream classification
// ===========================================================================

/// Minimal Venus command header (`vk_cmd_header` prefix).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VenusCmdHeader {
    pub opcode: u32,
    pub length: u32,
}

/// Coarse opcode families.  Exact numeric bounds come from Mesa's
/// `src/virtio/venus-protocol/vn_protocol_driver.h`; the ranges below are
/// indicative and must be verified against the target Venus version before
/// enabling a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VenusFamily {
    Init,
    Resource,
    Context,
    Memory,
    Render,
    FenceSync,
    Query,
    /// Unknown/unimplemented opcode family — explicitly not translated.
    Todo(u32),
}

impl VenusFamily {
    pub fn is_todo(self) -> bool {
        matches!(self, VenusFamily::Todo(_))
    }
}

/// Classify a Venus opcode.  This is a skeleton: only the family boundary is
/// established; individual opcodes inside a family are still TODO.
pub fn classify_venus(cmd: VenusCmdHeader) -> VenusFamily {
    match cmd.opcode {
        1..=49 => VenusFamily::Init,
        50..=149 => VenusFamily::Resource,
        150..=199 => VenusFamily::Context,
        200..=299 => VenusFamily::Memory,
        300..=799 => VenusFamily::Render,
        800..=999 => VenusFamily::FenceSync,
        1000..=1099 => VenusFamily::Query,
        other => VenusFamily::Todo(other),
    }
}

/// Virgl (Gallium) command families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirglFamily {
    Create3d,
    Resource,
    Context,
    CommandBuffer,
    Transfer,
    Fence,
    Todo(u32),
}

pub fn classify_virgl(opcode: u32) -> VirglFamily {
    match opcode {
        0x1 => VirglFamily::Create3d,
        0x2..=0x1f => VirglFamily::Resource,
        0x20..=0x3f => VirglFamily::Context,
        0x40 => VirglFamily::CommandBuffer,
        0x50..=0x6f => VirglFamily::Transfer,
        0x70..=0x7f => VirglFamily::Fence,
        other => VirglFamily::Todo(other),
    }
}

// ===========================================================================
// 3. Vulkan device + DMA-BUF import (ash, pure Rust)
// ===========================================================================

/// A genuine udmabuf must be imported as `DMA_BUF_EXT`; a plain memfd fallback
/// is imported as `OPAQUE_FD` through `VK_KHR_external_memory_fd`.
fn dmabuf_handle_type(buf: &DmaBuf) -> vk::ExternalMemoryHandleTypeFlags {
    if buf.is_udmabuf() {
        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
    } else {
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
    }
}

/// Vulkan-backed GPU context used by the host backend.
pub struct VulkanGpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    ext_mem_fd: external_memory_fd::Device,
    queue_family: u32,
    memory_type: u32,
}

impl VulkanGpu {
    /// Load the Vulkan loader at runtime (`ash`'s `loaded` feature, no C
    /// wrapper in this crate) and create a device with the external-memory
    /// extensions required for DMA-BUF import.
    ///
    /// TODO: check `enumerate_device_extension_properties` for each physical
    /// device before enabling the extensions; today we pick the first device
    /// and let `create_device` fail if it lacks them.
    pub fn load() -> Result<Self> {
        // Safety: Entry::load resolves the system Vulkan loader by name; the
        // returned function pointers are validated by ash.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| Error::Vulkan(format!("Entry::load: {e}")))?;
        let app = vk::ApplicationInfo::default()
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| Error::Vulkan(format!("create_instance: {e}")))?;

        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| Error::Vulkan(format!("enumerate_physical_devices: {e}")))?;
        let physical = *physicals.first().ok_or_else(|| Error::Vulkan("no Vulkan device".into()))?;

        let queue_family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
            .iter()
            .position(|p| {
                p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    || p.queue_flags.contains(vk::QueueFlags::COMPUTE)
            })
            .ok_or_else(|| Error::Vulkan("no graphics/compute queue".into()))? as u32;

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let memory_type = (0..mem_props.memory_type_count)
            .find(|&i| {
                mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .unwrap_or(0);

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let extensions = [
            // VK_KHR_external_memory_fd depends on VK_KHR_external_memory.
            ash::khr::external_memory::NAME.as_ptr(),
            external_memory_fd::NAME.as_ptr(),
            ash::ext::external_memory_dma_buf::NAME.as_ptr(),
        ];
        let features = vk::PhysicalDeviceFeatures::default();
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&extensions)
            .enabled_features(&features);
        let device = unsafe { instance.create_device(physical, &device_info, None) }
            .map_err(|e| Error::Vulkan(format!("create_device: {e}")))?;
        let ext_mem_fd = external_memory_fd::Device::new(&instance, &device);

        Ok(Self { _entry: entry, instance, device, ext_mem_fd, queue_family, memory_type })
    }

    /// The native Vulkan queue the host backend submits translated work on.
    pub fn queue(&self) -> vk::Queue {
        unsafe { self.device.get_device_queue(self.queue_family, 0) }
    }

    /// Import a DMA-BUF (or memfd fallback) as Vulkan device memory.
    ///
    /// This is the zero-copy path: no pixels are copied, only the fd is
    /// handed to the driver.  Vulkan takes ownership of the duplicated fd on
    /// success, so we keep the original in `DmaBuf`.
    pub fn import_dmabuf(&self, buf: &DmaBuf) -> Result<vk::DeviceMemory> {
        let dup = buf.try_clone_fd()?;
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(dmabuf_handle_type(buf))
            .fd(dup.as_raw_fd());
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(buf.len() as u64)
            .memory_type_index(self.memory_type)
            .push_next(&mut import);
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| Error::Vulkan(format!("allocate_memory(dma-buf): {e}")))?;
        // On success the driver owns `dup`; on failure it does not, but `dup`
        // is dropped automatically at scope exit in that case.
        std::mem::forget(dup);
        Ok(memory)
    }

    /// Query the supported DMA-BUF fd properties (format modifiers etc.).
    /// TODO: use this to negotiate modifiers with the compositor.
    #[allow(dead_code)]
    pub fn dma_buf_properties(&self, buf: &DmaBuf) -> Result<vk::MemoryFdPropertiesKHR<'static>> {
        let mut props = vk::MemoryFdPropertiesKHR::default();
        unsafe {
            self.ext_mem_fd.get_memory_fd_properties(
                dmabuf_handle_type(buf),
                buf.fd().as_raw_fd(),
                &mut props,
            )
        }
        .map_err(|e| Error::Vulkan(format!("get_memory_fd_properties: {e}")))?;
        Ok(props)
    }

    /// Execute a translated Venus command batch on the native device.
    ///
    /// TODO: build `vk::CommandBuffer` from classified Venus opcodes, record
    /// pipeline/barrier/draw commands, submit to `self.queue()`, and signal a
    /// Venus fence.  Only resource creation and import are wired today.
    pub fn submit_venus_batch(&self, _cmds: &[VenusCmdHeader], _mem: vk::DeviceMemory) -> Result<()> {
        Err(Error::Vulkan("Venus command translation is TODO".into()))
    }
}

impl Drop for VulkanGpu {
    fn drop(&mut self) {
        unsafe { self.device.destroy_device(None) };
        unsafe { self.instance.destroy_instance(None) };
    }
}

// ===========================================================================
// 4. Native presentation: Wayland zwp_linux_dmabuf_v1 / X11 DRI3
// ===========================================================================

/// Wayland wire message encoder (object id / opcode / byte payload).
#[derive(Clone, Debug)]
pub struct WlMessage {
    pub object: u32,
    pub opcode: u16,
    pub payload: Vec<u8>,
    /// Fds that must accompany this message via SCM_RIGHTS.
    pub fds: Vec<i32>,
}

impl WlMessage {
    pub fn new(object: u32, opcode: u16) -> Self {
        Self { object, opcode, payload: Vec::new(), fds: Vec::new() }
    }
    #[inline]
    fn put_u32(&mut self, v: u32) {
        self.payload.extend_from_slice(&v.to_ne_bytes());
    }
    pub fn u32(mut self, v: u32) -> Self {
        self.put_u32(v);
        self
    }
    pub fn string(mut self, s: &str) -> Self {
        let bytes = s.as_bytes();
        self.put_u32(bytes.len() as u32 + 1);
        self.payload.extend_from_slice(bytes);
        self.payload.push(0);
        while self.payload.len() % 4 != 0 {
            self.payload.push(0);
        }
        self
    }
    pub fn array(mut self, data: &[u8]) -> Self {
        self.put_u32(data.len() as u32);
        self.payload.extend_from_slice(data);
        while self.payload.len() % 4 != 0 {
            self.payload.push(0);
        }
        self
    }
    pub fn fd(mut self, fd: i32) -> Self {
        self.fds.push(fd);
        self
    }
    /// Serialize the 8-byte Wayland header plus payload.
    pub fn encode(&self) -> Vec<u8> {
        let size = 8 + self.payload.len();
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(&self.object.to_ne_bytes());
        let word = ((self.opcode as u32) & 0xffff) | ((size as u32) << 16);
        out.extend_from_slice(&word.to_ne_bytes());
        out.extend_from_slice(&self.payload);
        out
    }
}

/// Wayland linux-dmabuf presentation path.
///
/// Connection/registry binding uses `std::os::unix::net::UnixStream` (pure
/// Rust std, no C protocol library).  Request encoders are complete for the
/// messages shown; the actual round-trip/event handling and SCM_RIGHTS fd
/// passing are marked TODO.
pub struct WaylandDmabuf {
    stream: std::os::unix::net::UnixStream,
    next_id: u32,
    dmabuf_id: u32,
    compositor_id: u32,
    surface_id: u32,
}

impl WaylandDmabuf {
    /// Connect to `$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY` (fallback `wayland-0`).
    pub fn connect() -> Result<Self> {
        let display = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "wayland-0".into());
        let runtime = std::env::var("XDG_RUNTIME_DIR")
            .unwrap_or_else(|_| format!("/run/user/{}", unsafe { geteuid() }));
        let path = if display.starts_with('/') {
            display
        } else {
            format!("{runtime}/{display}")
        };
        let stream = std::os::unix::net::UnixStream::connect(&path)
            .map_err(|e| Error::Protocol(format!("Wayland connect {path}: {e}")))?;
        Ok(Self { stream, next_id: 0xff00_0000, dmabuf_id: 0, compositor_id: 0, surface_id: 0 })
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Bind `wl_compositor` and `zwp_linux_dmabuf_v1` from the registry.
    ///
    /// TODO: send `wl_display.get_registry`, read `wl_registry.global` events,
    /// match the two interface names, then `wl_registry.bind`.  Both ids are
    /// left at 0 until that round trip is implemented.
    pub fn bind_globals(&mut self) -> Result<()> {
        let _get_registry = WlMessage::new(1, 1).u32(self.alloc_id()).encode();
        // TODO: write to self.stream, read and dispatch events.
        Err(Error::Protocol("Wayland registry binding is TODO".into()))
    }

    /// Create a fresh `zwp_linux_buffer_params_v1` object.
    pub fn create_params(&mut self) -> Result<WlParams> {
        if self.dmabuf_id == 0 {
            return Err(Error::Protocol("bind_globals() must succeed first".into()));
        }
        let id = self.alloc_id();
        let _msg = WlMessage::new(self.dmabuf_id, 1).u32(id).encode();
        // TODO: flush _msg via sendmsg (with no fds), then return WlParams.
        Ok(WlParams { id, stream: None })
    }

    /// Forward an individual `xdg_surface` creation into the native session.
    ///
    /// TODO: bind `xdg_wm_base`, send `get_xdg_surface` + `get_xdg_toplevel`,
    /// and relay configure events back to the guest.  This is what enables
    /// seamless per-window presentation instead of a full-screen desktop.
    pub fn create_seamless_surface(&mut self) -> Result<u32> {
        if self.compositor_id == 0 {
            return Err(Error::Protocol("wl_compositor not bound".into()));
        }
        self.surface_id = self.alloc_id();
        let _msg = WlMessage::new(self.compositor_id, 1).u32(self.surface_id).encode();
        // TODO: round-trip and create xdg_surface/xdg_toplevel.
        Ok(self.surface_id)
    }

    #[inline]
    pub fn stream(&self) -> &std::os::unix::net::UnixStream {
        &self.stream
    }
}

/// A `zwp_linux_buffer_params_v1` request builder.
pub struct WlParams {
    id: u32,
    // TODO: use this duplicated stream handle in `add`/`create` to flush the
    // encoded messages and pass fds via SCM_RIGHTS.
    #[allow(dead_code)]
    stream: Option<std::os::unix::net::UnixStream>,
}

impl WlParams {
    /// `params.add(fd, plane_idx, offset, stride, modifier_hi, modifier_lo)`.
    /// The fd is queued for SCM_RIGHTS transfer; no pixel bytes are copied.
    pub fn add(&mut self, buf: &DmaBuf, plane: u32, offset: u32, stride: u32, modifier: u64) -> WlMessage {
        WlMessage::new(self.id, 1)
            .fd(buf.fd().as_raw_fd())
            .u32(plane)
            .u32(offset)
            .u32(stride)
            .u32((modifier >> 32) as u32)
            .u32(modifier as u32)
    }

    /// `params.create(width, height, format, flags)` -> `wl_buffer`.
    pub fn create(&mut self, width: u32, height: u32, format: u32, flags: u32) -> WlMessage {
        WlMessage::new(self.id, 2)
            .u32(width)
            .u32(height)
            .u32(format)
            .u32(flags)
    }

    /// Attach and commit a `wl_buffer` on a `wl_surface` — the presentation
    /// step that makes the imported DMA-BUF visible with zero CPU copies.
    pub fn attach_commit(surface: u32, buffer: u32, x: i32, y: i32) -> [WlMessage; 3] {
        [
            WlMessage::new(surface, 1).u32(buffer).u32(x as u32).u32(y as u32), // wl_surface.attach
            WlMessage::new(surface, 2)
                .u32(0).u32(0).u32(i32::MAX as u32).u32(i32::MAX as u32), // wl_surface.damage (whole surface)
            WlMessage::new(surface, 6),        // wl_surface.commit
        ]
    }
}

/// Forward keyboard/mouse input from the native session into the guest
/// (seamless-window input routing).
///
/// TODO: wire these to virtio input event queues / Venus input commands.
pub struct SeamlessInput;
impl SeamlessInput {
    pub fn key(&self, _keycode: u32, _pressed: bool) -> Result<()> {
        Err(Error::Protocol("seamless keyboard forwarding is TODO".into()))
    }
    pub fn pointer_motion(&self, _x: i32, _y: i32) -> Result<()> {
        Err(Error::Protocol("seamless pointer forwarding is TODO".into()))
    }
    pub fn pointer_button(&self, _button: u32, _pressed: bool) -> Result<()> {
        Err(Error::Protocol("seamless pointer forwarding is TODO".into()))
    }
}

/// X11 DRI3 presentation path (no CPU pixel copies).
pub struct X11Dri3 {
    stream: std::os::unix::net::UnixStream,
    setup_seq: u16,
}

impl X11Dri3 {
    /// Connect to `/tmp/.X11-unix/X<n>` parsed from `$DISPLAY`.
    pub fn connect(display: &str) -> Result<Self> {
        let num = display
            .rsplit(':')
            .next()
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let path = format!("/tmp/.X11-unix/X{num}");
        let stream = std::os::unix::net::UnixStream::connect(&path)
            .map_err(|e| Error::Protocol(format!("X11 connect {path}: {e}")))?;
        Ok(Self { stream, setup_seq: 0 })
    }

    /// DRI3QueryVersion request bytes (major=1, minor=0).
    pub fn query_version_request(&mut self) -> Vec<u8> {
        self.setup_seq = self.setup_seq.wrapping_add(1);
        let mut out = Vec::new();
        out.push(0); // DRI3 extension opcode (assigned by X server at query time)
        out.push(0); // DRI3QueryVersion
        out.extend_from_slice(&2u16.to_ne_bytes()); // length in 4-byte words
        out.extend_from_slice(&1u32.to_ne_bytes());
        out.extend_from_slice(&0u32.to_ne_bytes());
        out
    }

    /// `DRI3PixmapFromBuffer` request: passes the DMA-BUF fd via SCM_RIGHTS.
    /// TODO: perform the X11 connection setup + MIT-MAGIC-COOKIE auth
    /// handshake, resolve the DRI3 opcode, then flush with fd passing and
    /// parse the reply.
    pub fn pixmap_from_buffer(&mut self, buf: &DmaBuf, width: u32, height: u32, stride: u32, depth: u8, bpp: u8) -> Result<WlMessage> {
        let _ = (width, height, stride, depth, bpp);
        // The payload mirrors the X11 request; fds carries the DMA-BUF.
        Ok(WlMessage::new(0, 0).fd(buf.fd().as_raw_fd()))
    }

    /// Present a pixmap on a window.  TODO: DRI3 Present / PresentPixmap.
    pub fn present(&mut self, _pixmap: u32, _window: u32) -> Result<()> {
        Err(Error::Protocol("X11 DRI3 Present is TODO".into()))
    }

    #[inline]
    pub fn stream(&self) -> &std::os::unix::net::UnixStream {
        &self.stream
    }
}

#[cfg(unix)]
extern "C" {
    fn geteuid() -> u32;
}

// ===========================================================================
// 5. Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wl_message_encoding() {
        let msg = WlMessage::new(7, 3).u32(0x1122_3344).string("abc").array(&[1, 2, 3, 4, 5]);
        let bytes = msg.encode();
        // header = object(4) + opcode/size(4)
        assert_eq!(&bytes[0..4], &7u32.to_ne_bytes());
        let word = u32::from_ne_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(word & 0xffff, 3);
        assert_eq!((word >> 16) as usize, bytes.len());
        // first argument is u32 0x11223344; then string "abc\0" (len 4, padded)
        assert_eq!(&bytes[8..12], &0x1122_3344u32.to_ne_bytes());
        assert_eq!(&bytes[12..16], &4u32.to_ne_bytes());
        assert_eq!(&bytes[16..19], b"abc");
    }

    #[test]
    fn venus_family_classification() {
        assert_eq!(classify_venus(VenusCmdHeader { opcode: 1, length: 8 }), VenusFamily::Init);
        assert_eq!(classify_venus(VenusCmdHeader { opcode: 60, length: 8 }), VenusFamily::Resource);
        assert_eq!(classify_venus(VenusCmdHeader { opcode: 350, length: 8 }), VenusFamily::Render);
        assert!(classify_venus(VenusCmdHeader { opcode: 9999, length: 8 }).is_todo());
    }

    #[test]
    fn virtqueue_geometry_validation() {
        // Null pointers must be rejected without touching memory.
        let r = unsafe { VirtQueue::from_raw(core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(), 0) };
        assert!(r.is_err());
    }

    #[test]
    fn dmabuf_messages_queue_fds_without_copying_pixels() {
        let buf = DmaBuf::from_memfd(
            core::ffi::CStr::from_bytes_with_nul(b"phoenix-emu-gpu-test\0").unwrap(),
            4096,
        )
        .unwrap();
        let mut params = WlParams { id: 0xff00_0010, stream: None };
        let add = params.add(&buf, 0, 0, 256, 0x0102_0304_0506_0708);
        assert_eq!(add.fds.len(), 1);
        // payload ends with modifier_hi (0x01020304) then modifier_lo (0x05060708)
        assert_eq!(&add.payload[add.payload.len() - 4..], &0x0506_0708u32.to_ne_bytes());
        assert_eq!(&add.payload[add.payload.len() - 8..add.payload.len() - 4], &0x0102_0304u32.to_ne_bytes());
        let create = params.create(64, 64, 0x34325241, 0);
        assert!(create.fds.is_empty());
        let attached = WlParams::attach_commit(0xff00_0020, 0xff00_0030, 0, 0);
        assert_eq!(attached.len(), 3);
        assert_eq!(attached[2].opcode, 6); // wl_surface.commit
    }

    #[test]
    fn present_paths_are_explicitly_todo() {
        // The skeleton must not pretend complete implementation.
        match SeamlessInput.key(30, true).unwrap_err() {
            Error::Protocol(m) => assert!(m.contains("TODO")),
            e => panic!("unexpected {e:?}"),
        }
        match (X11Dri3 { stream: connect_null(), setup_seq: 0 }).present(1, 2).unwrap_err() {
            Error::Protocol(m) => assert!(m.contains("TODO")),
            e => panic!("unexpected {e:?}"),
        }
    }

    #[cfg(test)]
    fn connect_null() -> std::os::unix::net::UnixStream {
        // A dummy connected pair; never written to in this test.
        let (a, _b) = std::os::unix::net::UnixStream::pair().unwrap();
        a
    }
}
