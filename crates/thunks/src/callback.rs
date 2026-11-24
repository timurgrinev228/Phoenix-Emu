//! Reverse callbacks: host-callable `extern "C"` trampolines.
//!
//! The JIT/main owns executable memory. This module never allocates or writes
//! executable memory: it asks for a native slot through [`CodeSlot`] and hands
//! back the address of one of a fixed set of Rust `extern "C"` trampolines
//! (monomorphized per pool slot). Each trampoline:
//!
//! 1. saves/retrieves the current guest thread context (thread-local),
//! 2. translates SysV `rdi..r9` / `xmm0..xmm7` back into `CpuState.x` / `FpRegs.v`,
//! 3. sets `pc` to the guest callback and calls [`GuestCall::call_guest`],
//! 4. converts the guest's `x0`/`v0` return back into SysV `rax`/`xmm0`.
//!
//! Host state is preserved by the Rust `extern "C"` calling convention itself
//! (callee-saved GPRs and the host FPU control word are never modified here);
//! the guest-side `CpuState` / [`FpRegs`] are snapshotted per thread and written
//! back after the callback so the JIT sees guest-side changes.
//!
//! Supported reverse callbacks: Wayland `wl_listener.notify`, Vulkan
//! `PFN_vkDebugUtilsMessengerCallbackEXT`, `PFN_vkAllocationFunction`, X11
//! event handlers. See [`crate::abi`] for the documented ABI gaps.

use std::cell::Cell;
use std::sync::{Mutex, OnceLock, RwLock};

use ir::CpuState;

use crate::abi::{
    build_layout, fill_guest_args_from_sysv, guest_return_to_host, AbiLayout, FpRegs, ReturnBits,
};
use crate::spec::ThunkSpec;

/// Number of reverse-callback trampolines. Small and fixed by design.
pub const POOL_SIZE: usize = 32;

/// JIT callback used by the trampoline to enter translated guest code.
///
/// `pc` is the AAPCS64 callback entry point; `ctx` points to a fully populated
/// [`CpuState`] that the dispatcher may modify (returns, sp, tpidr, ...).
pub trait GuestCall {
    fn call_guest(&self, pc: u64, ctx: *mut CpuState);
}

/// Callback to main/JIT for a native code slot. This crate only *records* the
/// address; it never writes executable bytes.
pub trait CodeSlot {
    /// Reserve a slot of at least `min_len` bytes; `None` if unavailable.
    fn alloc_slot(&mut self, min_len: usize) -> Option<usize>;
    /// Release a slot previously returned by [`CodeSlot::alloc_slot`].
    fn free_slot(&mut self, addr: usize);
}

/// No-op [`CodeSlot`] for hosts that use the Rust trampoline address directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullCodeSlot;
impl CodeSlot for NullCodeSlot {
    fn alloc_slot(&mut self, _min_len: usize) -> Option<usize> {
        None
    }
    fn free_slot(&mut self, _addr: usize) {}
}

/// Well-known reverse-callback families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackKind {
    WaylandListenerNotify,
    VkDebugUtilsMessenger,
    VkAllocation,
    X11EventHandler,
    Generic,
}

/// Best-effort classification of a callback spec by its name.
pub fn kind_for_name(name: &str) -> CallbackKind {
    let n = name.to_ascii_lowercase();
    if n.contains("wl_listener") || n.contains("wl_proxy_add_listener") {
        CallbackKind::WaylandListenerNotify
    } else if n.contains("debugutils") || n.contains("messenger") {
        CallbackKind::VkDebugUtilsMessenger
    } else if n.contains("allocation") || n.contains("allocfunction") {
        CallbackKind::VkAllocation
    } else if n.starts_with("xeventhandler") || n.contains("eventhandler") {
        CallbackKind::X11EventHandler
    } else {
        CallbackKind::Generic
    }
}

/// Errors from trampoline registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrampolineError {
    PoolFull,
    NotRegistered,
}

impl std::fmt::Display for TrampolineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PoolFull => write!(f, "reverse-callback trampoline pool is full ({POOL_SIZE} slots)"),
            Self::NotRegistered => write!(f, "trampoline slot is not registered"),
        }
    }
}
impl std::error::Error for TrampolineError {}

/// SysV return image. 16 bytes -> `rax` (INTEGER) + `xmm0` (SSE), so it never
/// triggers the hidden sret ABI. Returns >8-byte structs are a documented gap.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrampolineReturn {
    pub lo: u64,
    pub fp: f64,
}

impl From<ReturnBits> for TrampolineReturn {
    fn from(b: ReturnBits) -> Self {
        Self { lo: b.int, fp: f64::from_bits(b.fp) }
    }
}

/// Public description of one installed reverse-callback trampoline.
#[derive(Clone, Debug)]
pub struct TrampolineDescriptor {
    /// Pool slot index.
    pub id: u32,
    /// AAPCS64 entry point of the guest callback.
    pub guest_pc: u64,
    /// Signature of the callback.
    pub spec: ThunkSpec,
    /// Precomputed AAPCS64 <-> SysV placement map.
    pub layout: AbiLayout,
    /// Native slot address obtained from [`CodeSlot`]; 0 if none.
    /// Owned by the JIT — this crate never writes to it.
    pub host_addr: usize,
    /// Address of the Rust `extern "C"` trampoline. Cast this to the host's
    /// callback function-pointer type (e.g. `PFN_vkAllocationFunction`).
    pub trampoline_fn: usize,
    /// Recognized callback family.
    pub callback_kind: CallbackKind,
}

impl TrampolineDescriptor {
    /// A pointer suitable for passing to the host as a callback function.
    pub fn host_fn_ptr<T>(&self) -> Option<T> {
        if self.trampoline_fn == 0 {
            return None;
        }
        // SAFETY: `trampoline_fn` is the address of a Rust `extern "C"` fn.
        // The caller must cast to the correct host signature.
        Some(unsafe { std::mem::transmute_copy::<usize, T>(&self.trampoline_fn) })
    }
}

type GuestCallFn = fn(*mut (), u64, *mut CpuState);

struct TrampolineEntry {
    guest_pc: u64,
    spec: ThunkSpec,
    layout: AbiLayout,
    call_fn: GuestCallFn,
    call_ctx: *mut (),
}

// SAFETY: registration stores a `'static + Sync` dispatcher once, before the
// callback is published to the host. Entries are immutable afterwards and are
// only read under an RwLock. The user guarantees `call_ctx` remains valid.
unsafe impl Send for TrampolineEntry {}
unsafe impl Sync for TrampolineEntry {}

#[derive(Clone)]
struct TrampolineView {
    guest_pc: u64,
    ret: crate::spec::AbiType,
    layout: AbiLayout,
    call_fn: GuestCallFn,
    call_ctx: *mut (),
}

struct Slot {
    entry: RwLock<Option<TrampolineEntry>>,
}

static SLOTS: OnceLock<[Slot; POOL_SIZE]> = OnceLock::new();
// Serializes "find free slot" with "publish entry" (and with unregister).
// Without it two concurrent registrations can both observe the same empty
// slot and overwrite each other's trampoline.
static ALLOC_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn slots() -> &'static [Slot; POOL_SIZE] {
    SLOTS.get_or_init(|| std::array::from_fn(|_| Slot { entry: RwLock::new(None) }))
}

fn alloc_lock() -> &'static Mutex<()> {
    ALLOC_LOCK.get_or_init(|| Mutex::new(()))
}

// ---- current-guest-context bridge (thread local, set by main/JIT) ---------

thread_local! {
    static CURRENT_CTX: Cell<*mut CpuState> = const { Cell::new(std::ptr::null_mut()) };
    static CURRENT_FP: Cell<*mut FpRegs> = const { Cell::new(std::ptr::null_mut()) };
}

/// Install (or clear with null) the `CpuState` of the guest thread currently
/// running. Returns the previous pointer. The JIT calls this around guest
/// entry/exit so reverse callbacks inherit `sp`, `tpidr_el0`, etc.
pub fn set_current_context(p: *mut CpuState) -> *mut CpuState {
    CURRENT_CTX.with(|c| c.replace(p))
}

/// Borrow the current guest context pointer.
pub fn with_current_context<R>(f: impl FnOnce(*mut CpuState) -> R) -> R {
    CURRENT_CTX.with(|c| f(c.get()))
}

/// Companion to [`set_current_context`] for the FP/SIMD register file. The JIT
/// installs this so reverse callbacks see and update the guest's `v0..v31`.
pub fn set_current_fp(p: *mut FpRegs) -> *mut FpRegs {
    CURRENT_FP.with(|c| c.replace(p))
}

fn snapshot_fp(cpu: &CpuState) -> FpRegs {
    let mut fp = CURRENT_FP.with(|c| {
        let p = c.get();
        if p.is_null() { FpRegs::new() } else { unsafe { (*p).clone() } }
    });
    fp.fpsr = cpu.fpsr;
    fp.fpcr = cpu.fpcr;
    fp
}

fn write_back_fp(cpu: &mut CpuState, fp: &FpRegs) {
    cpu.fpsr = fp.fpsr;
    cpu.fpcr = fp.fpcr;
    CURRENT_FP.with(|c| {
        let p = c.get();
        if !p.is_null() { unsafe { *p = fp.clone() } }
    });
}

fn snapshot_context() -> CpuState {
    with_current_context(|p| {
        if p.is_null() {
            CpuState::new(0, 0, 0)
        } else {
            // SAFETY: main/JIT guarantees the pointer is a live CpuState for
            // the duration of the guest thread.
            unsafe { (*p).clone() }
        }
    })
}

fn write_back_context(cpu: &CpuState) {
    with_current_context(|p| {
        if !p.is_null() {
            // SAFETY: see `snapshot_context`.
            unsafe { *p = cpu.clone() }
        }
    })
}

// ---- the fixed pool --------------------------------------------------------

/// Fixed-size owner/factory for reverse-callback trampolines.
#[derive(Debug, Default)]
pub struct TrampolinePool {
    allocated: Mutex<Vec<usize>>,
}

impl TrampolinePool {
    pub fn new() -> Self {
        Self::default()
    }

    fn allocate_id(&self) -> Option<usize> {
        let mut owned = self.allocated.lock().unwrap();
        // Also respect slots claimed by any other pool instance (global pool).
        for (i, slot) in slots().iter().enumerate() {
            if slot.entry.read().unwrap().is_none() && !owned.contains(&i) {
                owned.push(i);
                return Some(i);
            }
        }
        None
    }

    /// Install a guest callback and return its descriptor.
    ///
    /// `call` must live for `'static` and be `Sync` (the host may invoke the
    /// trampoline from any of its threads). `code` is asked for a native slot;
    /// passing [`NullCodeSlot`] is fine if the JIT uses `trampoline_fn` directly.
    pub fn register<C>(
        &self,
        guest_pc: u64,
        spec: ThunkSpec,
        call: &'static C,
        code: &mut dyn CodeSlot,
    ) -> Result<TrampolineDescriptor, TrampolineError>
    where
        C: GuestCall + Sync + 'static,
    {
        let _alloc_guard = alloc_lock().lock().unwrap();
        let id = self.allocate_id().ok_or(TrampolineError::PoolFull)?;
        let layout = build_layout(spec.args);
        let entry = TrampolineEntry {
            guest_pc,
            spec,
            layout: layout.clone(),
            call_fn: invoke_guest::<C>,
            call_ctx: call as *const C as *mut (),
        };
        *slots()[id].entry.write().unwrap() = Some(entry);
        let host_addr = code.alloc_slot(0).unwrap_or(0);
        Ok(TrampolineDescriptor {
            id: id as u32,
            guest_pc,
            spec,
            layout,
            host_addr,
            trampoline_fn: trampoline_addr(id),
            callback_kind: kind_for_name(spec.name),
        })
    }

    /// Remove a registration and free its native slot.
    pub fn unregister(&self, desc: &TrampolineDescriptor, code: &mut dyn CodeSlot) {
        let _alloc_guard = alloc_lock().lock().unwrap();
        let id = desc.id as usize;
        if id < POOL_SIZE {
            *slots()[id].entry.write().unwrap() = None;
            self.allocated.lock().unwrap().retain(|&x| x != id);
            if desc.host_addr != 0 {
                code.free_slot(desc.host_addr);
            }
        }
    }

    /// Read back the descriptor for a slot (without the native slot address).
    pub fn descriptor(&self, id: usize) -> Option<TrampolineDescriptor> {
        let guard = slots().get(id)?.entry.read().unwrap();
        let e = guard.as_ref()?;
        Some(TrampolineDescriptor {
            id: id as u32,
            guest_pc: e.guest_pc,
            spec: e.spec,
            layout: e.layout.clone(),
            host_addr: 0,
            trampoline_fn: trampoline_addr(id),
            callback_kind: kind_for_name(e.spec.name),
        })
    }

    pub fn len(&self) -> usize {
        self.allocated.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn invoke_guest<C: GuestCall>(ctx: *mut (), pc: u64, cpu: *mut CpuState) {
    // SAFETY: ctx points to the `'static C` stored at registration.
    unsafe { (*(ctx as *const C)).call_guest(pc, cpu) }
}

/// Address of the Rust trampoline for pool slot `id` (0 if out of range).
pub fn trampoline_addr(id: usize) -> usize {
    macro_rules! addr_table {
        ( $id:expr => [ $($idx:literal),* $(,)? ] ) => {
            match $id { $( $idx => trampoline::<$idx> as *const () as usize, )* _ => 0 }
        };
    }
    addr_table!(id => [
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    ])
}

/// The universal SysV -> AAPCS64 -> SysV trampoline. One monomorphization per
/// pool slot; each has a distinct address so the host can hold several
/// callbacks at once. Extra/unused argument registers are ignored per `spec`.
pub extern "C" fn trampoline<const I: usize>(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    f0: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    f4: f64,
    f5: f64,
    f6: f64,
    f7: f64,
) -> TrampolineReturn {
    let view = {
        let guard = {
            let slots = slots();
            if I >= POOL_SIZE {
                return TrampolineReturn::default();
            }
            slots[I].entry.read().unwrap()
        };
        match guard.as_ref() {
            Some(e) => TrampolineView {
                guest_pc: e.guest_pc,
                ret: e.spec.ret,
                layout: e.layout.clone(),
                call_fn: e.call_fn,
                call_ctx: e.call_ctx,
            },
            None => return TrampolineReturn::default(),
        }
    };

    let mut cpu = snapshot_context();
    let mut fp = snapshot_fp(&cpu);
    let ints = [a0, a1, a2, a3, a4, a5];
    let sse = [
        f0.to_bits(), f1.to_bits(), f2.to_bits(), f3.to_bits(),
        f4.to_bits(), f5.to_bits(), f6.to_bits(), f7.to_bits(),
    ];
    let mut stack_writer = |_off: u32, _bytes: &[u8]| {
        // Gap: reverse-callback stack args are not written to guest memory.
    };
    fill_guest_args_from_sysv(&mut cpu, &mut fp, &view.layout, &ints, &sse, &mut stack_writer);
    cpu.pc = view.guest_pc;
    // Keep AAPCS64 link register sane for guest code that returns.
    cpu.x[30] = 0;

    (view.call_fn)(view.call_ctx, view.guest_pc, &mut cpu);

    // The JIT writes guest v0..v31 into CURRENT_FP while it runs. `fp` above
    // is only the pre-call snapshot; converting from it would hand the host
    // stale zeroes and then roll the guest's FP registers back.
    let fp_after = CURRENT_FP.with(|c| {
        let p = c.get();
        if p.is_null() { fp.clone() } else { unsafe { (*p).clone() } }
    });
    let bits = guest_return_to_host(&cpu, &fp_after, view.ret);
    write_back_fp(&mut cpu, &fp_after);
    write_back_context(&cpu);
    bits.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::AbiType;

    // The trampoline pool is process-global (extern "C" fns need stable
    // addresses), so tests that touch it must not interleave.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    struct Counter {
        calls: Mutex<u32>,
        last_pc: Mutex<u64>,
    }
    impl GuestCall for Counter {
        fn call_guest(&self, pc: u64, _ctx: *mut CpuState) {
            *self.calls.lock().unwrap() += 1;
            *self.last_pc.lock().unwrap() = pc;
        }
    }

    #[test]
    fn descriptor_construction() {
        let _guard = TEST_LOCK.lock().unwrap();
        static C: Counter = Counter { calls: Mutex::new(0), last_pc: Mutex::new(0) };
        let pool = TrampolinePool::new();
        let mut code = NullCodeSlot;
        let spec = ThunkSpec::as_callback(
            "wl_listener_notify",
            &[AbiType::Ptr, AbiType::Ptr],
            AbiType::Void,
            Some("libwayland-client.so.0"),
        );
        let d = pool.register(0x4000_1234, spec, &C, &mut code).unwrap();
        assert_eq!(d.id, 0);
        assert_eq!(d.guest_pc, 0x4000_1234);
        assert_eq!(d.callback_kind, CallbackKind::WaylandListenerNotify);
        assert_eq!(d.layout.slots.len(), 2);
        assert_eq!(d.trampoline_fn, trampoline::<0> as *const () as usize);
        assert_ne!(d.trampoline_fn, 0);
        assert_eq!(d.host_addr, 0);
        assert_eq!(pool.len(), 1);
        pool.unregister(&d, &mut code);
        assert!(pool.is_empty());
    }

    #[test]
    fn descriptor_readback_and_addresses_distinct() {
        let _guard = TEST_LOCK.lock().unwrap();
        static C: Counter = Counter { calls: Mutex::new(0), last_pc: Mutex::new(0) };
        let pool = TrampolinePool::new();
        let mut code = NullCodeSlot;
        let spec = ThunkSpec::as_callback("cb", &[AbiType::I32], AbiType::I32, None);
        let d0 = pool.register(0x1000, spec, &C, &mut code).unwrap();
        let d1 = pool.register(0x2000, spec, &C, &mut code).unwrap();
        assert_ne!(d0.trampoline_fn, d1.trampoline_fn);
        assert_eq!(trampoline_addr(0), d0.trampoline_fn);
        assert_eq!(trampoline_addr(31), trampoline::<31> as *const () as usize);
        assert_eq!(trampoline_addr(POOL_SIZE), 0);
        let read = pool.descriptor(d1.id as usize).unwrap();
        assert_eq!(read.guest_pc, 0x2000);
        pool.unregister(&d0, &mut code);
        pool.unregister(&d1, &mut code);
    }

    #[test]
    fn trampoline_dispatches_to_guest_and_converts_return() {
        let _guard = TEST_LOCK.lock().unwrap();
        static C: Counter = Counter { calls: Mutex::new(0), last_pc: Mutex::new(0) };
        *C.calls.lock().unwrap() = 0;
        *C.last_pc.lock().unwrap() = 0;
        let pool = TrampolinePool::new();
        let mut code = NullCodeSlot;
        let spec = ThunkSpec::as_callback(
            "vkAllocationFunction",
            &[AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::I32],
            AbiType::Ptr,
            Some("libvulkan.so.1"),
        );
        let d = pool.register(0xDEAD_BEEF, spec, &C, &mut code).unwrap();
        let id = d.id as usize;
        // Call the universal trampoline with SysV args (four integers).
        let r = match id {
            0 => trampoline::<0>(11, 22, 33, 44, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            1 => trampoline::<1>(11, 22, 33, 44, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            _ => unreachable!(),
        };
        assert_eq!(r.lo, 11); // first SysV arg (rdi) was placed in guest x0 and returned
        assert_eq!(*C.calls.lock().unwrap(), 1);
        assert_eq!(*C.last_pc.lock().unwrap(), 0xDEAD_BEEF);
        pool.unregister(&d, &mut code);
    }

    #[test]
    fn callback_kind_classification() {
        assert_eq!(kind_for_name("wl_listener_notify"), CallbackKind::WaylandListenerNotify);
        assert_eq!(kind_for_name("vkDebugUtilsMessengerCallbackEXT"), CallbackKind::VkDebugUtilsMessenger);
        assert_eq!(kind_for_name("vkAllocationFunction"), CallbackKind::VkAllocation);
        assert_eq!(kind_for_name("XEventHandler"), CallbackKind::X11EventHandler);
        assert_eq!(kind_for_name("mystery"), CallbackKind::Generic);
    }
}
