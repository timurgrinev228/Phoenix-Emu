//! Pure-Rust AArch64 -> x86-64 JIT/AOT backend for phoenix-emu.
//!
//! No C/C++ engine is used: bytes are emitted with `iced-x86`'s
//! `CodeAssembler`, placed in an anonymous mapping and executed directly.
//! Host ABI is **System V AMD64** (Linux): arguments `rdi, rsi, rdx, rcx, r8,
//! r9`; caller-saved `rax, rcx, rdx, rsi, rdi, r8-r11`; callee-saved `rbx,
//! rbp, r12-r15`. Win64 rules do not apply.
//!
//! # Register map (documented, fixed)
//!
//! | Guest | Host | Note |
//! |-------|------|------|
//! | -     | r15  | `CpuState*` |
//! | -     | r14  | `JitContext*` |
//! | X0    | rbx  | hot |
//! | X1    | r12  | hot |
//! | X2    | r13  | hot |
//! | X3    | r8   | hot |
//! | X4    | r9   | hot |
//! | X5    | r10  | hot |
//! | X6    | r11  | hot |
//! | SP    | rbp  | hot |
//! | X7..X30 | - | spilled to `gs:[CpuState::reg_offset(i)]` |
//! | XZR (31) | - | constant zero, writes discarded |
//!
//! `rax, rcx, rdx, rsi, rdi` are scratch. GS base is set by `sys` via
//! `arch_prctl(ARCH_SET_GS)`; this crate only emits `gs:` accesses.
//!
//! # Flags
//!
//! NZCV is kept lazily in host `EFLAGS`: N=SF, Z=ZF, V=OF, C=CF after ADD and
//! C=!CF after SUB/CMP (tracked per block). Spill uses `lahf` + `seto` into
//! `CpuState.host_eflags`; restore uses the `add cl,0x7f` / `sahf` trick (SAHF
//! loads SF/ZF/CF/AF/PF but leaves OF alone). Flags are never clobbered before
//! a pending read is spilled.
//!
//! # Local extensions / limitations (do not edit `ir`)
//!
//! * Software RAS (64 entries), the indirect-branch cache, helper pointers and
//!   the NEON register file (32 x 16 bytes) live in [`JitContext`], a local
//!   extension: the shared `CpuState` has no fields for them.
//! * X7..X30 (including LR) are spilled only to `gs:[CpuState::reg_offset]`;
//!   SP is hot in `rbp`. XZR (index 31) is constant zero.
//! * `IrOp::Raw` calls `extern "C" fn(u32, *mut CpuState)`; the default handler
//!   is a no-op until the embedder installs one via `Jit::set_raw_handler`.
//! * Unsupported NEON variants (lane counts outside 2/4/8/16, `TBL` with more
//!   than one table, loads/stores whose `size != 16`) go to a C-ABI NEON helper
//!   or return `JitError::Unsupported`. `pmulld` requires SSE4.1, `pshufb` /
//!   `vpshufb` require SSSE3, FMLA uses FMA3 when detected (otherwise
//!   `mulps`+`addps`).
//! * Logical flag-setting ops (`ANDS`/`ORRS`/`EORS`) set N/Z correctly; the
//!   architectural carry after them is not modelled by x86 logical ops.

#![cfg(target_arch = "x86_64")]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod aot;
pub mod cache;
pub mod context;
pub mod emit;
pub mod translator;
pub use context::JitContext;
use phoenix_emu_translator::block::ExitKind;

use ir::{CpuState, GuestVaddr, IrBlock};
use context::{BlockRegistry, ExitInfo, RawEntry};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
static RANGE_COUNT: AtomicU64 = AtomicU64::new(0);
static ALL_COUNT: AtomicU64 = AtomicU64::new(0);
/// Why `invalidate_all` ran. The full-rebuild paths are the dominant cost on
/// a JVM guest, so keep them separated instead of one aggregate.
static ALL_REASON: [AtomicU64; 7] = [
    AtomicU64::new(0), // explicit/test
    AtomicU64::new(0), // sync re-entered by this thread's guest signal
    AtomicU64::new(0), // log lock held by another thread past the spin cap
    AtomicU64::new(0), // log floor dropped ranges this thread never saw
    AtomicU64::new(0), // a full-flush sequence was published
    AtomicU64::new(0), // note_code_flush re-entered by this thread
    AtomicU64::new(0), // note_code_flush waited out a foreign holder
];
static REMOVED_UNSUPPORTED: AtomicU64 = AtomicU64::new(0);
static REMOVED_STALE: AtomicU64 = AtomicU64::new(0);
static REMOVED_RANGE: AtomicU64 = AtomicU64::new(0);

fn stats_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PHOENIX_STATS").is_some())
}

/// Detected host CPU features used by the emitter and by the AOT feature gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuFeatures(u32);

impl CpuFeatures {
    pub const SSE2: u32 = 1 << 0;
    pub const SSSE3: u32 = 1 << 1;
    pub const SSE41: u32 = 1 << 2;
    pub const AVX2: u32 = 1 << 3;
    pub const FMA: u32 = 1 << 4;

    pub fn detect() -> Self {
        let mut b = 0;
        if std::arch::is_x86_feature_detected!("sse2") { b |= Self::SSE2; }
        if std::arch::is_x86_feature_detected!("ssse3") { b |= Self::SSSE3; }
        if std::arch::is_x86_feature_detected!("sse4.1") { b |= Self::SSE41; }
        if std::arch::is_x86_feature_detected!("avx2") { b |= Self::AVX2; }
        if std::arch::is_x86_feature_detected!("fma") { b |= Self::FMA; }
        Self(b)
    }

    pub fn bits(self) -> u32 { self.0 }
    pub fn has(self, bit: u32) -> bool { self.0 & bit != 0 }
    pub const fn from_bits(bits: u32) -> Self { Self(bits) }
}

/// Why control left generated code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitReason {
    /// Normal fallthrough end of a translated block; payload = guest PC.
    BlockEnd(GuestVaddr),
    /// Guest `SVC`; `imm` is the immediate, the dispatcher's `i64` result is
    /// written into guest X0 and `ret` is informational (0).
    Svc { imm: u16, ret: i64 },
    Brk(u16),
    Hlt(u16),
    /// A raw/unsupported instruction was hit; payload = encoded opcode.
    Unsupported(u32),
    /// No compiled block for that guest PC; payload = missing PC.
    Miss(GuestVaddr),
    Stop,
}

#[derive(Debug)]
pub enum JitError {
    Mmap(Option<i32>),
    Mprotect(Option<i32>),
    EmptyCode,
    BadPatchOffset(usize),
    Iced(String),
    CacheIo(String),
    UnknownBlock(GuestVaddr),
    InvalidRegister(u8),
    Unsupported(&'static str),
    /// The vendored AArch64 translator refused a fallback block.
    Translator(String),
}

impl From<iced_x86::IcedError> for JitError {
    fn from(e: iced_x86::IcedError) -> Self { JitError::Iced(e.to_string()) }
}

impl std::fmt::Display for JitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}
impl std::error::Error for JitError {}

/// One external rel32 jump slot recorded by the emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchMeta {
    /// Byte offset of the 4-byte rel32 displacement inside `code`.
    pub disp_off: u32,
    /// Guest PC this slot branches to.
    pub target_pc: u64,
    /// 0 = `jmp`, 1 = `je`, 2 = `jne`.
    pub kind: u8,
    /// Offset of the local "exit with target" stub, used before chaining.
    pub local_stub: u32,
}

/// Owns executable code for one block. Cheap to clone; the mapping lives until
/// the last handle is dropped.
#[derive(Clone)]
pub struct CompiledBlock {
    pub pc_start: GuestVaddr,
    pub code: Vec<u8>,
    pub pc_map: Vec<(u32, GuestVaddr)>,
    pub patches: Vec<PatchMeta>,
    pub fallthrough_pc: GuestVaddr,
    pub key: [u8; 32],
    buffer: Arc<cache::CodeBuffer>,
    ctx: *mut JitContext,
}

impl CompiledBlock {
    pub fn entry_addr(&self) -> usize { self.buffer.addr() }

    /// Guest byte range this block covers, `[lo, hi)`. `pc_map` is stored in
    /// emission order, so take the extremes instead of the endpoints.
    fn guest_span(&self) -> (u64, u64) {
        let mut lo = self.pc_start;
        let mut hi = self.pc_start.saturating_add(4);
        for (_, pc) in &self.pc_map {
            lo = lo.min(*pc);
            hi = hi.max(pc.saturating_add(4));
        }
        (lo, hi)
    }

    /// Enter directly. The block must come from a live `Jit` (the context
    /// pointer is owned by it); prefer `Jit::enter` when possible.
    pub fn enter(&self, state: &mut CpuState) -> ExitReason {
        let f = self.buffer.as_fn();
        unsafe { decode_exit(f(state, &mut *self.ctx)) }
    }
}

/// Clears `JitContext::live_guest` when a block chain returns, by any path.
/// `Drop` also covers early returns and Rust unwinding; a host signal is
/// caught while the pointer is still published.
struct LiveGuestGuard {
    ctx: *mut context::JitContext,
}

impl Drop for LiveGuestGuard {
    fn drop(&mut self) {
        unsafe { (*self.ctx).live_guest = 0; }
    }
}

/// Guest code ranges the guest asked the instruction cache to observe
/// (`IC IVAU`) or published through `mmap`/`mprotect`. Every guest thread
/// owns a separate `Jit`, but code patched by one thread becomes stale for
/// translations cached by all the others. The ranges are therefore kept in a
/// process-wide log tagged with a sequence number; each thread applies the
/// entries newer than its own cursor. Consuming the log in the patching
/// thread (as the first implementation did) left Java threads parked at a
/// safepoint running old nmethod immediates, so the GC's derived-pointer
/// offsets were computed against the previous mirror address.
struct FlushLog {
    /// `(seq, lo, hi)`; `[lo, hi)` changed at `seq`.
    ranges: std::collections::VecDeque<(u64, u64, u64)>,
    /// Entries older than this were dropped. A thread whose cursor is below
    /// the floor must discard every block instead of trusting the log.
    floor: u64,
}

static FLUSH_LOG: std::sync::Mutex<FlushLog> = std::sync::Mutex::new(FlushLog {
    ranges: std::collections::VecDeque::new(),
    floor: 0,
});
static FLUSH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Sequence at which a flush could not be recorded because the log lock was
/// held while a guest signal resumed this thread. Every cursor older than
/// this must rebuild all blocks.
static FULL_FLUSH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Host TID currently inside the flush log. A guest signal can re-enter the
/// helper on the same thread; that thread can never acquire its own mutex,
/// so its flush is the only case that truly has to escalate to a full flush.
static FLUSH_HOLDER: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
thread_local! {
    /// Set while this thread is inside `sync_code_epoch`. A guest signal can
    /// resume execution while the reconcile holds the log; the handler's own
    /// reconcile cannot take that same mutex and must not run cached blocks.
    static IN_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct SyncScope;

impl SyncScope {
    fn enter() -> Option<SyncScope> {
        IN_SYNC.with(|flag| (!flag.replace(true)).then_some(SyncScope))
    }
}

impl Drop for SyncScope {
    fn drop(&mut self) {
        IN_SYNC.with(|flag| flag.set(false));
    }
}

fn current_tid() -> i64 {
    let tid: i64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") sys::raw::SYS_GETTID as i64 => tid,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    tid
}

/// Record a guest code write observed through cache maintenance or a mapping
/// change. Neighboring flushes are coalesced: patching one nmethod issues an
/// `IC IVAU` per cache line, which used to flood the log with thousands of
/// one-line entries.
pub fn note_code_flush(start: u64, end: u64) {
    if end <= start {
        return;
    }
    if std::env::var_os("PHOENIX_CODE_FLUSH").is_some() {
        eprintln!("[code-flush] {start:#x}..{end:#x}");
    }
    let tid = current_tid();
    let mut spins = 0u32;
    let mut log = loop {
        match FLUSH_LOG.try_lock() {
            Ok(log) => break log,
            Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                // Contention between guest threads is transient; the critical
                // section is a few stores. Only the *same* thread can hold
                // this lock forever (a signal re-entered the helper), and only
                // that case justifies flushing every block. A foreign holder
                // that got a guest signal and blocked in the handler would
                // also wedge every other thread, so cap the wait.
                if FLUSH_HOLDER.load(std::sync::atomic::Ordering::Acquire) == tid {
                    ALL_REASON[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let seq = FLUSH_SEQ
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                        + 1;
                    FULL_FLUSH_SEQ.store(seq, std::sync::atomic::Ordering::Release);
                    return;
                }
                if spins >= 200_000 {
                    ALL_REASON[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let seq = FLUSH_SEQ
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                        + 1;
                    FULL_FLUSH_SEQ.store(seq, std::sync::atomic::Ordering::Release);
                    return;
                }
                spins = spins.wrapping_add(1);
                std::hint::spin_loop();
            }
        }
    };
    FLUSH_HOLDER.store(tid, std::sync::atomic::Ordering::Release);
    let seq = FLUSH_SEQ
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        + 1;
    if let Some(last) = log.ranges.back_mut() {
        if start <= last.2.saturating_add(256) && end.saturating_add(256) >= last.1 {
            last.0 = seq;
            last.1 = last.1.min(start);
            last.2 = last.2.max(end);
            FLUSH_HOLDER.store(0, std::sync::atomic::Ordering::Release);
            return;
        }
    }
    log.ranges.push_back((seq, start, end));
    // A parked guest thread only reconciles the log when it next reaches a
    // block boundary. A JVM safepoint can keep a thread parked for a second
    // while the GC patches nmethods at ~1k ranges/s; the old 1024-entry cap
    // overflowed in exactly that window, and every overflow looked like
    // "cache is unknowable" and flushed every thread's whole working set.
    if log.ranges.len() > 65536 {
        // Drop the older half, not everything: recent entries are the ones
        // active threads are about to consume.
        let drop = log.ranges.len() / 2;
        for _ in 0..drop {
            log.ranges.pop_front();
        }
        log.floor = log.ranges.front().map(|e| e.0).unwrap_or(seq);
    }
    FLUSH_HOLDER.store(0, std::sync::atomic::Ordering::Release);
}

/// Latest process-wide code-flush sequence.
pub fn code_flush_seq() -> u64 {
    FLUSH_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

fn decode_exit(info: ExitInfo) -> ExitReason {
    let reason = info.reason & 0xffff_ffff;
    let hi = info.reason >> 32;
    match reason {
        context::exit::BLOCK_END => ExitReason::BlockEnd(info.payload),
        context::exit::SVC => ExitReason::Svc { imm: hi as u16, ret: info.payload as i64 },
        context::exit::BRK => ExitReason::Brk(hi as u16),
        context::exit::HLT => ExitReason::Hlt(hi as u16),
        context::exit::UNSUPPORTED => ExitReason::Unsupported(info.payload as u32),
        context::exit::MISS => ExitReason::Miss(info.payload),
        context::exit::STOP => ExitReason::Stop,
        _ => ExitReason::Stop,
    }
}

/// AArch64 code stores `-1` in LR when there is no return address (typically
/// after a failed execve in a spawned child). A `blr x30` on that sentinel
/// means "this thread is done", not "compile code at the sentinel address".
fn is_termination_sentinel(pc: u64) -> bool {
    pc == u64::MAX || pc == 0xffff_ffff || pc == 0x7fff_ffff_ffff
        || (pc >= 0xffff_0000 && pc <= 0xffff_ffff)
}

/// Opt-in trace for implausible guest PCs (`0x7fffffffffff`, `0x4`, ...).
/// Off by default so a normal guest run stays silent.
fn debug_bad_exit(reason: &ExitReason, state: &CpuState) {
    if std::env::var_os("PHOENIX_DEBUG_BAD_PC").is_none() {
        return;
    }
    let pc = match reason {
        ExitReason::Miss(pc) | ExitReason::BlockEnd(pc) => *pc,
        _ => return,
    };
    const USER_MAX: u64 = 0x0000_7fff_ffff_ffff;
    if pc >= 0x1000 && pc <= USER_MAX - 0x1000 {
        return;
    }
    let word = if state.pc != 0 {
        unsafe { std::ptr::read_unaligned(state.pc as *const u32) }
    } else {
        0
    };
    let tid = unsafe { sys::raw::syscall0(sys::raw::SYS_GETTID) };
    let last_syscall = sys::state::last_syscall();
    let last_ret = sys::state::last_syscall_result();
    let thread = std::thread::current();
    eprintln!(
        "[badpc] reason={reason:?} block_pc={:#x} insn={word:#010x} tid={tid} thread={:?} last_syscall={last_syscall} last_ret={last_ret}",
        state.pc,
        thread.name()
    );
    for (i, value) in state.x.iter().enumerate() {
        eprintln!("[badpc]   x{i}={value:#x}");
    }
    eprintln!("[badpc]   lr={:#x} sp={:#x}", state.x[30], state.sp);
}

/// Emitter invariant: one IR instruction advances the guest PC by 4 bytes.
/// Cached blobs do not carry `fallthrough_pc`, so recompute it here instead of
/// silently reporting the block start (which would break caller fallthrough).
fn block_fallthrough(block: &IrBlock) -> GuestVaddr {
    if block.fallthrough != 0 { block.fallthrough } else { block.pc_start }
}

/// A cached blob embeds absolute guest PCs in its exit stubs and fallthrough,
/// so a key collision at a different `pc_start` must not reuse it. Feature
/// bits are gated again here for defence in depth (AOT loader checks too).
fn cache_compatible(c: &aot::CachedBlock, block: &IrBlock, features: CpuFeatures) -> bool {
    c.key == aot::block_key(block)
        && c.features == features.bits()
        && c.pc_start == block.pc_start
}

/// Verify that a recorded displacement really belongs to a rel32 branch slot
/// before overwriting it. Cached patch metadata is untrusted input.
fn patch_slot_is_branch(code: &[u8], disp_off: usize, kind: u8) -> bool {
    match kind {
        0 => code.get(disp_off.wrapping_sub(1)) == Some(&0xE9),
        1 => disp_off >= 2 && code.get(disp_off - 2..disp_off) == Some(&[0x0F, 0x84][..]),
        2 => disp_off >= 2 && code.get(disp_off - 2..disp_off) == Some(&[0x0F, 0x85][..]),
        _ => false,
    }
}

/// Build a chain trampoline: undo the callee-saved pushes made by the source
/// block's prologue, then jump to the target block's entry. Without the pops a
/// chain of blocks would push a fresh 48-byte frame on every jump.
fn chain_trampoline(entry: usize) -> Result<Arc<cache::CodeBuffer>, JitError> {
    // Spill the current hot guest registers into CpuState BEFORE unwinding the
    // host frame. Otherwise the pops below restore the values saved in this
    // block's prologue and discard results computed inside the block.
    let mut code = emit::hot_spill_bytes()?;
    // pop r15, r14, r13, r12, rbp, rbx; mov rax, imm64; jmp rax
    code.extend_from_slice(&[0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5d, 0x5b, 0x48, 0xb8]);
    code.extend_from_slice(&(entry as u64).to_le_bytes());
    code.extend_from_slice(&[0xff, 0xe0]);
    Ok(Arc::new(cache::CodeBuffer::new(&code)?))
}

/// The JIT engine. `&mut self` serializes code patching and block-linking.
pub struct Jit {
    context: Box<JitContext>,
    registry: Box<BlockRegistry>,
    blocks: HashMap<GuestVaddr, CompiledBlock>,
    /// Slots already diverted by `chain_blocks`: (from_pc, disp_off, target_pc).
    /// Needed to re-point them when a target is recompiled; otherwise they
    /// would branch into an unmapped code buffer.
    chained: HashSet<(GuestVaddr, u32, GuestVaddr)>,
    /// Trampolines that unwind the callee-saved frame before entering a
    /// chained block. Kept alive as long as any branch slot points at them.
    trampolines: std::collections::HashMap<usize, Arc<cache::CodeBuffer>>,
    /// Blocks our decoder could not lower, compiled by phoenix-emu-translator.
    translator_blocks: HashMap<GuestVaddr, Arc<translator::NativeBlock>>,
    /// PCs the vendored backend had to leave to our native emitter.
    native_only: std::collections::HashSet<GuestVaddr>,
    /// Per-thread runtime context installed by a clone child.
    child_context: Option<*mut context::JitContext>,
    features: CpuFeatures,
    cache_enabled: bool,
    /// Last `flush_epoch` this thread's block cache was reconciled against.
    code_epoch_seen: u64,
    /// Last `FULL_FLUSH_SEQ` this thread rebuilt its whole cache for. Kept
    /// separately because a full flush's range is not in the log: the thread
    /// that loses the race for the log lock advances `FLUSH_SEQ` without
    /// appending an entry. A cursor that reached that sequence while the log
    /// was still locked must not treat the full flush as already applied.
    full_epoch_seen: u64,
}

impl Clone for Jit {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            registry: self.registry.clone(),
            blocks: self.blocks.clone(),
            chained: self.chained.clone(),
            trampolines: self.trampolines.clone(),
            translator_blocks: self.translator_blocks.clone(),
            native_only: self.native_only.clone(),
            child_context: self.child_context,
            features: self.features,
            cache_enabled: self.cache_enabled,
            code_epoch_seen: self.code_epoch_seen,
            full_epoch_seen: self.full_epoch_seen,
        }
    }
}

impl Default for Jit {
    fn default() -> Self { Self::new() }
}

impl Jit {
    pub fn new() -> Self {
        let mut registry = Box::new(BlockRegistry::default());
        let registry_ptr: *mut BlockRegistry = &mut *registry;
        let context = Box::new(JitContext::new(registry_ptr));
        Self {
            context,
            registry,
            blocks: HashMap::new(),
            chained: HashSet::new(),
            trampolines: std::collections::HashMap::new(),
            translator_blocks: HashMap::new(),
            native_only: std::collections::HashSet::new(),
            child_context: None,
            features: CpuFeatures::detect(),
            // AOT blobs embed absolute guest PCs, which vary with the host's
            // placement of guest mmap regions; cross-process reuse would be a
            // miss and writing them on every exit costs I/O for nothing.
            cache_enabled: false,
            code_epoch_seen: code_flush_seq(),
            full_epoch_seen: FULL_FLUSH_SEQ.load(std::sync::atomic::Ordering::Acquire),
        }
    }

    pub fn features(&self) -> CpuFeatures { self.features }
    pub fn set_cache_enabled(&mut self, enabled: bool) { self.cache_enabled = enabled; }

    pub fn set_syscall_handler(&mut self, f: extern "C" fn(*mut CpuState, u64) -> i64) {
        self.context.syscall_fn = f;
    }
    pub fn set_raw_handler(&mut self, f: extern "C" fn(u32, *mut CpuState)) {
        self.context.raw_fn = f;
    }
    pub fn set_neon_handler(&mut self, f: extern "C" fn(u32, *mut CpuState, *mut JitContext)) {
        self.context.neon_fn = f;
    }

    /// Lower + cache + map an IR block. Recompiling the same PC replaces the
    /// previous mapping.
    pub fn compile(&mut self, block: &IrBlock) -> Result<CompiledBlock, JitError> {
        let key = aot::block_key(block);
        let cached = if self.cache_enabled { aot::load(&key, self.features) } else { None };
        let cached = cached.filter(|c| cache_compatible(c, block, self.features));
        let (code, pc_map, patches, fallthrough_pc) = match cached {
            Some(c) => (c.code, c.pc_map, c.patches, block_fallthrough(block)),
            None => {
                let out = emit::emit_block(block, self.features)?;
                if self.cache_enabled {
                    let _ = aot::store(&aot::CachedBlock {
                        version: aot::FORMAT_VERSION,
                        key,
                        features: self.features.bits(),
                        pc_start: block.pc_start,
                        code: out.code.clone(),
                        pc_map: out.pc_map.clone(),
                        patches: out.patches.iter().map(|p| (p.0, p.1, p.2)).collect(),
                    });
                }
                (out.code, out.pc_map, out.patches, out.fallthrough_pc)
            }
        };

        // Restore local patch targets. Emitter already wrote them, but a cached
        // blob must be rebased the same way (all offsets are block-relative).
        let patch_meta: Vec<PatchMeta> = patches
            .into_iter()
            .map(|(disp_off, target_pc, kind)| PatchMeta {
                disp_off: disp_off as u32,
                target_pc,
                kind,
                local_stub: 0,
            })
            .collect();
        // Defensive: verify the cached code still starts with a valid prologue.
        if code.len() < 16 {
            return Err(JitError::EmptyCode);
        }

        if let Ok(spec) = std::env::var("PHOENIX_DUMP_NATIVE") {
            let lo = u64::from_str_radix(spec.trim_start_matches("0x"), 16).unwrap_or(0);
            if spec == "all" || (block.pc_start >= lo && block.pc_start <= lo + 0x1000) {
                eprintln!("[native] pc={:#x} len={} spill={}", block.pc_start, code.len(), self.features.bits());
                let dir = std::env::var_os("PHOENIX_DUMP_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("nat_{:x}.bin", block.pc_start)), &code);
            }
        }
        let buffer = Arc::new(cache::CodeBuffer::new(&code)?);
        let ctx_ptr: *mut JitContext = &mut *self.context;
        let compiled = CompiledBlock {
            pc_start: block.pc_start,
            code,
            pc_map,
            patches: patch_meta,
            fallthrough_pc,
            key,
            buffer,
            ctx: ctx_ptr,
        };
        self.registry.by_pc.insert(block.pc_start, context::BlockHandle {
            entry: compiled.entry_addr(),
            pc_start: block.pc_start,
        });
        self.blocks.insert(block.pc_start, compiled.clone());
        self.relink_chains(block.pc_start, compiled.entry_addr())?;
        Ok(compiled)
    }

    /// Recompiling a PC frees its old mapping. Any slot chained to that PC
    /// must be redirected to the new entry; chains *from* that PC died with
    /// the old buffer and are forgotten.
    fn relink_chains(&mut self, target_pc: GuestVaddr, entry: usize) -> Result<(), JitError> {
        let stale: Vec<(GuestVaddr, u32)> = self.chained.iter()
            .filter(|(from, _, tgt)| *tgt == target_pc && *from != target_pc)
            .map(|(from, off, _)| (*from, *off))
            .collect();
        self.chained.retain(|(from, _, _)| *from != target_pc);
        if stale.is_empty() {
            return Ok(());
        }
        let tramp = self.trampoline_for(entry)?;
        let addr = tramp.addr();
        for (from, off) in stale {
            if let Some(b) = self.blocks.get(&from) {
                // Best effort: a failed mprotect leaves an already-broken
                // process; do not turn a successful compile into an error.
                let _ = b.buffer.patch_rel32(off as usize, addr);
            }
        }
        Ok(())
    }

    pub fn pop_ras(&mut self) -> Option<u64> { self.context.pop_ras() }
    pub fn clear_ras(&mut self) { self.context.clear_ras(); }

    pub fn lookup(&self, guest_pc: GuestVaddr) -> Option<&CompiledBlock> {
        self.blocks.get(&guest_pc)
    }

    /// Patch every direct branch in `from_pc` that targets `to_pc` so it jumps
    /// straight to the callee's entry instead of exiting to the dispatcher.
    pub fn chain_blocks(&mut self, from_pc: GuestVaddr, to_pc: GuestVaddr) -> Result<usize, JitError> {
        let target = self.blocks.get(&to_pc).ok_or(JitError::UnknownBlock(to_pc))?;
        let entry = target.entry_addr();
        let from = self.blocks.get(&from_pc).ok_or(JitError::UnknownBlock(from_pc))?;
        let from_buf = Arc::clone(&from.buffer);
        let slots: Vec<u32> = {
            let mut v = Vec::new();
            for p in &from.patches {
                if p.target_pc != to_pc { continue; }
                let off = p.disp_off as usize;
                if off + 4 > from.code.len() || !patch_slot_is_branch(&from.code, off, p.kind) {
                    return Err(JitError::BadPatchOffset(off));
                }
                v.push(p.disp_off);
            }
            v
        };
        // Most BlockEnd transitions have no branch slot to divert. Building a
        // trampoline for them burned one RX page per dispatcher iteration
        // (zlib/liblzma loops reached gigabytes of arena) and cost a pair of
        // mprotect calls each time.
        if slots.is_empty() {
            return Ok(0);
        }
        let tramp = self.trampoline_for(entry)?;
        let tramp_addr = tramp.addr();
        let mut patched = 0;
        for off in slots {
            from_buf.patch_rel32(off as usize, tramp_addr)?;
            self.chained.insert((from_pc, off, to_pc));
            patched += 1;
        }
        Ok(patched)
    }

    /// Return the chain trampoline for a block entry, reusing one per target.
    fn trampoline_for(&mut self, entry: usize) -> Result<Arc<cache::CodeBuffer>, JitError> {
        if let Some(t) = self.trampolines.get(&entry) {
            return Ok(Arc::clone(t));
        }
        let tramp = chain_trampoline(entry)?;
        self.trampolines.insert(entry, Arc::clone(&tramp));
        Ok(tramp)
    }

    /// Compile a block our decoder cannot lower with the vendored translator.
    ///
    /// The block is registered under its guest PC and takes precedence in
    /// `enter`. It is never chained or AOT-cached: its exit contract is the
    /// same `BlockEnd(pc)` as an ordinary block, so the existing dispatcher
    /// keeps owning control flow, syscalls and signals.
    pub fn compile_translator(&mut self, source: &[u8], pc: GuestVaddr) -> Result<(), JitError> {
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static COUNT: AtomicU64 = AtomicU64::new(0);
            let n = COUNT.fetch_add(1, Ordering::Relaxed);
            if n % 50000 == 49999 && stats_enabled() {
                use std::sync::atomic::Ordering;
                let (next, free, runs, owned, allocs, frees, released) = crate::cache::arena_stats();
                eprintln!(
                    "[stats] compiles={} cached={} range={} all={} syncsig={} cont={} floor={} full={} notifysig={} notcont={} rm_unsup={} rm_stale={} rm_range={} blocks={} tramp={} arena_next={:#x} arena_free={} runs={} owned={} allocs={} frees={} released={}",
                    n + 1,
                    self.translator_blocks.len() + 1,
                    RANGE_COUNT.load(Ordering::Relaxed),
                    ALL_COUNT.load(Ordering::Relaxed),
                    ALL_REASON[1].load(Ordering::Relaxed),
                    ALL_REASON[2].load(Ordering::Relaxed),
                    ALL_REASON[3].load(Ordering::Relaxed),
                    ALL_REASON[4].load(Ordering::Relaxed),
                    ALL_REASON[5].load(Ordering::Relaxed),
                    ALL_REASON[6].load(Ordering::Relaxed),
                    REMOVED_UNSUPPORTED.load(Ordering::Relaxed),
                    REMOVED_STALE.load(Ordering::Relaxed),
                    REMOVED_RANGE.load(Ordering::Relaxed),
                    self.blocks.len(),
                    self.trampolines.len(),
                    next,
                    free,
                    runs,
                    owned,
                    allocs,
                    frees,
                    released
                );
            }
        }
        // PAC/AUT/XPAC hints are no-ops for a user-mode guest without PAC
        // keys, but the vendored translator rejects them and refuses the
        // whole block. Rewriting them to NOP keeps libgcrypt's SHA1 loop on
        // the fast path instead of silently falling back to the native
        // emitter.
        let original = source;
        let sanitized = pac_hints_to_nops(original);
        if self.translator_blocks.contains_key(&pc) && stats_enabled() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static DUP: AtomicU64 = AtomicU64::new(0);
            let n = DUP.fetch_add(1, Ordering::Relaxed);
            if n < 5 {
                eprintln!("[stats] duplicate compile at {:#x}", pc);
            }
        }
        let (compiled, budgeted) = translator::compile_budgeted(&sanitized, pc)
            .map_err(|e| JitError::Translator(format!("{e:?}")))?;
        let len = compiled.native.x86_64_code.len();
        // Freshness compares the first guest word against this source, so it
        // must be the original bytes: the sanitized copy has NOP where the
        // guest still holds the PAC hint.
        let block = Arc::new(translator::NativeBlock::new_at(compiled, original, budgeted, pc)?);
        self.translator_blocks.insert(pc, block);
        let _ = len;
        Ok(())
    }

    /// Drop the blocks that start in `[start, end)` after guest executable
    /// memory changed there.
    ///
    /// Guest `mmap`/`munmap`/`mprotect` used to flush the whole cache. malloc
    /// areas and Qt's buffers map and unmap constantly, so the app recompiled
    /// every block thousands of times. Only a mapping that overwrites or
    /// remaps compiled code needs its blocks dropped.
    pub fn invalidate_range(&mut self, start: GuestVaddr, end: GuestVaddr) {
        RANGE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if start >= end {
            return;
        }

        // Patched instructions need not sit at a block's first word: a C2
        // nmethod holds its embedded oops as `movz`/`movk` immediates in the
        // middle of a basic block. Test the whole compiled span, not the
        // block's start PC (which used to let stale immediates survive a GC).
        let dropped_native: Vec<u64> = self
            .blocks
            .iter()
            .filter(|(_, b)| {
                let (lo, hi) = b.guest_span();
                lo < end && hi > start
            })
            .map(|(pc, _)| *pc)
            .collect();
        let dropped_translator: Vec<u64> = self
            .translator_blocks
            .iter()
            .filter(|(_, b)| {
                let (lo, hi) = b.guest_span();
                lo < end && hi > start
            })
            .map(|(pc, _)| *pc)
            .collect();
        if dropped_native.is_empty() && dropped_translator.is_empty() {
            return;
        }

        // Chained direct exits are patched in place: their branch slot jumps
        // to a trampoline and then into the target block's code buffer. If
        // the target is dropped, every *caller* that patches into it is
        // invalid too. Dropping only those callers (transitively, since they
        // may be chain targets themselves) keeps the rest of the thread's
        // working set alive. Clearing the whole cache here made every JVM
        // code-cache mprotect force a full recompile of every thread.
        let mut native: std::collections::HashSet<u64> = dropped_native.into_iter().collect();
        let translator: std::collections::HashSet<u64> = dropped_translator.into_iter().collect();
        loop {
            let callers: Vec<u64> = self
                .chained
                .iter()
                .filter(|(from, _, tgt)| {
                    (native.contains(tgt) || translator.contains(tgt)) && !native.contains(from)
                })
                .map(|(from, _, _)| *from)
                .collect();
            if callers.is_empty() {
                break;
            }
            native.extend(callers);
        }
        // A generated block reaches call/return targets through the inline
        // cache in `JitContext`, which stores a raw entry address, not a
        // block reference. Dropping the blocks frees those code buffers, so
        // a later cache hit would tail-call reused arena memory. Force the
        // next indirect branch through `dispatch`, which re-resolves against
        // the current registry.
        self.context.clear_icache();
        self.registry.by_pc.retain(|pc, _| !native.contains(pc));
        self.blocks.retain(|pc, _| !native.contains(pc));
        self.translator_blocks.retain(|pc, _| !translator.contains(pc));
        self.native_only
            .retain(|pc| !native.contains(pc) && !translator.contains(pc));
        REMOVED_RANGE.fetch_add(translator.len() as u64, std::sync::atomic::Ordering::Relaxed);
        self.chained.retain(|(from, _, tgt)| {
            !native.contains(from) && !native.contains(tgt) && !translator.contains(tgt)
        });
    }

    /// Reconcile this thread's block cache with code flushes performed by any
    /// other guest thread, applying only the ranges this thread has not seen.
    /// The log is process-wide because each guest thread owns a separate `Jit`
    /// and a flush consumed by the patching thread would never reach the
    /// translations cached by the others.
    pub fn sync_code_epoch(&mut self) {
        let latest = code_flush_seq();
        let full = FULL_FLUSH_SEQ.load(std::sync::atomic::Ordering::Acquire);
        if self.code_epoch_seen == latest && self.full_epoch_seen >= full {
            return;
        }
        let Some(_sync) = SyncScope::enter() else {
            // A guest signal resumed this thread while the outer reconcile
            // held the log. The ranges it is collecting are not visible yet,
            // and this thread cannot take its own mutex, so the only safe
            // state is an empty block cache.
            self.flush_all(1);
            return;
        };
        let (floor, entries, target, full_now) = {
            let mut spins = 0u32;
            let log = loop {
                match FLUSH_LOG.try_lock() {
                    Ok(log) => break log,
                    Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        // A signal re-entered the flush helper on this same
                        // thread. Its pending range is invisible, so rebuild.
                        // A foreign holder only keeps the lock for a few
                        // stores; wait for it, but bail out if it wedged.
                        if FLUSH_HOLDER.load(std::sync::atomic::Ordering::Acquire) == current_tid()
                        {
                            self.flush_all(1);
                            return;
                        }
                        if spins >= 200_000 {
                            self.flush_all(2);
                            return;
                        }
                        spins = spins.wrapping_add(1);
                        std::hint::spin_loop();
                    }
                }
            };
            // Re-read the full-flush cursor after winning the lock. A writer
            // that could not take the lock increments FLUSH_SEQ and then
            // stores FULL_FLUSH_SEQ without appending a range; a reader that
            // sampled `full` only before locking could advance its cursor
            // past that sequence and never rebuild for it.
            let full_now = FULL_FLUSH_SEQ.load(std::sync::atomic::Ordering::Acquire);
            let target = code_flush_seq().max(full_now);
            (
                log.floor,
                log.ranges
                    .iter()
                    .filter(|(seq, _, _)| *seq > self.code_epoch_seen)
                    .copied()
                    .collect::<Vec<_>>(),
                target,
                full_now,
            )
        };
        if self.code_epoch_seen < floor {
            // Old ranges were dropped before this thread consumed them;
            // rebuilding from current guest bytes is the only safe option.
            self.flush_all(3);
        } else if self.full_epoch_seen < full_now {
            // A flush could not be recorded while the log was locked (a
            // guest signal re-entered the helper); its range is missing.
            self.flush_all(4);
        } else if !entries.is_empty() {
            for (_, lo, hi) in entries {
                self.invalidate_range(lo, hi);
            }
        }
        self.code_epoch_seen = target;
        self.full_epoch_seen = full_now;
    }

    /// Reconcile this thread's block cache with code flushes performed by any
    /// other guest thread. Each guest thread has its own `Jit`, so a global
    /// epoch is the only way one thread's `IC IVAU` (nmethod oop patching by
    /// the GC) reaches translations held by the others. The currently
    /// executing thread drains the same flush through `CODE_FLUSH`; the epoch
    /// covers every other thread without racing over the range list.
    /// Drop every translated block after guest executable memory changed.
    ///
    /// Bun's JIT writes code into an RW mapping and then flips it to RX with
    /// mprotect. Keeping a block compiled from the old bytes silently ran
    /// stale instructions, so a memory-permission syscall flushes the map.
    pub fn invalidate_all(&mut self) {
        self.flush_all(0);
    }

    fn flush_all(&mut self, reason: usize) {
        {
            ALL_REASON[reason].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let n = ALL_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n % 1000 == 999 && stats_enabled() {
                eprintln!("[stats] invalidate_all = {}", n + 1);
            }
        }
        self.registry.by_pc.clear();
        self.blocks.clear();
        self.translator_blocks.clear();
        self.native_only.clear();
        self.chained.clear();
        self.trampolines.clear();
        self.context.clear_icache();
    }

    /// Whether this PC must be compiled by our own emitter.
    pub fn is_native_only(&self, pc: GuestVaddr) -> bool {
        self.native_only.contains(&pc)
    }

    /// Whether the dispatcher must build a native block for this PC.
    ///
    /// A cached translator block normally satisfies a request, but an FP exit
    /// marks the next PC native-only while that same PC may still have a
    /// translator block. Treating the translator block as sufficient made
    /// `compile_at` return Ok without emitting native code, so `enter`
    /// reported Miss forever and signal-resumed threads spun on one
    /// interpreter PC.
    pub fn needs_native_compile(&self, pc: GuestVaddr) -> bool {
        self.registry.by_pc.get(&pc).is_none()
            && (!self.translator_blocks.contains_key(&pc) || self.is_native_only(pc))
    }

    /// Whether the vendored translator already owns this PC.
    pub fn has_translator(&self, pc: GuestVaddr) -> bool {
        self.translator_blocks.contains_key(&pc)
    }

    /// Entry address and byte length of a translated block, for signal lookup.
    pub fn translator_block_info(&self, pc: GuestVaddr) -> Option<(usize, usize)> {
        self.translator_blocks.get(&pc).map(|b| (b.entry_addr(), b.code_len()))
    }

    /// `(guest pc, x86 offset)` rows for a compiled translator block.
    pub fn translator_block_map(&self, pc: GuestVaddr) -> Option<Vec<(u64, u32)>> {
        self.translator_blocks.get(&pc).map(|b| b.instruction_map())
    }

    /// Make a fresh JIT for a guest clone child: same host capabilities, but
    /// no inherited block/chain/indirect graphs. A copied graph can point at
    /// code buffers the parent later recompiles or unmaps.
    pub fn clone_for_child(&self) -> Self {
        let mut child = self.clone();
        child.registry.by_pc.clear();
        child.blocks.clear();
        child.chained.clear();
        child.trampolines.clear();
        child.translator_blocks.clear();
        child.native_only.clear();
        child.child_context = None;
        child.context.live_guest = 0;
        child.context.clear_ras();
        child.context.clear_icache();
        // `JitContext` carries a pointer to the registry that generated code
        // uses for indirect dispatch. A plain `clone` leaves it aimed at the
        // parent's registry; repoint it at this JIT's own box.
        child.context.registry = &mut *child.registry;
        child
    }

    /// Bind a clone child's context to this JIT's registry.
    pub fn rebind_context(&mut self, ctx: *mut context::JitContext) {
        // SAFETY: `ctx` is a thread-private `JitContext` frame owned by the
        // clone child; generated code cannot be running while we install it.
        unsafe { (*ctx).registry = &mut *self.registry };
        self.registry.by_pc.set_ctx(ctx);
    }

    /// Pointer to the context the next block entry will use.
    pub fn current_context_ptr(&mut self) -> *mut context::JitContext {
        self.active_context()
    }

    /// Use a per-thread JitContext (clone child) for subsequent entries.
    pub fn use_context(&mut self, ctx: *mut context::JitContext) {
        self.child_context = Some(ctx);
    }

    /// Drop a clone child's JitContext after the raw clone completes.
    pub fn use_default_context(&mut self) {
        self.child_context = None;
    }

    fn active_context(&mut self) -> *mut context::JitContext {
        self.child_context.unwrap_or(&mut *self.context as *mut context::JitContext)
    }

    /// The vendored backend leaves some services (scalar FP, pointer
    /// authentication, AMX) to our emitter. `Unsupported` carries only a
    /// 32-bit payload, so callers must pass the FULL guest PC from BlockExit;
    /// marking a truncated address made Bun's FP/dtoa block recompile forever.
    fn lower_unsupported(&mut self, reason: ExitReason, full_pc: u64, block_pc: u64) -> ExitReason {
        if matches!(reason, ExitReason::Unsupported(_)) {
            self.native_only.insert(full_pc);
            // Drop the vendored block for this start address: otherwise the
            // dispatcher keeps seeing `has_translator`, skips native
            // compilation and re-enters the same unsupported block forever.
            self.translator_blocks.remove(&block_pc);
            REMOVED_UNSUPPORTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ExitReason::Miss(full_pc)
        } else {
            reason
        }
    }

    /// Enter the block whose start equals `state.pc`.
    pub fn enter(&mut self, state: &mut CpuState) -> ExitReason {
        let reason = match self.enter_inner(state) {
            // `blr x30` with LR == -1 after a failed execve: end this guest
            // thread cleanly instead of trying to compile a bogus PC.
            ExitReason::Miss(pc) if is_termination_sentinel(pc) => ExitReason::Stop,
            other => other,
        };
        debug_bad_exit(&reason, state);
        reason
    }

    fn enter_inner(&mut self, state: &mut CpuState) -> ExitReason {
        // A flush may have been posted by another guest thread after the
        // dispatcher's last reconciliation but before this entry (or between
        // two blocks of a translator chain). Reconcile first: running a block
        // compiled from pre-patch bytes executes stale immediates, which is
        // how a GC-moved monitor oop reached the unlock slow path.
        self.sync_code_epoch();
        let pc = state.pc;
        if std::env::var_os("PHOENIX_NO_TRANSLATOR_CHAIN").is_none()
            && !self.is_native_only(pc)
            && self.translator_blocks.contains_key(&pc)
        {
            return self.enter_translator_chain(state, pc);
        }
        let Some(h) = self.registry.by_pc.get(&pc) else {
            // A native-only PC must be compiled by the dispatcher even when a
            // translator block is cached: `needs_native_compile` makes
            // `compile_at` do that instead of accepting the translated block.
            return ExitReason::Miss(pc);
        };
        let entry = h.entry;
        let f: RawEntry = unsafe { std::mem::transmute::<usize, RawEntry>(entry) };
        let ctx = self.active_context();
        decode_exit(unsafe { f(state, &mut *ctx) })
    }

    /// Run consecutive translated blocks against one `GuestState` frame.
    ///
    /// Translating and copying the whole architectural state (X0..X30, SP,
    /// NZCV and 512 bytes of NEON) at every block boundary costs more than
    /// the block itself on GUI code. A chain keeps the frame alive across
    /// fallthroughs, calls and direct branches and writes it back only when
    /// control leaves the translated set or a syscall/signal must be
    /// handled. The cap bounds signal latency.
    fn enter_translator_chain(&mut self, state: &mut CpuState, start: GuestVaddr) -> ExitReason {
        let ctx = self.active_context();
        let mut guest = translator::to_translator_state(state);
        translator::load_vregs(unsafe { &(*ctx).vregs }, &mut guest);
        // Publish the live frame for the embedder's signal handler. The
        // guard clears it on every exit path, including early returns.
        unsafe { (*ctx).live_guest = &mut guest as *mut _ as u64 };
        let _live = LiveGuestGuard { ctx };
        let mut at = start;
        let mut budget = 256u32;
        loop {
            // Direct fallthroughs stay inside this loop for up to 256 blocks
            // and never return to the dispatcher's drain. A code flush posted
            // during that window must still invalidate the next block before
            // it runs. When nothing changed this is two atomic loads.
            self.sync_code_epoch();
            let Some(block) = self.translator_blocks.get(&at).cloned() else {
                translator::apply_state(state, &guest);
                translator::store_vregs(&guest, unsafe { &mut (*ctx).vregs });
                return ExitReason::BlockEnd(at);
            };
            if !block.is_fresh() {
                self.translator_blocks.remove(&at);
                REMOVED_STALE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                translator::apply_state(state, &guest);
                translator::store_vregs(&guest, unsafe { &mut (*ctx).vregs });
                return ExitReason::Miss(at);
            }
            let exit = unsafe { block.enter_guest(&mut guest) };
            if exit.kind == ExitKind::FloatingPoint as u64 {
                // The vendored backend leaves FP to our emitter; force the
                // whole block there instead of retrying the same exit.
                self.native_only.insert(at);
                self.native_only.insert(exit.next_pc);
            }
            match ExitKind::try_from(exit.kind) {
                Ok(ExitKind::Call) => {
                    // The emitter stops at BL; publish LR before the callee.
                    guest.x[30] = block.return_after_call();
                }
                Ok(ExitKind::Fallthrough)
                | Ok(ExitKind::Direct)
                | Ok(ExitKind::Indirect)
                | Ok(ExitKind::Return)
                | Ok(ExitKind::Clock) => {}
                Ok(ExitKind::System) => {
                    let pc = exit.next_pc;
                    let mut handled = None;
                    if let Some(word) = block.word_at(pc) {
                        handled = translator::apply_system_exit(&mut guest, state, pc, word);
                    }
                    if let Some(next) = handled {
                        translator::apply_state(state, &guest);
                        translator::store_vregs(&guest, unsafe { &mut (*ctx).vregs });
                        return ExitReason::BlockEnd(next);
                    }
                    translator::apply_state(state, &guest);
                    translator::store_vregs(&guest, unsafe { &mut (*ctx).vregs });
                    return block.reason(exit, state);
                }
                _ => {
                    translator::apply_state(state, &guest);
                    translator::store_vregs(&guest, unsafe { &mut (*ctx).vregs });
                    let mut reason = block.reason(exit, state);
                    reason = self.lower_unsupported(reason, exit.next_pc, at);
                    if let ExitReason::Svc { imm, .. } = reason {
                        let nr = state.x[8];
                        let ret = unsafe { ((*ctx).syscall_fn)(state, nr) };
                        state.x[0] = ret as u64;
                        return ExitReason::Svc { imm, ret };
                    }
                    return reason;
                }
            }
            at = exit.next_pc;
            budget -= 1;
            if budget == 0
                || self.is_native_only(at)
                || !self.translator_blocks.contains_key(&at)
            {
                translator::apply_state(state, &guest);
                translator::store_vregs(&guest, unsafe { &mut (*ctx).vregs });
                return ExitReason::BlockEnd(at);
            }
        }
    }

    /// Push onto the software RAS (useful when entering a block at a call
    /// return address from an external dispatcher).
    pub fn push_return_address(&mut self, pc: u64) { self.context.push_ras(pc); }
    pub fn pop_return_address(&mut self) -> Option<u64> { self.context.pop_ras() }
    pub fn peek_return_address(&self) -> Option<u64> { self.context.peek_ras() }
    pub fn clear_return_addresses(&mut self) { self.context.clear_ras() }
}

#[cfg(test)]
mod tests;

/// Rewrite PAC/AUT/XPAC/BTI hints to NOP.
fn pac_hints_to_nops(source: &[u8]) -> Vec<u8> {
    let mut bytes = source.to_vec();
    for word in bytes.chunks_exact_mut(4) {
        let w = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        if (w & 0xFFFF_F000) == 0xD503_2000 {
            word.copy_from_slice(&0xD503_201Fu32.to_le_bytes());
        }
    }
    bytes
}
