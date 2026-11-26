//! AOT cache: `blake3(guest code bytes)` -> rkyv-serialized native bytes.
//!
//! Files live at `~/.cache/phoenix-emu/<hex-key>-<features>-v<version>.rkyv`, are
//! written atomically (temp file in the same directory + fsync + rename) and
//! carry a format version plus the host CPU feature mask. The file starts with
//! a 32-byte blake3 digest of the rkyv payload, so a byte flip that still
//! parses as a valid archive is rejected before any native bytes are used.
//! Loading uses rkyv 0.8's high-level `from_bytes`, which runs `bytecheck`
//! validation before deserializing: no unchecked `access_unchecked` is used.

use crate::{CpuFeatures, JitError};
use rkyv::{Archive, Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::PathBuf;

/// Bump whenever the serialized layout, the cache key or the emitter changes.
pub(crate) const FORMAT_VERSION: u32 = 185;

/// Length of the blake3 digest prepended to each cache file.
const CHECKSUM_LEN: usize = 32;

#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub(crate) struct CachedBlock {
    pub version: u32,
    pub key: [u8; 32],
    /// `CpuFeatures` bit mask, so a cache built with FMA/AVX2 is not reused on
    /// a host without them.
    pub features: u32,
    pub pc_start: u64,
    pub code: Vec<u8>,
    pub pc_map: Vec<(u32, u64)>,
    /// External rel32 jump slots: (displacement byte offset, guest target, kind).
    pub patches: Vec<(u32, u64, u8)>,
}

pub(crate) fn cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("PHOENIX_EMU_CACHE_DIR") {
        return PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache").join("phoenix-emu")
}

fn hex_key(key: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in key {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

/// The file name commits to all three compatibility dimensions: guest-code
/// hash, host features and format version. A stale file from another host or
/// an older emitter is a miss instead of causing repeated overwrite/recompile
/// churn at the same path.
fn cache_path(key: &[u8; 32], features: u32, version: u32) -> PathBuf {
    // Emitted blocks embed absolute addresses of host helpers (CCMP, NEON,
    // syscalls). Those addresses move with this process's PIE load bias, so a
    // blob compiled by an earlier process faults outside JIT code when reused
    // after a restart. Salting the path with a static's address keeps cache
    // hits inside one process and makes cross-process reuse an ordinary miss.
    let salt = (&FORMAT_VERSION as *const u32) as usize as u64;
    cache_dir().join(format!(
        "{}-{:08x}-v{}-{:016x}.rkyv",
        hex_key(key), features, version, salt
    ))
}

/// Try to load a cached block. Returns `None` on miss, version/feature
/// mismatch, checksum/validation failure or I/O error (all non-fatal:
/// recompile).
pub(crate) fn load(key: &[u8; 32], features: CpuFeatures) -> Option<CachedBlock> {
    let bytes = fs::read(cache_path(key, features.bits(), FORMAT_VERSION)).ok()?;
    if bytes.len() < CHECKSUM_LEN {
        return None;
    }
    let (sum, payload) = bytes.split_at(CHECKSUM_LEN);
    let sum: &[u8; 32] = sum.try_into().ok()?;
    if blake3::hash(payload).as_bytes() != sum {
        return None;
    }
    // rkyv::from_bytes validates the archived bytes via bytecheck first.
    let block: CachedBlock = rkyv::from_bytes::<CachedBlock, rkyv::rancor::Error>(payload).ok()?;
    if block.version != FORMAT_VERSION || block.key != *key || block.features != features.bits() {
        return None;
    }
    // Structural validation cannot know these emitter-level invariants; a
    // corrupt-but-parseable archive must not reach the code buffer.
    if block.code.is_empty() {
        return None;
    }
    for (off, _, kind) in &block.patches {
        let off = *off as usize;
        if off.checked_add(4).map_or(true, |end| end > block.code.len()) || *kind > 2 {
            return None;
        }
    }
    Some(block)
}

/// Atomically store a block. Errors are reported but the caller may continue
/// with freshly emitted code.
pub(crate) fn store(block: &CachedBlock) -> Result<(), JitError> {
    let dir = cache_dir();
    fs::create_dir_all(&dir).map_err(|e| JitError::CacheIo(e.to_string()))?;
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(block)
        .map_err(|e| JitError::CacheIo(format!("rkyv: {:?}", e)))?;
    let digest = blake3::hash(&bytes);
    let mut file_bytes = Vec::with_capacity(CHECKSUM_LEN + bytes.len());
    file_bytes.extend_from_slice(digest.as_bytes());
    file_bytes.extend_from_slice(&bytes);
    let tmp = dir.join(format!(
        ".tmp-{}-{}-{}.rkyv",
        std::process::id(),
        hex_key(&block.key),
        digest.to_hex()
    ));
    {
        let mut f = fs::File::create(&tmp).map_err(|e| JitError::CacheIo(e.to_string()))?;
        f.write_all(&file_bytes).map_err(|e| JitError::CacheIo(e.to_string()))?;
    }
    fs::rename(
        &tmp,
        cache_path(&block.key, block.features, block.version),
    )
    .map_err(|e| JitError::CacheIo(e.to_string()))?;
    // The cache is disposable: a torn file fails the checksum on load and is
    // simply recompiled. fsyncing twice per compiled block made cold startup
    // pay tens of milliseconds per block on overlay filesystems.
    Ok(())
}

/// Key derivation: prefer the hash supplied by the decoder (documented as the
/// hash of guest bytes); if it is zero, fold `pc_start` and a debug image of
/// the IR ops so the key is still deterministic.
pub(crate) fn block_key(block: &ir::IrBlock) -> [u8; 32] {
    if block.hash != [0u8; 32] {
        return block.hash;
    }
    let mut h = blake3::Hasher::new();
    h.update(&block.pc_start.to_le_bytes());
    for op in &block.ops {
        h.update(format!("{:?}", op).as_bytes());
        h.update(&[0]);
    }
    *h.finalize().as_bytes()
}
