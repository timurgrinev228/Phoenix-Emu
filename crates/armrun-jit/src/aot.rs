//! AOT cache: `blake3(guest code bytes)` -> rkyv-serialized native bytes.
//!
//! Files live at `~/.cache/armrun/<hex-key>.rkyv`, are written atomically
//! (temp file in the same directory + fsync + rename) and carry a format
//! version plus the host CPU feature mask. Loading uses rkyv 0.8's high-level
//! `from_bytes`, which runs `bytecheck` validation before deserializing: no
//! unchecked `access_unchecked` is used anywhere.

use crate::{CpuFeatures, JitError};
use rkyv::{Archive, Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::PathBuf;

/// Bump whenever the serialized layout or the emitter changes.
pub(crate) const FORMAT_VERSION: u32 = 2;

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
    if let Ok(p) = std::env::var("ARMRUN_CACHE_DIR") {
        return PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache").join("armrun")
}

fn cache_path(key: &[u8; 32]) -> PathBuf {
    let mut s = String::with_capacity(64);
    for b in key {
        s.push_str(&format!("{:02x}", b));
    }
    cache_dir().join(format!("{}.rkyv", s))
}

/// Try to load a cached block. Returns `None` on miss, version/feature
/// mismatch, validation failure or I/O error (all non-fatal: recompile).
pub(crate) fn load(key: &[u8; 32], features: CpuFeatures) -> Option<CachedBlock> {
    let bytes = fs::read(cache_path(key)).ok()?;
    // rkyv::from_bytes validates the archived bytes via bytecheck first.
    let block: CachedBlock = rkyv::from_bytes::<CachedBlock, rkyv::rancor::Error>(&bytes).ok()?;
    if block.version != FORMAT_VERSION || block.key != *key || block.features != features.bits() {
        return None;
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
    let tmp = dir.join(format!(
        ".tmp-{}-{}.rkyv",
        std::process::id(),
        blake3::hash(&bytes).to_hex()
    ));
    {
        let mut f = fs::File::create(&tmp).map_err(|e| JitError::CacheIo(e.to_string()))?;
        f.write_all(&bytes).map_err(|e| JitError::CacheIo(e.to_string()))?;
        f.sync_all().map_err(|e| JitError::CacheIo(e.to_string()))?;
    }
    fs::rename(&tmp, cache_path(&block.key)).map_err(|e| JitError::CacheIo(e.to_string()))?;
    Ok(())
}

/// Key derivation: prefer the hash supplied by the decoder (documented as the
/// hash of guest bytes); if it is zero, fold `pc_start` and a debug image of
/// the IR ops so the key is still deterministic.
pub(crate) fn block_key(block: &armrun_ir::IrBlock) -> [u8; 32] {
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
