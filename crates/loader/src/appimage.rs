//! AppImage type-2 reader: pure-Rust squashfs extraction, no FUSE.

use backhand::compression::{CompressionAction, Compressor, DefaultCompressor};
use backhand::kind::Kind;
use backhand::{BackhandError, FilesystemCompressor, InnerNode, Squashfs, SuperBlock};
use std::fs;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use crate::elf::{compute_payload_offset, parse_elf_header};

/// AppImage type-2 magic at file offset 8.
pub const APPIMAGE_MAGIC: &[u8; 3] = b"AI\x02";
/// Squashfs superblock magic.
pub const SQUASHFS_MAGIC: &[u8; 4] = b"hsqs";
/// Upper bound for the ELF header bytes read to locate the payload. Prevents a
/// hostile `e_shoff`/`e_shnum` pair from forcing a huge allocation.
const MAX_ELF_HEADER_BYTES: u64 = 16 * 1024 * 1024;

/// Errors produced by the AppImage reader.
#[derive(Debug)]
pub enum AppImageError {
    Io(io::Error),
    Invalid(String),
    Squashfs(String),
}

impl From<io::Error> for AppImageError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<BackhandError> for AppImageError {
    fn from(e: BackhandError) -> Self {
        Self::Squashfs(format!("{e}"))
    }
}

/// Verify the `AI\x02` type-2 marker at offset 8.
pub fn verify_marker(bytes: &[u8]) -> Result<(), AppImageError> {
    if bytes.len() < 11 {
        return Err(AppImageError::Invalid("file too short for AppImage marker".into()));
    }
    if &bytes[8..11] != APPIMAGE_MAGIC {
        return Err(AppImageError::Invalid(format!(
            "not an AppImage type 2 (marker at offset 8 is {:?})",
            &bytes[8..11]
        )));
    }
    Ok(())
}

/// An extracted AppImage directory.
#[derive(Clone, Debug)]
pub struct AppImage {
    pub source: PathBuf,
    /// Cache directory containing the extracted AppDir.
    pub dir: PathBuf,
    /// Full path of the `AppRun` entry point.
    pub apprun: PathBuf,
    /// blake3 of the source image (also the cache key).
    pub hash: String,
    pub payload_offset: u64,
}

impl AppImage {
    pub fn appdir(&self) -> &Path {
        &self.dir
    }

    /// Environment entries that must be passed to the guest process.
    pub fn envs(&self) -> Vec<(String, String)> {
        vec![
            ("APPDIR".into(), self.dir.to_string_lossy().into_owned()),
            ("APPIMAGE".into(), self.source.to_string_lossy().into_owned()),
        ]
    }

    /// Contents of `AppRun` with `$APPDIR` / `${APPDIR}` expanded.
    pub fn expanded_apprun(&self) -> Option<String> {
        let raw = fs::read_to_string(&self.apprun).ok()?;
        let appdir = self.dir.to_string_lossy();
        Some(raw.replace("${APPDIR}", &*appdir).replace("$APPDIR", &*appdir))
    }

    /// Build a `Command` that runs `AppRun` with the right environment.
    pub fn command(&self, args: &[String]) -> std::process::Command {
        let mut cmd = std::process::Command::new(&self.apprun);
        cmd.args(args).current_dir(&self.dir);
        for (k, v) in self.envs() {
            cmd.env(k, v);
        }
        cmd
    }

    /// Replace the current process with `AppRun` (Unix) or spawn and wait.
    pub fn exec(&self, args: &[String]) -> io::Result<()> {
        let mut cmd = self.command(args);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            let err = cmd.exec();
            Err(err)
        }
        #[cfg(not(unix))]
        {
            let status = cmd.status()?;
            std::process::exit(status.code().unwrap_or(1));
        }
    }
}

/// Pure-Rust compressor for backhand v4.
///
/// XZ and Zstd are provided by `lzma-rs` / `ruzstd`. Everything else is
/// delegated to backhand's `DefaultCompressor` (with only the pure-Rust
/// `gzip`, `lz4` and `uncompressed` features enabled in Cargo.toml).
struct PureCompressor;

static PURE: PureCompressor = PureCompressor;

impl CompressionAction for PureCompressor {
    type Error = BackhandError;
    type Compressor = Compressor;
    type FilesystemCompressor = FilesystemCompressor;
    type SuperBlock = SuperBlock;

    fn decompress(
        &self,
        bytes: &[u8],
        out: &mut Vec<u8>,
        compressor: Self::Compressor,
    ) -> Result<(), Self::Error> {
        match compressor {
            Compressor::Xz => {
                let mut input = io::Cursor::new(bytes);
                lzma_rs::xz_decompress(&mut input, out).map_err(|e| {
                    BackhandError::CompressionInit(format!("lzma-rs xz: {e:?}"))
                })?;
                Ok(())
            }
            Compressor::Zstd => {
                let mut decoder = ruzstd::StreamingDecoder::new(bytes)
                    .map_err(|e| BackhandError::CompressionInit(format!("ruzstd: {e:?}")))?;
                decoder
                    .read_to_end(out)
                    .map_err(|e| BackhandError::CompressionInit(format!("ruzstd io: {e:?}")))?;
                Ok(())
            }
            other => DefaultCompressor.decompress(bytes, out, other),
        }
    }

    fn compress(
        &self,
        bytes: &[u8],
        fc: Self::FilesystemCompressor,
        block_size: u32,
    ) -> Result<Vec<u8>, Self::Error> {
        DefaultCompressor.compress(bytes, fc, block_size)
    }
}

fn cache_root() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    home.unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".cache")
        .join("phoenix-emu")
        .join("appimage")
}

fn hash_file(path: &Path) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    f.seek(SeekFrom::Start(0))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 128 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Read enough of the file's leading ELF headers to compute the payload offset.
fn read_elf_header(file: &mut fs::File, file_len: u64) -> Result<Vec<u8>, AppImageError> {
    let mut base = [0u8; 64];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut base)?;
    let info = parse_elf_header(&base).map_err(|e| AppImageError::Invalid(format!("{e}")))?;
    let need = u64::from(info.e_shentsize)
        .saturating_mul(u64::from(info.e_shnum))
        .saturating_add(info.e_shoff)
        .max(
            u64::from(info.e_phentsize)
                .saturating_mul(u64::from(info.e_phnum))
                .saturating_add(info.e_phoff),
        )
        .max(64)
        // Include a few bytes of the payload so the SquashFS magic at the
        // computed offset can be verified without a second read.
        .saturating_add(16)
        .min(file_len)
        .min(MAX_ELF_HEADER_BYTES);
    let mut buf = vec![0u8; need as usize];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn safe_relative(path: &Path) -> Result<PathBuf, AppImageError> {
    let rel = path.strip_prefix("/").unwrap_or(path);
    for c in rel.components() {
        if !matches!(c, Component::Normal(_)) {
            return Err(AppImageError::Invalid(format!("unsafe squashfs path: {}", path.display())));
        }
    }
    Ok(rel.to_path_buf())
}

/// Reject symlink targets that leave the extraction root. Absolute targets are
/// never safe: they would redirect any later write to an arbitrary host path.
fn safe_link_target(root: &Path, dest: &Path, target: &Path) -> Result<(), AppImageError> {
    if target.is_absolute() {
        return Err(AppImageError::Invalid(format!(
            "absolute symlink target in squashfs: {} -> {}",
            dest.display(),
            target.display()
        )));
    }
    let rel = dest.strip_prefix(root).unwrap_or(dest);
    let mut depth = rel.parent().map_or(0, |p| p.components().count());
    for c in target.components() {
        match c {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => {
                depth = depth.checked_sub(1).ok_or_else(|| {
                    AppImageError::Invalid(format!(
                        "symlink escapes extraction root: {} -> {}",
                        dest.display(),
                        target.display()
                    ))
                })?;
            }
            _ => {
                return Err(AppImageError::Invalid(format!(
                    "unsafe symlink target: {} -> {}",
                    dest.display(),
                    target.display()
                )))
            }
        }
    }
    Ok(())
}

/// Ensure no existing path component between `root` and `dest` is a symlink.
/// Without this check a symlink entry extracted earlier can redirect a later
/// file write outside the cache directory even though the entry path itself is
/// relative and passes [`safe_relative`].
fn ensure_no_symlink_ancestors(root: &Path, dest: &Path) -> Result<(), AppImageError> {
    let rel = dest.strip_prefix(root).unwrap_or(dest);
    let mut cur = root.to_path_buf();
    for c in rel.components() {
        cur.push(c);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(AppImageError::Invalid(format!(
                    "refusing to write through symlink in squashfs: {}",
                    cur.display()
                )))
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn set_mode(path: &Path, mode: u16) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(u32::from(mode)));
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
}

fn mark_executable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mode = meta.permissions().mode();
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o111));
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

fn extract_all(root: &Path, path: &Path, offset: u64) -> Result<(), AppImageError> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);
    let squashfs =
        Squashfs::from_reader_with_offset_and_kind(reader, offset, Kind::new_v4(&PURE))?;
    let image = squashfs.into_filesystem_reader()?;

    for node in image.files() {
        let rel = safe_relative(&node.fullpath)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let dest = root.join(rel);
        match &node.inner {
            InnerNode::Dir(_) => {
                ensure_no_symlink_ancestors(root, &dest)?;
                fs::create_dir_all(&dest)?;
            }
            InnerNode::File(f) => {
                ensure_no_symlink_ancestors(root, &dest)?;
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut src = image.file(f).reader();
                let mut out = fs::File::create(&dest)?;
                io::copy(&mut src, &mut out)?;
                drop(out);
                set_mode(&dest, node.header.permissions);
            }
            InnerNode::Symlink(link) => {
                safe_link_target(root, &dest, &link.link)?;
                if let Some(parent) = dest.parent() {
                    ensure_no_symlink_ancestors(root, parent)?;
                    fs::create_dir_all(parent)?;
                }
                #[cfg(unix)]
                {
                    let _ = fs::remove_file(&dest);
                    std::os::unix::fs::symlink(&link.link, &dest)?;
                }
                #[cfg(not(unix))]
                let _ = link;
            }
            _ => {}
        }
    }
    Ok(())
}

fn find_apprun(root: &Path) -> Option<PathBuf> {
    let direct = root.join("AppRun");
    if direct.is_file() {
        return Some(direct);
    }
    fn walk(dir: &Path) -> Option<PathBuf> {
        for entry in fs::read_dir(dir).ok()? {
            let entry = entry.ok()?;
            let p = entry.path();
            // Never follow symlinked directories: a crafted image could create
            // a loop and make this walk recurse forever.
            let ft = entry.file_type().ok()?;
            if ft.is_symlink() {
                if p.file_name().map_or(false, |n| n == "AppRun") {
                    return Some(p);
                }
                continue;
            }
            if ft.is_dir() {
                if let Some(found) = walk(&p) {
                    return Some(found);
                }
            } else if p.file_name().map_or(false, |n| n == "AppRun") {
                return Some(p);
            }
        }
        None
    }
    walk(root)
}

/// Fallible implementation behind [`crate::open_appimage`].
pub fn try_open_appimage(path: impl AsRef<Path>) -> Result<AppImage, AppImageError> {
    let path = path.as_ref().to_path_buf();
    let mut file = fs::File::open(&path)?;
    let len = file.metadata()?.len();
    if len < 32 {
        return Err(AppImageError::Invalid("file too small to be an AppImage".into()));
    }

    // Marker check before any header parsing.
    let mut marker = [0u8; 16];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut marker)?;
    verify_marker(&marker)?;

    let header = read_elf_header(&mut file, len)?;
    let offset = compute_payload_offset(&header)
        .map_err(|e| AppImageError::Invalid(format!("{e}")))?;
    if offset.checked_add(96).map_or(true, |end| end > len) {
        return Err(AppImageError::Invalid(format!(
            "payload offset {offset} is past end of file ({len})"
        )));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut sb = [0u8; 4];
    file.read_exact(&mut sb)?;
    if &sb != SQUASHFS_MAGIC {
        return Err(AppImageError::Invalid(format!(
            "no squashfs superblock at payload offset {offset}"
        )));
    }

    let hash = hash_file(&path)?;
    let root = cache_root();
    fs::create_dir_all(&root)?;
    let final_dir = root.join(&hash);

    // Reuse a complete cache entry. Besides avoiding needless extraction this
    // removes the remove-then-rename race between concurrent runs of the same
    // AppImage.
    if let Some(apprun) = find_apprun(&final_dir) {
        return Ok(AppImage {
            source: path,
            dir: final_dir,
            apprun,
            hash,
            payload_offset: offset,
        });
    }
    if final_dir.exists() {
        fs::remove_dir_all(&final_dir)?;
    }

    let temp_dir = root.join(format!(".tmp-{hash}-{}", std::process::id()));
    if temp_dir.exists() {
        let _ = fs::remove_dir_all(&temp_dir);
    }
    fs::create_dir_all(&temp_dir)?;

    if let Err(e) = extract_all(&temp_dir, &path, offset) {
        let _ = fs::remove_dir_all(&temp_dir);
        return Err(e);
    }

    let apprun_temp = find_apprun(&temp_dir)
        .ok_or_else(|| AppImageError::Invalid("AppRun not found in AppImage".into()))?;
    // Expand `$APPDIR` for consumers that exec AppRun without a shell. Use the
    // final cache path directly: the temp dir is renamed away below, so any
    // embedded temp path would be stale.
    if let Ok(content) = fs::read_to_string(&apprun_temp) {
        if content.contains("$APPDIR") {
            let appdir = final_dir.to_string_lossy();
            let expanded = content
                .replace("${APPDIR}", &*appdir)
                .replace("$APPDIR", &*appdir);
            let _ = fs::write(&apprun_temp, expanded);
        }
    }
    mark_executable(&apprun_temp);

    if let Err(e) = fs::rename(&temp_dir, &final_dir) {
        let _ = fs::remove_dir_all(&temp_dir);
        // Another process may have published the same cache entry meanwhile.
        if let Some(apprun) = find_apprun(&final_dir) {
            return Ok(AppImage {
                source: path,
                dir: final_dir,
                apprun,
                hash,
                payload_offset: offset,
            });
        }
        return Err(e.into());
    }

    let apprun = find_apprun(&final_dir).unwrap_or_else(|| final_dir.join("AppRun"));
    Ok(AppImage {
        source: path,
        dir: final_dir,
        apprun,
        hash,
        payload_offset: offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_type2() -> Vec<u8> {
        // 384 bytes of ELF (see elf.rs tests) followed by a squashfs magic.
        let mut b = vec![0u8; 512];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1; // EI_VERSION, required by parse_elf_header
        b[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
        b[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        b[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
        b[24..32].copy_from_slice(&0x400_000u64.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        b[40..48].copy_from_slice(&256u64.to_le_bytes()); // e_shoff
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&1u16.to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        b[60..62].copy_from_slice(&1u16.to_le_bytes());
        b[64..68].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        b[72..80].copy_from_slice(&0u64.to_le_bytes());
        b[96..104].copy_from_slice(&0x100u64.to_le_bytes());
        b[104..112].copy_from_slice(&0x100u64.to_le_bytes());
        b[256 + 24..256 + 32].copy_from_slice(&320u64.to_le_bytes());
        b[256 + 32..256 + 40].copy_from_slice(&64u64.to_le_bytes());
        b[8..11].copy_from_slice(APPIMAGE_MAGIC);
        b[384..388].copy_from_slice(SQUASHFS_MAGIC);
        b
    }

    #[test]
    fn checks_type2_marker() {
        let b = synthetic_type2();
        verify_marker(&b).unwrap();
        let mut bad = b;
        bad[9] = b'X';
        assert!(verify_marker(&bad).is_err());
    }

    #[test]
    fn computes_payload_offset_without_searching_for_magic() {
        let b = synthetic_type2();
        let off = compute_payload_offset(&b).unwrap();
        assert_eq!(off, 384);
        assert_eq!(&b[off as usize..off as usize + 4], SQUASHFS_MAGIC);
    }

    #[test]
    fn safe_relative_rejects_parent_components() {
        assert_eq!(
            safe_relative(Path::new("/usr/lib/x.so")).unwrap(),
            PathBuf::from("usr/lib/x.so")
        );
        assert!(safe_relative(Path::new("/../evil")).is_err());
    }

    #[test]
    fn symlink_targets_cannot_escape_extraction_root() {
        let root = Path::new("/cache/app");
        let dest = root.join("usr/lib/x");
        assert!(safe_link_target(root, &dest, Path::new("../../../../etc/passwd")).is_err());
        assert!(safe_link_target(root, &dest, Path::new("/etc/passwd")).is_err());
        assert!(safe_link_target(root, &dest, Path::new("../y")).is_ok());
    }
}
