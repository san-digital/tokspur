//! Private `.tokspur/` state management, shared `serve.lock` (`flock`), authoritative asset adoption and `psutil`-free inference worker detection.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt, symlink};
use std::path::{Component, Path, PathBuf};

use tokspur_json::{Json, JsonLimits, parse_json_limited};
use tokspur_sys::fd::{
    FileStat, O_CLOEXEC, O_CREAT, O_DIRECTORY, O_EXCL, O_NOFOLLOW, O_RDONLY, O_RDWR, O_WRONLY,
    fchmod, file_volume_uuid, flock_exclusive_nonblocking, fstat, fsync, lstat_at, lstat_path,
    openat, pread_exact, pwrite_all, set_nocache, unlink_at,
};
use tokspur_sys::host::{ProcessSnapshot, list_live_processes};
use tokspur_sys::net::port_available;
use tokspur_sys::random_bytes;
use tokspur_text::sha256::{Sha256, hex};

use crate::error::CliError;
use crate::layout::{RuntimeLayout, SCALAR_WORKER_NAME, ensure_no_symlink_components};

/// Darwin `<sys/param.h>` `MAXCOMLEN` (`16`); verified in `tokspur-sys/tests/sdk_bindings.rs`.
pub const DARWIN_MAXCOMLEN: usize = 16;

const MAX_JSON_FILE: usize = 16 * 1024 * 1024;
const ASSET_STREAM_CHUNK: usize = 8 * 1024 * 1024;

/// Exclusive non-blocking `flock` guard over `<tokspur_base>/state/serve.lock`, shared with Python `local.py:state_lock`.
pub struct StateLock {
    _file: File,
}

impl StateLock {
    pub fn acquire(tokspur_base: &Path) -> Result<Self, CliError> {
        let state_dir = private_dir(tokspur_base, Path::new("state"))?;
        let dir_fd = open_nofollow_dir(&state_dir, "private state directory")?;
        let file = openat(
            dir_fd.as_fd(),
            c"serve.lock",
            O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC,
            0o600,
        )
        .map_err(|source| CliError::Io {
            context: "cannot open serve.lock".to_owned(),
            source,
        })?;
        let info = fstat(file.as_fd()).map_err(|source| CliError::Io {
            context: "cannot stat serve.lock".to_owned(),
            source,
        })?;
        if !info.is_regular() {
            return Err(CliError::Validation(
                "serve.lock must be a regular file".to_owned(),
            ));
        }
        flock_exclusive_nonblocking(file.as_fd()).map_err(|err| {
            if err.kind() == std::io::ErrorKind::WouldBlock {
                CliError::StateLocked
            } else {
                CliError::Io {
                    context: "cannot lock serve.lock".to_owned(),
                    source: err,
                }
            }
        })?;
        Ok(Self { _file: file })
    }
}

pub fn open_nofollow_dir(path: &Path, label: &str) -> Result<File, CliError> {
    // An absolute path never consults the base descriptor, so anchor it at `/`: the working directory may have been deleted or made unreadable.
    let (base_path, base_label) = if path.is_absolute() {
        ("/", "root directory")
    } else {
        (".", "working directory")
    };
    let base = File::open(base_path).map_err(|source| CliError::Io {
        context: format!("cannot open {base_label}"),
        source,
    })?;
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| CliError::Validation(format!("{label} contains a NUL byte")))?;
    openat(
        base.as_fd(),
        &c_path,
        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        0,
    )
    .map_err(|source| CliError::Io {
        context: format!("cannot open {label}"),
        source,
    })
}

/// Ensures `<tokspur_base>/<relative>` exists with `0o700` permissions and zero symlink traversal.
pub fn private_dir(tokspur_base: &Path, relative: &Path) -> Result<PathBuf, CliError> {
    if relative.is_absolute() {
        return Err(CliError::Validation(
            "Private state subpath must be relative".to_owned(),
        ));
    }
    for comp in relative.components() {
        if matches!(comp, Component::ParentDir | Component::CurDir) {
            return Err(CliError::Validation(
                "Private state must not traverse parent directories".to_owned(),
            ));
        }
    }
    let root_parent = tokspur_base.parent().ok_or_else(|| {
        CliError::Validation("Private state base has no parent directory".to_owned())
    })?;
    ensure_no_symlink_components(root_parent, "state root")?;
    if !root_parent.exists() {
        fs::create_dir_all(root_parent).map_err(|source| CliError::Io {
            context: "cannot create state root parent".to_owned(),
            source,
        })?;
    }

    let base_name = tokspur_base
        .file_name()
        .ok_or_else(|| CliError::Validation("invalid .tokspur directory name".to_owned()))?;
    let mut current = root_parent.to_path_buf();
    let mut parts = vec![base_name];
    for comp in relative.components() {
        parts.push(comp.as_os_str());
    }

    for part in parts {
        current.push(part);
        let c_cur = CString::new(current.as_os_str().as_bytes())
            .map_err(|_| CliError::Validation("state path contains NUL".to_owned()))?;
        match lstat_path(&c_cur) {
            Ok(st) => {
                if st.is_symlink() {
                    return Err(CliError::Validation(
                        "Private state must not be a symlink".to_owned(),
                    ));
                }
                if !st.is_dir() {
                    return Err(CliError::Validation(
                        "Private state component is not a directory".to_owned(),
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                // Create at 0700 so no other user can open the directory before the fchmod below.
                fs::DirBuilder::new()
                    .mode(0o700)
                    .create(&current)
                    .map_err(|source| CliError::Io {
                        context: "cannot create private state directory".to_owned(),
                        source,
                    })?;
            }
            Err(source) => {
                return Err(CliError::Io {
                    context: "cannot inspect private state directory".to_owned(),
                    source,
                });
            }
        }
        let dir_fd = open_nofollow_dir(&current, "private state directory")?;
        fchmod(dir_fd.as_fd(), 0o700).map_err(|source| CliError::Io {
            context: "cannot set 0700 on private state directory".to_owned(),
            source,
        })?;
    }
    Ok(current)
}

/// Formats `Json` with 2-space indentation and sorted object keys matching Python `json.dumps(..., indent=2, sort_keys=True)`.
pub fn format_pretty_sorted_json(value: &Json) -> Result<Vec<u8>, CliError> {
    let mut out = Vec::new();
    write_pretty_json(value, 0, &mut out)?;
    out.push(b'\n');
    Ok(out)
}

fn write_pretty_json(value: &Json, indent: usize, out: &mut Vec<u8>) -> Result<(), CliError> {
    match value {
        Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {
            let encoded = value.dump().map_err(|source| CliError::Json {
                context: "failed to serialise JSON scalar",
                source,
            })?;
            out.extend_from_slice(&encoded);
        }
        Json::Array(items) => {
            if items.is_empty() {
                out.extend_from_slice(b"[]");
                return Ok(());
            }
            out.extend_from_slice(b"[\n");
            for (idx, item) in items.iter().enumerate() {
                out.extend(std::iter::repeat_n(b' ', indent + 2));
                write_pretty_json(item, indent + 2, out)?;
                if idx + 1 < items.len() {
                    out.push(b',');
                }
                out.push(b'\n');
            }
            out.extend(std::iter::repeat_n(b' ', indent));
            out.push(b']');
        }
        Json::Object(fields) => {
            if fields.is_empty() {
                out.extend_from_slice(b"{}");
                return Ok(());
            }
            let mut sorted: Vec<&(Vec<u8>, Json)> = fields.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            out.extend_from_slice(b"{\n");
            for (idx, (key, val)) in sorted.iter().enumerate() {
                out.extend(std::iter::repeat_n(b' ', indent + 2));
                let key_json =
                    Json::String((*key).clone())
                        .dump()
                        .map_err(|source| CliError::Json {
                            context: "failed to serialise JSON key",
                            source,
                        })?;
                out.extend_from_slice(&key_json);
                out.extend_from_slice(b": ");
                write_pretty_json(val, indent + 2, out)?;
                if idx + 1 < sorted.len() {
                    out.push(b',');
                }
                out.push(b'\n');
            }
            out.extend(std::iter::repeat_n(b' ', indent));
            out.push(b'}');
        }
    }
    Ok(())
}

/// Atomically writes `0o600` sorted JSON under `tokspur_base / rel_path`, refusing symlink destinations.
pub fn write_private_json(
    tokspur_base: &Path,
    rel_path: &Path,
    value: &Json,
) -> Result<PathBuf, CliError> {
    write_private_bytes(tokspur_base, rel_path, &format_pretty_sorted_json(value)?)
}

/// Atomically publishes owner-only bytes without following a destination symlink.
pub(crate) fn write_private_bytes(
    tokspur_base: &Path,
    rel_path: &Path,
    payload: &[u8],
) -> Result<PathBuf, CliError> {
    let parent_rel = rel_path.parent().unwrap_or_else(|| Path::new(""));
    let file_name = rel_path
        .file_name()
        .ok_or_else(|| CliError::Validation("invalid JSON filename".to_owned()))?;
    let parent_dir = private_dir(tokspur_base, parent_rel)?;
    let target_path = parent_dir.join(file_name);

    let dir_fd = open_nofollow_dir(&parent_dir, "private JSON parent directory")?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| CliError::Validation("JSON filename contains NUL".to_owned()))?;
    if let Ok(existing) = lstat_at(dir_fd.as_fd(), &c_name)
        && existing.is_symlink()
    {
        return Err(CliError::Validation(
            "Refusing to overwrite a symlink".to_owned(),
        ));
    }

    let mut rnd = [0u8; 12];
    random_bytes(&mut rnd);
    let tmp_name_str = format!(".write-{}.tmp", hex(&rnd));
    let tmp_c = CString::new(tmp_name_str.as_bytes())
        .map_err(|_| CliError::Validation("invalid temp name".to_owned()))?;
    let tmp_file = openat(
        dir_fd.as_fd(),
        &tmp_c,
        O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY | O_CLOEXEC,
        0o600,
    )
    .map_err(|source| CliError::Io {
        context: "cannot create temporary JSON file".to_owned(),
        source,
    })?;

    let write_res = (|| -> Result<(), CliError> {
        pwrite_all(tmp_file.as_fd(), payload, 0).map_err(|source| CliError::Io {
            context: "cannot write temporary JSON file".to_owned(),
            source,
        })?;
        fchmod(tmp_file.as_fd(), 0o600).map_err(|source| CliError::Io {
            context: "cannot chmod temporary JSON file".to_owned(),
            source,
        })?;
        fsync(tmp_file.as_fd()).map_err(|source| CliError::Io {
            context: "cannot fsync temporary JSON file".to_owned(),
            source,
        })?;
        if let Ok(existing) = lstat_at(dir_fd.as_fd(), &c_name)
            && existing.is_symlink()
        {
            return Err(CliError::Validation(
                "Refusing to overwrite a symlink".to_owned(),
            ));
        }
        fs::rename(parent_dir.join(&tmp_name_str), &target_path).map_err(|source| {
            CliError::Io {
                context: "cannot atomically publish JSON file".to_owned(),
                source,
            }
        })?;
        fsync(dir_fd.as_fd()).map_err(|source| CliError::Io {
            context: "cannot fsync JSON parent directory".to_owned(),
            source,
        })?;
        Ok(())
    })();

    drop(tmp_file);
    if write_res.is_err() {
        let _ignored = unlink_at(dir_fd.as_fd(), &tmp_c, false);
    }
    write_res?;
    Ok(target_path)
}

/// Bound both the allocation and the read, even if the file grows after stat.
pub(crate) fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, CliError> {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let io_error = |source| CliError::Io {
        context: format!("cannot read {name}"),
        source,
    };
    let too_large = || CliError::Validation(format!("{name} exceeds {limit} byte input limit"));
    let file = File::open(path).map_err(io_error)?;
    let len = file.metadata().map_err(io_error)?.len();
    if len > limit as u64 {
        return Err(too_large());
    }
    let mut bytes = Vec::with_capacity(len as usize);
    file.take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() > limit {
        return Err(too_large());
    }
    Ok(bytes)
}

pub fn read_json_file(path: &Path) -> Result<Json, CliError> {
    parse_state_json(&read_bounded(path, MAX_JSON_FILE)?)
}

pub(crate) fn parse_state_json(bytes: &[u8]) -> Result<Json, CliError> {
    parse_json_limited(bytes, JsonLimits::new(MAX_JSON_FILE, 500_000, 64)).map_err(|source| {
        CliError::Json {
            context: "invalid JSON document",
            source,
        }
    })
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct FileIdentity {
    pub(crate) device: i32,
    pub(crate) inode: u64,
    pub(crate) size: u64,
    pub(crate) mtime_ns: i128,
    pub(crate) ctime_ns: i128,
    volume_uuid: Option<String>,
}

impl std::fmt::Debug for FileIdentity {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FileIdentity")
            .field("device", &self.device)
            .field("inode", &self.inode)
            .field("size", &self.size)
            .field("mtime_ns", &self.mtime_ns)
            .field("ctime_ns", &self.ctime_ns)
            .field(
                "volume_uuid",
                &self.volume_uuid.as_ref().map(|_| "[redacted]"),
            )
            .finish()
    }
}

impl FileIdentity {
    fn from_stat(st: FileStat, volume_uuid: Option<String>) -> Self {
        Self {
            device: st.dev,
            inode: st.ino,
            size: st.size,
            mtime_ns: st.mtime_ns,
            ctime_ns: st.ctime_ns,
            volume_uuid,
        }
    }

    fn of_resolved_path(path: &Path) -> Result<Self, CliError> {
        let f = File::open(path).map_err(|source| CliError::Io {
            context: "cannot open asset for identity check".to_owned(),
            source,
        })?;
        let st = fstat(f.as_fd()).map_err(|source| CliError::Io {
            context: "cannot stat asset descriptor".to_owned(),
            source,
        })?;
        let volume_uuid = file_volume_uuid(f.as_fd())
            .map_err(|source| CliError::Io {
                context: "cannot read asset volume identity".to_owned(),
                source,
            })?
            .map(|value| hex(&value));
        Ok(Self::from_stat(st, volume_uuid))
    }

    fn matches_adopted(&self, recorded: &Self) -> bool {
        let same_volume = match &recorded.volume_uuid {
            Some(uuid) => self.volume_uuid.as_ref() == Some(uuid),
            None => self.device == recorded.device,
        };
        same_volume
            && self.inode == recorded.inode
            && self.size == recorded.size
            && self.mtime_ns == recorded.mtime_ns
            && self.ctime_ns == recorded.ctime_ns
    }
}

fn recorded_volume_uuid(asset: &Json) -> Result<Option<String>, CliError> {
    let value = asset.find("volume_uuid").map_err(|source| CliError::Json {
        context: "invalid asset volume identity",
        source,
    })?;
    if value.is_none() {
        return Ok(None);
    }
    let text = json_str(asset, "volume_uuid")?;
    if text.len() != 32 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(CliError::Validation("invalid asset volume UUID".to_owned()));
    }
    Ok(Some(text.to_ascii_lowercase()))
}

pub(crate) fn json_str<'a>(obj: &'a Json, key: &str) -> Result<&'a str, CliError> {
    let raw = obj
        .find(key)
        .map_err(|source| CliError::Json {
            context: "expected JSON object",
            source,
        })?
        .ok_or_else(|| {
            CliError::Validation(format!(
                "missing configuration field '{key}'; re-run adopt/configure"
            ))
        })?
        .string()
        .map_err(|source| CliError::Json {
            context: "expected JSON string field",
            source,
        })?;
    std::str::from_utf8(raw)
        .map_err(|_| CliError::Validation(format!("non-UTF-8 string in field '{key}'")))
}

pub(crate) fn json_u64(obj: &Json, key: &str) -> Result<u64, CliError> {
    obj.find(key)
        .map_err(|source| CliError::Json {
            context: "expected JSON object",
            source,
        })?
        .ok_or_else(|| {
            CliError::Validation(format!(
                "missing configuration field '{key}'; re-run adopt/configure"
            ))
        })?
        .unsigned_integer()
        .map_err(|source| CliError::Json {
            context: "expected JSON unsigned integer",
            source,
        })
}

fn json_i128(obj: &Json, key: &str) -> Result<i128, CliError> {
    let lexeme = obj
        .find(key)
        .map_err(|source| CliError::Json {
            context: "expected JSON object",
            source,
        })?
        .ok_or_else(|| {
            CliError::Validation(format!(
                "missing configuration field '{key}'; re-run adopt/configure"
            ))
        })?
        .number_lexeme()
        .map_err(|source| CliError::Json {
            context: "expected JSON number",
            source,
        })?;
    lexeme
        .parse::<i128>()
        .map_err(|_| CliError::Validation(format!("invalid integer in field '{key}'")))
}

pub(crate) fn optional_asset_role(obj: &Json) -> Result<Option<&str>, CliError> {
    let Some(val) = obj.find("role").map_err(|source| CliError::Json {
        context: "expected JSON object",
        source,
    })?
    else {
        return Ok(None);
    };
    let raw = val.string().map_err(|source| CliError::Json {
        context: "expected JSON string in field 'role'",
        source,
    })?;
    let role = std::str::from_utf8(raw)
        .map_err(|_| CliError::Validation("non-UTF-8 string in field 'role'".to_owned()))?;
    if role != "derived_pack" {
        return Err(CliError::Validation(format!(
            "unsupported asset role '{role}'"
        )));
    }
    Ok(Some(role))
}

fn group_candidate_file_specs<'a>(
    assets_profile: &'a Json,
    group: &str,
    include_dflash2_draft: bool,
) -> Result<Vec<&'a Vec<Json>>, CliError> {
    let group_obj =
        assets_profile.find(group).ok().flatten().ok_or_else(|| {
            CliError::Validation("flash-next-assets.json missing group".to_owned())
        })?;
    let primary_files = group_obj
        .find("files")
        .ok()
        .flatten()
        .and_then(|f| f.array().ok())
        .ok_or_else(|| {
            CliError::Validation("flash-next-assets.json missing group files".to_owned())
        })?;
    let mut out = vec![primary_files];
    if let Some(variants) = group_obj
        .find("variants")
        .map_err(|source| CliError::Json {
            context: "invalid variants field in flash-next-assets.json",
            source,
        })?
    {
        let arr = variants.array().map_err(|source| CliError::Json {
            context: "variants in flash-next-assets.json must be an array",
            source,
        })?;
        for variant in arr {
            let v_files = variant
                .find("files")
                .ok()
                .flatten()
                .and_then(|f| f.array().ok())
                .ok_or_else(|| {
                    CliError::Validation(
                        "flash-next-assets.json variant missing files list".to_owned(),
                    )
                })?;
            out.push(v_files);
        }
    }
    if include_dflash2_draft
        && group == "draft"
        && let Some(profile_key) = dflash2_profile_group_key(assets_profile)
        && let Some(dflash2_files) = assets_profile
            .find(profile_key)
            .ok()
            .flatten()
            .and_then(|g| g.find("files").ok().flatten())
            .and_then(|f| f.array().ok())
    {
        out.push(dflash2_files);
    }
    Ok(out)
}

pub(crate) fn target_only(profile: &Json) -> bool {
    profile.find("target_only").ok().flatten() == Some(&Json::Bool(true))
}

pub(crate) fn dflash2_profile_group_key(assets_profile: &Json) -> Option<&'static str> {
    if assets_profile
        .find("dflash2_draft")
        .ok()
        .flatten()
        .is_some()
    {
        Some("dflash2_draft")
    } else if assets_profile
        .find("legacy_dflash2_draft")
        .ok()
        .flatten()
        .is_some()
    {
        Some("legacy_dflash2_draft")
    } else {
        None
    }
}

pub(crate) fn repo_leaf_name(repo: &str) -> Result<&str, CliError> {
    let Some((owner, leaf)) = repo.split_once('/') else {
        return Err(CliError::Validation(format!(
            "invalid repository identifier '{repo}'"
        )));
    };
    let valid_part = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && !part.contains('/')
            && part
                .bytes()
                .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
    };
    if !valid_part(owner) || !valid_part(leaf) {
        return Err(CliError::Validation(format!(
            "invalid repository identifier '{repo}'"
        )));
    }
    Ok(leaf)
}

/// The name that selects a profile's primary DFlash2 checkpoint where a variant name is expected.
pub(crate) const DEFAULT_DFLASH2_VARIANT: &str = "default";

/// One DFlash2 checkpoint the asset profile pins: the primary one or a named variant.
pub(crate) struct Dflash2Checkpoint<'a> {
    /// The variant's name in the profile, or `None` for the primary checkpoint.
    pub variant: Option<&'a str>,
    pub repo: &'a str,
    /// The pinned repository revision. A variant without one is pinned by content only and cannot be downloaded.
    pub revision: Option<&'a str>,
    pub files: &'a Vec<Json>,
}

impl Dflash2Checkpoint<'_> {
    /// The directory name under the managed models directory. A variant gets a directory of its own, so it never replaces the primary checkpoint's files.
    pub(crate) fn managed_leaf(&self) -> Result<String, CliError> {
        let leaf = repo_leaf_name(self.repo)?;
        let Some(variant) = self.variant else {
            return Ok(leaf.to_owned());
        };
        if variant.is_empty()
            || variant == "."
            || variant == ".."
            || !variant
                .bytes()
                .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
        {
            return Err(CliError::Validation(format!(
                "invalid DFlash2 variant name '{variant}' in the asset profile"
            )));
        }
        Ok(format!("{leaf}-{variant}"))
    }
}

fn optional_profile_str<'a>(obj: &'a Json, key: &str) -> Result<Option<&'a str>, CliError> {
    let Some(value) = obj.find(key).map_err(|source| CliError::Json {
        context: "expected JSON object",
        source,
    })?
    else {
        return Ok(None);
    };
    let raw = value.string().map_err(|source| CliError::Json {
        context: "expected JSON string field",
        source,
    })?;
    std::str::from_utf8(raw)
        .map(Some)
        .map_err(|_| CliError::Validation(format!("non-UTF-8 string in field '{key}'")))
}

/// Finds the DFlash2 checkpoint `variant` names in the asset profile. `None` and `default` select the primary checkpoint.
pub(crate) fn select_dflash2_checkpoint<'a>(
    assets_profile: &'a Json,
    variant: Option<&str>,
) -> Result<Dflash2Checkpoint<'a>, CliError> {
    let missing =
        || CliError::Validation("selected model profile is missing dflash2_draft".to_owned());
    let group = dflash2_profile_group_key(assets_profile)
        .and_then(|key| assets_profile.find(key).ok().flatten())
        .ok_or_else(missing)?;
    let repo = json_str(group, "repo")?;
    let files_of = |obj: &'a Json| {
        obj.find("files")
            .ok()
            .flatten()
            .and_then(|files| files.array().ok())
            .ok_or_else(|| {
                CliError::Validation("asset profile DFlash2 checkpoint missing files".to_owned())
            })
    };
    let Some(wanted) = variant.filter(|name| *name != DEFAULT_DFLASH2_VARIANT) else {
        return Ok(Dflash2Checkpoint {
            variant: None,
            repo,
            revision: Some(json_str(group, "revision")?),
            files: files_of(group)?,
        });
    };
    let variants = match group.find("variants").map_err(|source| CliError::Json {
        context: "invalid variants field in the asset profile",
        source,
    })? {
        Some(variants) => variants
            .array()
            .map_err(|source| CliError::Json {
                context: "variants in the asset profile must be an array",
                source,
            })?
            .as_slice(),
        None => &[],
    };
    let mut known = Vec::new();
    for entry in variants {
        let Some(name) = optional_profile_str(entry, "name")? else {
            continue;
        };
        if name == wanted {
            return Ok(Dflash2Checkpoint {
                variant: Some(name),
                repo,
                revision: optional_profile_str(entry, "revision")?,
                files: files_of(entry)?,
            });
        }
        known.push(name);
    }
    Err(CliError::Validation(if known.is_empty() {
        format!("Unknown DFlash2 variant '{wanted}': this model pins no drafter variants")
    } else {
        format!(
            "Unknown DFlash2 variant '{wanted}': this model pins {}",
            known.join(", ")
        )
    }))
}

/// Whether the adoption's `dflash2_draft` record is the checkpoint `files` pins, file for file. The record is only trusted once `check_adoption` has passed on the same adoption.
pub(crate) fn adoption_records_dflash2_files(adoption: &Json, files: &[Json]) -> bool {
    let Some(assets) = adoption
        .find("dflash2_draft")
        .ok()
        .flatten()
        .and_then(|group| group.find("assets").ok().flatten())
        .and_then(|assets| assets.array().ok())
    else {
        return false;
    };
    assets.len() == files.len()
        && assets.iter().zip(files).all(|(asset, spec)| {
            json_str(asset, "sha256")
                .and_then(|digest| matches_local_asset_digest(spec, digest))
                .unwrap_or(false)
        })
}

pub(crate) fn directory_has_candidate_assets(
    assets_profile: &Json,
    group: &str,
    dir: &Path,
) -> Result<bool, CliError> {
    if !dir.is_dir() {
        return Ok(false);
    }
    let candidates = group_candidate_file_specs(assets_profile, group, false)?;
    for cand in candidates {
        let mut all_exist = true;
        for spec in cand {
            let name = json_str(spec, "name")?;
            if !dir.join(name).is_file() {
                all_exist = false;
                break;
            }
        }
        if all_exist {
            return Ok(true);
        }
    }
    Ok(false)
}

fn asset_record_json(
    resolved: &Path,
    digest: String,
    recorded_identity: FileIdentity,
    role: Option<&str>,
) -> Result<Json, CliError> {
    let resolved_str = resolved
        .to_str()
        .ok_or_else(|| CliError::Validation("asset path is not valid UTF-8".to_owned()))?;
    let device_u64 = u64::try_from(recorded_identity.device)
        .map_err(|_| CliError::Validation("negative st_dev on asset".to_owned()))?;
    let mtime_u64 = u64::try_from(recorded_identity.mtime_ns)
        .map_err(|_| CliError::Validation("negative mtime_ns on asset".to_owned()))?;
    let ctime_u64 = u64::try_from(recorded_identity.ctime_ns)
        .map_err(|_| CliError::Validation("negative ctime_ns on asset".to_owned()))?;

    let mut record = vec![
        ("path", Json::from(resolved_str)),
        ("sha256", Json::from(digest)),
        ("device", Json::integer(device_u64)),
        ("inode", Json::integer(recorded_identity.inode)),
        ("size", Json::integer(recorded_identity.size)),
        ("mtime_ns", Json::integer(mtime_u64)),
        ("ctime_ns", Json::integer(ctime_u64)),
    ];
    if let Some(uuid) = recorded_identity.volume_uuid {
        record.push(("volume_uuid", Json::from(uuid)));
    }
    if let Some(role_name) = role {
        record.push(("role", Json::from(role_name)));
    }
    Ok(Json::new_object(record))
}

/// Stops a hash between chunks once a stop signal has arrived. Only commands that install the stop handlers (`pull`) can see one here; elsewhere the signal still ends the process at once. Hashing a pinned shard takes long enough that waiting for it would make Ctrl-C look ignored.
fn ensure_hash_not_interrupted(spec_name: &str) -> Result<(), CliError> {
    if tokspur_sys::stop_requested() {
        return Err(CliError::Validation(format!(
            "Verification interrupted: {spec_name}"
        )));
    }
    Ok(())
}

/// Resolve the sidecar in a draft group that has already passed check_adoption.
pub(crate) fn adopted_mtp_path(assets: &[Json]) -> Option<PathBuf> {
    let asset = match assets {
        [single] => single,
        group => group.iter().find(|asset| {
            asset
                .find("sha256")
                .ok()
                .flatten()
                .and_then(|v| v.string().ok())
                == Some(tokspur_pack::MTP_SIDECAR_SHA256.as_bytes())
        })?,
    };
    let path = asset.find("path").ok().flatten()?.string().ok()?;
    std::str::from_utf8(path).ok().map(PathBuf::from)
}

// Reused or explicitly adopted files may have an older qualified digest.
fn matches_local_asset_digest(spec: &Json, digest: &str) -> Result<bool, CliError> {
    if digest == json_str(spec, "sha256")? {
        return Ok(true);
    }
    let Some(compatible) =
        spec.find("compatible_local_sha256")
            .map_err(|source| CliError::Json {
                context: "invalid asset profile",
                source,
            })?
    else {
        return Ok(false);
    };
    let pins = compatible.array().map_err(|source| CliError::Json {
        context: "compatible_local_sha256 must be an array",
        source,
    })?;
    for pin in pins {
        if pin.string().map_err(|source| CliError::Json {
            context: "invalid compatible asset digest",
            source,
        })? == digest.as_bytes()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn verify_asset(path: &Path, spec: &Json) -> Result<Json, CliError> {
    verify_asset_with_specs(path, spec, &[spec])
}

fn verify_asset_with_specs(
    path: &Path,
    spec: &Json,
    allowed_specs: &[&Json],
) -> Result<Json, CliError> {
    let spec_name = json_str(spec, "name")?;
    let expected_size = json_u64(spec, "size")?;
    let role = optional_asset_role(spec)?;
    let is_derived_pack = role == Some("derived_pack");

    let resolved = fs::canonicalize(path).map_err(|source| CliError::Io {
        context: format!("cannot resolve asset {spec_name}"),
        source,
    })?;
    let before = FileIdentity::of_resolved_path(&resolved)?;
    if before.size != expected_size {
        let short = resolved
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(spec_name);
        return Err(CliError::Validation(format!("Unexpected size: {short}")));
    }

    let parent = resolved
        .parent()
        .ok_or_else(|| CliError::Validation("asset path has no parent".to_owned()))?;
    let file_name = resolved
        .file_name()
        .ok_or_else(|| CliError::Validation("asset path has no filename".to_owned()))?;
    let dir_fd = open_nofollow_dir(parent, "asset parent directory")?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| CliError::Validation("asset filename contains NUL".to_owned()))?;
    let file = openat(
        dir_fd.as_fd(),
        &c_name,
        O_RDONLY | O_NOFOLLOW | O_CLOEXEC,
        0,
    )
    .map_err(|source| CliError::Io {
        context: format!("cannot open asset {spec_name}"),
        source,
    })?;
    let opened = fstat(file.as_fd()).map_err(|source| CliError::Io {
        context: "cannot stat opened asset".to_owned(),
        source,
    })?;
    if !opened.is_regular() {
        return Err(CliError::Validation(
            "Asset must be a regular file".to_owned(),
        ));
    }
    if is_derived_pack && opened.nlink != 1 {
        return Err(CliError::Validation(
            "Derived pack asset must not have multiple hard links".to_owned(),
        ));
    }
    set_nocache(file.as_fd(), true).map_err(|source| CliError::Io {
        context: "cannot set F_NOCACHE on asset".to_owned(),
        source,
    })?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; ASSET_STREAM_CHUNK];
    let mut at = 0u64;
    while at < before.size {
        ensure_hash_not_interrupted(spec_name)?;
        let take = (before.size - at).min(ASSET_STREAM_CHUNK as u64) as usize;
        pread_exact(file.as_fd(), &mut buf[..take], at).map_err(|source| CliError::Io {
            context: format!("failed reading asset {spec_name}"),
            source,
        })?;
        hasher.update(&buf[..take]);
        at += take as u64;
    }

    let after_open = fstat(file.as_fd()).map_err(|source| CliError::Io {
        context: "cannot re-stat opened asset".to_owned(),
        source,
    })?;
    if (after_open.dev, after_open.ino) != (before.device, before.inode) {
        return Err(CliError::Validation(
            "Asset changed while opening".to_owned(),
        ));
    }
    if FileIdentity::of_resolved_path(&resolved)? != before {
        return Err(CliError::Validation(
            "Asset changed during verification".to_owned(),
        ));
    }
    let digest = hex(&hasher.finalize());
    let mut digest_ok = false;
    for candidate in allowed_specs {
        if matches_local_asset_digest(candidate, &digest)? {
            digest_ok = true;
            break;
        }
    }
    if !digest_ok {
        let short = resolved
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(spec_name);
        return Err(CliError::Validation(format!("Checksum mismatch: {short}")));
    }

    let mut recorded_identity = before;
    if is_derived_pack {
        if (after_open.mode & 0o222) != 0 {
            fchmod(file.as_fd(), 0o444).map_err(|source| CliError::Io {
                context: format!("cannot seal derived pack {spec_name} read-only (0444)"),
                source,
            })?;
        }
        let sealed = fstat(file.as_fd()).map_err(|source| CliError::Io {
            context: "cannot stat sealed derived pack".to_owned(),
            source,
        })?;
        if (sealed.mode & 0o222) != 0 || sealed.nlink != 1 {
            return Err(CliError::Validation(
                "Derived pack asset must be read-only with a single link".to_owned(),
            ));
        }
        drop(file);
        let post_seal = FileIdentity::of_resolved_path(&resolved)?;
        if (
            post_seal.device,
            post_seal.inode,
            post_seal.size,
            post_seal.mtime_ns,
        ) != (
            recorded_identity.device,
            recorded_identity.inode,
            recorded_identity.size,
            recorded_identity.mtime_ns,
        ) {
            return Err(CliError::Validation(
                "Asset changed during verification".to_owned(),
            ));
        }
        recorded_identity = post_seal;
    } else {
        drop(file);
    }

    asset_record_json(&resolved, digest, recorded_identity, role)
}

/// Returns pinned variant file specs in `dflash2_draft.variants` sharing `file_name` whose SHA-256 differs from `primary_sha256`.
pub(crate) fn dflash2_superseded_file_specs<'a>(
    assets_profile: &'a Json,
    file_name: &str,
    primary_sha256: &str,
) -> Result<Vec<&'a Json>, CliError> {
    let Some(key) = dflash2_profile_group_key(assets_profile) else {
        return Ok(Vec::new());
    };
    let Some(group) = assets_profile.find(key).ok().flatten() else {
        return Ok(Vec::new());
    };
    let Some(variants) = group
        .find("variants")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for variant in variants {
        if let Some(files) = variant
            .find("files")
            .ok()
            .flatten()
            .and_then(|f| f.array().ok())
        {
            for spec in files {
                if json_str(spec, "name")? == file_name
                    && json_str(spec, "sha256")? != primary_sha256
                {
                    out.push(spec);
                }
            }
        }
    }
    Ok(out)
}

/// Checks whether `path` is an unmodified, single-link regular file matching one of `superseded_specs` by size and full SHA-256.
pub(crate) fn verify_superseded_asset(
    path: &Path,
    superseded_specs: &[&Json],
) -> Result<Option<FileIdentity>, CliError> {
    if superseded_specs.is_empty() {
        return Ok(None);
    }
    let resolved = fs::canonicalize(path).map_err(|source| CliError::Io {
        context: "cannot resolve existing asset".to_owned(),
        source,
    })?;
    let parent = resolved
        .parent()
        .ok_or_else(|| CliError::Validation("asset path has no parent".to_owned()))?;
    let file_name = resolved
        .file_name()
        .ok_or_else(|| CliError::Validation("asset path has no filename".to_owned()))?;
    let dir_fd = open_nofollow_dir(parent, "asset parent directory")?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| CliError::Validation("asset filename contains NUL".to_owned()))?;
    let lstat_info = lstat_at(dir_fd.as_fd(), &c_name).map_err(|source| CliError::Io {
        context: "cannot stat existing asset".to_owned(),
        source,
    })?;
    if !lstat_info.is_regular() || lstat_info.nlink != 1 {
        return Ok(None);
    }
    let mut matching_size: Vec<&Json> = Vec::new();
    for cand in superseded_specs {
        if optional_asset_role(cand)?.is_none() && json_u64(cand, "size")? == lstat_info.size {
            matching_size.push(*cand);
        }
    }
    let Some(&first_spec) = matching_size.first() else {
        return Ok(None);
    };
    if verify_asset_with_specs(&resolved, first_spec, &matching_size).is_err() {
        return Ok(None);
    }
    let after = FileIdentity::of_resolved_path(&resolved)?;
    if (
        after.device,
        after.inode,
        after.size,
        after.mtime_ns,
        after.ctime_ns,
    ) != (
        lstat_info.dev,
        lstat_info.ino,
        lstat_info.size,
        lstat_info.mtime_ns,
        lstat_info.ctime_ns,
    ) {
        return Ok(None);
    }
    Ok(Some(after))
}

/// Verifies a downloaded `.part` file in a single streaming SHA-256 pass, unlinking on checksum mismatch, and atomically publishes `dest_path`.
pub(crate) fn publish_verified_part(
    part_path: &Path,
    dest_path: &Path,
    spec: &Json,
    replace_existing: Option<&FileIdentity>,
) -> Result<Json, CliError> {
    let spec_name = json_str(spec, "name")?;
    let expected_size = json_u64(spec, "size")?;
    let expected_sha256 = json_str(spec, "sha256")?;
    let role = optional_asset_role(spec)?;
    let is_derived_pack = role == Some("derived_pack");

    let parent = dest_path
        .parent()
        .ok_or_else(|| CliError::Validation("asset path has no parent".to_owned()))?;
    if part_path.parent() != Some(parent) {
        return Err(CliError::Validation(
            "partial asset path must share parent directory with destination".to_owned(),
        ));
    }
    let dest_name = dest_path
        .file_name()
        .ok_or_else(|| CliError::Validation("asset path has no filename".to_owned()))?;
    let part_name = part_path
        .file_name()
        .ok_or_else(|| CliError::Validation("partial asset path has no filename".to_owned()))?;
    let short = dest_name.to_str().unwrap_or(spec_name);

    let dir_fd = open_nofollow_dir(parent, "asset parent directory")?;
    let part_c = CString::new(part_name.as_bytes())
        .map_err(|_| CliError::Validation("asset filename contains NUL".to_owned()))?;
    let dest_c = CString::new(dest_name.as_bytes())
        .map_err(|_| CliError::Validation("asset filename contains NUL".to_owned()))?;

    let lstat_before = lstat_at(dir_fd.as_fd(), &part_c).map_err(|source| CliError::Io {
        context: format!("cannot stat downloaded {spec_name}"),
        source,
    })?;
    if !lstat_before.is_regular() {
        return Err(CliError::Validation(
            "Downloaded asset must be a regular file".to_owned(),
        ));
    }
    if lstat_before.nlink != 1 {
        return Err(CliError::Validation(
            "Downloaded asset must not have multiple hard links".to_owned(),
        ));
    }
    if lstat_before.size != expected_size {
        return Err(CliError::Validation(format!("Unexpected size: {short}")));
    }

    let file = openat(
        dir_fd.as_fd(),
        &part_c,
        O_RDONLY | O_NOFOLLOW | O_CLOEXEC,
        0,
    )
    .map_err(|source| CliError::Io {
        context: format!("cannot open downloaded {spec_name}"),
        source,
    })?;
    let opened = fstat(file.as_fd()).map_err(|source| CliError::Io {
        context: "cannot stat opened downloaded asset".to_owned(),
        source,
    })?;
    if !opened.is_regular()
        || opened.nlink != 1
        || (
            opened.dev,
            opened.ino,
            opened.size,
            opened.mtime_ns,
            opened.ctime_ns,
        ) != (
            lstat_before.dev,
            lstat_before.ino,
            lstat_before.size,
            lstat_before.mtime_ns,
            lstat_before.ctime_ns,
        )
    {
        return Err(CliError::Validation(
            "Asset changed while opening".to_owned(),
        ));
    }
    set_nocache(file.as_fd(), true).map_err(|source| CliError::Io {
        context: "cannot set F_NOCACHE on downloaded asset".to_owned(),
        source,
    })?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; ASSET_STREAM_CHUNK];
    let mut at = 0u64;
    while at < opened.size {
        ensure_hash_not_interrupted(spec_name)?;
        let take = (opened.size - at).min(ASSET_STREAM_CHUNK as u64) as usize;
        pread_exact(file.as_fd(), &mut buf[..take], at).map_err(|source| CliError::Io {
            context: format!("failed reading downloaded {spec_name}"),
            source,
        })?;
        hasher.update(&buf[..take]);
        at += take as u64;
    }

    let after_hash = fstat(file.as_fd()).map_err(|source| CliError::Io {
        context: "cannot re-stat downloaded asset".to_owned(),
        source,
    })?;
    let lstat_after = lstat_at(dir_fd.as_fd(), &part_c).map_err(|source| CliError::Io {
        context: "cannot re-inspect downloaded asset".to_owned(),
        source,
    })?;
    if (
        after_hash.dev,
        after_hash.ino,
        after_hash.size,
        after_hash.mtime_ns,
        after_hash.ctime_ns,
    ) != (
        opened.dev,
        opened.ino,
        opened.size,
        opened.mtime_ns,
        opened.ctime_ns,
    ) || (
        lstat_after.dev,
        lstat_after.ino,
        lstat_after.size,
        lstat_after.mtime_ns,
        lstat_after.ctime_ns,
    ) != (
        opened.dev,
        opened.ino,
        opened.size,
        opened.mtime_ns,
        opened.ctime_ns,
    ) {
        return Err(CliError::Validation(
            "Asset changed during verification".to_owned(),
        ));
    }

    let digest = hex(&hasher.finalize());
    if digest != expected_sha256 {
        drop(file);
        let _ignored = unlink_at(dir_fd.as_fd(), &part_c, false);
        return Err(CliError::Validation(format!("Checksum mismatch: {short}")));
    }

    match lstat_at(dir_fd.as_fd(), &dest_c) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Ok(existing)
            if !is_derived_pack
                && existing.is_regular()
                && existing.nlink == 1
                && replace_existing.is_some_and(|old| {
                    (
                        existing.dev,
                        existing.ino,
                        existing.size,
                        existing.mtime_ns,
                        existing.ctime_ns,
                    ) == (old.device, old.inode, old.size, old.mtime_ns, old.ctime_ns)
                }) => {}
        Ok(_) => {
            return Err(CliError::Validation(format!(
                "Refusing to overwrite existing asset: {short}"
            )));
        }
        Err(source) => {
            return Err(CliError::Io {
                context: "cannot inspect destination asset".to_owned(),
                source,
            });
        }
    }

    let target_mode = if is_derived_pack { 0o444 } else { 0o644 };
    fchmod(file.as_fd(), target_mode).map_err(|source| CliError::Io {
        context: format!("cannot set permissions on {spec_name}"),
        source,
    })?;
    fsync(file.as_fd()).map_err(|source| CliError::Io {
        context: format!("cannot fsync {spec_name}"),
        source,
    })?;
    fs::rename(part_path, dest_path).map_err(|source| CliError::Io {
        context: format!("cannot publish verified asset {spec_name}"),
        source,
    })?;
    fsync(dir_fd.as_fd()).map_err(|source| CliError::Io {
        context: "cannot fsync asset parent directory".to_owned(),
        source,
    })?;

    let sealed = fstat(file.as_fd()).map_err(|source| CliError::Io {
        context: "cannot stat published asset".to_owned(),
        source,
    })?;
    if is_derived_pack && ((sealed.mode & 0o222) != 0 || sealed.nlink != 1) {
        return Err(CliError::Validation(
            "Derived pack asset must be read-only with a single link".to_owned(),
        ));
    }
    drop(file);

    let resolved = fs::canonicalize(dest_path).map_err(|source| CliError::Io {
        context: format!("cannot resolve asset {spec_name}"),
        source,
    })?;
    let published_identity = FileIdentity::of_resolved_path(&resolved)?;
    if (
        published_identity.device,
        published_identity.inode,
        published_identity.size,
        published_identity.mtime_ns,
    ) != (opened.dev, opened.ino, opened.size, opened.mtime_ns)
    {
        return Err(CliError::Validation(
            "Asset changed during verification".to_owned(),
        ));
    }
    asset_record_json(&resolved, digest, published_identity, role)
}

pub(crate) fn check_adoption_group(
    adoption: &Json,
    assets_profile: &Json,
    adoption_key: &str,
    profile_key: &str,
    include_dflash2_draft: bool,
) -> Result<(), CliError> {
    let group_obj = adoption
        .find(adoption_key)
        .map_err(|source| CliError::Json {
            context: "invalid adoption.json",
            source,
        })?
        .ok_or_else(|| {
            CliError::Validation(format!(
                "missing configuration field '{adoption_key}'; re-run adopt/configure"
            ))
        })?;
    let dir_str = json_str(group_obj, "directory")?;
    let assets = group_obj
        .find("assets")
        .map_err(|source| CliError::Json {
            context: "invalid adoption group",
            source,
        })?
        .ok_or_else(|| {
            CliError::Validation(
                "missing configuration field 'assets'; re-run adopt/configure".to_owned(),
            )
        })?
        .array()
        .map_err(|source| CliError::Json {
            context: "adoption assets must be an array",
            source,
        })?;

    let candidate_specs =
        group_candidate_file_specs(assets_profile, profile_key, include_dflash2_draft)?;
    let same_len: Vec<&Vec<Json>> = candidate_specs
        .into_iter()
        .filter(|spec_files| assets.len() == spec_files.len())
        .collect();
    if same_len.is_empty() {
        return Err(CliError::Validation(
            "Incomplete adopted asset set".to_owned(),
        ));
    }

    let mut matched_spec: Option<&Vec<Json>> = None;
    for spec_files in &same_len {
        let mut all_match = true;
        for (asset, spec) in assets.iter().zip(spec_files.iter()) {
            let asset_sha = json_str(asset, "sha256")?;
            let spec_role = optional_asset_role(spec)?;
            let asset_role = optional_asset_role(asset)?;
            if asset_role != spec_role || !matches_local_asset_digest(spec, asset_sha)? {
                all_match = false;
                break;
            }
        }
        if all_match {
            matched_spec = Some(*spec_files);
            break;
        }
    }
    let matched_spec = matched_spec.ok_or_else(|| {
        CliError::Validation("Asset manifest differs from the pinned profile".to_owned())
    })?;

    for (asset, spec) in assets.iter().zip(matched_spec.iter()) {
        let spec_name = json_str(spec, "name")?;
        let is_derived_pack = optional_asset_role(spec)? == Some("derived_pack");
        let asset_path = PathBuf::from(json_str(asset, "path")?);
        let actual = FileIdentity::of_resolved_path(&asset_path)
            .map_err(|_| CliError::Validation(format!("Asset changed; re-adopt: {spec_name}")))?;
        if is_derived_pack {
            let f = File::open(&asset_path).map_err(|_| {
                CliError::Validation(format!("Asset changed; re-adopt: {spec_name}"))
            })?;
            let st = fstat(f.as_fd()).map_err(|_| {
                CliError::Validation(format!("Asset changed; re-adopt: {spec_name}"))
            })?;
            if (st.mode & 0o222) != 0 || st.nlink != 1 {
                return Err(CliError::Validation(format!(
                    "Asset changed; re-adopt: {spec_name}"
                )));
            }
        }
        let recorded = FileIdentity {
            device: i32::try_from(json_i128(asset, "device")?)
                .map_err(|_| CliError::Validation("invalid recorded asset device".to_owned()))?,
            inode: json_u64(asset, "inode")?,
            size: json_u64(asset, "size")?,
            mtime_ns: json_i128(asset, "mtime_ns")?,
            ctime_ns: json_i128(asset, "ctime_ns")?,
            volume_uuid: recorded_volume_uuid(asset)?,
        };
        if recorded.device < 0 {
            return Err(CliError::Validation(
                "invalid recorded asset device".to_owned(),
            ));
        }
        if !actual.matches_adopted(&recorded) {
            return Err(CliError::Validation(format!(
                "Asset changed; re-adopt: {spec_name}"
            )));
        }
        let selected = Path::new(dir_str).join(spec_name);
        let resolved_selected = fs::canonicalize(&selected).map_err(|_| {
            CliError::Validation("Selected asset link changed; re-adopt".to_owned())
        })?;
        if resolved_selected != asset_path {
            return Err(CliError::Validation(
                "Selected asset link changed; re-adopt".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Validates full adoption against the pinned asset profile, including legacy draft records and the Python reference in `src/tokspur/local.py`.
pub fn check_adoption(adoption: &Json, assets_profile: &Json) -> Result<(), CliError> {
    let schema = adoption
        .find("schema")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok());
    let verification = adoption
        .find("verification")
        .ok()
        .flatten()
        .and_then(|v| v.string().ok());
    if schema != Some(1) || verification != Some(b"full-sha256".as_slice()) {
        return Err(CliError::Validation(
            "Full asset verification is required".to_owned(),
        ));
    }

    for group in ["target", "draft"] {
        if group == "draft"
            && target_only(assets_profile)
            && adoption.find("draft").ok().flatten().is_none()
        {
            continue;
        }
        check_adoption_group(adoption, assets_profile, group, group, true)?;
    }
    if adoption
        .find("dflash2_draft")
        .map_err(|source| CliError::Json {
            context: "invalid adoption.json",
            source,
        })?
        .is_some()
    {
        let profile_key = dflash2_profile_group_key(assets_profile).ok_or_else(|| {
            CliError::Validation("flash-next-assets.json missing dflash2_draft".to_owned())
        })?;
        check_adoption_group(
            adoption,
            assets_profile,
            "dflash2_draft",
            profile_key,
            false,
        )?;
    }
    Ok(())
}

pub(crate) fn verify_group_directory(
    specs: &Json,
    profile_group: &str,
    label: &str,
    raw_dir: &Path,
    only: Option<&Vec<Json>>,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    let directory = fs::canonicalize(raw_dir).map_err(|source| CliError::Io {
        context: format!("cannot resolve {label} directory"),
        source,
    })?;
    let dir_str = directory
        .to_str()
        .ok_or_else(|| CliError::Validation("directory path is not valid UTF-8".to_owned()))?;
    // A caller that names one pinned file set gets that set or an error, never another set that happens to be in the directory.
    let candidates = match only {
        Some(files) => vec![files],
        None => group_candidate_file_specs(specs, profile_group, false)?,
    };
    let mut active: Vec<&Vec<Json>> = if candidates.len() == 1 {
        vec![candidates[0]]
    } else {
        let mut present = Vec::new();
        for cand in &candidates {
            let mut all_exist = true;
            for spec in *cand {
                let name = json_str(spec, "name")?;
                let expected_size = json_u64(spec, "size")?;
                // Local DFlash2 variants use the same filenames. Size narrows candidates
                // first; same-filename, same-size variants disambiguate by SHA-256 below.
                if !fs::metadata(directory.join(name)).is_ok_and(|file| file.len() == expected_size)
                {
                    all_exist = false;
                    break;
                }
            }
            if all_exist {
                present.push(*cand);
            }
        }
        if present.len() > 1 {
            let first = present[0];
            let mut same_layout = true;
            for other in &present[1..] {
                if other.len() != first.len() {
                    same_layout = false;
                    break;
                }
                for (a, b) in first.iter().zip(other.iter()) {
                    if json_str(a, "name")? != json_str(b, "name")?
                        || json_u64(a, "size")? != json_u64(b, "size")?
                        || optional_asset_role(a)? != optional_asset_role(b)?
                    {
                        same_layout = false;
                        break;
                    }
                }
                if !same_layout {
                    break;
                }
            }
            if !same_layout {
                return Err(CliError::Validation(format!(
                    "Ambiguous {label} asset variants present in {}",
                    directory.display()
                )));
            }
        }
        if present.is_empty() {
            vec![candidates[0]]
        } else {
            present
        }
    };
    let slot_count = active[0].len();
    let mut verified = Vec::with_capacity(slot_count);
    for idx in 0..slot_count {
        let primary_spec = &active[0][idx];
        let name = json_str(primary_spec, "name")?;
        let mut allowed_specs = Vec::with_capacity(active.len());
        for cand in &active {
            let _ = json_str(&cand[idx], "sha256")?;
            allowed_specs.push(&cand[idx]);
        }
        writeln!(out, "Verifying {label}: {name}").map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
        out.flush().map_err(|source| CliError::Io {
            context: "stdout flush failed".to_owned(),
            source,
        })?;
        let record = verify_asset_with_specs(&directory.join(name), primary_spec, &allowed_specs)?;
        let actual_sha = json_str(&record, "sha256")?;
        active.retain(|cand| matches_local_asset_digest(&cand[idx], actual_sha).unwrap_or(false));
        verified.push(record);
    }
    Ok(Json::new_object([
        ("directory", Json::from(dir_str)),
        ("assets", Json::Array(verified)),
    ]))
}

pub(crate) fn preserved_dflash2_group(tokspur_base: &Path, specs: &Json) -> Option<Json> {
    let profile_key = dflash2_profile_group_key(specs)?;
    let existing = read_json_file(&tokspur_base.join("adoption.json")).ok()?;
    let group_obj = existing.find("dflash2_draft").ok().flatten()?.clone();
    check_adoption_group(&existing, specs, "dflash2_draft", profile_key, false).ok()?;
    Some(group_obj)
}

pub(crate) fn finalize_and_write_adoption(
    tokspur_base: &Path,
    specs: &Json,
    adopted: Json,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    let target = adopted
        .find("target")
        .map_err(|source| CliError::Json {
            context: "invalid target adoption",
            source,
        })?
        .ok_or_else(|| CliError::Validation("missing target adoption".to_owned()))?;
    let assets = target
        .find("assets")
        .map_err(|source| CliError::Json {
            context: "invalid target adoption assets",
            source,
        })?
        .ok_or_else(|| CliError::Validation("missing target assets".to_owned()))?
        .array()
        .map_err(|source| CliError::Json {
            context: "invalid target assets",
            source,
        })?;
    let first = assets
        .first()
        .ok_or_else(|| CliError::Validation("empty target assets".to_owned()))?;
    let first_path = Path::new(json_str(first, "path")?);
    if json_str(first, "sha256")? == crate::text_assets::SHARD1_SHA256
        || crate::text_assets::has_text_metadata(first_path)
    {
        crate::text_assets::derive(tokspur_base, first_path)?;
        writeln!(
            out,
            "Pinned tokenizer and chat template derived from verified metadata."
        )
        .map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
    }
    check_adoption(&adopted, specs)?;
    write_private_json(tokspur_base, Path::new("adoption.json"), &adopted)?;
    Ok(adopted)
}

pub(crate) fn adopt_weights_locked(
    layout: &RuntimeLayout,
    tokspur_base: &Path,
    target_dir: &Path,
    draft_dir: &Path,
    dflash2_dir: Option<&Path>,
    dflash2_variant: Option<&str>,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    let specs = read_json_file(&layout.assets_profile_path())?;
    let mut fields: Vec<(&str, Json)> = vec![
        ("schema", Json::integer(1)),
        ("verification", Json::from("full-sha256")),
    ];
    for (group, raw_dir) in [("target", target_dir), ("draft", draft_dir)] {
        if group == "draft"
            && target_only(&specs)
            && raw_dir == target_dir
            && !directory_has_candidate_assets(&specs, group, raw_dir)?
        {
            continue;
        }
        fields.push((
            group,
            verify_group_directory(&specs, group, group, raw_dir, None, out)?,
        ));
    }
    if let Some(df_dir) = dflash2_dir {
        fields.push((
            "dflash2_draft",
            verify_dflash2_directory(&specs, df_dir, dflash2_variant, out)?,
        ));
    } else if let Some(existing_df) = preserved_dflash2_group(tokspur_base, &specs) {
        fields.push(("dflash2_draft", existing_df));
    }

    let adopted = finalize_and_write_adoption(tokspur_base, &specs, Json::new_object(fields), out)?;
    writeln!(
        out,
        "Existing weights verified in place. No model files copied or downloaded."
    )
    .map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    Ok(adopted)
}

/// Verifies a DFlash2 checkpoint directory against the pinned asset profile. With `variant` the directory must hold that checkpoint; without it, any checkpoint the profile pins.
fn verify_dflash2_directory(
    specs: &Json,
    dflash2_dir: &Path,
    variant: Option<&str>,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    let profile_key = dflash2_profile_group_key(specs).ok_or_else(|| {
        CliError::Validation("flash-next-assets.json missing dflash2_draft".to_owned())
    })?;
    let Some(name) = variant else {
        return verify_group_directory(specs, profile_key, "dflash2", dflash2_dir, None, out);
    };
    let checkpoint = select_dflash2_checkpoint(specs, Some(name))?;
    verify_group_directory(
        specs,
        profile_key,
        "dflash2",
        dflash2_dir,
        Some(checkpoint.files),
        out,
    )
    .map_err(|err| match err {
        CliError::Validation(message) => CliError::Validation(format!(
            "{message}; the directory does not hold the pinned DFlash2 variant '{name}'"
        )),
        other => other,
    })
}

/// Verifies `dflash2_dir` against the pinned asset profile (against `dflash2_variant` alone when one is named) and records `"dflash2_draft"` in `adoption.json` under an already-held `StateLock`.
pub(crate) fn record_dflash2_in_adoption(
    tokspur_base: &Path,
    specs: &Json,
    adoption: &Json,
    dflash2_dir: &Path,
    dflash2_variant: Option<&str>,
    out: &mut dyn Write,
) -> Result<(Json, PathBuf), CliError> {
    let df_group = verify_dflash2_directory(specs, dflash2_dir, dflash2_variant, out)?;
    let resolved_dir = PathBuf::from(json_str(&df_group, "directory")?);
    let mut updated = adoption.clone();
    if let Json::Object(ref mut obj) = updated {
        obj.retain(|(k, _)| k != b"dflash2_draft");
        obj.push((b"dflash2_draft".to_vec(), df_group));
    }
    check_adoption(&updated, specs)?;
    write_private_json(tokspur_base, Path::new("adoption.json"), &updated)?;
    Ok((updated, resolved_dir))
}

/// Runs `tokspur adopt --target <dir> --draft <dir>`.
pub fn adopt_weights(
    layout: &RuntimeLayout,
    target_dir: &Path,
    draft_dir: &Path,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    adopt_weights_with_dflash2(layout, target_dir, draft_dir, None, out)
}

/// Runs `tokspur adopt` with optional `--dflash2-dir`.
pub fn adopt_weights_with_dflash2(
    layout: &RuntimeLayout,
    target_dir: &Path,
    draft_dir: &Path,
    dflash2_dir: Option<&Path>,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let tokspur_base = layout.tokspur_base()?;
    let _lock = StateLock::acquire(&tokspur_base)?;
    adopt_weights_locked(
        layout,
        &tokspur_base,
        target_dir,
        draft_dir,
        dflash2_dir,
        None,
        out,
    )?;
    Ok(())
}

/// Runs `tokspur adopt --check-only`.
pub fn check_adopted_weights(layout: &RuntimeLayout, out: &mut dyn Write) -> Result<(), CliError> {
    let tokspur_base = layout.tokspur_base()?;
    let _lock = StateLock::acquire(&tokspur_base)?;
    let adoption = read_json_file(&tokspur_base.join("adoption.json"))?;
    let assets_profile = read_json_file(&layout.assets_profile_path())?;
    check_adoption(&adoption, &assets_profile)?;
    writeln!(
        out,
        "Existing weights verified in place. No model files copied or downloaded."
    )
    .map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    Ok(())
}

pub(crate) fn configure_runtime_locked(
    layout: &RuntimeLayout,
    tokspur_base: &Path,
    port: u32,
    require_port_free: bool,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    if !(1024..=65535).contains(&port) {
        return Err(CliError::Validation(
            "Use an unprivileged local port".to_owned(),
        ));
    }
    let port_u16 = port as u16;
    if require_port_free && !port_available(port_u16) {
        return Err(CliError::Validation(format!(
            "Port {port} is occupied; configuration left unchanged"
        )));
    }

    let adoption = read_json_file(&tokspur_base.join("adoption.json"))?;
    let assets_profile = read_json_file(&layout.assets_profile_path())?;
    check_adoption(&adoption, &assets_profile)?;
    let profile = read_json_file(&layout.hardware_profile_path())?;
    let public_model = json_str(&profile, "public_model")?.to_owned();

    let state = private_dir(tokspur_base, Path::new("state"))?;
    let owner_path = state.join("owner.json");
    let expected_owner = Json::new_object([
        ("project", Json::from("tokspur")),
        ("schema", Json::integer(1)),
    ]);
    if owner_path.exists() {
        let actual_owner = read_json_file(&owner_path)?;
        let owner_ok = actual_owner
            .find("project")
            .ok()
            .flatten()
            .and_then(|v| v.string().ok())
            == Some(b"tokspur".as_slice())
            && actual_owner
                .find("schema")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                == Some(1)
            && actual_owner.object().is_ok_and(|o| o.len() == 2);
        if !owner_ok {
            return Err(CliError::Validation("Unknown state owner".to_owned()));
        }
    }
    write_private_json(tokspur_base, Path::new("state/owner.json"), &expected_owner)?;

    // Keep a key only if the server would admit it: a single-link 0600 file of 64 lowercase hex digits and a newline. Anything else, such as the empty file an interrupted write could leave, is replaced. The replacement is published atomically, so an interruption leaves the old state.
    let key_file = state.join("api-key");
    let key_valid = match fs::symlink_metadata(&key_file) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(CliError::Validation(
                "state/api-key must not be a symlink".to_owned(),
            ));
        }
        Ok(meta) => {
            meta.file_type().is_file()
                && meta.len() == 65
                && meta.permissions().mode() & 0o777 == 0o600
                && meta.nlink() == 1
                && fs::read(&key_file).is_ok_and(|bytes| {
                    bytes.split_last().is_some_and(|(last, digits)| {
                        *last == b'\n'
                            && digits.len() == 64
                            && digits
                                .iter()
                                .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
                    })
                })
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(source) => {
            return Err(CliError::Io {
                context: "cannot inspect state/api-key".to_owned(),
                source,
            });
        }
    };
    if !key_valid {
        let mut secret = [0u8; 32];
        random_bytes(&mut secret);
        write_private_bytes(
            tokspur_base,
            Path::new("state/api-key"),
            format!("{}\n", hex(&secret)).as_bytes(),
        )?;
    }

    let target_dir = PathBuf::from(json_str(
        adoption
            .find("target")
            .ok()
            .flatten()
            .ok_or_else(|| CliError::Validation("adoption missing target".to_owned()))?,
        "directory",
    )?);
    if target_dir.is_dir() {
        let model_dir = private_dir(tokspur_base, Path::new("state/models"))?;
        let link = model_dir.join(&public_model);
        if let Ok(meta) = fs::symlink_metadata(&link) {
            if meta.file_type().is_symlink() {
                let resolved_link = fs::canonicalize(&link).unwrap_or_default();
                let resolved_target =
                    fs::canonicalize(&target_dir).map_err(|source| CliError::Io {
                        context: "cannot resolve adopted target directory".to_owned(),
                        source,
                    })?;
                if resolved_link != resolved_target {
                    fs::remove_file(&link).map_err(|source| CliError::Io {
                        context: "cannot update model symlink".to_owned(),
                        source,
                    })?;
                    symlink(&target_dir, &link).map_err(|source| CliError::Io {
                        context: "cannot create model symlink".to_owned(),
                        source,
                    })?;
                }
            } else {
                return Err(CliError::Validation(
                    "Refusing to replace an existing model directory".to_owned(),
                ));
            }
        } else {
            symlink(&target_dir, &link).map_err(|source| CliError::Io {
                context: "cannot create model symlink".to_owned(),
                source,
            })?;
        }
    }

    write_private_json(
        tokspur_base,
        Path::new("configured.json"),
        &Json::new_object([
            ("port", Json::integer(u64::from(port))),
            ("profile", profile),
            ("model", Json::from(public_model)),
        ]),
    )?;
    writeln!(
        out,
        "Configured tokspur at http://127.0.0.1:{port}; inference not started."
    )
    .map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    Ok(())
}

/// Runs `tokspur configure --port <port>` (`cli.py:48-100`).
pub fn configure_runtime(
    layout: &RuntimeLayout,
    port: u32,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    let tokspur_base = layout.tokspur_base()?;
    let _lock = StateLock::acquire(&tokspur_base)?;
    configure_runtime_locked(layout, &tokspur_base, port, true, out)
}

/// Whether an executable of this name runs a later argv word as its program: a Python interpreter (a script or a `-m` module) or a POSIX shell (a script).
fn runs_later_words(executable: &str) -> bool {
    let lower = executable.to_ascii_lowercase();
    lower.starts_with("python")
        || lower.starts_with("pypy")
        || matches!(executable, "sh" | "bash" | "zsh" | "dash")
}

/// Pure process-matching predicate kept in step with `local.py:inference_processes`.
pub fn is_inference_worker_process(snap: &ProcessSnapshot, self_pid: i32) -> bool {
    if snap.pid == self_pid || snap.is_zombie() {
        return false;
    }
    const WORKER_NAMES: &[&str] = &[
        "omlx",
        "omlx-server",
        "splash",
        "llama-server",
        "tokspur-native",
        "branch8-target",
        "stage8-target",
        SCALAR_WORKER_NAME,
    ];

    fn basename(arg: &std::ffi::OsString) -> Option<&str> {
        Path::new(arg).file_name().and_then(|s| s.to_str())
    }
    let args_4 = &snap.argv[..snap.argv.len().min(4)];
    // What runs is argv[0] and the kernel's short name. A later word is an operand (`tail -f logs/llama-server`), unless an interpreter is running it as a script or module.
    let mut names = BTreeSet::new();
    if let Some(executable) = args_4.first().and_then(basename) {
        names.insert(executable);
    }
    if !snap.comm.is_empty() {
        names.insert(snap.comm.as_str());
    }
    let launched = if names.iter().any(|name| runs_later_words(name)) {
        args_4.get(1..).unwrap_or_default()
    } else {
        &[]
    };

    let mut is_worker = names.iter().any(|n| WORKER_NAMES.contains(n));
    is_worker |= launched
        .iter()
        .filter_map(basename)
        .any(|word| WORKER_NAMES.contains(&word) || word == "mlx_lm.server");
    // Darwin p_comm fallback only when foreign/unreadable argv is empty; never match when readable argv disagrees.
    let scalar_short = &SCALAR_WORKER_NAME[..DARWIN_MAXCOMLEN];
    is_worker |= snap.argv.is_empty() && snap.comm == scalar_short;
    is_worker |= names.contains("ollama") && args_4.iter().any(|arg| arg == "runner");
    is_worker
}

/// Scans all live OS processes via `libproc` and returns active inference workers (`[{"pid": ..., "runtime": "inference worker"}]`).
pub fn inference_processes() -> Result<Vec<i32>, CliError> {
    let self_pid = std::process::id() as i32;
    let procs = list_live_processes().map_err(|source| CliError::Io {
        context: "cannot enumerate live OS processes".to_owned(),
        source,
    })?;
    let mut pids: Vec<i32> = procs
        .iter()
        .filter(|snap| is_inference_worker_process(snap, self_pid))
        .map(|snap| snap.pid)
        .collect();
    pids.sort_unstable();
    pids.dedup();
    Ok(pids)
}

/// Whether `tokspur-server` may inherit this variable from the caller. The server reads nothing from its environment, so it gets the usual session basics and this project's own settings. Everything else stays out of the process that holds the API key and the prompts: loader overrides (`DYLD_*`), exported credentials, `HF_*` and Python overrides.
fn server_environment_allows(name: &str) -> bool {
    matches!(
        name,
        "PATH" | "HOME" | "USER" | "LOGNAME" | "SHELL" | "LANG" | "TZ" | "TERM"
    ) || name.starts_with("LC_")
        || name.starts_with("TOKSPUR_")
}

/// Builds the allowlisted `tokspur-server` environment matching `local.py:isolated_environment`.
pub fn isolated_environment(tokspur_base: &Path) -> Result<BTreeMap<String, String>, CliError> {
    let mut env = BTreeMap::new();
    for (key, value) in std::env::vars_os() {
        let Ok(k) = key.into_string() else {
            continue;
        };
        if !server_environment_allows(&k) {
            continue;
        }
        let v = value
            .into_string()
            .map_err(|_| CliError::Validation(format!("environment variable {k} must be UTF-8")))?;
        env.insert(k, v);
    }
    let hf_home = private_dir(tokspur_base, Path::new("state/hf-home"))?;
    let tmp_dir = private_dir(tokspur_base, Path::new("state/tmp"))?;
    env.insert("HF_HOME".to_owned(), hf_home.to_string_lossy().into_owned());
    env.insert("HF_HUB_OFFLINE".to_owned(), "1".to_owned());
    env.insert("HF_HUB_DISABLE_IMPLICIT_TOKEN".to_owned(), "1".to_owned());
    env.insert("HF_HUB_DISABLE_TELEMETRY".to_owned(), "1".to_owned());
    env.insert("DO_NOT_TRACK".to_owned(), "1".to_owned());
    env.insert("TMPDIR".to_owned(), tmp_dir.to_string_lossy().into_owned());
    env.insert("NO_PROXY".to_owned(), "localhost,127.0.0.1,::1".to_owned());
    fs::set_permissions(&hf_home, fs::Permissions::from_mode(0o700)).map_err(|source| {
        CliError::Io {
            context: "cannot set state/hf-home permissions".to_owned(),
            source,
        }
    })?;
    fs::set_permissions(&tmp_dir, fs::Permissions::from_mode(0o700)).map_err(|source| {
        CliError::Io {
            context: "cannot set state/tmp permissions".to_owned(),
            source,
        }
    })?;
    Ok(env)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::ffi::OsString;

    use super::*;

    #[test]
    fn qwen4_accepts_the_previous_mtp_only_for_local_reuse() {
        let profile = parse_json_limited(
            include_bytes!("../../../../profiles/qwen4-35b-assets.json"),
            JsonLimits::new(MAX_JSON_FILE, 500_000, 64),
        )
        .unwrap();
        let groups = group_candidate_file_specs(&profile, "draft", false).unwrap();
        let spec = &groups[0][0];
        let previous = "665a2bdff3350c3fece326cb27c93d181ef1a24eeaf7490cc07b9127714ab0e4";
        let current = "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2";
        assert_eq!(json_str(spec, "sha256").unwrap(), current);
        assert!(matches_local_asset_digest(spec, previous).unwrap());
        assert!(matches_local_asset_digest(spec, current).unwrap());
        assert!(!matches_local_asset_digest(spec, &"0".repeat(64)).unwrap());
        let targets = group_candidate_file_specs(&profile, "target", false).unwrap();
        assert!(!matches_local_asset_digest(&targets[0][0], previous).unwrap());
    }

    #[test]
    fn the_shipped_profile_has_every_file_set_the_adoption_check_reads() {
        let profile = parse_json_limited(
            include_bytes!("../../../../profiles/flash-next-assets.json"),
            JsonLimits::new(MAX_JSON_FILE, 500_000, 64),
        )
        .unwrap();
        let sizes = |group: &str, include_dflash2_draft: bool| -> Vec<usize> {
            group_candidate_file_specs(&profile, group, include_dflash2_draft)
                .unwrap()
                .iter()
                .map(|files| files.len())
                .collect()
        };
        assert_eq!(sizes("target", true), [2]);
        assert_eq!(sizes("draft", false), [1]);
        // The MTP sidecar, then the DFlash2 checkpoint a receipt may name instead.
        assert_eq!(sizes("draft", true), [1, 2]);
        // WiSE-FT50 and the three earlier releases.
        assert_eq!(sizes("dflash2_draft", false), [2, 2, 2, 2]);
    }

    #[test]
    fn the_shipped_profiles_name_their_dflash2_variants_for_download() {
        let parse = |bytes: &[u8]| {
            parse_json_limited(bytes, JsonLimits::new(MAX_JSON_FILE, 500_000, 64)).unwrap()
        };
        let qwen4 = parse(include_bytes!("../../../../profiles/qwen4-35b-assets.json"));
        let flash_next = parse(include_bytes!(
            "../../../../profiles/flash-next-assets.json"
        ));

        // No name, and the reserved name, select the primary checkpoint.
        for name in [None, Some(DEFAULT_DFLASH2_VARIANT)] {
            let primary = select_dflash2_checkpoint(&qwen4, name).unwrap();
            assert_eq!(primary.variant, None);
            assert_eq!(
                primary.revision,
                Some("84fb99ec6b85c4a41d8007d53a6d41d835ae1d00")
            );
            assert_eq!(
                primary.managed_leaf().unwrap(),
                "Qwen4-35B-A3B-tokspur-DFlash2"
            );
        }

        let japanese = select_dflash2_checkpoint(&qwen4, Some("japanese")).unwrap();
        assert_eq!(japanese.variant, Some("japanese"));
        assert_eq!(japanese.repo, "san-digital/Qwen4-35B-A3B-tokspur-DFlash2");
        assert_eq!(
            japanese.revision,
            Some("19651b4e62df18bf5982e25293c309649c151050")
        );
        assert_eq!(
            japanese.managed_leaf().unwrap(),
            "Qwen4-35B-A3B-tokspur-DFlash2-japanese"
        );
        assert_eq!(
            json_str(&japanese.files[1], "sha256").unwrap(),
            "a577c031b25ac52487aa115fdd84e82ec5a63019f9ecb58873867d718a74fa03"
        );

        // Pinned by content only: it can be adopted from a directory but has nothing to download.
        let stage1 = select_dflash2_checkpoint(&qwen4, Some("radixark-stage1")).unwrap();
        assert_eq!(stage1.revision, None);

        let unknown = select_dflash2_checkpoint(&qwen4, Some("korean"))
            .err()
            .unwrap()
            .to_string();
        assert_eq!(
            unknown,
            "Unknown DFlash2 variant 'korean': this model pins radixark-stage1, japanese"
        );

        for name in [None, Some(DEFAULT_DFLASH2_VARIANT)] {
            let flash_primary = select_dflash2_checkpoint(&flash_next, name).unwrap();
            assert_eq!(flash_primary.variant, None);
            assert_eq!(
                flash_primary.revision,
                Some("62320e2e8e340bd16bce407056d5a6c7c2f382a6")
            );
            assert_eq!(
                flash_primary.managed_leaf().unwrap(),
                "Qwen3.8-Flash-Next-DFlash2"
            );
            assert_eq!(
                json_str(&flash_primary.files[1], "sha256").unwrap(),
                "3ea8b9ceec83e24148af2a1b21795a59d3c75e0673b968765a11d2374dc7ffac"
            );
        }

        // Flash-Next's older checkpoints carry revisions, so the same option downloads them.
        for (name, revision) in [
            ("v0.6.0-block16", "f951d24e0959ab87d3ec182ae9e68473ca964d42"),
            ("v0.5.0-block16", "1ddcc67fa6916f58136a6ea3e99d2e816da90a0a"),
            ("v0.4.0-block8", "dd826e37c887c4b6f360023d0ae855683f51068d"),
        ] {
            let older = select_dflash2_checkpoint(&flash_next, Some(name)).unwrap();
            assert_eq!(older.revision, Some(revision));
            assert_eq!(
                older.managed_leaf().unwrap(),
                format!("Qwen3.8-Flash-Next-DFlash2-{name}")
            );
        }
        assert!(select_dflash2_checkpoint(&flash_next, Some("japanese")).is_err());

        // Every named variant makes a safe directory name, and none takes the reserved name.
        for profile in [&qwen4, &flash_next] {
            let group = profile.find("dflash2_draft").unwrap().unwrap();
            for entry in group.find("variants").unwrap().unwrap().array().unwrap() {
                let name = json_str(entry, "name").unwrap();
                assert_ne!(name, DEFAULT_DFLASH2_VARIANT);
                let checkpoint = select_dflash2_checkpoint(profile, Some(name)).unwrap();
                assert!(checkpoint.managed_leaf().unwrap().ends_with(name));
            }
        }
    }

    #[test]
    fn flash_next_primary_pins_the_block_16_config() {
        let profile = parse_json_limited(
            include_bytes!("../../../../profiles/flash-next-assets.json"),
            JsonLimits::new(MAX_JSON_FILE, 500_000, 64),
        )
        .unwrap();
        let primary = select_dflash2_checkpoint(&profile, None).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/flash-next-dflash2/config.json");
        assert_eq!(json_str(&primary.files[0], "name").unwrap(), "config.json");
        verify_asset(&path, &primary.files[0]).unwrap();
        let config = read_json_file(&path).unwrap();
        let draft = config.find("dflash_config").unwrap().unwrap();
        assert_eq!(json_u64(draft, "block_size").unwrap(), 16);
        for retired in ["wiseft50-block8", "wiseft50-block16"] {
            assert!(select_dflash2_checkpoint(&profile, Some(retired)).is_err());
        }
    }

    #[test]
    fn a_dflash2_variant_name_that_would_leave_the_models_directory_is_refused() {
        for name in ["../escape", "a/b", "..", "with space"] {
            let profile = parse_json_limited(
                format!(
                    r#"{{"dflash2_draft": {{"repo": "owner/Drafter", "revision": "r", "files": [],
                        "variants": [{{"name": "{name}", "revision": "r", "files": []}}]}}}}"#
                )
                .as_bytes(),
                JsonLimits::new(MAX_JSON_FILE, 500_000, 64),
            )
            .unwrap();
            let checkpoint = select_dflash2_checkpoint(&profile, Some(name)).unwrap();
            assert!(
                checkpoint
                    .managed_leaf()
                    .unwrap_err()
                    .to_string()
                    .contains("invalid DFlash2 variant name"),
                "{name}"
            );
        }
    }

    #[test]
    fn verify_group_directory_disambiguates_same_size_variants_by_digest_and_refuses_distinct_layouts()
     {
        let tmp = std::env::temp_dir().join(format!(
            "tokspur-same-size-variants-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let cfg_bytes = b"{\"block_size\":16}\n";
        let v1_bytes = b"safetensors-v060-f951d24!";
        let v2_bytes = b"safetensors-v050-1ddcc67!";
        let v3_cfg = b"{\"block_size\":8}\n";
        assert_eq!(v1_bytes.len(), v2_bytes.len());
        let sha = |data: &[u8]| {
            let mut h = Sha256::new();
            h.update(data);
            hex(&h.finalize())
        };

        let specs = parse_json_limited(
            format!(
                r#"{{
                    "dflash2_draft": {{
                        "repo": "fixture-org/Fixture-DFlash2",
                        "revision": "0123456789abcdef0123456789abcdef01234567",
                        "files": [
                            {{"name": "config.json", "size": {}, "sha256": "{}"}},
                            {{"name": "model.safetensors", "size": {}, "sha256": "{}"}}
                        ],
                        "variants": [
                            {{
                                "name": "v0.5.0-block16",
                                "files": [
                                    {{"name": "config.json", "size": {}, "sha256": "{}"}},
                                    {{"name": "model.safetensors", "size": {}, "sha256": "{}"}}
                                ]
                            }},
                            {{
                                "name": "v0.4.0-block8",
                                "files": [
                                    {{"name": "config.json", "size": {}, "sha256": "{}"}},
                                    {{"name": "model.safetensors", "size": {}, "sha256": "{}"}}
                                ]
                            }},
                            {{
                                "name": "distinct-layout",
                                "files": [
                                    {{"name": "alt.gguf", "size": {}, "sha256": "{}"}}
                                ]
                            }}
                        ]
                    }}
                }}"#,
                cfg_bytes.len(),
                sha(cfg_bytes),
                v1_bytes.len(),
                sha(v1_bytes),
                cfg_bytes.len(),
                sha(cfg_bytes),
                v2_bytes.len(),
                sha(v2_bytes),
                v3_cfg.len(),
                sha(v3_cfg),
                v1_bytes.len(),
                sha(v1_bytes),
                v1_bytes.len(),
                sha(v1_bytes),
            )
            .as_bytes(),
            JsonLimits::new(MAX_JSON_FILE, 500_000, 64),
        )
        .unwrap();

        let mut sink = Vec::new();
        // Variant 2 (same size as primary, different model.safetensors SHA-256) verifies cleanly.
        fs::write(tmp.join("config.json"), cfg_bytes).unwrap();
        fs::write(tmp.join("model.safetensors"), v2_bytes).unwrap();
        let adopted_v2 =
            verify_group_directory(&specs, "dflash2_draft", "dflash2", &tmp, None, &mut sink)
                .unwrap();
        assert!(
            check_adoption_group(
                &Json::new_object([("dflash2_draft", adopted_v2)]),
                &specs,
                "dflash2_draft",
                "dflash2_draft",
                false,
            )
            .is_ok()
        );

        // Variant 3 (block-8 config size) verifies cleanly.
        fs::write(tmp.join("config.json"), v3_cfg).unwrap();
        fs::write(tmp.join("model.safetensors"), v1_bytes).unwrap();
        let adopted_v3 =
            verify_group_directory(&specs, "dflash2_draft", "dflash2", &tmp, None, &mut sink)
                .unwrap();
        assert!(
            check_adoption_group(
                &Json::new_object([("dflash2_draft", adopted_v3)]),
                &specs,
                "dflash2_draft",
                "dflash2_draft",
                false,
            )
            .is_ok()
        );

        // Named selection: the directory now holds v0.4.0-block8. Asking for it by name passes, and asking for the primary or the same-size v0.5.0-block16 is refused although the directory holds a pinned checkpoint.
        let named = |name: &str, sink: &mut Vec<u8>| {
            verify_dflash2_directory(&specs, &tmp, Some(name), sink)
        };
        let adopted_named = named("v0.4.0-block8", &mut sink).unwrap();
        let block8 = select_dflash2_checkpoint(&specs, Some("v0.4.0-block8")).unwrap();
        let block16 = select_dflash2_checkpoint(&specs, Some("v0.5.0-block16")).unwrap();
        let adoption_named = Json::new_object([("dflash2_draft", adopted_named)]);
        assert!(adoption_records_dflash2_files(
            &adoption_named,
            block8.files
        ));
        assert!(!adoption_records_dflash2_files(
            &adoption_named,
            block16.files
        ));
        assert!(!adoption_records_dflash2_files(
            &Json::Object(Vec::new()),
            block8.files
        ));
        for other in ["default", "v0.5.0-block16"] {
            let err = named(other, &mut sink).unwrap_err().to_string();
            assert!(
                err.contains(&format!(
                    "the directory does not hold the pinned DFlash2 variant '{other}'"
                )),
                "{err}"
            );
        }
        // The same-size pair is told apart by digest alone.
        fs::write(tmp.join("config.json"), cfg_bytes).unwrap();
        fs::write(tmp.join("model.safetensors"), v2_bytes).unwrap();
        assert!(named("v0.5.0-block16", &mut sink).is_ok());
        let wrong_digest = named("default", &mut sink).unwrap_err().to_string();
        assert!(
            wrong_digest.starts_with("Checksum mismatch: model.safetensors;"),
            "{wrong_digest}"
        );
        assert!(
            named("no-such-variant", &mut sink)
                .unwrap_err()
                .to_string()
                .starts_with("Unknown DFlash2 variant 'no-such-variant'")
        );
        fs::write(tmp.join("config.json"), v3_cfg).unwrap();
        fs::write(tmp.join("model.safetensors"), v1_bytes).unwrap();

        // Distinct-layout variant coexisting in the same directory is rejected as ambiguous.
        fs::write(tmp.join("alt.gguf"), v1_bytes).unwrap();
        let ambig_err =
            verify_group_directory(&specs, "dflash2_draft", "dflash2", &tmp, None, &mut sink)
                .unwrap_err()
                .to_string();
        assert!(ambig_err.contains("Ambiguous dflash2 asset variants"));
        fs::remove_file(tmp.join("alt.gguf")).unwrap();

        // Cross-variant mismatch (config from v1, model from tampered bytes) fails checksum.
        fs::write(tmp.join("config.json"), cfg_bytes).unwrap();
        fs::write(tmp.join("model.safetensors"), b"safetensors-tampered-bad!").unwrap();
        assert!(
            verify_group_directory(&specs, "dflash2_draft", "dflash2", &tmp, None, &mut sink)
                .is_err()
        );

        fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn file_identity_debug_redacts_volume_uuid() {
        let private_uuid = "1234567890abcdef1234567890abcdef";
        let identity = FileIdentity {
            device: 1,
            inode: 2,
            size: 3,
            mtime_ns: 4,
            ctime_ns: 5,
            volume_uuid: Some(private_uuid.to_owned()),
        };
        let rendered = format!("{identity:?}");
        assert!(!rendered.contains(private_uuid));
        assert!(rendered.contains("[redacted]"));
    }

    #[test]
    fn server_environment_is_an_allowlist() {
        for name in [
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "SHELL",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "TZ",
            "TERM",
            "TOKSPUR_STATE_ROOT",
        ] {
            assert!(server_environment_allows(name), "{name}");
        }
        for name in [
            "DYLD_INSERT_LIBRARIES",
            "DYLD_LIBRARY_PATH",
            "LD_PRELOAD",
            "AWS_SECRET_ACCESS_KEY",
            "GITHUB_TOKEN",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "PYTHONPATH",
            "PYTHONHOME",
            "HTTPS_PROXY",
            "SSH_AUTH_SOCK",
            "TMPDIR",
            "PATHEXT",
            "LANGUAGE",
            "tokspur_lowercase",
            "",
        ] {
            assert!(!server_environment_allows(name), "{name}");
        }
    }

    fn snap(pid: i32, comm: &str, argv: &[&str]) -> ProcessSnapshot {
        ProcessSnapshot {
            pid,
            ppid: 1,
            pgid: pid,
            uid: 501,
            status: 2,
            start_tvsec: 100,
            start_tvusec: 0,
            comm: comm.to_owned(),
            name: comm.to_owned(),
            executable_path: None,
            argv: argv.iter().map(OsString::from).collect(),
        }
    }

    #[test]
    fn worker_classification_matches_python_local_contract() {
        let full = SCALAR_WORKER_NAME;
        let short = &SCALAR_WORKER_NAME[..DARWIN_MAXCOMLEN];
        let cases = [
            (
                snap(10, "", &["/x/build/owned-native/tokspur-native", "target"]),
                true,
            ),
            (snap(11, "omlx-server", &[]), true),
            (
                snap(12, "bash", &["bash", "-c", "echo tokspur-native"]),
                false,
            ),
            (snap(13, "Python", &["python", "-m", "pytest"]), false),
            (snap(14, "branch8-target", &[]), true),
            (snap(15, "", &["/x/private/branch8-target", "target"]), true),
            (snap(16, "stage8-target", &[]), true),
            (snap(17, "", &["/x/private/stage8-target", "target"]), true),
            (
                snap(201, "", &[&format!("/private/candidate/{full}"), "target"]),
                true,
            ),
            (snap(202, full, &[]), true),
            (snap(203, short, &[]), true),
            (snap(205, short, &["/usr/bin/unrelated"]), false),
            (snap(206, &format!("{short}x"), &[]), false),
            (snap(207, &short[..short.len() - 1], &[]), false),
            (
                snap(208, "unrelated", &["bash", "-c", &format!("echo {full}")]),
                false,
            ),
            (snap(209, "unrelated", &[]), false),
            (
                snap(210, full, &[&format!("/private/candidate/{full}")]),
                false,
            ),
            (snap(211, "ollama", &["ollama", "runner"]), true),
            (snap(212, "ollama", &["ollama", "list"]), false),
            (snap(214, "ollama", &["ollama", "serve"]), false),
            (
                snap(213, "python3", &["python3", "-m", "mlx_lm.server"]),
                true,
            ),
            // A worker name as an operand of another program is not a worker.
            (
                snap(220, "tail", &["tail", "-f", "logs/llama-server"]),
                false,
            ),
            (snap(221, "vim", &["/usr/bin/vim", "splash"]), false),
            (
                snap(
                    222,
                    "less",
                    &["less", "/x/build/owned-native/tokspur-native"],
                ),
                false,
            ),
            (snap(223, "cat", &["cat", "mlx_lm.server"]), false),
            (
                snap(224, "grep", &["grep", "-r", "ollama", "runner"]),
                false,
            ),
            // An interpreter runs the script or module named by a later word.
            (
                snap(
                    225,
                    "python3.12",
                    &["/venv/bin/python3.12", "/venv/bin/omlx", "serve"],
                ),
                true,
            ),
            (
                snap(
                    226,
                    "Python",
                    &["/Frameworks/Python", "/venv/bin/mlx_lm.server", "--model"],
                ),
                true,
            ),
            (
                snap(227, "bash", &["bash", "/opt/bin/llama-server", "--port"]),
                true,
            ),
            (
                snap(228, "python3", &["python3", "train.py", "--epochs"]),
                false,
            ),
            (
                snap(229, "llama-server", &["/opt/bin/llama-server", "--port"]),
                true,
            ),
        ];
        for (p, expected) in cases {
            assert_eq!(
                is_inference_worker_process(&p, 210),
                expected,
                "pid={}",
                p.pid
            );
        }
    }
}
