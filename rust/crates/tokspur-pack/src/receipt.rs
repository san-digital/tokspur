//! Check the file named by a successful native pack v3 build before the CLI prints its receipt.

use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path};

use tokspur_gguf::{Gguf, checked_add};
use tokspur_sys::fd::{
    FileStat, O_CLOEXEC, O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK, O_RDONLY, fstat, openat,
};
use tokspur_text::sha256::{hex, sha256};

use crate::{PACK_ALIGNMENT, PACK_ARCHITECTURE, PackError, aligned};

fn open_output(output: &Path) -> io::Result<(File, FileStat)> {
    let mut parts = output.components();
    let Some(Component::Normal(name)) = parts.next_back() else {
        return Err(io::ErrorKind::InvalidInput.into());
    };
    let flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW;
    let mut dir = File::open(if output.is_absolute() { "/" } else { "." })?;
    for part in parts {
        if matches!(part, Component::RootDir | Component::CurDir) {
            continue;
        }
        let part = CString::new(part.as_os_str().as_bytes())?;
        dir = openat(dir.as_fd(), &part, flags | O_DIRECTORY, 0)?;
    }
    let file = openat(
        dir.as_fd(),
        &CString::new(name.as_bytes())?,
        flags | O_NONBLOCK,
        0,
    )?;
    let stat = fstat(file.as_fd())?;
    Ok((file, stat))
}

/// Recompute the receipt fields from the published GGUF directory and the raw manifest bytes.
/// The native builder owns the payload proof, the manifest contents and the seal.
pub fn verify_v3_receipt(
    output: &Path,
    tensor_count: u64,
    payload_bytes: u64,
    file_bytes: u64,
    manifest_sha256: &[u8],
) -> Result<(), PackError> {
    let open = || {
        open_output(output).map_err(|source| PackError::Io {
            context: "cannot open published pack v3",
            source,
        })
    };
    let (file, before) = open()?;
    if !before.is_regular()
        || before.nlink != 1
        || before.permissions() & 0o222 != 0
        || before.size != file_bytes
    {
        return Err(PackError::Format(
            "expected a single read-only pack v3 file of the reported size",
        ));
    }
    let gguf = Gguf::from_file(file)?;
    if gguf.metadata().len() != 5
        || gguf.data_offset() > 24 * 1024 * 1024
        || gguf.string_value("general.architecture")? != PACK_ARCHITECTURE.as_bytes()
        || gguf.unsigned_value("general.alignment")? != PACK_ALIGNMENT
        || gguf.unsigned_value("tokspur_pack.version")? != 3
        || gguf.string_value("tokspur_pack.recipe")? != b"tokspur-pack-v3"
        || gguf.tensors().is_empty()
        || gguf.tensors().len() as u64 != tensor_count
    {
        return Err(PackError::Format(
            "pack v3 header differs from build receipt",
        ));
    }
    let mut end = gguf.data_offset();
    let mut payload = 0;
    for tensor in gguf.tensors() {
        if tensor.offset != aligned(end, PACK_ALIGNMENT)? {
            return Err(PackError::Format("unexpected pack v3 tensor offset"));
        }
        end = checked_add(tensor.offset, tensor.bytes)?;
        payload = checked_add(payload, tensor.bytes)?;
    }
    let manifest = gguf.string_value("tokspur_pack.manifest")?;
    if end != file_bytes
        || payload != payload_bytes
        || !manifest_sha256.eq_ignore_ascii_case(hex(&sha256(manifest)).as_bytes())
    {
        return Err(PackError::Format(
            "pack v3 byte counts or manifest digest differ from build receipt",
        ));
    }
    gguf.assert_unchanged()?;
    if open()?.1 != before {
        return Err(PackError::Format(
            "published pack v3 changed during verification",
        ));
    }
    Ok(())
}
