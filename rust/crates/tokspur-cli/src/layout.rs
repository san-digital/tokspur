//! Working-directory-independent layout resolution (`CheckoutLayout` and `StagedLayout`) derived from `std::env::current_exe()`.

use std::ffi::CString;
use std::fmt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use tokspur_json::parse_json;
use tokspur_sys::fd::lstat_path;

use crate::error::CliError;

pub const SCALAR_WORKER_NAME: &str = "scalar-channel-target";
pub const OWNED_METALLIB_NAME: &str = "tokspur-owned.metallib";
pub const NAX_METALLIB_NAME: &str = "tokspur-nax.metallib";

/// Resolved runtime layout for the `tokspur` CLI.
#[derive(Clone, PartialEq, Eq)]
pub enum RuntimeLayout {
    /// Repository checkout containing `profiles/` and `native/Makefile`.
    Checkout(CheckoutLayout),
    /// Self-contained staged native package containing `provenance.json` and sibling binaries/profiles.
    Staged(StagedLayout),
}

impl fmt::Debug for RuntimeLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkout(_) => formatter.write_str("RuntimeLayout::Checkout([redacted])"),
            Self::Staged(_) => formatter.write_str("RuntimeLayout::Staged([redacted])"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelProfile {
    #[default]
    FlashNext,
    Qwen4,
}

impl ModelProfile {
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::FlashNext => "flash-next",
            Self::Qwen4 => "qwen4",
        }
    }
    pub const fn licence_name(self) -> &'static str {
        match self {
            Self::FlashNext => "Qwen Community License 1.0",
            Self::Qwen4 => "Apache-2.0",
        }
    }
    pub const fn state_dir_name(self) -> &'static str {
        match self {
            Self::FlashNext => ".tokspur",
            Self::Qwen4 => ".tokspur-qwen4-35b",
        }
    }
    pub(crate) fn assets(self) -> &'static str {
        match self {
            Self::FlashNext => "flash-next-assets.json",
            Self::Qwen4 => "qwen4-35b-assets.json",
        }
    }
    pub(crate) fn policy(self) -> &'static str {
        match self {
            Self::FlashNext => "owned-target-experimental.json",
            Self::Qwen4 => "qwen4-35b-target.json",
        }
    }
    pub(crate) fn hardware_profile(self) -> &'static str {
        match self {
            Self::FlashNext => "m5-max-128.json",
            Self::Qwen4 => "m5-max-64.json",
        }
    }
    pub(crate) fn hardware_profile_for_ram(self, total_bytes: u64) -> &'static str {
        const GIB: u64 = 1024 * 1024 * 1024;
        match self {
            Self::FlashNext => "m5-max-128.json",
            Self::Qwen4 => {
                if total_bytes >= 64 * GIB {
                    "m5-max-64.json"
                } else if total_bytes >= 48 * GIB {
                    "qwen4-48gb.json"
                } else if total_bytes >= 36 * GIB {
                    "qwen4-36gb.json"
                } else {
                    "qwen4-32gb.json"
                }
            }
        }
    }
    pub(crate) fn active_hardware_profile(self) -> &'static str {
        match tokspur_sys::host::effective_host_memsize_bytes() {
            Ok(total_bytes) => self.hardware_profile_for_ram(total_bytes),
            Err(_) => self.hardware_profile(),
        }
    }
}

/// Paths inside a repository checkout.
#[derive(Clone, PartialEq, Eq)]
pub struct CheckoutLayout {
    pub model: ModelProfile,
    pub root: PathBuf,
    pub state_root: PathBuf,
    pub state_root_overridden: bool,
}

impl fmt::Debug for CheckoutLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CheckoutLayout")
            .field("state_root_overridden", &self.state_root_overridden)
            .finish_non_exhaustive()
    }
}

/// Paths for a self-contained staged package directory plus optional external mutable state root.
#[derive(Clone, PartialEq, Eq)]
pub struct StagedLayout {
    pub model: ModelProfile,
    pub package_dir: PathBuf,
    pub state_root: Option<PathBuf>,
}

impl fmt::Debug for StagedLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StagedLayout")
            .field("has_state_root", &self.state_root.is_some())
            .finish_non_exhaustive()
    }
}

/// Exact resolved executables, Metal library and policy file selected for `verify-build` and `serve`.
#[derive(Clone, PartialEq, Eq)]
pub struct LaunchTargets {
    pub server_bin: PathBuf,
    pub worker_bin: PathBuf,
    pub metallib: PathBuf,
    pub policy: PathBuf,
}

impl LaunchTargets {
    /// Companion Metal 4.0 NAX shader library expected beside `tokspur-owned.metallib`.
    #[must_use]
    pub fn nax_metallib_path(&self) -> PathBuf {
        self.metallib.with_file_name(NAX_METALLIB_NAME)
    }
}

impl fmt::Debug for LaunchTargets {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LaunchTargets")
            .finish_non_exhaustive()
    }
}

pub fn validate_clean_absolute_path(path: &Path, label: &str) -> Result<PathBuf, CliError> {
    if !path.is_absolute() {
        return Err(CliError::Validation(format!(
            "{label} must be an absolute path"
        )));
    }
    if path.as_os_str().as_bytes().contains(&0) {
        return Err(CliError::Validation(format!("{label} contains a NUL byte")));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir | Component::CurDir) {
            return Err(CliError::Validation(format!(
                "{label} must not contain relative traversal components"
            )));
        }
    }
    Ok(path.to_path_buf())
}

/// Verifies that no existing ancestor or leaf component of `path` is a symlink.
pub fn ensure_no_symlink_components(path: &Path, label: &str) -> Result<(), CliError> {
    let clean = validate_clean_absolute_path(path, label)?;
    let mut current = PathBuf::new();
    for comp in clean.components() {
        current.push(comp.as_os_str());
        if current == Path::new("/") {
            continue;
        }
        let c_path = CString::new(current.as_os_str().as_bytes())
            .map_err(|_| CliError::Validation(format!("{label} contains a NUL byte")))?;
        match lstat_path(&c_path) {
            Ok(st) if st.is_symlink() => {
                return Err(CliError::Validation(format!(
                    "{label} must not traverse symlinks"
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(source) => {
                return Err(CliError::Io {
                    context: format!("cannot inspect {label}"),
                    source,
                });
            }
        }
    }
    Ok(())
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn is_checkout_root(candidate: &Path) -> bool {
    (candidate.join("profiles/flash-next-assets.json").is_file()
        || candidate.join("profiles/qwen4-35b-assets.json").is_file())
        && candidate.join("native/Makefile").is_file()
}

pub(crate) fn probe_layout_manifests_and_default_state_root() -> (Option<PathBuf>, bool, bool) {
    if let Some(pkg_env) = non_empty_env_path("TOKSPUR_PACKAGE_DIR") {
        if let Ok(package_dir) = validate_clean_absolute_path(&pkg_env, "TOKSPUR_PACKAGE_DIR") {
            return (
                None,
                package_dir.join(ModelProfile::FlashNext.assets()).is_file(),
                package_dir.join(ModelProfile::Qwen4.assets()).is_file(),
            );
        }
        return (None, false, false);
    }

    let exe_dir = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    if let Some(ref dir) = exe_dir
        && std::fs::symlink_metadata(dir.join("provenance.json")).is_ok()
    {
        return (
            None,
            dir.join(ModelProfile::FlashNext.assets()).is_file(),
            dir.join(ModelProfile::Qwen4.assets()).is_file(),
        );
    }

    let root = if let Some(root_env) = non_empty_env_path("TOKSPUR_ROOT") {
        validate_clean_absolute_path(&root_env, "TOKSPUR_ROOT")
            .ok()
            .filter(|clean| is_checkout_root(clean))
    } else {
        exe_dir.and_then(|dir| {
            dir.ancestors()
                .find(|candidate| is_checkout_root(candidate))
                .map(Path::to_path_buf)
        })
    };

    if let Some(root) = root {
        let profiles = root.join("profiles");
        (
            Some(root),
            profiles.join(ModelProfile::FlashNext.assets()).is_file(),
            profiles.join(ModelProfile::Qwen4.assets()).is_file(),
        )
    } else {
        (None, false, false)
    }
}

impl RuntimeLayout {
    /// Resolves `StagedLayout` or `CheckoutLayout` from `current_exe()` and explicit overrides without consulting `current_dir()`.
    pub fn detect(explicit_state_root: Option<&Path>) -> Result<Self, CliError> {
        Self::for_model(explicit_state_root, ModelProfile::FlashNext)
    }
    pub fn for_model(
        explicit_state_root: Option<&Path>,
        model: ModelProfile,
    ) -> Result<Self, CliError> {
        let current_exe = std::env::current_exe().map_err(|source| CliError::Io {
            context: "cannot resolve current executable path".to_owned(),
            source,
        })?;
        let canonical_exe = std::fs::canonicalize(&current_exe).map_err(|source| CliError::Io {
            context: "cannot canonicalize current executable path".to_owned(),
            source,
        })?;
        let exe_dir = canonical_exe
            .parent()
            .ok_or_else(|| {
                CliError::Validation("executable path has no parent directory".to_owned())
            })?
            .to_path_buf();

        let state_override = explicit_state_root
            .map(Path::to_path_buf)
            .or_else(|| non_empty_env_path("TOKSPUR_STATE_ROOT"));

        if let Some(pkg_env) = non_empty_env_path("TOKSPUR_PACKAGE_DIR") {
            let package_dir = validate_clean_absolute_path(&pkg_env, "TOKSPUR_PACKAGE_DIR")?;
            let state_root = validate_staged_state_root(&package_dir, state_override)?;
            return Ok(Self::Staged(StagedLayout {
                model,
                package_dir,
                state_root,
            }));
        }

        if std::fs::symlink_metadata(exe_dir.join("provenance.json")).is_ok() {
            let state_root = validate_staged_state_root(&exe_dir, state_override)?;
            return Ok(Self::Staged(StagedLayout {
                model,
                package_dir: exe_dir,
                state_root,
            }));
        }

        let root = if let Some(root_env) = non_empty_env_path("TOKSPUR_ROOT") {
            let clean = validate_clean_absolute_path(&root_env, "TOKSPUR_ROOT")?;
            if !is_checkout_root(&clean) {
                return Err(CliError::Validation(
                    "TOKSPUR_ROOT does not point to a valid tokspur checkout".to_owned(),
                ));
            }
            clean
        } else {
            exe_dir
                .ancestors()
                .find(|dir| is_checkout_root(dir))
                .map(Path::to_path_buf)
                .ok_or_else(|| {
                    CliError::Validation(
                        "Cannot locate tokspur checkout or staged provenance.json from executable path"
                            .to_owned(),
                    )
                })?
        };

        let (state_root, state_root_overridden) = if let Some(raw_state) = state_override {
            let clean = validate_clean_absolute_path(&raw_state, "state root")?;
            ensure_no_symlink_components(&clean, "state root")?;
            (clean, true)
        } else {
            (root.clone(), false)
        };

        Ok(Self::Checkout(CheckoutLayout {
            model,
            root,
            state_root,
            state_root_overridden,
        }))
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Checkout(_) => "checkout",
            Self::Staged(_) => "staged",
        }
    }

    /// Returns `<state_root>/<model_state_dir>` for commands that read or mutate local state.
    pub fn tokspur_base(&self) -> Result<PathBuf, CliError> {
        match self {
            Self::Checkout(c) => Ok(c.state_root.join(c.model.state_dir_name())),
            Self::Staged(s) => {
                let root = s.state_root.as_ref().ok_or_else(|| {
                    CliError::Validation(
                        "Staged tokspur package requires --state-root <abs-path> or TOKSPUR_STATE_ROOT outside the package directory".to_owned(),
                    )
                })?;
                Ok(root.join(s.model.state_dir_name()))
            }
        }
    }

    /// Returns the managed model download directory (`<state_root>/models` for staged packages or `--state-root`, and `<root>/.tokspur/models` inside a checkout).
    pub fn managed_models_dir(&self) -> Result<PathBuf, CliError> {
        match self {
            Self::Checkout(c) => {
                let dir = if c.state_root_overridden {
                    c.state_root.join("models")
                } else {
                    c.root.join(".tokspur/models")
                };
                ensure_no_symlink_components(&dir, "managed models directory")?;
                Ok(dir)
            }
            Self::Staged(s) => {
                let root = s.state_root.as_ref().ok_or_else(|| {
                    CliError::Validation(
                        "Staged tokspur package requires --state-root <abs-path> or TOKSPUR_STATE_ROOT outside the package directory".to_owned(),
                    )
                })?;
                let dir = root.join("models");
                ensure_no_symlink_components(&dir, "managed models directory")?;
                if at_or_below_directory(&dir, &s.package_dir)? {
                    return Err(CliError::Validation(
                        "Managed models directory must be separate from the immutable package directory"
                            .to_owned(),
                    ));
                }
                Ok(dir)
            }
        }
    }

    pub fn model(&self) -> ModelProfile {
        match self {
            Self::Checkout(c) => c.model,
            Self::Staged(s) => s.model,
        }
    }

    pub fn assets_profile_path(&self) -> PathBuf {
        match self {
            Self::Checkout(c) => c.root.join("profiles").join(c.model.assets()),
            Self::Staged(s) => s.package_dir.join(s.model.assets()),
        }
    }

    pub fn hardware_profile_path(&self) -> PathBuf {
        match self {
            Self::Checkout(c) => c
                .root
                .join("profiles")
                .join(c.model.active_hardware_profile()),
            Self::Staged(s) => s.package_dir.join(s.model.active_hardware_profile()),
        }
    }

    pub fn hardware_profile_path_for_ram(&self, total_bytes: u64) -> PathBuf {
        match self {
            Self::Checkout(c) => c
                .root
                .join("profiles")
                .join(c.model.hardware_profile_for_ram(total_bytes)),
            Self::Staged(s) => s
                .package_dir
                .join(s.model.hardware_profile_for_ram(total_bytes)),
        }
    }

    pub fn experimental_policy_path(&self) -> PathBuf {
        match self {
            Self::Checkout(c) => {
                let exp = c.root.join("profiles").join(c.model.policy());
                if c.model == ModelProfile::Qwen4 || exp.is_file() {
                    exp
                } else {
                    c.root.join("profiles/m5-max-128.json")
                }
            }
            Self::Staged(s) => s.package_dir.join(s.model.policy()),
        }
    }

    pub fn checkout_receipt_path(&self) -> Option<PathBuf> {
        match self {
            Self::Checkout(c) => {
                if c.state_root_overridden {
                    let alt = c.state_root.join(".tokspur/receipts/build-manifest.json");
                    if alt.exists() {
                        return Some(alt);
                    }
                }
                Some(c.root.join(".tokspur/receipts/build-manifest.json"))
            }
            Self::Staged(_) => None,
        }
    }

    /// Resolves the exact `(server_bin, worker_bin, metallib, policy)` launch targets without falling back to external engines.
    pub fn resolve_launch_targets(&self) -> Result<LaunchTargets, CliError> {
        match self {
            Self::Checkout(c) => {
                let server_candidates = [
                    c.root.join("build/rust-fast-math/release/tokspur-server"),
                    c.root.join("build/rust-target/release/tokspur-server"),
                    c.root.join("rust/target/release/tokspur-server"),
                ];
                let server_bin = server_candidates
                    .iter()
                    .find(|p| p.is_file())
                    .cloned()
                    .unwrap_or_else(|| server_candidates[0].clone());

                let build_dir = c.root.join("build/owned-native");
                let scalar_worker = build_dir.join(SCALAR_WORKER_NAME);
                let worker_bin = if std::fs::symlink_metadata(&scalar_worker).is_ok() {
                    scalar_worker
                } else {
                    build_dir.join("tokspur-native")
                };

                let metallib = build_dir.join(OWNED_METALLIB_NAME);
                let policy = self.experimental_policy_path();
                Ok(LaunchTargets {
                    server_bin,
                    worker_bin,
                    metallib,
                    policy,
                })
            }
            Self::Staged(s) => {
                let prov_path = s.package_dir.join("provenance.json");
                crate::verify::inspect_nofollow(
                    &prov_path,
                    4 * 1024 * 1024,
                    "staged provenance.json",
                )?;
                let prov_bytes = std::fs::read(&prov_path).map_err(|source| CliError::Io {
                    context: "cannot read staged provenance.json".to_owned(),
                    source,
                })?;
                let prov = parse_json(&prov_bytes).map_err(|source| CliError::Json {
                    context: "invalid staged provenance.json",
                    source,
                })?;
                let has_scalar = prov
                    .find("entries")
                    .ok()
                    .flatten()
                    .and_then(|e| e.find(SCALAR_WORKER_NAME).ok().flatten())
                    .is_some();
                let worker_name = if has_scalar {
                    SCALAR_WORKER_NAME
                } else {
                    "tokspur-native"
                };
                Ok(LaunchTargets {
                    server_bin: s.package_dir.join("tokspur-server"),
                    worker_bin: s.package_dir.join(worker_name),
                    metallib: s.package_dir.join(OWNED_METALLIB_NAME),
                    policy: s.package_dir.join(s.model.policy()),
                })
            }
        }
    }
}

/// Check directory identity as well as spelling on case-insensitive or normalizing volumes.
/// A prospective path can include components that do not exist yet.
pub(crate) fn at_or_below_directory(path: &Path, directory: &Path) -> Result<bool, CliError> {
    if path.starts_with(directory) {
        return Ok(true);
    }
    let identity = |entry: &Path| match std::fs::symlink_metadata(entry) {
        Ok(meta) => Ok(Some((meta.dev(), meta.ino()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(CliError::Io {
            context: "cannot inspect staged directory identity".to_owned(),
            source,
        }),
    };
    let Some(boundary) = identity(directory)? else {
        return Ok(false);
    };
    for ancestor in path.ancestors() {
        if identity(ancestor)? == Some(boundary) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn validate_staged_state_root(
    package_dir: &Path,
    raw: Option<PathBuf>,
) -> Result<Option<PathBuf>, CliError> {
    let Some(state_root) = raw else {
        return Ok(None);
    };
    let clean = validate_clean_absolute_path(&state_root, "staged state root")?;
    ensure_no_symlink_components(&clean, "staged state root")?;
    if at_or_below_directory(&clean, package_dir)? || at_or_below_directory(package_dir, &clean)? {
        return Err(CliError::Validation(
            "Staged state root must be separate from the immutable package directory".to_owned(),
        ));
    }
    Ok(Some(clean))
}
