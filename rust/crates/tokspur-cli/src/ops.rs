//! Read-only credential lookup (`tokspur key`), live status inspection (`tokspur status`), and cooperative server shutdown (`tokspur stop`).

use std::fs;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpStream};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::time::{Duration, Instant};

use tokspur_json::Json;
use tokspur_sys::fd::pause;
use tokspur_sys::host::{process_bsd_identity, process_executable_path};
use tokspur_sys::process::kill;
use tokspur_sys::{ESRCH, SIGTERM};

use crate::VERSION;
use crate::error::CliError;
use crate::layout::{ModelProfile, RuntimeLayout, ensure_no_symlink_components};
use crate::state::{StateLock, format_pretty_sorted_json, inference_processes, read_json_file};

fn configured_or_default_port(layout: &RuntimeLayout, tokspur_base: &Path) -> u16 {
    let configured_path = tokspur_base.join("configured.json");
    if configured_path.is_file()
        && let Ok(existing) = read_json_file(&configured_path)
        && let Some(p) = existing
            .find("port")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .and_then(|n| u16::try_from(n).ok())
        && p >= 1024
    {
        return p;
    }
    read_json_file(&layout.hardware_profile_path())
        .ok()
        .and_then(|prof| {
            prof.find("port")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                .and_then(|n| u16::try_from(n).ok())
        })
        .unwrap_or(18081)
}

/// Prints the local bearer API key for `layout` without acquiring `serve.lock` (safe while serving).
pub fn print_api_key(layout: &RuntimeLayout, out: &mut dyn Write) -> Result<i32, CliError> {
    let tokspur_base = layout.tokspur_base()?;
    if let Some(parent) = tokspur_base.parent() {
        ensure_no_symlink_components(parent, "state root")?;
    }
    if tokspur_base.exists() {
        ensure_no_symlink_components(&tokspur_base, "private state base")?;
    }
    let state_dir = tokspur_base.join("state");
    if state_dir.exists() {
        ensure_no_symlink_components(&state_dir, "private state directory")?;
    }
    let key_file = state_dir.join("api-key");
    let setup_hint = match layout.model() {
        ModelProfile::FlashNext => {
            "API key not found; run 'tokspur pull' or 'tokspur configure' first"
        }
        ModelProfile::Qwen4 => {
            "API key not found; run 'tokspur --model qwen4 pull --dflash2' or 'tokspur --model qwen4 configure' first"
        }
    };
    let meta = match fs::symlink_metadata(&key_file) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(CliError::Validation(setup_hint.to_owned()));
        }
        Err(source) => {
            return Err(CliError::Io {
                context: "cannot inspect state/api-key".to_owned(),
                source,
            });
        }
    };
    if meta.file_type().is_symlink() {
        return Err(CliError::Validation(
            "state/api-key must not be a symlink".to_owned(),
        ));
    }
    if !meta.file_type().is_file()
        || meta.permissions().mode() & 0o777 != 0o600
        || meta.nlink() != 1
        || meta.len() != 65
    {
        return Err(CliError::Validation(
            "state/api-key has invalid permissions, link count or length; re-run configure"
                .to_owned(),
        ));
    }
    let bytes = fs::read(&key_file).map_err(|source| CliError::Io {
        context: "cannot read state/api-key".to_owned(),
        source,
    })?;
    let valid = bytes.split_last().is_some_and(|(last, digits)| {
        *last == b'\n'
            && digits.len() == 64
            && digits
                .iter()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    });
    if !valid {
        return Err(CliError::Validation(
            "state/api-key is malformed; re-run configure".to_owned(),
        ));
    }
    out.write_all(&bytes).map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    Ok(0)
}

#[derive(Debug, Clone)]
struct ProcessRecord {
    pid: i32,
    supervisor: Option<i32>,
    port: u16,
    drafter: Option<String>,
    start_tvsec: Option<u64>,
    start_tvusec: Option<u64>,
    supervisor_start_tvsec: Option<u64>,
    supervisor_start_tvusec: Option<u64>,
    /// When the receipt was last written, in whole seconds. It bounds the start time of the processes a receipt without start times can name.
    written_sec: Option<u64>,
}

fn read_process_record(
    receipt_path: &Path,
    fallback_port: u16,
) -> Result<Option<ProcessRecord>, CliError> {
    let meta = match fs::symlink_metadata(receipt_path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(CliError::Io {
                context: "cannot inspect state/process.json".to_owned(),
                source,
            });
        }
    };
    if meta.file_type().is_symlink() {
        return Err(CliError::Validation(
            "state/process.json must not be a symlink".to_owned(),
        ));
    }
    let doc = read_json_file(receipt_path)?;
    let pid_u64 = doc
        .find("pid")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .ok_or_else(|| CliError::Validation("state/process.json missing pid".to_owned()))?;
    let pid = i32::try_from(pid_u64)
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| CliError::Validation("state/process.json has invalid pid".to_owned()))?;
    let supervisor = doc
        .find("supervisor")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .and_then(|n| i32::try_from(n).ok())
        .filter(|&p| p > 0);
    let port = doc
        .find("port")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&p| p >= 1024)
        .unwrap_or(fallback_port);
    let drafter = doc
        .find("drafter")
        .ok()
        .flatten()
        .and_then(|v| v.string().ok())
        .and_then(|b| std::str::from_utf8(b).ok())
        .map(str::to_owned);
    let u64_opt = |key: &str| -> Option<u64> {
        doc.find(key)
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
    };
    Ok(Some(ProcessRecord {
        pid,
        supervisor,
        port,
        drafter,
        start_tvsec: u64_opt("start_tvsec"),
        start_tvusec: u64_opt("start_tvusec"),
        supervisor_start_tvsec: u64_opt("supervisor_start_tvsec"),
        supervisor_start_tvusec: u64_opt("supervisor_start_tvusec"),
        written_sec: u64::try_from(meta.mtime()).ok(),
    }))
}

/// Identity rule for a receipt without start times, as 0.7.0 wrote them. The supervisor writes the receipt after it has started the server, so both processes are at least as old as the receipt. Whatever runs under a reused PID started later, and is refused whatever it is called.
fn legacy_identity_matches(
    start_tvsec: u64,
    written_sec: Option<u64>,
    executable_name: &str,
    allowed_names: &[&str],
) -> bool {
    written_sec.is_some_and(|written| start_tvsec <= written)
        && allowed_names.iter().any(|allowed| {
            executable_name == *allowed
                || (*allowed == "python" && executable_name.starts_with("python"))
        })
}

fn pid_matches_owned(
    pid: i32,
    expected_sec: Option<u64>,
    expected_usec: Option<u64>,
    written_sec: Option<u64>,
    allowed_names: &[&str],
) -> bool {
    let Ok(Some(bsd)) = process_bsd_identity(pid) else {
        return false;
    };
    if bsd.is_zombie() {
        return false;
    }
    if let (Some(sec), Some(usec)) = (expected_sec, expected_usec) {
        return bsd.start_tvsec == sec && bsd.start_tvusec == usec;
    }
    let Some(exec_path) = process_executable_path(pid) else {
        return false;
    };
    let Some(name) = exec_path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    legacy_identity_matches(bsd.start_tvsec, written_sec, name, allowed_names)
}

fn probe_loopback_health(port: u16) -> bool {
    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    let timeout = Duration::from_millis(250);
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, timeout) else {
        return false;
    };
    if stream.set_read_timeout(Some(timeout)).is_err()
        || stream.set_write_timeout(Some(timeout)).is_err()
    {
        return false;
    }
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 256];
    let Ok(n) = stream.read(&mut buf) else {
        return false;
    };
    let head = std::str::from_utf8(&buf[..n]).unwrap_or("");
    head.starts_with("HTTP/1.1 200 ") || head.starts_with("HTTP/1.0 200 ")
}

struct ModelStatus {
    model: ModelProfile,
    state: &'static str,
    port: u16,
    pid: Option<i32>,
    supervisor: Option<i32>,
    drafter: Option<String>,
    weights_adopted: bool,
    configured: bool,
}

fn inspect_model_status(
    state_root: Option<&Path>,
    model: ModelProfile,
) -> Result<ModelStatus, CliError> {
    let layout = RuntimeLayout::for_model(state_root, model)?;
    let tokspur_base = layout.tokspur_base()?;
    let fallback_port = configured_or_default_port(&layout, &tokspur_base);
    let weights_adopted = tokspur_base.join("adoption.json").is_file();
    let configured = tokspur_base.join("configured.json").is_file();
    let receipt_path = tokspur_base.join("state/process.json");
    let Some(rec) = read_process_record(&receipt_path, fallback_port)? else {
        return Ok(ModelStatus {
            model,
            state: "stopped",
            port: fallback_port,
            pid: None,
            supervisor: None,
            drafter: None,
            weights_adopted,
            configured,
        });
    };
    let server_alive = pid_matches_owned(
        rec.pid,
        rec.start_tvsec,
        rec.start_tvusec,
        rec.written_sec,
        &["tokspur-server"],
    );
    if !server_alive {
        return Ok(ModelStatus {
            model,
            state: "stale",
            port: rec.port,
            pid: Some(rec.pid),
            supervisor: rec.supervisor,
            drafter: rec.drafter,
            weights_adopted,
            configured,
        });
    }
    let state = if probe_loopback_health(rec.port) {
        "ready"
    } else {
        "starting"
    };
    Ok(ModelStatus {
        model,
        state,
        port: rec.port,
        pid: Some(rec.pid),
        supervisor: rec.supervisor,
        drafter: rec.drafter,
        weights_adopted,
        configured,
    })
}

fn models_to_inspect(selected: ModelProfile, model_explicit: bool) -> Vec<ModelProfile> {
    if model_explicit {
        vec![selected]
    } else {
        vec![ModelProfile::FlashNext, ModelProfile::Qwen4]
    }
}

/// Implements `tokspur [--model ...] status [--json]`.
pub fn print_status(
    state_root: Option<&Path>,
    selected_model: ModelProfile,
    model_explicit: bool,
    json_output: bool,
    out: &mut dyn Write,
) -> Result<i32, CliError> {
    let profiles = models_to_inspect(selected_model, model_explicit);
    let mut statuses = Vec::with_capacity(profiles.len());
    for model in profiles {
        statuses.push(inspect_model_status(state_root, model)?);
    }
    if json_output {
        let workers: Vec<Json> = inference_processes()?
            .into_iter()
            .map(|pid| Json::integer(u64::try_from(pid).unwrap_or(0)))
            .collect();
        let active_count = statuses
            .iter()
            .filter(|s| matches!(s.state, "ready" | "starting"))
            .count() as u64;
        let models_json: Vec<Json> = statuses
            .iter()
            .map(|s| {
                let mut fields = vec![
                    ("model", Json::from(s.model.cli_name())),
                    ("state", Json::from(s.state)),
                    ("port", Json::integer(u64::from(s.port))),
                    (
                        "endpoint",
                        Json::from(format!("http://127.0.0.1:{}/v1", s.port)),
                    ),
                    ("weights_adopted", Json::from(s.weights_adopted)),
                    ("configured", Json::from(s.configured)),
                    (
                        "pid",
                        s.pid
                            .and_then(|p| u64::try_from(p).ok())
                            .map_or(Json::Null, Json::integer),
                    ),
                    (
                        "supervisor",
                        s.supervisor
                            .and_then(|p| u64::try_from(p).ok())
                            .map_or(Json::Null, Json::integer),
                    ),
                ];
                if let Some(ref d) = s.drafter {
                    fields.push(("drafter", Json::from(d.as_str())));
                }
                Json::new_object(fields)
            })
            .collect();
        let doc = Json::new_object([
            ("version", Json::from(VERSION)),
            ("active_servers", Json::integer(active_count)),
            ("models", Json::Array(models_json)),
            ("inference_worker_pids", Json::Array(workers)),
        ]);
        let formatted = format_pretty_sorted_json(&doc)?;
        out.write_all(&formatted).map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
        return Ok(0);
    }

    for s in &statuses {
        match (s.state, s.pid) {
            ("ready" | "starting", Some(pid)) => {
                let drafter_note = s
                    .drafter
                    .as_deref()
                    .map(|d| format!(", drafter {d}"))
                    .unwrap_or_default();
                writeln!(
                    out,
                    "{}: {} (pid {}, http://127.0.0.1:{}/v1{})",
                    s.model.cli_name(),
                    s.state,
                    pid,
                    s.port,
                    drafter_note
                )
            }
            ("stale", Some(pid)) => {
                writeln!(
                    out,
                    "{}: stale (pid {} is not running; run 'tokspur stop' to clear)",
                    s.model.cli_name(),
                    pid
                )
            }
            _ => {
                writeln!(out, "{}: stopped (port {})", s.model.cli_name(), s.port)
            }
        }
        .map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
    }
    Ok(0)
}

/// Implements `tokspur [--model ...] stop [--timeout-seconds <1..300>]`.
pub fn stop_servers(
    state_root: Option<&Path>,
    selected_model: ModelProfile,
    model_explicit: bool,
    timeout_seconds: u64,
    out: &mut dyn Write,
) -> Result<i32, CliError> {
    let profiles = models_to_inspect(selected_model, model_explicit);
    let mut acted = false;

    for model in profiles {
        let layout = RuntimeLayout::for_model(state_root, model)?;
        let tokspur_base = layout.tokspur_base()?;
        let fallback_port = configured_or_default_port(&layout, &tokspur_base);
        let receipt_path = tokspur_base.join("state/process.json");
        let Some(rec) = read_process_record(&receipt_path, fallback_port)? else {
            continue;
        };
        let sup_alive = rec.supervisor.is_some_and(|sup_pid| {
            pid_matches_owned(
                sup_pid,
                rec.supervisor_start_tvsec,
                rec.supervisor_start_tvusec,
                rec.written_sec,
                &["tokspur", "python"],
            )
        });
        let srv_alive = pid_matches_owned(
            rec.pid,
            rec.start_tvsec,
            rec.start_tvusec,
            rec.written_sec,
            &["tokspur-server"],
        );

        if !sup_alive && !srv_alive {
            let _lock = StateLock::acquire(&tokspur_base)?;
            if let Err(err) = fs::remove_file(&receipt_path)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                return Err(CliError::Io {
                    context: "cannot remove stale state/process.json".to_owned(),
                    source: err,
                });
            }
            writeln!(
                out,
                "Removed stale process record for {}.",
                model.cli_name()
            )
            .map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            acted = true;
            continue;
        }

        // Signal the CLI supervisor when verified so its SupervisorGuard drains the server and worker group and removes process.json; also signal the server PID directly in case the supervisor already exited.
        if let Some(sup_pid) = rec.supervisor
            && sup_alive
            && let Err(err) = kill(sup_pid, SIGTERM)
            && err.raw_os_error() != Some(ESRCH)
        {
            return Err(CliError::Io {
                context: format!("cannot signal tokspur supervisor pid {sup_pid}"),
                source: err,
            });
        }
        if srv_alive
            && let Err(err) = kill(rec.pid, SIGTERM)
            && err.raw_os_error() != Some(ESRCH)
        {
            return Err(CliError::Io {
                context: format!("cannot signal tokspur-server pid {}", rec.pid),
                source: err,
            });
        }

        let deadline = Instant::now() + Duration::from_secs(timeout_seconds);
        loop {
            let sup_now = rec.supervisor.is_some_and(|sup_pid| {
                pid_matches_owned(
                    sup_pid,
                    rec.supervisor_start_tvsec,
                    rec.supervisor_start_tvusec,
                    rec.written_sec,
                    &["tokspur", "python"],
                )
            });
            let srv_now = pid_matches_owned(
                rec.pid,
                rec.start_tvsec,
                rec.start_tvusec,
                rec.written_sec,
                &["tokspur-server"],
            );
            if !sup_now && !srv_now {
                break;
            }
            if Instant::now() >= deadline {
                return Err(CliError::Validation(format!(
                    "Timed out after {timeout_seconds}s waiting for {} server (pid {}) to stop",
                    model.cli_name(),
                    rec.pid
                )));
            }
            pause(25);
        }

        if receipt_path.exists()
            && let Ok(_lock) = StateLock::acquire(&tokspur_base)
        {
            drop(fs::remove_file(&receipt_path));
        }
        writeln!(
            out,
            "Stopped tokspur ({}, pid {}).",
            model.cli_name(),
            rec.pid
        )
        .map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
        acted = true;
    }

    if !acted {
        writeln!(out, "No tokspur server is running.").map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::legacy_identity_matches;

    #[test]
    fn a_receipt_without_start_times_never_names_a_younger_process() {
        const SERVER: &[&str] = &["tokspur-server"];
        const SUPERVISOR: &[&str] = &["tokspur", "python"];
        // Each case is the process start, the receipt write time, the executable name, the allowed names and the expected answer.
        let cases = [
            // The recorded processes started no later than the receipt was written.
            (100, Some(100), "tokspur-server", SERVER, true),
            (90, Some(100), "tokspur", SUPERVISOR, true),
            (90, Some(100), "python3.12", SUPERVISOR, true),
            // A reused PID belongs to a process that started after the receipt was written.
            (101, Some(100), "tokspur-server", SERVER, false),
            (101, Some(100), "python3.12", SUPERVISOR, false),
            (101, Some(100), "tokspur", SUPERVISOR, false),
            // Without the receipt time nothing can be established.
            (90, None, "tokspur-server", SERVER, false),
            // Only the executables tokspur starts count, by their whole name.
            (90, Some(100), "tokspur-server", SUPERVISOR, false),
            (90, Some(100), "tokspur-native", SUPERVISOR, false),
            (90, Some(100), "tokspur-server-old", SERVER, false),
            (90, Some(100), "sleep", SUPERVISOR, false),
        ];
        for (start, written, name, allowed, expected) in cases {
            assert_eq!(
                legacy_identity_matches(start, written, name, allowed),
                expected,
                "start {start}, written {written:?}, executable {name}"
            );
        }
    }
}
