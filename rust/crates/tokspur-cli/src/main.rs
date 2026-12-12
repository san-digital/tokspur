//! Entry point for the standalone `tokspur` CLI binary.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::os::unix::process::CommandExt;
use std::process::{Command, ExitCode};

use tokspur_cli::{VERSION, error::CliError, execute, parse_args_from_env};

// The v0.7.0 updater writes its own launcher, which forwards uninstall to this binary.
// Use the installer from this active release, including its data and running-server checks.
fn uninstall(args: &[String]) -> Result<i32, CliError> {
    if !(args.is_empty() || matches!(args, [flag] if flag == "--purge-data")) {
        return Err(CliError::Usage(
            "usage: tokspur uninstall [--purge-data]".to_owned(),
        ));
    }

    let not_installed = || {
        CliError::Validation("uninstall requires the active installed tokspur launcher".to_owned())
    };
    let home = std::env::var_os("TOKSPUR_HOME")
        .filter(|value| !value.is_empty())
        .ok_or_else(not_installed)?;
    if std::env::var_os("TOKSPUR_BIN_DIR").is_none_or(|value| value.is_empty()) {
        return Err(not_installed());
    }
    let home = std::fs::canonicalize(home).map_err(|source| CliError::Io {
        context: "cannot locate the installation directory".to_owned(),
        source,
    })?;
    let tag = format!("v{VERSION}");
    let release = home.join("releases").join(&tag);
    let executable = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|source| CliError::Io {
            context: "cannot locate the running executable".to_owned(),
            source,
        })?;
    if executable != release.join("package/tokspur") {
        return Err(not_installed());
    }
    let current = std::fs::read_to_string(home.join("current")).map_err(|source| CliError::Io {
        context: "cannot read the installed version".to_owned(),
        source,
    })?;
    if current.trim_end() != tag {
        return Err(not_installed());
    }

    let source = Command::new("/bin/sh")
        .arg(release.join("install.sh"))
        .arg("--uninstall")
        .args(args)
        .exec();
    Err(CliError::Io {
        context: "cannot start the packaged uninstaller".to_owned(),
        source,
    })
}

fn main() -> ExitCode {
    let args = std::env::args_os()
        .skip(1)
        .map(|value| {
            value
                .into_string()
                .map_err(|_| CliError::Usage("command-line arguments must be UTF-8".to_owned()))
        })
        .collect::<Result<Vec<_>, _>>();
    let mut stdout = io::stdout().lock();
    match args.and_then(|args| match args.split_first() {
        Some((command, options)) if command == "uninstall" => uninstall(options),
        _ => execute(parse_args_from_env(args)?, &mut stdout),
    }) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        Err(error) => {
            let mut stderr = io::stderr().lock();
            let _ignored = writeln!(stderr, "tokspur: {error}");
            ExitCode::from(u8::try_from(error.exit_code()).unwrap_or(1))
        }
    }
}
