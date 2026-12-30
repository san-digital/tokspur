// SPDX-License-Identifier: Apache-2.0
use std::env;
use zed_extension_api::{self as zed, Command, ContextServerId, Project, Result};

struct TokspurExtension;

impl zed::Extension for TokspurExtension {
    fn new() -> Self {
        Self
    }

    fn context_server_command(
        &mut self,
        _context_server_id: &ContextServerId,
        _project: &Project,
    ) -> Result<Command> {
        let home = env::var("HOME").unwrap_or_default();
        let unified_script = format!("{home}/.gemini/config/plugins/tokspur/bin/tokspur_ag_mcp.py");
        let tokspur_bin = format!("{home}/.local/bin/tokspur");

        // Prefer the full unified MCP server (`tokspur_ag_mcp.py`), falling back to `npx -y @tokspur/mcp` or `tokspur mcp`.
        if std::path::Path::new(&unified_script).is_file() {
            Ok(Command {
                command: "python3".into(),
                args: vec![unified_script],
                env: vec![
                    ("PYTHONUNBUFFERED".into(), "1".into()),
                    ("TOKSPUR_AUTO_UPDATE".into(), "0".into()),
                ],
            })
        } else if std::path::Path::new(&tokspur_bin).is_file() {
            Ok(Command {
                command: tokspur_bin,
                args: vec!["mcp".into()],
                env: vec![("TOKSPUR_AUTO_UPDATE".into(), "0".into())],
            })
        } else {
            Ok(Command {
                command: "npx".into(),
                args: vec!["-y".into(), "@tokspur/mcp".into()],
                env: vec![("TOKSPUR_AUTO_UPDATE".into(), "0".into())],
            })
        }
    }
}

zed::register_extension!(TokspurExtension);
