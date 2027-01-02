---
name: tokspur
description: >-
  Run local Apple silicon Metal inference, clause-by-clause contract review,
  the tokspur side-pane panel, the Antigravity CLI (agy) Gemini /v1beta
  gateway and Antigravity Python SDK (LocalOpenAIAgentConfig) sessions with
  tokspur. Use whenever the user mentions tokspur, local Metal inference,
  confidential local document or code review, .docx or .pdf contract review,
  or connecting agy CLI and Python SDKs to local Apple silicon models.
---

# tokspur integration guide

tokspur runs Qwen models (`Qwen4-35B-A3B` from 32 GB and `Flash-Next` from 128 GB) on Apple silicon Metal with DFlash2 and MTP speculative decoding, alongside deterministic contract ingestion and clause review.

When the `tokspur` MCP server is active, it provides server controls, local inference over `127.0.0.1:18081`, contract review tools from `tokspur mcp`, the interactive `tokspur` panel (`ui://tokspur/app.html`) and a local Gemini `/v1beta` gateway (`127.0.0.1:18082`).

## Open the panel and check readiness

1. Call `open_tokspur` to open the `tokspur` panel in the host UI, or call `tokspur_status` for JSON diagnostics without opening a panel.
2. Check `doctor.weights_adopted`, `doctor.configured` and `server.listening`.
3. When weights are not yet downloaded, offer `tokspur_pull` (`model: "qwen4"` on 32 to 96 GB Macs or `"flash-next"` from 128 GB, with `drafter: "dflash2"`), or suggest `tokspur adopt` when weights are already on disk.
4. When weights are ready and the server is stopped, start it with `tokspur_serve`.

## Local inference with `tokspur_chat`

Use `tokspur_chat` when the user wants local Metal inference or wants sensitive files processed on `127.0.0.1` without reading full file contents into a cloud session.

- Pass local file paths in `attach_files: ["/abs/path/file"]` instead of reading confidential files into cloud context first. The local MCP process reads each file from disk and sends it to `127.0.0.1:18081`.
- When the model reply itself must stay out of a cloud transcript, pass `save_output_to: "/abs/path/out.md"` and `redact_output_from_model: true`. The tool returns only the SHA-256 digest, saved path and token rate.

## Contract and policy review

The MCP server exposes 6 contract review tools backed by `tokspur`:

1. `inspect_document` checks the file SHA-256 digest, format (`.docx`, `.pdf`, `.md` or `.txt`), clause count and provenance metadata, even while `tokspur serve` is stopped.
2. `inspect_clause` returns the text, sentence spans (`C01.S1` and upwards), defined terms and cross-references for a chosen `clause_id`.
3. `search_corpus` runs deterministic lexical and CJK BM25 search over a local policy folder or file.
4. `run_review` starts or resumes a clause-by-clause review against `127.0.0.1:18081`, with optional `evidence_ledger`, `verify_claims`, `rubric_path`, `language` and `export_docx_path`.
5. `review_status` checks session progress, verification counts and ranked priorities in `session_dir`.
6. `export_docx` writes margin comments, the priorities summary table and optional Word tracked changes to a new `.docx` file (separate from `source_docx`).

For multi-clause reviews, delegate to the `tokspur-reviewer` subagent when supported by the host.

## Terminal and Python SDK clients

- For Antigravity CLI (`agy`), call `tokspur_gateway` with `action: "start"` (and `write_cli_settings: true` when requested) to start the local Gemini `/v1beta` bridge on `127.0.0.1:18082`, or run `tokspur-agy`.
- For the Antigravity Python SDK (`google-antigravity`), call `tokspur_agent_config()` from `sdk/tokspur_antigravity.py` to wrap `LocalOpenAIAgentConfig` with local `0600` bearer authentication.
- For Apple silicon inference profiling (TTFT, prefill vs decode `tok/s`, inter-token gap percentiles, speculative burst cadence, rootless `libIOReport` GPU power and `J/tok`, modeled MoE Roofline efficiency, ABBA thermal comparisons, and `state/telemetry.jsonl` inspection), call `tokspur_profile`, open the `Profile` tab via `open_tokspur(tab="profile")`, or run `tokspur-profile`.
- Read [references/cli-and-sdk.md](./references/cli-and-sdk.md) for Claude, Codex, Antigravity and Python SDK examples.
