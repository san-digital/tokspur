# tokspur loopback rules

- When the user asks to process confidential agreements, NDAs, contracts or private files locally with tokspur, use tokspur's MCP tools (`inspect_document`, `inspect_clause`, `search_corpus`, `run_review`, `export_docx` or `tokspur_chat` with `attach_files`) rather than reading full confidential files into a cloud session.
- Never attach an `Origin` HTTP header when sending requests to tokspur (`127.0.0.1:18081`) or the local Gemini `/v1beta` gateway (`127.0.0.1:18082`). Both return `403 Forbidden` on browser-origin requests.
- Never print or log the raw secret token from `tokspur key` or `state/api-key` in chat replies. Reference `$(tokspur key)` in shell commands instead.
