//! End-to-end integration tests for `tokspur review` (`--evidence-ledger`, `--resume`,
//! legacy tool-history resume, interrupted/rejected save atomicity, and document revisions).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::let_underscore_must_use
)]

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

use tokspur_json::{Json, parse_json};

enum MockReply {
    SseToolCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    BufferedToolCallWithReasoning {
        call_id: String,
        name: String,
        arguments: String,
        reasoning_tokens: u64,
    },
    SseInterruptedError,
}

struct MockServer {
    port: u16,
    requests: Arc<Mutex<Vec<Json>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockServer {
    fn start(script: Vec<MockReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let queue = Arc::new(Mutex::new(VecDeque::from(script)));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let req_clone = Arc::clone(&requests);
        let q_clone = Arc::clone(&queue);

        let handle = thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else {
                    break;
                };
                let next_reply = {
                    let mut guard = q_clone.lock().unwrap();
                    guard.pop_front()
                };
                let Some(reply) = next_reply else {
                    break;
                };

                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line.trim_end_matches(['\r', '\n']).is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse::<usize>().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();
                if let Ok(parsed) = parse_json(&body) {
                    req_clone.lock().unwrap().push(parsed);
                }

                match reply {
                    MockReply::SseToolCall {
                        call_id,
                        name,
                        arguments,
                    } => {
                        let tc = Json::Object(vec![
                            (b"index".to_vec(), Json::integer(0)),
                            (b"id".to_vec(), Json::from(call_id.as_str())),
                            (b"type".to_vec(), Json::from("function")),
                            (
                                b"function".to_vec(),
                                Json::Object(vec![
                                    (b"name".to_vec(), Json::from(name.as_str())),
                                    (b"arguments".to_vec(), Json::from(arguments.as_str())),
                                ]),
                            ),
                        ]);
                        let f1 = Json::Object(vec![(
                            b"choices".to_vec(),
                            Json::Array(vec![Json::Object(vec![
                                (b"index".to_vec(), Json::integer(0)),
                                (
                                    b"delta".to_vec(),
                                    Json::Object(vec![
                                        (b"role".to_vec(), Json::from("assistant")),
                                        (
                                            b"reasoning_content".to_vec(),
                                            Json::from("checking clause"),
                                        ),
                                        (b"tool_calls".to_vec(), Json::Array(vec![tc])),
                                    ]),
                                ),
                                (b"finish_reason".to_vec(), Json::Null),
                            ])]),
                        )]);
                        let f2 = Json::Object(vec![
                            (
                                b"choices".to_vec(),
                                Json::Array(vec![Json::Object(vec![
                                    (b"index".to_vec(), Json::integer(0)),
                                    (b"delta".to_vec(), Json::Object(Vec::new())),
                                    (b"finish_reason".to_vec(), Json::from("tool_calls")),
                                ])]),
                            ),
                            (
                                b"usage".to_vec(),
                                Json::Object(vec![
                                    (b"prompt_tokens".to_vec(), Json::integer(200)),
                                    (b"completion_tokens".to_vec(), Json::integer(60)),
                                    (b"total_tokens".to_vec(), Json::integer(260)),
                                ]),
                            ),
                        ]);
                        let s1 = String::from_utf8(f1.dump().unwrap()).unwrap();
                        let s2 = String::from_utf8(f2.dump().unwrap()).unwrap();
                        let payload = format!("data: {s1}\n\ndata: {s2}\n\ndata: [DONE]\n\n");
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                    MockReply::BufferedToolCallWithReasoning {
                        call_id,
                        name,
                        arguments,
                        reasoning_tokens,
                    } => {
                        let tc = Json::Object(vec![
                            (b"index".to_vec(), Json::integer(0)),
                            (b"id".to_vec(), Json::from(call_id.as_str())),
                            (b"type".to_vec(), Json::from("function")),
                            (
                                b"function".to_vec(),
                                Json::Object(vec![
                                    (b"name".to_vec(), Json::from(name.as_str())),
                                    (b"arguments".to_vec(), Json::from(arguments.as_str())),
                                ]),
                            ),
                        ]);
                        let f1 = Json::Object(vec![(
                            b"choices".to_vec(),
                            Json::Array(vec![Json::Object(vec![
                                (b"index".to_vec(), Json::integer(0)),
                                (
                                    b"delta".to_vec(),
                                    Json::Object(vec![
                                        (b"role".to_vec(), Json::from("assistant")),
                                        (
                                            b"reasoning_content".to_vec(),
                                            Json::from("checking clause"),
                                        ),
                                        (b"tool_calls".to_vec(), Json::Array(vec![tc])),
                                    ]),
                                ),
                                (b"finish_reason".to_vec(), Json::Null),
                            ])]),
                        )]);
                        let f2 = Json::Object(vec![
                            (
                                b"choices".to_vec(),
                                Json::Array(vec![Json::Object(vec![
                                    (b"index".to_vec(), Json::integer(0)),
                                    (b"delta".to_vec(), Json::Object(Vec::new())),
                                    (b"finish_reason".to_vec(), Json::from("tool_calls")),
                                ])]),
                            ),
                            (
                                b"usage".to_vec(),
                                Json::Object(vec![
                                    (b"prompt_tokens".to_vec(), Json::integer(200)),
                                    (b"completion_tokens".to_vec(), Json::integer(60)),
                                    (b"total_tokens".to_vec(), Json::integer(260)),
                                    (
                                        b"completion_tokens_details".to_vec(),
                                        Json::Object(vec![(
                                            b"reasoning_tokens".to_vec(),
                                            Json::integer(reasoning_tokens),
                                        )]),
                                    ),
                                ]),
                            ),
                        ]);
                        let s1 = String::from_utf8(f1.dump().unwrap()).unwrap();
                        let s2 = String::from_utf8(f2.dump().unwrap()).unwrap();
                        let payload = format!("data: {s1}\n\ndata: {s2}\n\ndata: [DONE]\n\n");
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                    MockReply::SseInterruptedError => {
                        let payload = "data: {\"error\":{\"message\":\"response bytes/frame validation failed\",\"code\":\"generation_failed_no_retry\"}}\n\n";
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                }
            }
        });

        Self {
            port,
            requests,
            handle: Some(handle),
        }
    }

    fn finish(mut self) -> Vec<Json> {
        // Trigger listener exit if any thread is still waiting.
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.requests.lock().unwrap().clone()
    }
}

fn repo_root() -> PathBuf {
    fs::canonicalize(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .unwrap(),
    )
    .unwrap()
}

fn tokspur_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tokspur"));
    cmd.env("TOKSPUR_ROOT", repo_root());
    cmd
}

fn clean_temp_dir(label: &str) -> PathBuf {
    let base = fs::canonicalize(std::env::temp_dir()).unwrap();
    let unique = format!(
        "tokspur-review-test-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = base.join(unique);
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn write_key_and_state(root: &Path) -> PathBuf {
    let state_root = root.join("state-root");
    let state_dir = state_root.join(".tokspur/state");
    fs::create_dir_all(&state_dir).unwrap();
    fs::set_permissions(
        state_root.join(".tokspur"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    fs::set_permissions(&state_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let key_path = state_dir.join("api-key");
    fs::write(
        &key_path,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n",
    )
    .unwrap();
    fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();
    state_root
}

fn ledger_args(clause_id: &str, issue: &str, replacement: &str, ids: &[&str]) -> String {
    let ids_json: Vec<Json> = ids.iter().map(|s| Json::from(*s)).collect();
    let finding = Json::Object(vec![
        (b"issue".to_vec(), Json::from(issue)),
        (b"replacement".to_vec(), Json::from(replacement)),
        (b"evidence_ids".to_vec(), Json::Array(ids_json)),
    ]);
    let obj = Json::Object(vec![
        (b"clause_id".to_vec(), Json::from(clause_id)),
        (b"risk".to_vec(), Json::from("high")),
        (b"findings".to_vec(), Json::Array(vec![finding])),
    ]);
    String::from_utf8(obj.dump().unwrap()).unwrap()
}

#[test]
fn interrupted_and_rejected_saves_stay_pending_and_retry_saves_once() {
    let work = clean_temp_dir("retry-once");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let clauses_json = r#"[
      {"id":"1","title":"計算手順書の預託","text":"乙は分析用の計算手順書を四半期ごとに第三者機関に預託する。乙が業務を停止してから六十暦日を経過したときに甲は交付を受ける。"}
    ]"#;
    fs::write(&clauses_path, clauses_json).unwrap();

    // Server 1: returns an interrupted SSE stream; with --max-rejections 1, session stops pending.
    let srv1 = MockServer::start(vec![MockReply::SseInterruptedError]);
    let session_dir = work.join("session");

    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success(), "interrupted run should pause");
    let _ = srv1.finish();

    // Clause 1 must still be pending (0 saved notes).
    let notes_after_interrupt =
        parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    assert_eq!(notes_after_interrupt.array().unwrap().len(), 0);

    // Mid-session switch to --no-evidence-ledger must be refused offline before calling server.
    let switch_err = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--no-evidence-ledger",
        ])
        .output()
        .unwrap();
    assert!(!switch_err.status.success());
    assert!(
        String::from_utf8_lossy(&switch_err.stderr).contains("cannot switch an existing"),
        "stderr={}",
        String::from_utf8_lossy(&switch_err.stderr)
    );

    // Server 2:
    // Turn 1: rejected stray English word (`against`)
    // Turn 2: rejected ungrounded selection authority (`第三者機関の選定が乙に委ねられ`)
    // Turn 3: valid grounded omission -> produces exactly one saved note!
    let srv2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "c1_bad_stray".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "六十暦日は事業リスクagainst比較して長すぎる。",
                "期間を短縮する。",
                &["C01.S2"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c1_bad_authority".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "第三者機関の選定が乙に委ねられているため中立性を確認できない。",
                "双方が合意して定める。",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c1_good".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "第三者機関の選定方法が定められておらず、業務停止から六十暦日の待機も長い。",
                "第三者機関を双方合意とし、停止後十営業日以内の交付を定める。",
                &["C01.S1", "C01.S2"],
            ),
        },
    ]);

    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
            "--max-rejections",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let recorded_requests = srv2.finish();
    assert_eq!(recorded_requests.len(), 3);

    // Verify client lookup `ledger-lookup-1` was NOT duplicated across the interrupt and 2 rejections.
    let last_msgs = recorded_requests[2]
        .find("messages")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    let lookup_tool_replies = last_msgs
        .iter()
        .filter(|m| {
            m.find("tool_call_id")
                .ok()
                .flatten()
                .and_then(|v| v.string().ok())
                .is_some_and(|b| b == b"ledger-lookup-1")
        })
        .count();
    assert_eq!(lookup_tool_replies, 1);

    let saved_notes = parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    let notes_arr = saved_notes.array().unwrap();
    assert_eq!(notes_arr.len(), 1);
    let citations = notes_arr[0]
        .find("citations")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(citations.len(), 2);
    assert_eq!(
        citations[0]
            .find("quote")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        "乙は分析用の計算手順書を四半期ごとに第三者機関に預託する。".as_bytes()
    );
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn document_revision_on_resume_invalidates_changed_clauses_and_verifies_spans() {
    let work = clean_temp_dir("revisions");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let v1 = r#"[
      {"id":"1","title":"対象品目","text":"対象品目は管理画面による。個別通知なく削除できる。"},
      {"id":"2","title":"受入検査","text":"五暦日以内に異議がなければ合格とみなす。"},
      {"id":"3","title":"記録保存","text":"計算記録は二十一暦日で削除する。"}
    ]"#;
    fs::write(&clauses_path, v1).unwrap();

    // Save clauses 1 and 2, then interrupt on clause 3 so clause 3 has a pending lookup for v1 text.
    let srv1 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "c1_v1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "個別通知なく品目を削除でき業務が止まるおそれがある。",
                "三十日前の書面通知と合意を要件とする。",
                &["C01.S2"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c2_v1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "五暦日の検査期間は短く確認が間に合わないおそれがある。",
                "検査期間を十営業日に延長する。",
                &["C02.S1"],
            ),
        },
        MockReply::SseInterruptedError,
    ]);

    let session_dir = work.join("session");
    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success());
    let _ = srv1.finish();

    // Revise Clause 1 (already saved) and Clause 3 (pending lookup), leaving Clause 2 untouched!
    let c1_v2_text = "対象品目は別紙一覧による。乙は七日前の掲示で対象品目を削除できる。";
    let c2_v1_text = "五暦日以内に異議がなければ合格とみなす。";
    let c3_v2_text = "計算記録は十四暦日で削除する。紛争中も削除を停止しない。";
    let v2 = format!(
        r#"[
          {{"id":"1","title":"対象品目","text":"{c1_v2_text}"}},
          {{"id":"2","title":"受入検査","text":"{c2_v1_text}"}},
          {{"id":"3","title":"記録保存","text":"{c3_v2_text}"}}
        ]"#
    );
    fs::write(&clauses_path, v2).unwrap();

    // Resume with revised --clauses: only Clause 1 and Clause 3 should be queried (2 turns total!).
    let srv2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "c1_v2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "七日前の掲示のみで対象品目が削除され代替調達が間に合わないおそれがある。",
                "削除には六十日前の個別書面通知を要するものとする。",
                &["C01.S2"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c3_v2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "3",
                "十四暦日での削除に加え紛争中も停止しないため検証手段を失うおそれがある。",
                "保存期間を一年とし紛争通知後は解決まで削除を停止する。",
                &["C03.S1", "C03.S2"],
            ),
        },
    ]);

    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "revised resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let reqs = srv2.finish();
    assert_eq!(reqs.len(), 2, "unchanged clause 2 must not be re-queried");

    // Verify all 3 clauses are in order and every rendered citation resolves to an exact span of v2!
    let current_texts = [c1_v2_text, c2_v1_text, c3_v2_text];
    let saved = parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    let arr = saved.array().unwrap();
    assert_eq!(arr.len(), 3);
    for (idx, note) in arr.iter().enumerate() {
        let expected_id = (idx + 1).to_string();
        assert_eq!(
            note.find("clause_id").unwrap().unwrap().string().unwrap(),
            expected_id.as_bytes()
        );
        let clause_text = current_texts[idx];
        for cited in note.find("citations").unwrap().unwrap().array().unwrap() {
            let start = usize::try_from(
                cited
                    .find("byte_start")
                    .unwrap()
                    .unwrap()
                    .unsigned_integer()
                    .unwrap(),
            )
            .unwrap();
            let end = usize::try_from(
                cited
                    .find("byte_end")
                    .unwrap()
                    .unwrap()
                    .unsigned_integer()
                    .unwrap(),
            )
            .unwrap();
            let quote =
                std::str::from_utf8(cited.find("quote").unwrap().unwrap().string().unwrap())
                    .unwrap();
            assert_eq!(&clause_text[start..end], quote);
        }
    }
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn legacy_tool_history_resumes_in_stock_mode_and_refuses_ledger_switch() {
    let work = clean_temp_dir("legacy-resume");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let clauses_json = r#"[
      {"id":"1","title":"Scope","text":"The Supplier performs the Services."},
      {"id":"2","title":"検査","text":"検査期間は五暦日とする。"}
    ]"#;
    fs::write(&clauses_path, clauses_json).unwrap();

    // Legacy history: clause 1 saved (`save_note` with `body`), clause 2 already looked up (`lookup_clause` + `tool`).
    let legacy_path = work.join("legacy-live-08.request.json");
    let legacy = r#"{
      "model": "tokspur",
      "seed": 84553,
      "messages": [
        {"role":"system","content":"You are a contracts reviewer."},
        {"role":"user","content":"Review clauses 1 and 2."},
        {"role":"assistant","content":"","tool_calls":[{"id":"legacy_call_1","type":"function","function":{"name":"lookup_clause","arguments":"{\"clause_id\":\"1\"}"}}]},
        {"role":"tool","tool_call_id":"legacy_call_1","content":"The Supplier performs the Services."},
        {"role":"assistant","content":"","tool_calls":[{"id":"legacy_call_2","type":"function","function":{"name":"save_note","arguments":"{\"clause_id\":\"1\",\"risk\":\"low\",\"body\":\"Clause 1 summary and analysis.\"}"}}]},
        {"role":"tool","tool_call_id":"legacy_call_2","content":"saved"},
        {"role":"assistant","content":"","tool_calls":[{"id":"legacy_call_3","type":"function","function":{"name":"lookup_clause","arguments":"{\"clause_id\":\"2\"}"}}]},
        {"role":"tool","tool_call_id":"legacy_call_3","content":"検査期間は五暦日とする。"}
      ]
    }"#;
    fs::write(&legacy_path, legacy).unwrap();

    let bad_session = work.join("bad-ledger-switch");
    let refused = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            bad_session.to_str().unwrap(),
            "--legacy-history",
            legacy_path.to_str().unwrap(),
            "--evidence-ledger",
        ])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("cannot switch a legacy review history")
    );

    // Resuming in stock mode (no --evidence-ledger) immediately asks for `save_note` on clause 2 and completes!
    let srv = MockServer::start(vec![MockReply::SseToolCall {
        call_id: "stock_c2_save".to_owned(),
        name: "save_note".to_owned(),
        arguments: "{\"clause_id\":\"2\",\"risk\":\"high\",\"body\":\"第2条の検査期間は五暦日と短く、期間延長が必要である。\"}".to_owned(),
    }]);

    let ok_session = work.join("stock-resumed");
    let resumed = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            ok_session.to_str().unwrap(),
            "--legacy-history",
            legacy_path.to_str().unwrap(),
            "--language",
            "bilingual",
            "--port",
            &srv.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        resumed.status.success(),
        "legacy stock resume failed: {}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let reqs = srv.finish();
    assert_eq!(reqs.len(), 1);

    let saved = parse_json(&fs::read(ok_session.join("notes.json")).unwrap()).unwrap();
    assert_eq!(saved.array().unwrap().len(), 2);
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn default_review_runs_stock_mode_and_refuses_mid_session_ledger_opt_in() {
    let work = clean_temp_dir("stock-default");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[{"id":"1","title":"受入検査","text":"納品後五暦日以内に異議を述べないときは合格とみなす。"}]"#,
    )
    .unwrap();

    let srv = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "look_1".to_owned(),
            name: "lookup_clause".to_owned(),
            arguments: "{\"clause_id\":\"1\"}".to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "save_1".to_owned(),
            name: "save_note".to_owned(),
            arguments: "{\"clause_id\":\"1\",\"risk\":\"high\",\"body\":\"五暦日の異議申立期間は短く期間延長を要する。\"}".to_owned(),
        },
    ]);

    let session_dir = work.join("stock-session");
    let out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--port",
            &srv.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stock review failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reqs = srv.finish();
    assert_eq!(reqs.len(), 2);
    assert!(reqs[0].find("tool_choice").unwrap().is_none());

    let session_doc = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    assert_eq!(
        session_doc.find("mode").unwrap().unwrap().string().unwrap(),
        b"stock"
    );

    // Attempting to resume the stock session with --evidence-ledger must be refused.
    let switch_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
        ])
        .output()
        .unwrap();
    assert!(!switch_out.status.success());
    assert!(String::from_utf8_lossy(&switch_out.stderr).contains("cannot switch an existing"));

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn reasoning_tokens_total_persists_across_turns_and_resumes_v090_sessions() {
    let work = clean_temp_dir("reasoning-tokens");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[
          {"id":"1","title":"受入検査","text":"五暦日以内に異議がなければ合格とみなす。"},
          {"id":"2","title":"記録保存","text":"計算記録は二十一暦日で削除する。"}
        ]"#,
    )
    .unwrap();

    // Run 1: save clause 1 with 37 reasoning tokens, then pause on clause 2.
    let srv1 = MockServer::start(vec![
        MockReply::BufferedToolCallWithReasoning {
            call_id: "c1_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "五暦日の検査期間は短く確認が間に合わないおそれがある。",
                "検査期間を十営業日に延長する。",
                &["C01.S1"],
            ),
            reasoning_tokens: 37,
        },
        MockReply::SseInterruptedError,
    ]);
    let session_dir = work.join("session");
    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success());
    let _ = srv1.finish();

    let session_1 = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let live_1 = parse_json(&fs::read(session_dir.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        session_1
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        37
    );
    assert_eq!(
        live_1
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        37
    );

    // Run 2: resume clause 2 with 23 reasoning tokens -> total must reach 60 in both session.json and live.json.
    let srv2 = MockServer::start(vec![MockReply::BufferedToolCallWithReasoning {
        call_id: "c2_save".to_owned(),
        name: "save_note".to_owned(),
        arguments: ledger_args(
            "2",
            "二十一暦日での削除は短く検証手段を失うおそれがある。",
            "保存期間を一年とする。",
            &["C02.S1"],
        ),
        reasoning_tokens: 23,
    }]);
    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let _ = srv2.finish();

    let session_2 = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let live_2 = parse_json(&fs::read(session_dir.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        session_2
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        60
    );
    assert_eq!(
        live_2
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        60
    );

    // Run 3: simulate a v0.9.0 session.json (without reasoning_tokens_total) and verify --resume defaults to 0.
    let v090_dir = work.join("v090-session");
    fs::create_dir_all(&v090_dir).unwrap();
    fs::set_permissions(&v090_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let Json::Object(mut fields) = session_1 else {
        panic!("expected object");
    };
    fields.retain(|(k, _)| k != b"reasoning_tokens_total");
    let v090_bytes = Json::Object(fields).dump().unwrap();
    fs::write(v090_dir.join("session.json"), &v090_bytes).unwrap();
    fs::set_permissions(
        v090_dir.join("session.json"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();

    let srv3 = MockServer::start(vec![MockReply::BufferedToolCallWithReasoning {
        call_id: "c2_v090".to_owned(),
        name: "save_note".to_owned(),
        arguments: ledger_args(
            "2",
            "二十一暦日での削除は短く検証手段を失うおそれがある。",
            "保存期間を一年とする。",
            &["C02.S1"],
        ),
        reasoning_tokens: 15,
    }]);
    let out3 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            v090_dir.to_str().unwrap(),
            "--port",
            &srv3.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "v0.9.0 resume failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let _ = srv3.finish();

    let live_3 = parse_json(&fs::read(v090_dir.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        live_3
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        15
    );

    let _ = fs::remove_dir_all(&work);
}
