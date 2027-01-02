<p align="center">
  <a href="https://tokspur.com/#gh-light-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-960.png" width="320" alt="tokspur"></a>
  <a href="https://tokspur.com/#gh-dark-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-reversed-960.png" width="320" alt="tokspur"></a>
</p>

# Run Qwen on your Mac

**Run Qwen4 on a 32 GB Mac or the full 177B Flash-Next model on 128 GB.** Both run locally on Apple silicon with no charge per token.

Use Qwen in OpenCode, Codex CLI or your editor. You can also check a contract against your policies and open the suggested edits in Word.

**[tokspur v1.5.0](https://github.com/san-digital/tokspur/releases/tag/v1.5.0)** can reuse more of a long document when you change a date or a figure near the end. The extra checkpoint needs an M5 Mac with macOS 27 or later, live forks, a 32K context and enough memory. To upgrade from v1.4.2, stop the server, run `tokspur update` and restart it with your existing models and settings.

While Qwen summarises a contract, [ask whether email counts as written notice](#branch-a-chat). The answer appears separately while the summary continues. [See both replies](https://tokspur.com/#supplier-agreement).

[Install tokspur](#install-tokspur) | [Choose a model](#choose-a-model) | [Connect a client](#connect-a-client) | [Review a contract](#review-a-contract) | [Benchmarks](#how-fast-is-it)

## Choose a model

You need macOS 26 or later and at least 32 GB of unified memory. M1 to M4 Macs use Metal 3.2. M5 Macs can use Metal 4 NAX on macOS 27 or later.

| Unified memory | Default model | Download with DFlash2 | Model licence |
| --- | --- | --- | --- |
| 32 GB to under 128 GB | [Qwen4-35B-A3B](#run-qwen4) | 33.7 GB | Apache 2.0 |
| 128 GB or more | [Qwen3.8 Flash-Next](#run-flash-next) | 119.4 GB | Qwen Community License 1.0 |

On a new installation, tokspur picks the model that fits your Mac. If you’ve set up only one model, it keeps using it. Run `tokspur doctor` to check. [Memory and disk space](https://tokspur.com/get-started/#requirements)

<a name="install-in-seconds"></a>

## Install tokspur

Run these commands in Terminal to install the signed, notarised release, download the model and its DFlash2 drafter, then start the local server. To choose a model yourself, replace the last 2 lines with the commands for [Qwen4](#run-qwen4) or [Flash-Next](#run-flash-next).

```sh
curl -fsSL https://tokspur.com/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
tokspur pull --dflash2
tokspur serve --drafter dflash2 --shared-prefix-cache
```

Leave the server running and [send your first request](https://tokspur.com/get-started/#first-request) from another Terminal window. Repeat the `export` line in each new window or add it to `~/.zshrc`. You can check the installed version with `tokspur --version` and verify the files with `tokspur verify-build`.

To update, stop the server and run `tokspur update`. If you use Flash-Next with DFlash2 and are upgrading from v1.3.0 or earlier, run `tokspur --model flash-next pull --dflash2` to update the drafter. Run `tokspur verify-build`, then restart the server with your usual settings. By default, tokspur checks for updates once a day.

Once you’ve downloaded the model, you can run it offline. Your editor or agent may use its own online services. [Privacy and update settings](https://tokspur.com/privacy/)

## Run Qwen4

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache
```

The download includes 32.90 GB for Qwen4 and 790 MB for DFlash2. This setup uses the full 248,320-token draft vocabulary and can [reuse the start of a prompt](https://tokspur.com/docs/configuration/#cache).

We tested the optional [Qwen4 speed preset](https://tokspur.com/docs/configuration/#qwen4) on a 128 GB M5 Max. To try it, stop the server and run `tokspur --model qwen4 serve --speed-preset`. On Metal 4 Macs with at least 64 GB, Qwen4 uses wide NAX prefill for long prompts while keeping the routed experts in layers 0 to 7 in FP32. For Macs with less memory, start with the commands above.

<details>
<summary>Japanese drafter and multilingual workloads</summary>

For Japanese legal, financial and technical documents, pull the dedicated Japanese DFlash2 checkpoint alongside the default drafter.

```sh
tokspur --model qwen4 pull --dflash2-variant japanese
tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache \
  --dflash2-variant japanese --dflash2-vocab-gather cjk80k
```

tokspur remembers the active drafter variant automatically. Pass `--dflash2-variant default` to switch back, or add `--dflash2-vocab-gather cjk80k` to the default drafter for Chinese, Japanese and Korean workloads.

</details>

<details>
<summary>Million-token contexts, multi-agent serving and SSD checkpoints</summary>

With DFlash2, Qwen4 supports 65,536 tokens on 32 GB and 36 GB Macs, 131,072 on 48 GB, 262,144 on 64 GB, 524,288 on 96 GB and 1,048,576 on 128 GB.

On M5 with Metal 4, Qwen4 and DFlash2 share a 50 MiB workspace. In our [long-prompt test](https://tokspur.com/results/#qwen4-context), a 65,447-token prompt and a 3-token answer fitted within a 25 GiB worker budget on a 128 GB M5 Max.

When several agents use the same files, add `--agents 4` or `--agents 8` to the Qwen4 serve command above. The server stores the shared start of their prompts once. [Memory limits](https://tokspur.com/get-started/#requirements) | [Batching](https://tokspur.com/docs/configuration/#agents)

Without `--agents`, tokspur accepts four requests at once by default. One runs and three wait. A fifth gets a `429`. Set how many wait, from 1 to 8, with `--waiting-requests`. With `--waiting-requests 1`, the first request must start before the server accepts a second.

To pick up a long conversation after a restart, give tokspur space on your SSD. On a 128 GB M5 Max, we restored 72,035 tokens in **1.81 seconds**.

```sh
tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache --checkpoint-cap-gib 6
```

SSD checkpoints are off by default. Keep them in a private directory because they contain prompt data. Use a single agent with SSD checkpoints.

</details>

[Qwen4 weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | [DFlash2 for tokspur and llama.cpp](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2)

## Run Flash-Next

On a Mac with 128 GB or more, these commands start Flash-Next with the [speed preset](https://tokspur.com/docs/configuration/#speed-mode), a 98,304-token DFlash2 draft vocabulary, the 50/50 WiSE-FT DFlash2 checkpoint and `--dflash2-verify-rows budget8` on Metal 4. The drafter has a block size of 16. The preset limits each verification step to 8 rows, including the starting token. The model and its built-in MTP drafter take 118.2 GB. DFlash2 adds 1.21 GB. There’s no extra `adopt`, `configure` or `pack build` step.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2
```

To select the earlier block-16 DFlash2 checkpoint explicitly, run `tokspur --model flash-next pull --dflash2-variant v0.6.0-block16` and pass `--dflash2-variant v0.6.0-block16` to `serve`. For the built-in MTP drafter, leave DFlash2 out. If you’ve already set up Qwen4, add `--model flash-next` after `tokspur` in both commands.

```sh
tokspur pull
tokspur serve --speed-preset
```

<details>
<summary>Give Flash-Next a million tokens of context</summary>

On an M5 Mac with at least 128 GB and macOS 27 or later, install DFlash2 as above. Stop the server and close other memory-heavy apps before you start.

```sh
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache \
  --context-length 1048576 --native-memory-gib 116 --kv-mode share --parked-lanes-mib 1024
```

The experimental 1M window includes the prompt, tool results and reply. For shorter projects, DFlash2 supports 262,144 tokens within the standard 96 GiB budget. [Flash-Next setup and memory limits](https://tokspur.com/guides/flash-next/)

</details>

[Flash-Next weights](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF) | [Flash-Next drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2)

## Get faster follow-ups

With DFlash2 running, set the temperature to zero in your client. Start with the source files or the full contract. Keep that text in the same order and put your question at the end.

When you change the question, tokspur can pick up from a saved 512-token boundary in the text across 1 slot, 4 standard slots or `--live-forks` and emit the verified greedy first token immediately from prefill. If you repeat the whole prompt while it’s still in memory, tokspur can skip reading it again. It generates a fresh reply each time.

In our [v1.4.0 test on a 128 GB M5 Max](https://tokspur.com/results/#follow-ups) on 29th December 2026 at zero swap, we changed the final instruction after 1,024 parcel records. With DFlash2 at temperature zero, both models reused **25,600 tokens** in every serving mode, returning the first text in **155 ms** on Qwen4 and **169 ms** on Flash-Next with `--live-forks` (155 ms and 178 ms across 4 standard slots, and 5 ms and 6 ms on exact 26K repeats).

## Branch a chat

With live KV forking, your app can start up to 3 more replies from the same point in the original chat. Start from the prompt or include the answer so far. When 3 chats run in the background, one can pause until the foreground reply finishes.

Live forks are off by default. This mode needs DFlash2, the speed preset, 4 agents and a 32,768-token context. With DFlash2 installed, stop your usual server and run the command for your model.

**Qwen4**

```sh
tokspur --model qwen4 serve --speed-preset --drafter dflash2 --agents 4 --context-length 32768 --live-forks
```

**Flash-Next**

```sh
tokspur --model flash-next serve --speed-preset --drafter dflash2 --agents 4 --context-length 32768 --live-forks
```

In the [Python guide](https://tokspur.com/guides/live-forks/#example), choose the model you started and run an example.

- **Agreement** asks “Does email count?” when “written notice” appears in the summary. The branch includes the answer so far (`latest`).
- **Booking** asks for a staff checklist while Qwen drafts an email to guests. The branch uses the original policy (`prompt`).

The script uses the [local API](https://tokspur.com/docs/api/#live-forks) to start a second reply with the first chat’s handle. It releases the handle when it finishes.

This mode accepts text through Chat Completions at temperature zero with thinking off. Leave out tools and custom stops. For editors, MCP, document review or SSD checkpoints, restart with your usual command.

On a 128 GB M5 Max at zero swap, tokspur v1.4.0 packs up to **16 speculative verification rows across 4 active chats** while preserving each request's solo draft width and exact cross-mode output parity. Across 4 shared 9K groups per model, aggregate output reached **52.1 tokens/s** on Qwen4 and **40.5 tokens/s** on Flash-Next, with [all 24 shared 2K and 9K branches](https://tokspur.com/results/#live-forks) returning text before the original reply finished, and 4 independent 2K chats reached **67.7 tokens/s** on Qwen4 and **49.2 tokens/s** on Flash-Next (20.2% and 21.3% faster than 4 standard slots).

## Stream tool calls

This mode runs Qwen4 across eight requests. Two independent GPU lanes take turns, with up to six more requests waiting in arrival order. When a new prompt interrupts a reply, the decoder gets priority for as long as the previous prefill packet took. A slow reader can hold that priority for up to 2 ms between packets.

```sh
tokspur --model qwen4 serve --speed-preset --drafter dflash2 --agents 8 --context-length 131072 --streamed-tool-arrivals
```

Send streaming Chat Completions at temperature zero with thinking off. Tools are optional. Return each result with the call ID from its own stream. This mode reads each prompt in full, so include the tool history on follow-ups. Leave out custom stops, fork headers and scheduling priorities. The server checks both GPU allocations against the existing memory limits before accepting requests.

## Connect a client

Run `tokspur key` for the local API key and set the model name to `tokspur`. If you’ve set up both models, use `tokspur --model qwen4 key` or `tokspur --model flash-next key` to match the running server.

The server supports OpenAI Chat Completions and Responses, plus Anthropic Messages. For MCP tools, configure your client to launch `tokspur mcp` over standard input and output.

| Client | Base URL or command | Native protocol |
| --- | --- | --- |
| OpenCode, Cline, Aider and Chat Completions clients | `http://127.0.0.1:18081/v1` | `/v1/chat/completions` |
| Codex CLI | `http://127.0.0.1:18081/v1` | `/v1/responses` |
| Claude Desktop and other MCP hosts | `tokspur mcp` | Local `stdio` MCP tools |
| Claude Code | `http://127.0.0.1:18081` | `/v1/messages` |

When thinking is on, Responses and Messages use a default reasoning budget of 1,024 tokens for low effort, 2,048 for medium, 4,096 for high and 8,192 for extra high. The server reduces this budget to at most half the output limit or half the space left in the context window, whichever is smaller.

At that limit, the server closes the reasoning only if the full closing sequence fits and leaves at least one token for the answer. Otherwise the model continues within the remaining output allowance. An explicit `thinking.budget_tokens` in Messages replaces the default. These rules also apply with `--agents 4` or `--agents 8`.

[Client setup guides](https://tokspur.com/docs/integrations/) | [Client packages and launchers](integrations/README.md) | [API reference](https://tokspur.com/docs/api/)

## Review a contract

A supplier wants payment in 14 days. Your policy says 30. Ask tokspur to show you both passages and propose wording you can accept or reject in Word.

With the server running, put your policies in `references/` and run this command beside the agreement. Omit `--corpus ./references` to review the agreement on its own.

```sh
tokspur review --document agreement.docx --corpus ./references --session "$PWD/policy-review" \
  --evidence-ledger --verify-claims --thinking-schedule adaptive \
  --export-docx "$PWD/agreement-reviewed.docx" --docx-track-changes
```

Open `agreement-reviewed.docx` for the priorities, comments and tracked changes. Check each suggestion against the quoted text in `policy-review/notes.md`. The verification pass can flag disputed claims. It can still miss an issue. For automation, read `policy-review/notes.json`.

When a new draft arrives, reuse the session.

```sh
tokspur review --resume "$PWD/policy-review" --document revised.docx --corpus ./references \
  --export-docx "$PWD/revised-reviewed.docx" --docx-track-changes
```

[Try the payment example](https://tokspur.com/docs/review/#example) | [DOCX, PDF and text input](https://tokspur.com/docs/review/) | [Custom review rules](https://tokspur.com/docs/review/#references)

## How fast is it?

### Follow-ups, 16-row live grouping and determinism

We timed [tokspur v1.3.0](https://github.com/san-digital/tokspur/releases/tag/v1.3.0) and [tokspur v1.4.0](https://github.com/san-digital/tokspur/releases/tag/v1.4.0) on a freshly rebooted 128 GB M5 Max at zero swap with DFlash2, 4 client slots, a 32,768-token context and temperature zero on 29th December 2026. Rates count visible tokens over full client request or group time, including prompt reading.

| Workload | Qwen4 4-slot v1.4.0 | Qwen4 live v1.4.0 | Flash-Next 4-slot v1.4.0 | Flash-Next live v1.4.0 |
| --- | ---: | ---: | ---: | ---: |
| Changed 26K question, median first text | 155 ms | **155 ms** | 178 ms | **169 ms** |
| Exact 26K repeat, median first text | 31 ms | **5 ms** | 51 ms | **6 ms** |
| Serial changed prompts | 113.2 tokens/s | **114.4 tokens/s** | 72.5 tokens/s | **73.6 tokens/s** |
| Serial exact repeats | 128.5 tokens/s | **129.4 tokens/s** | 79.2 tokens/s | **80.6 tokens/s** |
| Shared 2K prompt and 3 branches | 72.2 tokens/s | **91.4 tokens/s** | 51.7 tokens/s | **62.1 tokens/s** |
| Shared 9K prompt and 3 branches | 46.1 tokens/s | **52.1 tokens/s** | 36.1 tokens/s | **40.5 tokens/s** |
| 4 independent 2K prompts | 56.3 tokens/s | **67.7 tokens/s** | 40.6 tokens/s | **49.2 tokens/s** |

Across all **416 checked requests per model** (352 graded questions, 48 serial timing prompts and 16 independent 2K chat replies), 4-slot standard serving and `--live-forks` produced **416/416 identical replies and identical final-logit digests** on both Qwen4 (183/352 graded) and Flash-Next (232/352 graded), and repeated **16/16 paired runs byte for byte** across server restarts.

### Flash-Next with a million tokens

We asked Flash-Next to find records and apply rules in two synthetic archives of just over a million tokens each. Both runs used DFlash2 on a 128 GB M5 Max. We timed each request through to the last token. The total includes both initial reads and excludes server startup.

| Flash-Next | All 208 requests | Median of 206 cached follow-ups | Exact answers |
| --- | ---: | ---: | ---: |
| [v0.12.0](https://github.com/san-digital/tokspur/releases/tag/v0.12.0) | 55m 10s | 931 ms | 122/208 |
| [v0.13.0 candidate, 17th December 2026](https://github.com/san-digital/tokspur/pull/42) | **24m 24s** | **435 ms** | **136/208** |

The v0.13.0 candidate took about 11 minutes to read each archive and answer the first question. It got **14 more answers right** overall, correcting 16 mistakes and missing 2 questions that v0.12.0 got right. [Test method](https://tokspur.com/results/methodology/#archives)

### Coding on a 128 GB M5 Max

| Task | Result | What we timed |
| --- | ---: | --- |
| Qwen4 on [Anubis 3.9](https://tokspur.com/results/#anubis) | **194.26 tokens/s** | Fastest of 21 Qwen4-35B-A3B entries on 19th December 2026. We submitted the v0.11.0 run on 14th December 2026. The 5 runs averaged 195.42 tokens/s including thinking tokens. |
| Qwen4 returning 256 tokens of Rust | **0.71 seconds** | The full HTTP reply with 2,059 tokens cached. The first payload arrived in 38 ms, compared with 2.10 seconds on a fresh prompt. |
| Qwen4 with DFlash2 | **8.1×** as fast | Generation across 11 tests rose from 42.59 to 343.93 tokens/s. All 484 tokens matched direct decoding. On the 6 scored prompts alone, Qwen4 reached 405 tokens/s. |
| Flash-Next writing Rust | **232.4 tokens/s** | 4 complete HTTP requests with 2,048 tokens cached. All 4 solutions compiled and passed execution tests. |

On a physical 64 GB M1 Max running Metal 3.2, Qwen4 matched all `3,872/3,872` reference tokens across eight configurations and completed cached 256-token HTTP replies in 6.53 seconds.

[Full benchmarks and methodology](https://tokspur.com/results/) | [Benchmark your own Mac](COMMUNITY.md)

### Do the answers repeat?

In our 29th December 2026 zero-swap qualification on a 128 GB M5 Max, both Qwen4 and Flash-Next repeated **16/16 paired runs** byte for byte across solo, 4-slot and `--live-forks` launches, and matched all **100 paired replies** in the 904-reply single-slot suite. [Repeatability details](https://tokspur.com/results/#repeatability)

## Manage tokspur

Check running servers with `tokspur status` and stop them with `tokspur stop`. [Updates and releases](https://tokspur.com/releases/)

## Need a custom deployment?

San Digital can train a drafter on your vocabulary, set up local review rules or help your team run Qwen on its own Macs. [Talk to San Digital](https://tokspur.com/consulting/)

## Build from source

Install Xcode with the Metal toolchain, Git, Python 3.12 and Rust 1.99.1.

```sh
git clone https://github.com/san-digital/tokspur.git
cd tokspur
python3.12 scripts/bootstrap.py --python python3.12
. .venv/bin/activate
tokspur doctor
```

## Licences

The runtime is licensed under [Apache 2.0](LICENSE). Model weights carry their own [model licences](MODEL_LICENCES.md) (Apache 2.0 for Qwen4-35B-A3B and Qwen Community License 1.0 for Qwen3.8 Flash-Next). See the [runtime credits](NOTICE) and [drafter training credits](drafter/NOTICE) for third-party attributions. See [Security](https://github.com/san-digital/tokspur/security) for vulnerability reporting.
