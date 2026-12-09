<p align="center">
  <a href="https://tokspur.com/#gh-light-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-960.png" width="320" alt="tokspur"></a>
  <a href="https://tokspur.com/#gh-dark-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-reversed-960.png" width="320" alt="tokspur"></a>
</p>

<p align="center"><strong>Private chat and code on your Mac.</strong></p>

<p align="center">
  <a href="https://tokspur.com/">Website</a> |
  <a href="https://tokspur.com/get-started/">Get started</a> |
  <a href="https://tokspur.com/docs/">Docs</a> |
  <a href="https://tokspur.com/engine/">Engine</a> |
  <a href="https://github.com/san-digital/tokspur">GitHub</a>
</p>

Tokspur runs Qwen3.8 Flash-Next locally on a Mac. It uses a native Metal worker and serves an OpenAI-compatible chat API.

## Install

The default Flash-Next model needs an Apple M5 Max with a 40-core GPU, 128 GB of unified memory and macOS 27 or later.

```sh
curl -fsSL https://tokspur.com/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

The [setup guide](https://tokspur.com/get-started/) covers checking the install and connecting a client.

## Add the model

```sh
tokspur pull
tokspur serve --speed-preset
```

`tokspur pull` downloads the pinned model from [`san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF`](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF), checks every file by SHA-256 and sets up local state with no extra `adopt`, `configure` or `pack build` step. See the [model guide](https://tokspur.com/docs/models/) for details.

If you already downloaded that repository, serve it directly:

```sh
tokspur serve /path/to/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF --speed-preset
```

Connect to `http://127.0.0.1:18081/v1` with model `tokspur` and the generated API key.

## Faster decoding with DFlash2

The optional [DFlash2 drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) speeds up code, `<think>` reasoning and multilingual output.

```sh
tokspur pull --dflash2
tokspur serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

For multilingual or CJK prompts with reasoning, add `--dflash2-vocab-gather cjk64k --dflash2-lookup hybrid --ple-ram-resident`.

## Qwen4-35B-A3B on Apple silicon

Choose the Qwen4 text target with `--model qwen4`. By default, Tokspur serves the three verified raw Q4_K shards (32.90 GB), even when a locally built planar pack is present. Select Planar Pack v3 with `serve --pack-v3` or supply its path with `--derived-pack PATH`. Tokspur derives the tokenizer and chat template and keeps its state in `.tokspur-qwen4-35b`.

```sh
tokspur --model qwen4 pull
tokspur --model qwen4 serve
```

For faster generation, download the [tokspur Qwen4 DFlash2 drafter](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2) and select it when starting the server:

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --drafter dflash2
```

With the Qwen4 DFlash2 drafter, Tokspur processes known prompt tokens in batches of up to eight. At the default 65,536-token context, Tokspur chooses the native worker budget from installed unified memory. Run `tokspur --model qwen4 doctor` to see the selected profile, or pass `serve --native-memory-gib N` to set a worker budget explicitly.

| Installed unified memory | Native worker budget | Q8 Tile64 verifier cache |
| --- | ---: | --- |
| 32 to under 36 GiB | 25 GiB | Off |
| 36 to under 48 GiB | 27 GiB | On |
| 48 to under 64 GiB | 36 GiB | On |
| 64 GiB and above | 48 GiB | On |

The four budgets were exercised on a 128 GiB M5 Max. Qualification on physical 32, 36, 48 and 64 GiB Macs is pending. An explicit budget of 26 GiB or less disables the additional verifier cache by default; override it with `--native-q8-tile64-cache off|on`. At the 25 and 27 GiB defaults, the shared-prefix and parked-conversation caches are each capped at 384 MiB, and the worker reserves a further 768 MiB when deciding whether to save a snapshot.

The Qwen4 DFlash2 drafter uses the full 248,320-token vocabulary by default and shares the target output projection. Explicit `--dflash2-vocab-slice` and `--dflash2-vocab-gather` options select smaller heads. The verifier checks up to seven proposals per round with batched FP32 projections. `tokspur --model qwen4 adopt --dflash2-dir PATH` also accepts the upstream [RadixArk DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Qwen's multi-token prediction head is available with `pull --mtp` and `serve --drafter mtp`. For direct decoding on edits that repeat the prompt, use `serve --prompt-lookup`. Each Qwen4 command takes the global `--model qwen4` option; an unqualified `tokspur serve` selects Flash-Next. To use an existing download, run `tokspur --model qwen4 serve /path/to/Qwen4-35B-A3B-GGUF`.

## Context and output

- The default context is 64K (65,536 tokens). Start the server with `--context-length 8192` (8K) or `--context-length 32768` (32K) to lower KV cache memory on tighter hosts, or `--context-length 131072` for 128K when additional memory headroom is available.
- The prompt, chat history and tool declarations share the context with the output. Set your client's context size to match the server.
- Output defaults to 8,192 tokens, including thinking. Set `max_tokens` or `max_completion_tokens` from 1 to 32,768. The server lowers the limit to fit the space left and refuses prompts that leave none.
- Thinking is on by default. Turn it off with `enable_thinking: false`, guide it with `reasoning_effort` (`low`, `medium`, `high` or `xhigh`), or cap it with `thinking_budget` from 0 to 32,768, where 0 turns it off.

The [API guide](https://tokspur.com/docs/api/) lists every request setting.

## Memory and parked chats

- With the MTP drafter, `--speed-preset` parks up to 4 GiB of conversation state in RAM once a chat reaches 2,048 tokens. To resume, resend the previous messages with the same sampling settings and the same `seed`, if you set one. `--parked-lanes-mib` changes the budget, and `--parked-lanes-mib 0` turns parking off.
- DFlash2 parking is experimental. It needs an explicit `--parked-lanes-mib`, `--shared-prefix-cache` and `--native-dflash2-defer-context off`.
- The worker maps the 85.9 GB Pack v3 read-only as Metal buffers of up to 4 GiB each. `--pack-v3` refuses to fall back to an older pack layout.
- With MTP or DFlash2 and the checkpoint broker off, the worker stops a request when macOS reports memory pressure. The client gets HTTP 503, or an error in the stream if it has started. Once pressure clears, the next request can use the same worker.

## Build from source

Install Xcode with the Metal toolchain, Git, Python 3.12 and Rust 1.99.1, then run these from the checkout root.

```sh
python3.12 scripts/bootstrap.py
.venv/bin/tokspur doctor
```

## Licences

[Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits and [model licences](MODEL_LICENCES.md) for the weights. Report vulnerabilities through the [Security page](https://github.com/san-digital/tokspur/security).
