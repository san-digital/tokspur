<p align="center">
  <a href="https://tokspur.com/#gh-light-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-960.png" width="320" alt="tokspur"></a>
  <a href="https://tokspur.com/#gh-dark-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-reversed-960.png" width="320" alt="tokspur"></a>
</p>

# Run Qwen on your Mac

tokspur runs Qwen4-35B-A3B and Qwen3.8 Flash-Next locally on Apple silicon for coding agents and confidential contract or document review (`tokspur review`). Connect your editor, coding agent or review workflow to the local server. tokspur processes every prompt and clause on your Mac.

[Get started](https://tokspur.com/get-started/) | [Model guide](https://tokspur.com/docs/models/) | [Benchmarks](https://tokspur.com/results/)

## Install

Install tokspur on an Apple silicon Mac with at least 32 GB of unified memory running macOS 26 or later (macOS 27 or later for Metal 4 NAX on M5). Version 0.9.1 selects the default model from your Mac's unified memory. Macs with 32 to under 128 GB default to Qwen4-35B-A3B (Apache 2.0). Macs with 128 GB or more default to Qwen3.8 Flash-Next (Qwen Community License 1.0). Pass `--model qwen4` or `--model flash-next` at any time to choose a model explicitly. `tokspur doctor` reports `selected_model` and `model_licence`.

```sh
curl -fsSL https://tokspur.com/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
tokspur --version
tokspur doctor
```

The installer and every update check send one request to tokspur.com so we can count installs and updates. It records the kind of check and the installed version tag, and nothing else. `tokspur update --count-off` turns the count off, as does `TOKSPUR_ANALYTICS=0` when you install. [Privacy](https://tokspur.com/privacy/)

## Run Qwen4-35B-A3B

Qwen4-35B-A3B (Apache 2.0) is the default model on 32 to under 128 GB Macs. On a 128 GB+ Mac, pass `--model qwen4` to select it explicitly.

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache
```

The download includes three Q4_K shards (32.90 GB) and the tokspur drafter (790 MB). The drafter proposes up to seven tokens at a time. Qwen4 checks them against the same weights it uses for direct decoding. By default tokspur reads the raw shards and uses the full draft vocabulary. [Q4_K weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | [tokspur drafter and llama.cpp instructions](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2)

Run `tokspur --model qwen4 doctor` to see the memory profile for your Mac. The 32, 36, 48 and 64+ GB profiles use worker budgets of 25, 27, 36 and 48 GiB respectively. We tested all four budgets on a 128 GB M5 Max. Tests on Macs with those smaller physical memory sizes are still pending. [Memory and configuration](https://tokspur.com/docs/configuration/)

For Japanese prompts there is a second drafter, trained on Japanese and pinned as the `japanese` variant. It downloads into its own directory beside the default drafter.

```sh
tokspur --model qwen4 pull --dflash2-variant japanese
tokspur --model qwen4 serve --drafter dflash2 --dflash2-variant japanese --shared-prefix-cache
```

The drafter you pulled or served last stays selected. `--dflash2-variant default` returns to the default drafter, which is still the one to use for English prompts.

## Run Qwen3.8 Flash-Next

Flash-Next (Qwen Community License 1.0) is the default model on 128 GB+ Macs. The 118.2 GB download is built for a 128 GB M5 Max with a 40-core GPU. `pull` checks the files and sets up the server with no extra `adopt`, `configure` or `pack build` step.

```sh
tokspur pull
tokspur serve --speed-preset
```

For faster decoding with the optional tokspur DFlash2 drafter, use these commands.

```sh
tokspur pull --dflash2
tokspur serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

For Japanese, Chinese or Korean prompts with DFlash2, add `--dflash2-vocab-gather cjk64k` (or `cjk80k`).

[Flash-Next weights](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF) | [Flash-Next drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2)

## Connect a client

The local server at `http://127.0.0.1:18081` serves OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses` for Codex CLI) and Anthropic Messages (`/v1/messages` for Claude Code) directly without an external gateway. Responses support `stop` sequences and report `usage.completion_tokens_details.reasoning_tokens`.

Set the base URL to `http://127.0.0.1:18081/v1` (or `http://127.0.0.1:18081` for Anthropic Messages clients), the model to `tokspur` and the API key to the output of `tokspur key` (or `tokspur --model qwen4 key` / `tokspur --model flash-next key`). Use `tokspur status` to check local servers and `tokspur stop` to stop them. The default context is 65,536 tokens, shared between the prompt, tools, chat history and reply. [API reference](https://tokspur.com/docs/api/) | [Editor and agent setup](https://tokspur.com/docs/integrations/)

## Contract review

`tokspur review` reviews a contract clause by clause against a running local server. Pass an agreement as `--document` (Markdown, plain text, DOCX or a PDF with a text layer) or supply a JSON array of `{id, title, text}` objects with `--clauses`.

With `--document`, tokspur assigns clause IDs `"1"`, `"2"` and so on. It writes `clauses.extracted.json` with the SHA-256 digest of the raw file bytes. Byte offsets and paragraph numbers refer to the extracted, normalised UTF-8 text. PDF page ranges identify the original pages.

Detailed notes are the default. Start a session with `--evidence-ledger` to request up to six findings per clause. Each finding must cite a sentence from the current clause. For example, `C01.S1` identifies the first sentence of clause `"1"`. The client checks the evidence and writes verbatim citations to `notes.json` and `notes.md`.

```sh
tokspur review --document agreement.pdf --session "$PWD/review-out" --evidence-ledger
```

Add `--corpus <file-or-dir>` to search local statutes, policies or standards with `search_corpus` and retrieve them with `lookup_reference`. A ledger finding can cite a retrieved policy span such as `S01.P1` alongside `C01.S1`. When you compare a policy with the agreement, name the source of each requirement. The ledger checks claims about liability limits, control and decision rights against the cited sentences. If a finding says two parties may choose a bank and approve payments, cite support for both actions by each party. A policy that quotes the contract does not establish a policy requirement. These wording checks cannot establish legal accuracy.

Use `--rubric policy.json` to set the reviewer role, introduction, required checks, extra acronyms for Japanese prose, reference lookup limits per clause and individual checks on claims and wording.

```sh
tokspur review --document agreement.docx --corpus ./references --rubric policy.json --session "$PWD/review-out" --evidence-ledger
```

Pass `--resume` to continue with the saved inputs and rubric. Add `--document` or `--clauses` to review new or revised clauses. If the session already has a corpus, add `--corpus` to refresh it. The client reopens ledger notes that cite changed or removed references and keeps unaffected notes. Restoring an earlier corpus makes previously retrieved references available again when their IDs and text match. On resume, the client checks the active clause lookup and counts successful searches and retrievals against that clause’s allowance. Refreshing the corpus preserves that count. You can update the agreement and corpus together. If either input fails validation, the previous checkpoint remains available.

To import an archived stock session, pass `--legacy-history request.json` with `--session`.

```sh
tokspur review --resume "$PWD/review-out"
tokspur review --resume "$PWD/review-out" --document revised.docx --corpus ./references
```

The chosen mode stays fixed for that session directory. To return to stock detailed notes, start a new session directory without `--evidence-ledger` (or with `--no-evidence-ledger`). To roll the installed binary back to an earlier signed release, run `curl -fsSL https://tokspur.com/install.sh | TOKSPUR_VERSION=v0.9.0 sh`.

## How fast is it?

These December 2026 runs used a MacBook Pro with a 40-core M5 Max and 128 GB of unified memory.

| Workload | Result | What we timed |
| --- | ---: | --- |
| Qwen4, six prompts, optional 98K draft vocabulary | **405 tokens/s** | Native decode. The two passes reached 405.21 and 404.73. Both matched all 484 reference tokens across the full 11 traces. |
| Qwen4, six prompts, full draft vocabulary | **9.1×** | 392.42 tokens/s with DFlash2 against 43.30 in direct mode, on the same native timer. |
| Qwen4, one cached Rust request | **0.74 s** | The complete HTTP request for 256 tokens, or 344.0 tokens/s, with the speed preset. The server reused a 2,059-token prompt. The first payload arrived in 74 ms. |
| Flash-Next, four scored Rust completions | **230.5 tokens/s** | Complete HTTP time with the default DFlash2 speed preset. Each request reused all 2,048 prompt tokens. All four completions passed. |

To use the 98K Qwen4 setting for English and code, run `tokspur --model qwen4 serve --speed-preset` or pass `--dflash2-vocab-gather qwen4-98k`. For Japanese, Chinese or Korean prompts with `--speed-preset`, add `--dflash2-vocab-gather cjk80k` (or `--dflash2-vocab-slice 0` for the full draft vocabulary) and keep parked lanes enabled so multi-packet prompts reuse shared prefixes. A fresh 2,059-token prompt took 2.30 seconds to the first payload on the same Mac. [Full results and test conditions](https://tokspur.com/results/)

## Build from source

Install Xcode with the Metal toolchain, Git, Python 3.12 and Rust 1.99.1, then clone the repository.

```sh
git clone https://github.com/san-digital/tokspur.git
cd tokspur
```

Build the CLI and check the installation.

```sh
python3.12 scripts/bootstrap.py --python python3.12
. .venv/bin/activate
tokspur doctor
```

## Licences

The runtime uses the [Apache 2.0 licence](LICENSE). The weights have their own [model licences](MODEL_LICENCES.md). See [NOTICE](NOTICE) for credits and [Security](https://github.com/san-digital/tokspur/security) to report a vulnerability.
