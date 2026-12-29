# MOIRA Live Testing

An independent, local experiment comparing nine trading-agent variants. GitHub Pages displays verified **aggregate returns, risk metrics and weekly decisions**. A private Hugging Face Dataset stores released price/news files. No participant submission service or real broker integration is included.

- Dashboard: https://carolyn-jiang.github.io/MOIRA-Live-testing/
- Private data: https://huggingface.co/datasets/CarolynJiang/MOIRA-Live-testing
- Public feed contract: [docs/FEED.md](docs/FEED.md)
- Calendar and accounting: [docs/calendar-accounting.md](docs/calendar-accounting.md)
- Maintenance: [docs/maintenance.md](docs/maintenance.md)

## Models

| Agent | Current backbone | Learning regime |
|---|---|---|
| Codex | `gpt-6.1-sol` | General-purpose |
| FinMem | `gpt-6-luna` | Memory feedback |
| MOIRA | `gpt-6-luna` | Frozen policy |
| SPR-1 | `gpt-6-luna` | Scheduled Policy Revision |
| SPR-3 | `gpt-6-luna` | Scheduled Policy Revision |
| SPR-5 | `gpt-6-luna` | Scheduled Policy Revision |
| FP-5 (Frozen Policy) | `gpt-6-luna` | Frozen policy |
| SPR-5 Mini | `gpt-5.4-mini` | Scheduled Policy Revision |
| SPR-5 Nano | `gpt-5.4-nano` | Scheduled Policy Revision |

All time shows current backbones. Weekly views use the configuration for the selected New York week. The six original specialist agents used `gpt-4.1-mini` through Week 8 and use `gpt-6-luna` from Week 9. SPR-5 Mini and SPR-5 Nano join in Week 9 with independent memories. Shared news summarization is separate from agent inference.

## Evaluation

Decisions enter at the next valuation and settle one valuation later. Intraday releases update cumulative returns and weekly decisions. The 16:00 New York close updates daily leaderboard metrics. Compare beta with fallback, unrestricted beta and equal dollar exposure at 0, 1, 4, 8 or 15 bp per side.

FP-5 Week 1 was run several times. The dashboard shows the run whose return was closest to SPR-5, followed by the recorded returns from Week 2 onward. `docs/app.js` applies this Week 1 path when the page loads. `docs/state.json` keeps the previously published Week 1 run, so its FP-5 values differ from the dashboard.

## Local checks

Run `npm test` with Node.js 24. Preview with `python3 -m http.server --directory docs 8000`. The public feed contains aggregates only. Historical model IDs remain stable for compatibility with prior publications.

The live deployment uses a separate private scheduler. The Python modules here include historical experiment tools. Use the table above for the current deployment configuration.

## Local setup

Use Python 3.11 and Node.js 20 or newer. There are no frontend package dependencies or build step.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The native Moira/FinMem implementation is a **separate Git checkout**. Its actual source repository and exact revision are recorded in [native-framework.lock.json](native-framework.lock.json). Do not substitute a different framework version merely because its API looks similar.

```sh
git clone https://github.com/Carolyn-Jiang/pair-trading-fix.git ../pair-trading-fix
git -C ../pair-trading-fix checkout --detach c856a3cf5102284d8e84cffdc72d527356b1e9be
export PAIR_TRADING_FIX_ROOT="$(cd ../pair-trading-fix && pwd)"
.venv/bin/python scripts/verify_native.py --framework-dir "$PAIR_TRADING_FIX_ROOT"
```

The verifier makes no network or model request. Native imports require the exact clean commit and matching hashes for 44 source/configuration files. Native code is not copied into the public data feed. The framework repository's license and notices continue to apply.

Store the runtime directory and credentials **outside this repository**, for example in an adjacent private directory with owner-only permissions. Supported bootstrap rejects an in-repository runtime directory. `config.json` in that private directory records absolute local paths to the framework, retained seed material and key file. Configure `OPENAI_API_KEY` only in the local private key file; authenticate GitHub/Hugging Face locally. Never put API credentials in `docs/`, Git history, a browser request, a dataset file or the chat.

Native live calls also require the organizer's local action adapter. The private configuration must supply `finmem_action_adapter` with its absolute `path` and verified `sha256`. The adapter must remain inside the private runtime and outside this public repository. Missing or mismatched files fail closed; its implementation and operational settings are not part of the public dashboard.

The first real call to the tokenizer may need its `cl100k_base` vocabulary. Supply an already populated `TIKTOKEN_CACHE_DIR` in offline environments. Tests inject counting stubs where appropriate; production summary validation uses the actual `cl100k_base` encoder.
