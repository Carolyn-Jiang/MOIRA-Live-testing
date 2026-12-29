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

## Research code

Use [protocol](protocol/README.md) for the nine-agent experiment. Run the offline checks from that directory with Python 3.11 or later and its own requirements file.

[Pair selection memory](protocol/pair_selection.py) keeps each SPR agent's reviews separate from reflection retrieval. [Decision and revision logic](protocol/agents.py) supplies selection history at pair review and uses independent training copies. No private records are included.

The deployed scheduler runs separately. The earlier native tools under `live_testing/` are for historical compatibility only. Their registry and setup do not configure the dashboard or the current research package.
