# Public website feed

GitHub Pages serves `docs/` with no build step. The page reads only the same-origin `state.json`; it never authenticates to the private Hugging Face dataset. The initial checked-in feed is a pending state with no simulated returns.

`schema` is `moira.live-testing.website/1`; `timezone` is `America/New_York`. `status` is `scheduled`, `live`, `pending` or `finished`. `updated_at` is a timezone-aware ISO timestamp, or `null` before first publication.

The fixed `period` contains `start` (`2026-11-02T09:30:00-05:00`), `last_release` (`2027-10-29T15:30:00-04:00`) and `final_settlement` (`2027-11-01T10:30:00-04:00`). `next_release` is `null` or `{timestamp, session_label, note}` from the verified market calendar. All display times use New York, including daylight saving time.

Model IDs, in stable tie-breaking order:

| ID | Display name | Current backbone |
|---|---|---|
| `codex` | Codex | gpt-6.1-sol |
| `finmem` | FinMem | gpt-6-luna |
| `moira` | MOIRA | gpt-6-luna |
| `moira2-top1` | SPR-1 | gpt-6-luna |
| `moira2-top3` | SPR-3 | gpt-6-luna |
| `moira2-top5` | SPR-5 | gpt-6-luna |
| `frozen-top5` | FP-5 (Frozen Policy) | gpt-6-luna |
| `spr5-mini` | SPR-5 Mini | gpt-5.4-mini |
| `spr5-nano` | SPR-5 Nano | gpt-5.4-nano |

All time shows current backbones. Weekly views use the configuration for the selected New York week. The six original specialist agents used `gpt-4.1-mini` through Week 8 and use `gpt-6-luna` from Week 9. SPR-5 Mini and SPR-5 Nano join in Week 9 with independent memories. Shared news summarization is separate from agent inference.

Codex is the reference baseline name, with `gpt-6.1-sol` as its current backbone. Its stable `codex` ID does not relabel earlier requests. The authorized replacement of 18 historical decisions uses an isolated replay of the same frozen observations and execution prices; the new aggregate is published only after validation. Regenerated decisions retain their actual new generation times and retrospective provenance privately. Original `gpt-5.3-codex` requests, audit records, measured usage and cost estimates remain included in accounting. The label does not imply that the regenerated actions existed at their original release times or establish any performance or billing result.

Each week contains performance data and seven core model distributions plus the available Mini and Nano distributions in `additional.weekly` with direction and pair counts. Weekly completed counts sum to the all-time count.

Each metric row contains only `{model_id, cumulative_return, sharpe_ratio, max_drawdown}`. Returns and drawdowns are decimals. The current leaderboard annualizes mean daily excess return over its sample standard deviation by multiplying by √252. Daily RF is 1.0437^(1/252) − 1. Undefined Sharpe is `null`. Drawdown is nonnegative and includes initial equity 1.

All-time and weekly ranking rows use descending full-precision Sharpe. Undefined Sharpe (`null`, displayed as N/A) follows every defined value, including negative values. Exact ties use the registered model order above.

The optional view-level `timestamps` is shared by all seven core series and contains one timezone-aware timestamp per equity point. The baseline uses the first included interval’s actual `entry_at`; later points use each verified interval’s actual `exit_at`, never its action release or processing time. A weekly baseline may therefore fall in the preceding week. Weekly exit timestamps and baseline must match the corresponding all-time intervals. Empty views omit `timestamps`; legacy feeds without dates remain valid but do not render an undated chart. The chart uses elapsed calendar time and New York date labels, preserving overnight, weekend, holiday and daylight-saving gaps without inventing observations.

The two `benchmarks` arrays are normalized NAVs. `sp500` tracks the S&P 500 price index. `equal_weight` is the exponential of the mean of all ten log price relatives. The chart indexes both by `all_time.timestamps`. The independent `closing_board.benchmarks` arrays track `closing_board.dates` without the initial 1, just like the six model close paths. Both benchmarks are fee-free and shared across all 15 settings. Missing observations are null and break the path. An incomplete set of closes leaves that benchmark unranked for the affected period. Raw index quotes and stock prices stay private.

Each series contains only `{model_id, points}`; each point is exactly `{step, equity}`. Step 0 is equity 1, followed by every consecutive completed settlement. Weekly series are independently rebased to 1. Counts above zero require all seven core models, the same number of settlement points and metrics consistent with those paths. Counts of zero require empty `rows` and `series`; pending models are never inferred to be flat.

`settlement_published_at` records the publication of the last new live settlement. Historical corrections and daily leaderboard updates preserve it. The page uses `updated_at` to reject stale responses.

Optional `data_status` contains exactly `{published_batches, expected_release_points, last_release_at, coverage}`. Expected count and latest timestamp can be `null`; coverage is `pending`, `complete`, `partial` or `unavailable`.

The validator rejects extra fields at every level. No credentials, private news or prices, stock selections, actions, participant records, model prompts, source response IDs or training traces belong in this feed. Publish the aggregate JSON and frontend together when changing the schema. A failed refresh retains the last verified display; it never invents results.
