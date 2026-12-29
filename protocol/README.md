# Agent learning regimes in live pair trading

This research package isolates the current decision, memory, policy revision and scoring logic. Python 3.11 or newer with IANA time zone data is required.

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
```

Tests use synthetic prices, deterministic model outputs and synthetic vectors. No network or account is needed for the tests after dependency installation.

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

## Inputs and execution

See test_protocol.py for a complete synthetic example. Call agents.configure with time-indexed prices, news by ticker, company descriptions, and two application-supplied functions. Use ISO timestamps with New York offsets, positive prices and at least 20 observations before the first decision. Keep one configuration per process.

* infer(agent, tag, prompt, payload, fields) returns a dictionary satisfying the field schemas. Resolve the agent ID through agents.BACKBONES. The Codex adapter uses a portable structured call.
* embed(agent, tag, texts) returns one vector per text in order. Use text-embedding-3-large for the experiment.
* Call agents.mature at the second market node after each action, then retrieval.feedback and append the settled row to that agent's bank. Pass the updated bank to agents.decision. Retain separate ordered action streams, rule archives, pair selection histories and FinMem layers. Initialize each SPR agent as shown below. Only pass information available by the current node.
* For SPR, use review_rules on the prior decision log and per-agent zero and four bp CR scores, then train_one with the corresponding checkpoint and matching review. Each candidate competes with the retained policy. The calendar uses New York time.
* evaluation.evaluate accepts a predecessor and consecutive decisions. The last two supply execution prices for earlier actions. For daily metrics use complete trading sessions. Returns are fractions. The three sizing modes are absolute beta, beta with fallback and equal dollar. Fees apply to charged sides.

Production feeds, model-provider clients, account configuration, checkpoint contents, task scheduling and website deployment are external to this package. All identifiers in the synthetic fixtures are examples.

## Pair selection memory

Initialize once per SPR checkpoint, including separate instances for Mini and Nano. The cutoff precedes the first included decision. Use the same ordered pair convention throughout.

```python
from pair_selection import new_memory, snapshot

checkpoint["selection_memory"] = new_memory(model, cutoff)
# Pass selection=checkpoint["selection_memory"] to agents.decision.
# Append the returned action to checkpoint["actions"] before reporting.
episodes = snapshot(checkpoint["selection_memory"], model,
                    checkpoint["actions"], checkpoint["memory"], as_of)
```

Each explicit review starts an episode, including decisions to retain the incumbent. The episode stores the trigger, incumbent, ranking, assessment, selected pair and rationale. A review can choose the incumbent if it ranks in the five candidates. The agent makes its final decision with the selected pair at the same release.

The application persists the JSON-compatible selection object with its private checkpoint. The action history and settled reflections remain separate. The summary joins outcomes by release time and uses only exits available by the cutoff. During policy revision every candidate receives a fresh copy ending before the trial. The synthetic tests exercise owner isolation, review triggers, delayed feedback and the 15 evaluation settings.
