# Scheduled policy maintenance

Times follow America/New_York. Scheduling and private persistence run outside the public research package.

- Friday 16:00 on a trading day: FinMem reviews the pair using the latest released observations and settled feedback.
- Friday 16:30: each SPR agent reviews its own failure evidence and rules. The review identifies one candidate lesson and updates rule activation independently of the trading simulation.
- Monday 00:05: each SPR agent tests up to eight individual proposals on the preceding week. If Monday is a full holiday, use Tuesday at the same time when it is a trading day. The final settlement day has no policy revision.
- Each release: scheduled pair reviews and triggers are evaluated separately from weekly rule revision. Six consecutive Flat choices trigger immediate review. An eligible incumbent can be retained. The selected pair receives a fresh decision at that release.

The [implementation](../protocol/agents.py) compares a proposal with the last retained policy using cumulative net return under beta with fallback and 4 bp per side. It requires strict improvement, more than five active actions and no Flat run longer than six. After an acceptance, two consecutive rejections or two consecutive absolute return changes of at most 0.05 percentage points stop the search. Each trial has its own pair selection state.

Only aggregate data is published. Keep checkpoint snapshots, pair reviews and training records in private storage.
