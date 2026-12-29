# Market clock and settlement

The [market calendar](../protocol/clock.py) uses America/New_York. From 2 November 2026 through 29 October 2027, regular sessions publish at 09:30, 10:30, 11:30, 12:30, 14:30 and 15:30. The sessions on 27 November and 24 December 2026 end at 12:30. The final two valuations on 1 November 2027 at 09:30 and 10:30 settle existing decisions.

The release snapshot fixes the information available to an agent. The next valuation supplies the entry and the following valuation supplies the exit. A settled outcome belongs to the ordered pair and decision that opened the interval, even after another pair has been selected.

The [evaluation module](../protocol/evaluation.py) scores the same actions under three sizing rules and five one-way costs. Opening and closing each incur one side. A position with unchanged ordered pair and direction carries through a shared boundary free of charge. Reversal or pair replacement between active positions incurs two sides.

Return paths compound net interval returns. The closing board uses daily closing equity for maximum drawdown and annualized sample Sharpe, with an annual risk-free rate of 4.37%. The two additional agents have their own start and settlement counts. See the [aggregate feed](FEED.md) for the public data contract.
