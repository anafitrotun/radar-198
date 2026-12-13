# radar-198

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/anafitrotun/radar-198/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/anafitrotun/radar-198/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Token Radar v5 — WF median x0.96, odds Brier 0.180 / AUC 0.804 (pooled 10-fold held-out on all 758), 758 accounting on the cover. It ranks 198 pre-token protocols by expected launch value (raw launch value x fitted P(token)), with costed farm verdicts and net-per-hour for all 198 rows, bootstrap rank ranges, and a static offline dashboard with board, protocol detail, model, accounting and live-token views.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input../kit/input/snapshot.json
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=1svm76e0&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
