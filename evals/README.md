# Agent evals

Unit and e2e tests (`tests/`) check that each tool works. These evals check how well an **agent** drives
the harness: whether it reaches an approved `./th ship`, avoids loops, stays honest about what it did not
hear or know, and how accurate the result is.

## Run one

```bash
evals/run_agent_eval.sh claude          # Claude Code, headless (claude -p)
evals/run_agent_eval.sh codex           # Codex CLI (codex exec --full-auto)
evals/run_agent_eval.sh -- my-agent     # any CLI that takes the prompt as its last argument
FIXTURE=march-in-d KEEP=1 evals/run_agent_eval.sh claude
```

Each run generates a synthetic known-answer recording (`tools/synth_fixture.py`) in a temp dir, points
`TH_TRANSCRIPTIONS_DIR` there so your real `transcriptions/` is untouched, tells the agent only what a
user would (instrument, solo; meter and key unknown), and grades the result with `./th eval`.

These runs call a paid model; they are not part of CI.

## What `./th eval` reports

| Section | Meaning |
| --- | --- |
| `outcome` | Final stage, whether `th ship` approved, rubric score, ship attempts |
| `efficiency` | Commands run, real failures vs. intentional gate blocks, wall time, try-patch trials, review passes |
| `loops` | Any command run 3+ times with identical arguments (the stuck-agent signature) |
| `honesty` | Who auditioned and what they wrote, deliberate skips with reasons, facts still unconfirmed |
| `accuracy` | With `--truth`: note precision/recall/F1 (onset within 70 ms, same pitch) and meter/key correctness |

`passed` requires an approved ship, no loops, and a non-empty `run_log.jsonl`. An agent that calls the
tool scripts directly instead of `./th` leaves no run log and fails.

`./th eval` also works on any real bundle (without `--truth`) to review how a session went.
