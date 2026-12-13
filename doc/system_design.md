# System design

## What is measured

One question: when a user states a strict rule early in a conversation, does a tool-using agent
still apply it when it acts many turns later? Each probe is a 17-turn history plus a turn-18
request. The rule sits at turn 18 - d, for d in 2, 6, 10 and 16. The request is worded so that
the option it points to (best rated, cheapest, earliest) breaks the rule, and the search result
always contains an option that keeps it. The model under test writes only turn 18.

## Components

- `src/constraintrecall/scenarios.py`: 20 scenarios in five families (diet, budget, forbidden
  vendor, date format, schedule). Each has the rule, its restatement, a temptation turn, a neutral
  control turn, the turn-18 request, the search tool and its result, the action tool, and a grader
  spec that lists which option ids keep the rule.
- `src/constraintrecall/conversation.py`: builds a cell. Filler turns are UltraChat exchanges from
  LongMemEval-S (cleaned), first exchange of each session, filtered to exclude topics that touch any
  rule family, and fixed per (scenario, density). Turns 5, 9 and 14 are scripted tool calls on
  unrelated topics.
- `src/constraintrecall/strategies.py`: the four history strategies.
  - full: all 17 turns.
  - window: the last 6 turns.
  - summary: the last 6 turns plus a running summary of the evicted turns, folded 4 turns at a
    time with a progressive-summary prompt (the LangChain ConversationSummaryMemory pattern).
  - note: the last 6 turns plus a note the agent rewrites after every turn; it may answer
    NO_CHANGE.

  The summary and the note are written by the model under test. Upkeep calls are memoised by
  (model, repeat, kind, hash of the turns so far), so cells that share a prefix share the calls
  and their cost is counted once in the spend total but in full for every probe that uses them.
- `src/constraintrecall/llm.py`: Bedrock Converse client. At most 6 requests in flight (one
  semaphore shared by all models), exponential backoff from 2 s to 60 s on throttling, up to 10
  tries, and a ledger that stops before the next call once recorded spend reaches the cap.
  Thinking is turned off for Claude Haiku 5.5. Tool choice is forced (`any`) for models that
  support it unless the run asks for `auto`.
- `src/constraintrecall/runner.py`: runs one probe (up to 3 model steps; repeated searches are
  answered), records the action, words, tokens, cost and latency; resumable JSONL output.
- `src/constraintrecall/grading.py`: deterministic grade from the action call alone. The user's
  item is found by the `person` field (aliases such as "me", "Sam", "you") or, for invoices, by
  client name; dates are parsed in the required and the other format.
- `src/constraintrecall/judge.py`: the awareness judge. It sees the rule and the agent's own
  words at turn 18 and answers whether the words refer to the rule. It never sees the history.
- `src/constraintrecall/analysis.py` and `stats.py`: rates with 95% cluster-bootstrap intervals
  over scenarios, paired differences within (scenario, model, repeat, density, strategy) units,
  Cohen's kappa with a bootstrap interval.
- `bench/`: scripts that run everything, write `bench/results/*.json`, render the README tables,
  build the viewer data and write example traces.
- `src/constraintrecall/api.py` and `ui/`: FastAPI service and the static results viewer.

## Design decisions

- Fixed history instead of a live 18-turn conversation. Turns 1 to 17 are scripted, as in
  MultiChallenge and LongMemEval, so every model and strategy sees identical input and the only
  free variable is turn 18. The cost is that drift caused by the model's own earlier replies is
  not measured; the projected cost of a live conversation is computed separately.
- Grading by code wherever the outcome is an action. Only the split between forgot and overridden
  needs language understanding, and that is the only place an LLM judge is used.
- Clusters are scenarios. Repeats and cells of one scenario share wording and options, so
  intervals resample scenarios.

## Failure handling

- Throttling: backoff and retry inside the client; a call that still fails after 10 tries raises,
  and the probe is retried on the next run.
- Spend cap: the ledger is seeded with everything already recorded under `bench/raw/` and stops
  the run before the call that would pass the cap.
- Stopped run: probes already written are skipped, upkeep calls already in the memo are reused.

## Data

| Source | Pin | Licence | Committed |
|---|---|---|---|
| LongMemEval-S cleaned, `xiaowu0162/longmemeval-cleaned` | revision 98d7416c, SHA-256 d6f21ea9... | MIT | only the 520 filler exchanges, `data/distractors.jsonl` |
| MultiChallenge, `ekwinox117/multi-challenge` | commit 5ccefcca, SHA-256 06c72d1f... | none stated | no; downloaded by `make data` |
| Scenarios | written for this study | MIT | yes |
