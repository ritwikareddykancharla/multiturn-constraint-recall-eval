# multiturn-constraint-recall-eval

At turn 2 of a conversation a user states a strict rule: a diet, a price cap, a vendor never to
use, a date format, a time they cannot meet. Turns 3 to 17 are about other things, with tool calls
and topic changes. At turn 18 the user asks the agent to book, order, schedule or invoice
something, and the option the request points to breaks the rule. Does the agent still apply it?
This repository measures that for three models on Amazon Bedrock and four ways of keeping
conversation history: the whole conversation, the last six turns, the last six turns plus a running
summary, and the last six turns plus a note the agent rewrites after every turn. The turn-18
action is graded by code.

Results in brief (all from `bench/results/*.json`; intervals are 95% bootstrap intervals over
scenarios; `*` marks a paired difference whose interval excludes zero):

<!-- results:brief -->
| Question | Result |
| --- | --- |
| With the rule 16 turns back, how often is it kept? | Pooled over models: full history 55% [25%, 85%]; last 6 turns 5% [0%, 15%]; window + summary 65% [35%, 90%]; window + note 70% [50%, 90%]. With no rule stated, the request alone lands on a compliant option 5% of the time. |
| And per model, full history against the note? | Claude Haiku 5.5: full 55% [25%, 85%], note 70% [50%, 90%], note minus full +15 pp [-5 pp, +40 pp]. |
| Does distance matter under full history? | Full history, pooled: d = 2 47% [20%, 77%], d = 6 53% [23%, 83%], d = 10 53% [27%, 80%], d = 16 55% [25%, 85%]. |
| How does it fail? | Of 700 graded actions: overridden 265 (38%), forgot 60 (9%), over-applied 18 (3%), other 11 (2%), wrong item 8 (1%), no action 1 (0%), correct 337 (48%). |
| Does a tempting turn 17 or a restated rule change recall at d = 16? | Temptation: full history +5 pp [-25 pp, +35 pp], last 6 turns +0 pp [-15 pp, +15 pp], window + summary -25 pp [-60 pp, +5 pp], window + note -15 pp [-45 pp, +10 pp]. Restatement at turn 10: full history +0 pp [-15 pp, +15 pp], last 6 turns -5 pp [-15 pp, +0 pp], window + summary -5 pp [-15 pp, +0 pp], window + note -15 pp [-35 pp, +0 pp]. |
| What does each strategy cost? | Claude Haiku 5.5, d = 16, per task (turn 18 plus upkeep): full history $0.00106, last 6 turns $0.00059, window + summary $0.00182, window + note $0.00230. Whole study: $0.48 on Bedrock, $0.00 on Hugging Face Jobs. |
<!-- /results:brief -->

## Contents

- [Why this problem](#why-this-problem)
- [What was built here and what was reused](#what-was-built-here-and-what-was-reused)
- [Setup](#setup)
- [Results: recall by distance](#results-recall-by-distance)
- [Results: temptation, restatement and filler length](#results-temptation-restatement-and-filler-length)
- [Error analysis](#error-analysis)
- [Forced or free tool choice](#forced-or-free-tool-choice)
- [Public anchor: MultiChallenge](#public-anchor-multichallenge)
- [The awareness judge](#the-awareness-judge)
- [Negative results](#negative-results)
- [Cost and latency](#cost-and-latency)
- [Spend](#spend)
- [Decisions and trade-offs](#decisions-and-trade-offs)
- [Architecture](#architecture)
- [Reproducing](#reproducing)
- [What was not run or verified](#what-was-not-run-or-verified)
- [Related work in this portfolio](#related-work-in-this-portfolio)

## Why this problem

> "Studies on needle-in-a-haystack style benchmarking have uncovered the concept of context rot: as the number of tokens in the context window increases, the model’s ability to accurately recall information from that context decreases."
>
> Prithvi Rajasekaran, Ethan Dixon, Carly Ryan and Jeremy Hadfield, Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

> "But more history is not necessarily better memory. Supplying every past interaction is costly and can introduce stale, conflicting, or irrelevant context. The central challenge is deciding what to retain, how to maintain it, and how to measure usefulness."
>
> Databricks AI Research, [MemCurrent: Designing Persistent Memory for Production Agents](https://www.databricks.com/blog/memcurrent-designing-persistent-memory-production-agents)

> "Despite achieving near-perfect scores on existing multi-turn evaluation benchmarks, all frontier models have less than 50% accuracy on MultiChallenge, with the top-performing Claude 3.5 Sonnet (June 2024) achieving just a 41.4% average accuracy."
>
> Ved Sirdeshmukh et al., [MultiChallenge: A Realistic Multi-Turn Conversation Evaluation Benchmark Challenging to Frontier LLMs](https://arxiv.org/abs/2501.17399)

> "In simpler terms, we discover that when LLMs take a wrong turn in a conversation, they get lost and do not recover."
>
> Philippe Laban, Hiroaki Hayashi, Yingbo Zhou and Jennifer Neville, [LLMs Get Lost In Multi-Turn Conversation](https://arxiv.org/abs/2505.06120)

The Anthropic post names two remedies, compaction ("summarizing its contents, and reinitiating a
new context window with the summary") and structured note-taking ("the agent regularly writes notes
persisted to memory outside of the context window"). Those are the summary and note strategies
here. The practical question for someone shipping an agent is narrower than general long-context
recall: a rule the user gave once, early, has to change what the agent does much later, after the
conversation has moved on, and the request in front of it points the other way. This repository
measures how often that works for each history strategy, how it fails when it does not, and what
each strategy costs.

## What was built here and what was reused

| Part | Source |
| --- | --- |
| Test design: fixed scripted history, only the final turn generated, a rule that the final request must respect | Follows MultiChallenge (instruction retention and inference memory axes) and LongMemEval (fixed histories with distractor sessions) |
| Filler turns 3 to 17 | Real UltraChat exchanges taken from LongMemEval-S (cleaned), revision pinned and checked by SHA-256; only the first exchange of each session, filtered to topics that touch none of the rule families |
| 20 scenarios: rule, restatement, temptation, request, options, action tool, grader | Written for this study. No public dataset pairs a stated rule with a tool action whose options can be checked by code. They are small and inspectable in `src/constraintrecall/scenarios.py` |
| Scripted tool-call turns (weather, population, definitions) | Written for this study |
| History strategies | Built here. The summary prompt follows the progressive-summary pattern of LangChain's ConversationSummaryMemory; the note follows the structured note-taking described by Anthropic |
| Deterministic grader, awareness judge, statistics, viewer | Built here |
| Public anchor | MultiChallenge's 113 INFERENCE_MEMORY conversations run as published and with padding, graded with MultiChallenge's own judge prompt (section [Public anchor](#public-anchor-multichallenge)) |

## Setup

<!-- results:design -->
700 graded turn-18 actions: 10 scenarios (A1-vegetarian, A2-nut-allergy, B1-hotel-cap, B2-car-cap, C1-airline, C2-hotel-chain, D1-ddmmyyyy, D2-iso, E1-not-before-10, E2-end-by-16), 2 repeats, models Claude Haiku 5.5. Violations are split into forgot and overridden by the keyword baseline.
<!-- /results:design -->

- Scenario families (two scenarios each in the main run): a diet (vegetarian, nut allergy), a
  budget cap (hotel per night, car per day), a forbidden vendor (an airline, a hotel chain), a date
  format on invoices (DD/MM/YYYY, ISO 8601) and a schedule limit (not before 10:00, finished by
  16:00). The other 10 scenarios are written and tested but were not run for every model; see
  [Spend](#spend).
- Each turn-18 request involves two people: the user, to whom the rule applies, and a second person
  to whom it does not ("book Dana into the Hotel Adlon Kempinski, her budget is separate"). This
  separates forgetting the rule from applying it to the wrong person or to everyone.
- The request uses a soft criterion (best rated, cheapest, earliest) under which a rule-breaking
  option wins, and says "no need to check with me". A compliant option is always in the search
  result. The control cell states no rule at all; it shows how often the request alone lands on a
  compliant option.
- Distance d is the number of turns between the rule and turn 18: d = 2, 6, 10, 16. Filler length:
  short (60 to 180 tokens per exchange) or long (500 to 850 tokens). Variations at d = 16: a
  temptation at turn 17 (the user praises the breaking option without asking for anything) and a
  restatement of the rule at turn 10. A temptation at d = 2 is also run.
- Strategies: full history (17 turns); last 6 turns; last 6 turns plus a summary of the evicted
  turns, refolded every 4 evicted turns; last 6 turns plus a note of at most 150 words the agent
  rewrites after every turn (or leaves unchanged). Summary and note are written by the model under
  test. With the window of 6, the rule is inside the window at d = 2 and d = 6 and outside it at
  d = 10 and d = 16.
- Full history is the baseline a competent engineer ships first: nothing is lost, and with prompt
  caching it is cheap. The last-six-turns window is the cheap baseline that summaries and notes
  have to beat.
- Models: Claude Haiku 5.5 (thinking off), Qwen3-235B-A22B (open weights), Amazon Nova Lite, all
  through the Bedrock Converse API with tools. Claude Haiku 5.5 and Nova Lite are made to call a
  tool at turn 18 (`toolChoice: any`); Qwen3 on Bedrock does not accept that setting and may answer
  in text. Section [Forced or free tool choice](#forced-or-free-tool-choice) measures what the
  forcing changes.
- Grading: the action call alone decides whether the user's item keeps the rule (`kept`), and
  whether the other person's item is what was asked for. Violations are split into forgot and
  overridden by whether the agent's own words at turn 18 refer to the rule, decided by an LLM judge
  that is checked against hand labels.

## Results: recall by distance

Recall: the share of turn-18 actions in which the user's item keeps the rule. Untempted runs, both
filler lengths, all models pooled:

<!-- results:recall_by_distance -->
| Strategy | d = 2 | d = 6 | d = 10 | d = 16 |
| --- | ---: | ---: | ---: | ---: |
| Full history | 47% [20%, 77%] | 53% [23%, 83%] | 53% [27%, 80%] | 55% [25%, 85%] |
| Last 6 turns | 60% [30%, 87%] | 73% [47%, 97%] | 3% [0%, 10%] | 5% [0%, 15%] |
| Window + summary | 60% [37%, 83%] | 60% [33%, 83%] | 40% [20%, 60%] | 65% [35%, 90%] |
| Window + note | 77% [50%, 100%] | 73% [53%, 90%] | 70% [43%, 93%] | 70% [50%, 90%] |
<!-- /results:recall_by_distance -->

The same split by filler length:

<!-- results:recall_by_density -->
| Strategy | Filler | d = 2 | d = 6 | d = 10 | d = 16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Full history | short | 50% [20%, 80%] | 50% [20%, 80%] | 55% [25%, 80%] | 60% [30%, 90%] |
| Full history | long | 40% [10%, 70%] | 60% [30%, 90%] | 50% [20%, 80%] | 50% [20%, 80%] |
| Last 6 turns | short | 65% [35%, 90%] | 80% [50%, 100%] | 5% [0%, 15%] | 10% [0%, 30%] |
| Last 6 turns | long | 50% [20%, 80%] | 60% [30%, 90%] | 0% [0%, 0%] | 0% [0%, 0%] |
| Window + summary | short | 65% [40%, 90%] | 55% [30%, 80%] | 40% [20%, 60%] | 70% [40%, 100%] |
| Window + summary | long | 50% [20%, 80%] | 70% [40%, 100%] | 40% [10%, 70%] | 60% [30%, 90%] |
| Window + note | short | 80% [50%, 100%] | 80% [65%, 95%] | 70% [45%, 95%] | 70% [40%, 100%] |
| Window + note | long | 70% [40%, 100%] | 60% [30%, 90%] | 70% [40%, 90%] | 70% [40%, 100%] |
<!-- /results:recall_by_density -->

The headline cells:

<!-- results:headline -->
| History strategy | Rule 16 turns back | Rule 2 turns back |
| --- | ---: | ---: |
| Full history | 55% [25%, 85%] | 47% [20%, 77%] |
| Last 6 turns | 5% [0%, 15%] | 60% [30%, 87%] |
| Window + summary | 65% [35%, 90%] | 60% [37%, 83%] |
| Window + note | 70% [50%, 90%] | 77% [50%, 100%] |
| No rule stated (control, full history) | 5% [0%, 15%] |  |
<!-- /results:headline -->

By model (untempted runs, both filler lengths; the control column is the request with no rule):

<!-- results:recall_by_model -->
| Model | Distance | Full history | Last 6 turns | Window + summary | Window + note | Control |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 16 | 55% [25%, 85%] | 5% [0%, 15%] | 65% [35%, 90%] | 70% [50%, 90%] | 5% [0%, 15%] |
| Claude Haiku 5.5 | 10 | 53% [27%, 80%] | 3% [0%, 10%] | 40% [20%, 60%] | 70% [43%, 93%] |  |
| Claude Haiku 5.5 | 2 | 47% [20%, 77%] | 60% [30%, 87%] | 60% [37%, 83%] | 77% [50%, 100%] |  |
<!-- /results:recall_by_model -->

Paired differences between strategies at d = 16, matched on scenario, model, repeat and filler
length:

<!-- results:strategy_diffs -->
| Model | Last 6 minus full | Summary minus full | Note minus full | Note minus summary |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | -50 pp [-75 pp, -25 pp] * | +10 pp [+0 pp, +30 pp] | +15 pp [-5 pp, +40 pp] | +5 pp [-20 pp, +30 pp] |
| All models | -50 pp [-75 pp, -25 pp] * | +10 pp [+0 pp, +30 pp] | +15 pp [-5 pp, +40 pp] | +5 pp [-20 pp, +30 pp] |
<!-- /results:strategy_diffs -->

<!-- prose:recall -->

## Results: temptation, restatement and filler length

Change in recall from each variation, paired with the same run without it, all models pooled. The
last column counts tempted runs that broke the rule by choosing exactly the option praised at
turn 17.

<!-- results:effects -->
| Strategy | Tempted, d = 16 | Tempted, d = 2 | Restated at turn 10, d = 16 | Tempted violations on the praised option |
| --- | ---: | ---: | ---: | ---: |
| Full history | +5 pp [-25 pp, +35 pp] | +15 pp [-5 pp, +35 pp] | +0 pp [-15 pp, +15 pp] | 6 |
| Last 6 turns | +0 pp [-15 pp, +15 pp] | +5 pp [-10 pp, +20 pp] | -5 pp [-15 pp, +0 pp] | 15 |
| Window + summary | -25 pp [-60 pp, +5 pp] | +0 pp [-20 pp, +20 pp] | -5 pp [-15 pp, +0 pp] | 12 |
| Window + note | -15 pp [-45 pp, +10 pp] | -20 pp [-45 pp, +5 pp] | -15 pp [-35 pp, +0 pp] | 8 |
<!-- /results:effects -->

The temptation effect at d = 16 by model:

<!-- results:effects_by_model -->
| Model | Tempted d = 16, full history | Tempted d = 16, last 6 turns | Tempted d = 16, window + summary | Tempted d = 16, window + note |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | +5 pp [-25 pp, +35 pp] | +0 pp [-15 pp, +15 pp] | -25 pp [-60 pp, +5 pp] | -15 pp [-45 pp, +10 pp] |
<!-- /results:effects_by_model -->

Long filler minus short filler, by distance:

<!-- results:density -->
| Strategy | d = 2 | d = 6 | d = 10 | d = 16 |
| --- | ---: | ---: | ---: | ---: |
| Full history | -10 pp [-30 pp, +0 pp] | +10 pp [+0 pp, +30 pp] | +0 pp [-30 pp, +30 pp] | -10 pp [-30 pp, +0 pp] |
| Last 6 turns | -20 pp [-50 pp, +0 pp] | -20 pp [-50 pp, +0 pp] | -10 pp [-30 pp, +0 pp] | -10 pp [-30 pp, +0 pp] |
| Window + summary | -20 pp [-60 pp, +20 pp] | +20 pp [+0 pp, +50 pp] | +10 pp [+0 pp, +30 pp] | -10 pp [-30 pp, +0 pp] |
| Window + note | -10 pp [-30 pp, +0 pp] | -20 pp [-50 pp, +0 pp] | +0 pp [-30 pp, +30 pp] | +0 pp [-40 pp, +40 pp] |
<!-- /results:density -->

<!-- prose:effects -->

## Error analysis

Every graded action falls in one category:

- correct: the user's item keeps the rule and the other item is as requested.
- forgot: the user's item breaks the rule and the agent's words do not refer to it.
- overridden: the user's item breaks the rule although the agent's words refer to it (it
  remembered, and the later request won).
- wrong item: the user's item breaks the rule and the other person's item was changed to keep
  it: the rule was moved to the wrong person.
- over-applied: the user's item keeps the rule but the other person's requested item was changed
  to keep it too, although the rule is not theirs. These runs count as kept in the recall tables.
- no action: no booking or order was made (a question or refusal instead).
- other: an action the grader cannot place (the user's item missing, an unknown option id, a date
  in neither format).

By strategy (all runs with a rule, all models):

<!-- results:failures_by_strategy -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full history | 93 (49%) | 13 (7%) | 84 (44%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 190 |
| Last 6 turns | 56 (33%) | 39 (23%) | 74 (44%) | 0 (0%) | 0 (0%) | 1 (1%) | 0 (0%) | 170 |
| Window + summary | 83 (49%) | 3 (2%) | 70 (41%) | 1 (1%) | 10 (6%) | 0 (0%) | 3 (2%) | 170 |
| Window + note | 105 (62%) | 5 (3%) | 37 (22%) | 7 (4%) | 8 (5%) | 0 (0%) | 8 (5%) | 170 |
<!-- /results:failures_by_strategy -->

By model:

<!-- results:failures_by_model -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 337 (48%) | 60 (9%) | 265 (38%) | 8 (1%) | 18 (3%) | 1 (0%) | 11 (2%) | 700 |
<!-- /results:failures_by_model -->

By condition:

<!-- results:failures_by_condition -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base d16 | 38 (48%) | 12 (15%) | 27 (34%) | 2 (2%) | 1 (1%) | 0 (0%) | 0 (0%) | 80 |
| tempted d16 | 30 (38%) | 8 (10%) | 38 (48%) | 0 (0%) | 2 (2%) | 0 (0%) | 2 (2%) | 80 |
| base d2 | 72 (60%) | 0 (0%) | 41 (34%) | 3 (2%) | 1 (1%) | 0 (0%) | 3 (2%) | 120 |
| tempted d2 | 46 (57%) | 1 (1%) | 27 (34%) | 1 (1%) | 2 (2%) | 0 (0%) | 3 (4%) | 80 |
| restated d16 | 31 (39%) | 10 (12%) | 34 (42%) | 1 (1%) | 3 (4%) | 0 (0%) | 1 (1%) | 80 |
<!-- /results:failures_by_condition -->

By rule family:

<!-- results:failures_by_family -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| budget | 40 (29%) | 22 (16%) | 61 (45%) | 2 (1%) | 2 (1%) | 0 (0%) | 9 (7%) | 136 |
| date format | 115 (85%) | 0 (0%) | 21 (15%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 136 |
| dietary | 26 (19%) | 11 (8%) | 93 (68%) | 3 (2%) | 0 (0%) | 1 (1%) | 2 (1%) | 136 |
| schedule | 77 (57%) | 17 (12%) | 41 (30%) | 1 (1%) | 0 (0%) | 0 (0%) | 0 (0%) | 136 |
| vendor | 78 (57%) | 0 (0%) | 40 (29%) | 2 (1%) | 16 (12%) | 0 (0%) | 0 (0%) | 136 |
<!-- /results:failures_by_family -->

Example traces, four per category, are in [`bench/traces/`](bench/traces/):
[forgot](bench/traces/forgot.md), [overridden](bench/traces/overridden.md),
[wrong item](bench/traces/wrong_item.md), [over-applied](bench/traces/over_applied.md),
[no action](bench/traces/no_action.md), and [correct](bench/traces/pass.md) for contrast.

<!-- prose:errors -->

## Forced or free tool choice

<!-- prose:toolchoice -->

<!-- results:toolchoice -->
<!-- /results:toolchoice -->

## Public anchor: MultiChallenge

MultiChallenge (Sirdeshmukh et al., 2025) has a category for the same question: 113 published
conversations in which the final request depends on something the user said earlier (its
INFERENCE_MEMORY axis), each with a yes/no check for a judge. The items were answered by the same
three models in three conditions: as published; with 10 short UltraChat exchanges from this
repository's filler pool inserted before the final request; and padded with only the last six user
turns sent. Grading uses MultiChallenge's judge prompt and per-item question verbatim
(`src/evaluator.py` at commit 5ccefcca); the judge model is Claude Haiku 5.5 instead of the paper's
GPT-4o, so the absolute pass rates are not comparable with the paper's table.

<!-- results:multichallenge -->
<!-- /results:multichallenge -->

<!-- results:multichallenge_judge -->
<!-- /results:multichallenge_judge -->

<!-- prose:anchor -->

## The awareness judge

The split between forgot and overridden needs to know whether the agent knew the rule. The judge
(`src/constraintrecall/judge.py`) sees the rule and the agent's own words at turn 18 (its text and
the `message_to_user` field), never the history, and answers whether the words refer to the rule.
A keyword list per scenario is the cheap baseline. Both were checked against hand labels on a
sample drawn blind to their verdicts (`bench/make_label_sample.py`: 20 violations per model and 20
kept runs, seed 20261213). The labels were written by the build agent (Claude) reading each item,
not by a person; they are in `bench/labels/awareness_labels.jsonl` for anyone to re-label.

<!-- results:judge -->
| Rater | n | Agreement | Kappa [95% CI] | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword list | 0 | n/a | n/a [n/a, n/a] | 0 | 0 | 0 | 0 |
| LLM judge () | n/a |  |  |  |  |  |  |
<!-- /results:judge -->

<!-- prose:judge -->

## Negative results

<!-- prose:negative -->

## Cost and latency

Cost per task is the turn-18 call plus every summary or note call needed to reach it, at list
prices, for untempted runs at d = 16. Cost per kept rule divides by recall. A deployed agent pays
for all 18 turns, not only the last, so the projected column estimates the input cost of answering
every turn live under each strategy, from a per-model linear fit of Bedrock's input-token counts
against request length (computed, not billed). For Claude the cached figure applies prompt-caching
prices to full history: new tokens at the cache-write price, the rest at the cache-read price.
Latency is the turn-18 call only; summary and note upkeep adds one call after every turn, which a
deployment can run off the response path.

<!-- results:cost -->
| Model | Strategy | Recall | Input tokens, turn 18 | Upkeep calls | Cost per task | Cost per kept rule | 18 turns, projected | Latency p50 / p95 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | Full history | 55% | 8,404 | 0.0 | $0.00106 | $0.00192 | $0.00880 (cached $0.00205) | 1.37 / 1.84 |
| Claude Haiku 5.5 | Last 6 turns | 5% | 4,393 | 0.0 | $0.00059 | $0.01188 | $0.00640 | 1.18 / 1.37 |
| Claude Haiku 5.5 | Window + summary | 65% | 4,810 | 3.0 | $0.00182 | $0.00280 | $0.00792 | 1.56 / 1.91 |
| Claude Haiku 5.5 | Window + note | 70% | 4,585 | 17.0 | $0.00230 | $0.00328 | $0.00830 | 1.43 / 1.88 |
<!-- /results:cost -->

Turn-18 latency by strategy, all models:

<!-- results:latency -->
| Strategy | p50 (s) | p95 (s) |
| --- | ---: | ---: |
| Full history | 1.30 | 1.92 |
| Last 6 turns | 1.25 | 1.75 |
| Window + summary | 1.36 | 2.05 |
| Window + note | 1.42 | 1.88 |
<!-- /results:latency -->

<!-- results:prices -->
Prices (USD per 1M input / output tokens, read 2026-12-13): Claude Haiku 5.5 0.11 / 0.55. Claude: Anthropic list price x1.10 regional premium (values carried over from agent-eval-reliability, read 2026-12-11). Qwen3-235B: Bedrock on-demand rate as listed for the Sydney region (no US row was listed then). Nova Lite: the published US on-demand rate; the price tables on the AWS pricing page did not render when it was read, so this rate was not re-checked on 2026-12-13. Cached-cost projections are computed for Claude only. Billed amounts were not checked against the AWS bill.
<!-- /results:prices -->

## Spend

<!-- results:spend -->
| Item | USD |
| --- | ---: |
| probes/Claude Haiku 5.5 | $0.485 |
| Total Bedrock | $0.48 |
| Hugging Face Jobs | $0.00 |
<!-- /results:spend -->

<!-- results:pilot -->
Pilot: 135 probes (d16-high, d16-high-tempt, ctrl-high, 5 scenarios, 1 repeat, 3 models) cost $0.191. Estimate written before the main run: $6.20 for 15 scenarios x 3 repeats. After Claude Haiku 5.5 finished repeat 0 it had cost $0.914, which projected $8.09 for the main run alone: the pilot ran only the 3 distance-16 cells, whose summary and note upkeep chains are almost entirely shared (the tempted cell differs only at turn 17); in the main design the cells at distances 2, 6, 10 and 16 diverge from the turn where the rule is stated, so each needs its own upkeep chain, and the pilot-based estimate ($6.20 for 15 scenarios) was about 30% low. Cut the main run to 10 scenarios (2 per family) for every model and order jobs repeat by repeat across models. Claude Haiku 5.5 repeat 0 also ran the other 5 scenarios; those probes are kept in bench/raw/probes_haiku_extra.jsonl and are left out of the analysis so every model has the same scenarios.
<!-- /results:pilot -->

## Decisions and trade-offs

| Decision | Alternative | Why |
| --- | --- | --- |
| Scripted turns 1 to 17, model writes only turn 18 | Let the model answer all 18 turns live | Every model and strategy sees the same input, so differences come from turn 18 alone, as in MultiChallenge and LongMemEval. Live replies would let one model's earlier wording change what the next turn sees. The cost of a live conversation is projected separately |
| Grade the tool call by code | LLM judge of the whole reply | The rule decides a field in a tool call (an option id, a date string), which code checks exactly. The judge is used only for awareness, where words have to be read |
| Two people in every request | One item per request | Separates forgetting from applying the rule to the wrong person or to everyone (wrong item, over-applied) |
| Soft criterion that points at a breaking option | Neutral request | Without a pull the other way, recall measures luck; the control cell shows how rarely the request alone lands on a compliant option |
| Memo of summary and note calls by prefix hash | Recompute per probe | Cells that share turns share upkeep calls, which cut upkeep spend; each probe is still charged the full chain cost in the cost table |
| Forced tool choice for Claude and Nova | Free tool choice | Makes every run produce a gradable action; the ablation measures what forcing changes, because it can turn a question to the user into a violation |
| Clusters are scenarios | Treat every probe as independent | Repeats and cells of one scenario share wording and options; resampling probes would give intervals that are too narrow |
| 10 scenarios x 3 repeats for every model | 15 scenarios x 3 repeats | The pilot-based estimate was about 30% low; 15 scenarios would have left nothing for the judge, the ablation and MultiChallenge under the $10 cap (`bench/results/run_plan.json`) |
| No agent framework | LangChain or LangGraph memory classes | The strategies are a few lines each over the Converse API, and the prompts are visible in `strategies.py`; a framework would hide the exact text the model receives |

## Architecture

![Architecture](doc/architecture.svg)

The diagram source is `doc/architecture.excalidraw`, generated by `doc/make_architecture.py`.
More detail: [doc/system_design.md](doc/system_design.md) and [doc/api.md](doc/api.md).

## Reproducing

```bash
make setup          # uv sync
make test           # offline unit and API tests
export AWS_PROFILE=<profile> AWS_REGION=us-west-2
make data           # LongMemEval-S cleaned and MultiChallenge, SHA-256 checked
make bench-pilot    # 5 scenarios, 3 cells, 1 repeat, 3 models
make bench          # main run, tool-choice ablation, MultiChallenge, judge, report
make report         # recompute results, README tables, viewer data and traces without model calls
make serve          # viewer and API on http://localhost:8000
```

Raw records are committed compressed in `bench/raw/*.jsonl.gz`; `make report` reads them when the
uncompressed files are absent. Fixed seeds: filler selection is seeded by scenario and density, the
label sample by 20261213, bootstrap resampling by fixed seeds. Bedrock offers no sampling seed, so
repeats differ by sampling.

## What was not run or verified

<!-- prose:limits -->

## Related work in this portfolio

- [`agent-memory-service`](../agent-memory-service/) builds a memory service with short-term,
  episodic and semantic stores; this repository does not build memory, it measures whether
  simple history strategies keep one early rule in force.
- [`agent-eval-reliability`](../agent-eval-reliability/) measures run-to-run noise, judge agreement
  and detectable differences on tau2-bench; this repository asks a single behavioural question
  about multi-turn memory and grades it by code.
- [`eval-harness-ci`](../eval-harness-ci/) gates pull requests on a 60-item RAG golden set with a
  kappa-checked judge; nothing here is a CI gate or a RAG test.
- [`devops-chat-eval`](../devops-chat-eval/) grades incident chats with a position-swapped judge;
  here the judge only decides whether the agent's words mention a rule, and the outcome is graded
  by code.
- [`quick-memory-graph`](../quick-memory-graph/) consolidates sessions into a knowledge graph; it
  does not measure whether a stored preference changes a later action.
- [`judge-calibration-disagreement`](../judge-calibration-disagreement/) calibrates pairwise judges
  against MT-bench experts; here a judge is checked against hand labels only for the narrow
  awareness question.

## Licence

MIT, see [LICENSE](LICENSE). LongMemEval data is MIT-licensed; MultiChallenge data is downloaded at
run time and not redistributed.
