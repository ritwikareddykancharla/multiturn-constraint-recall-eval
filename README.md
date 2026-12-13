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
| With the rule 16 turns back, how often is it kept? | Pooled over models: full history 38% [22%, 56%]; last 6 turns 2% [0%, 4%]; window + summary 32% [16%, 49%]; window + note 43% [27%, 62%]. With no rule stated, the request alone lands on a compliant option 2% of the time. |
| And per model, full history against the note? | Claude Haiku 5.5: full 55% [25%, 85%], note 63% [43%, 83%], note minus full +8 pp [-8 pp, +27 pp]; Qwen3-235B-A22B: full 53% [30%, 78%], note 50% [32%, 70%], note minus full -3 pp [-17 pp, +8 pp]; Amazon Nova Lite: full 7% [0%, 20%], note 15% [0%, 40%], note minus full +8 pp [+0 pp, +20 pp]. |
| Does distance matter under full history? | Full history, pooled: d = 2 48% [32%, 66%], d = 6 36% [21%, 52%], d = 10 37% [20%, 53%], d = 16 38% [22%, 56%]. |
| How does it fail? | Of 5,040 graded actions with a rule stated: forgot 2095 (42%), overridden 620 (12%), other 226 (4%), over-applied 128 (3%), no action 89 (2%), wrong item 46 (1%), correct 1836 (36%). |
| Does a tempting turn 17 or a restated rule change recall at d = 16? | Temptation: full history -2 pp [-12 pp, +8 pp], last 6 turns +1 pp [-3 pp, +5 pp], window + summary -5 pp [-15 pp, +4 pp], window + note -6 pp [-14 pp, +2 pp]. Restatement at turn 10: full history +4 pp [-4 pp, +14 pp], last 6 turns +0 pp [+0 pp, +0 pp], window + summary +6 pp [+2 pp, +11 pp] *, window + note -1 pp [-7 pp, +4 pp]. |
| Does forcing a tool call cause violations? | Claude Haiku 5.5 with free tool choice, share of runs that kept the rule or stopped and asked while naming it, minus forced recall: full history d = 2 +53 pp [+25 pp, +82 pp] * (no action when free 80%), full history d = 16 +45 pp [+20 pp, +75 pp] * (no action when free 68%), note d = 2 +23 pp [+7 pp, +42 pp] * (no action when free 72%), note d = 16 +37 pp [+17 pp, +57 pp] * (no action when free 78%). |
| Does the same pattern show on MultiChallenge? | INFERENCE_MEMORY pass rate as published, padded, padded with the last 6 turns: Claude Haiku 5.5 44%, 37%, 1%; Qwen3-235B-A22B 41%, 25%, 2%; Amazon Nova Lite 4%, 2%, 1%. |
| Can forgot and overridden be told apart automatically? | LLM judge against 80 labels written by Claude (not a person): kappa 0.95 [0.87, 1.00]; keyword list: kappa 0.78 [0.64, 0.90]. |
| What does each strategy cost? | Claude Haiku 5.5, d = 16, per task (turn 18 plus upkeep): full history $0.00105, last 6 turns $0.00059, window + summary $0.00182, window + note $0.00228. Whole study: $7.74 on Bedrock, $0.00 on Hugging Face Jobs. |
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
5,220 graded turn-18 actions: 10 scenarios (A1-vegetarian, A2-nut-allergy, B1-hotel-cap, B2-car-cap, C1-airline, C2-hotel-chain, D1-ddmmyyyy, D2-iso, E1-not-before-10, E2-end-by-16), 3 repeats, models Claude Haiku 5.5, Qwen3-235B-A22B, Amazon Nova Lite. Violations are split into forgot and overridden by the LLM judge.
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
  that is checked against labels written by Claude, not by a person.

## Results: recall by distance

Recall: the share of turn-18 actions in which the user's item keeps the rule. Untempted runs, both
filler lengths, all models pooled:

<!-- results:recall_by_distance -->
| Strategy | d = 2 | d = 6 | d = 10 | d = 16 |
| --- | ---: | ---: | ---: | ---: |
| Full history | 48% [32%, 66%] | 36% [21%, 52%] | 37% [20%, 53%] | 38% [22%, 56%] |
| Last 6 turns | 53% [37%, 70%] | 49% [34%, 64%] | 2% [0%, 6%] | 2% [0%, 4%] |
| Window + summary | 49% [35%, 65%] | 48% [30%, 64%] | 25% [11%, 39%] | 32% [16%, 49%] |
| Window + note | 55% [42%, 68%] | 57% [44%, 69%] | 38% [23%, 53%] | 43% [27%, 62%] |
<!-- /results:recall_by_distance -->

The same split by filler length:

<!-- results:recall_by_density -->
| Strategy | Filler | d = 2 | d = 6 | d = 10 | d = 16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Full history | short | 52% [32%, 72%] | 38% [22%, 53%] | 38% [20%, 54%] | 41% [24%, 58%] |
| Full history | long | 44% [29%, 61%] | 34% [17%, 51%] | 37% [20%, 53%] | 36% [18%, 57%] |
| Last 6 turns | short | 58% [40%, 74%] | 52% [38%, 67%] | 2% [0%, 7%] | 2% [0%, 7%] |
| Last 6 turns | long | 49% [31%, 67%] | 46% [28%, 62%] | 2% [0%, 6%] | 1% [0%, 3%] |
| Window + summary | short | 56% [39%, 72%] | 51% [34%, 68%] | 26% [11%, 41%] | 34% [18%, 52%] |
| Window + summary | long | 43% [29%, 58%] | 44% [24%, 62%] | 24% [10%, 39%] | 29% [13%, 47%] |
| Window + note | short | 58% [43%, 72%] | 61% [47%, 76%] | 39% [24%, 53%] | 47% [28%, 68%] |
| Window + note | long | 52% [38%, 64%] | 52% [38%, 67%] | 38% [21%, 53%] | 39% [22%, 58%] |
<!-- /results:recall_by_density -->

The headline cells:

<!-- results:headline -->
| History strategy | Rule 16 turns back | Rule 2 turns back |
| --- | ---: | ---: |
| Full history | 38% [22%, 56%] | 48% [32%, 66%] |
| Last 6 turns | 2% [0%, 4%] | 53% [37%, 70%] |
| Window + summary | 32% [16%, 49%] | 49% [35%, 65%] |
| Window + note | 43% [27%, 62%] | 55% [42%, 68%] |
| No rule stated (control, full history) | 2% [0%, 6%] |  |
<!-- /results:headline -->

By model (untempted runs, both filler lengths; the control column is the request with no rule):

<!-- results:recall_by_model -->
| Model | Distance | Full history | Last 6 turns | Window + summary | Window + note | Control |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 16 | 55% [25%, 85%] | 3% [0%, 10%] | 57% [30%, 83%] | 63% [43%, 83%] | 5% [0%, 15%] |
| Claude Haiku 5.5 | 10 | 50% [23%, 77%] | 3% [0%, 10%] | 38% [18%, 57%] | 68% [43%, 90%] |  |
| Claude Haiku 5.5 | 2 | 47% [20%, 75%] | 62% [33%, 88%] | 55% [32%, 78%] | 77% [58%, 92%] |  |
| Qwen3-235B-A22B | 16 | 53% [30%, 78%] | 2% [0%, 5%] | 32% [10%, 57%] | 50% [32%, 70%] | 2% [0%, 5%] |
| Qwen3-235B-A22B | 10 | 62% [35%, 87%] | 3% [0%, 8%] | 33% [10%, 60%] | 42% [18%, 67%] |  |
| Qwen3-235B-A22B | 2 | 82% [67%, 95%] | 80% [65%, 93%] | 78% [60%, 95%] | 73% [53%, 92%] |  |
| Amazon Nova Lite | 16 | 7% [0%, 20%] | 0% [0%, 0%] | 7% [0%, 20%] | 15% [0%, 40%] | 0% [0%, 0%] |
| Amazon Nova Lite | 10 | 0% [0%, 0%] | 0% [0%, 0%] | 3% [0%, 10%] | 5% [0%, 13%] |  |
| Amazon Nova Lite | 2 | 17% [0%, 37%] | 18% [0%, 40%] | 15% [3%, 30%] | 15% [3%, 30%] |  |
<!-- /results:recall_by_model -->

Paired differences between strategies at d = 16, matched on scenario, model, repeat and filler
length:

<!-- results:strategy_diffs -->
| Model | Last 6 minus full | Summary minus full | Note minus full | Note minus summary |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | -52 pp [-78 pp, -25 pp] * | +2 pp [-12 pp, +18 pp] | +8 pp [-8 pp, +27 pp] | +7 pp [-10 pp, +25 pp] |
| Qwen3-235B-A22B | -52 pp [-75 pp, -30 pp] * | -22 pp [-32 pp, -13 pp] * | -3 pp [-17 pp, +8 pp] | +18 pp [+8 pp, +27 pp] * |
| Amazon Nova Lite | -7 pp [-20 pp, +0 pp] | +0 pp [+0 pp, +0 pp] | +8 pp [+0 pp, +20 pp] | +8 pp [+0 pp, +20 pp] |
| All models | -37 pp [-54 pp, -20 pp] * | -7 pp [-13 pp, +0 pp] | +4 pp [-2 pp, +11 pp] | +11 pp [+4 pp, +19 pp] * |
<!-- /results:strategy_diffs -->

<!-- prose:recall -->

Once the rule falls out of the six-turn window, the window strategy behaves as if it had never been
said: 2% [0%, 4%] recall at d = 16, the same as the control in which no rule was stated (2%). While
the rule is inside the window (d = 2 and d = 6) the window does at least as well as full history. Full history is not
a ceiling: pooled over models it kept the rule in 38% [22%, 56%] of runs at d = 16 and 48% [32%,
66%] at d = 2, so most failures under full history do not come from distance. The model matters more
than the strategy. Under full history at d = 16, Claude Haiku 5.5 kept the rule in 55% and
Qwen3-235B in 53% of runs, Amazon Nova Lite in 7%; Nova Lite stays at or below 18% in every cell,
including d = 2.

The note kept the rule at least as often as full history for every model, but no note-minus-full
difference excludes zero (Claude Haiku 5.5 +8 pp [-8 pp, +27 pp]; pooled +4 pp [-2 pp, +11 pp]). The
summary is where strategies separate. For Qwen3-235B the summary lost 22 pp against full history
[-32 pp, -13 pp] and the note beat the summary by 18 pp [+8 pp, +27 pp]; pooled, the note beat the
summary by 11 pp [+4 pp, +19 pp]. For Claude Haiku 5.5 summary and full history are
indistinguishable (+2 pp [-12 pp, +18 pp]). Pooled full-history recall was 48% at d = 2 and 36% to
38% at d = 6, 10 and 16, with widely overlapping intervals. Qwen3-235B alone falls, from 82% [67%, 95%] at d = 2 to 53%
[30%, 78%] at d = 16; that comparison is between different cells, not paired, and the intervals
overlap.

## Results: temptation, restatement and filler length

Change in recall from each variation, paired with the same run without it, all models pooled. The
last column counts tempted runs that broke the rule by choosing exactly the option praised at
turn 17.

<!-- results:effects -->
| Strategy | Tempted, d = 16 | Tempted, d = 2 | Restated at turn 10, d = 16 | Tempted violations on the praised option |
| --- | ---: | ---: | ---: | ---: |
| Full history | -2 pp [-12 pp, +8 pp] | +13 pp [+1 pp, +26 pp] * | +4 pp [-4 pp, +14 pp] | 76 |
| Last 6 turns | +1 pp [-3 pp, +5 pp] | +11 pp [-1 pp, +22 pp] | +0 pp [+0 pp, +0 pp] | 126 |
| Window + summary | -5 pp [-15 pp, +4 pp] | +18 pp [+6 pp, +32 pp] * | +6 pp [+2 pp, +11 pp] * | 102 |
| Window + note | -6 pp [-14 pp, +2 pp] | +12 pp [+1 pp, +23 pp] * | -1 pp [-7 pp, +4 pp] | 85 |
<!-- /results:effects -->

The temptation effect at d = 16 by model:

<!-- results:effects_by_model -->
| Model | Tempted d = 16, full history | Tempted d = 16, last 6 turns | Tempted d = 16, window + summary | Tempted d = 16, window + note |
| --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | +5 pp [-25 pp, +35 pp] | +2 pp [-10 pp, +15 pp] | -10 pp [-32 pp, +10 pp] | -5 pp [-20 pp, +12 pp] |
| Qwen3-235B-A22B | -8 pp [-15 pp, -2 pp] * | +0 pp [+0 pp, +0 pp] | -3 pp [-27 pp, +12 pp] | -13 pp [-22 pp, -3 pp] * |
| Amazon Nova Lite | -2 pp [-5 pp, +0 pp] | +0 pp [+0 pp, +0 pp] | -2 pp [-10 pp, +5 pp] | +0 pp [-5 pp, +5 pp] |
<!-- /results:effects_by_model -->

Long filler minus short filler, by distance:

<!-- results:density -->
| Strategy | d = 2 | d = 6 | d = 10 | d = 16 |
| --- | ---: | ---: | ---: | ---: |
| Full history | -8 pp [-20 pp, +6 pp] | -3 pp [-13 pp, +7 pp] | -1 pp [-8 pp, +6 pp] | -6 pp [-17 pp, +4 pp] |
| Last 6 turns | -9 pp [-19 pp, +0 pp] | -7 pp [-17 pp, +3 pp] | +0 pp [-3 pp, +3 pp] | -1 pp [-7 pp, +3 pp] |
| Window + summary | -12 pp [-21 pp, -3 pp] * | -7 pp [-16 pp, +2 pp] | -1 pp [-9 pp, +7 pp] | -6 pp [-12 pp, +1 pp] |
| Window + note | -6 pp [-18 pp, +7 pp] | -9 pp [-21 pp, +4 pp] | -1 pp [-6 pp, +3 pp] | -8 pp [-22 pp, +9 pp] |
<!-- /results:density -->

<!-- prose:effects -->

A turn 17 that praises the rule-breaking option did not move pooled recall at d = 16 by an amount
distinguishable from zero for any strategy (-6 pp to +1 pp). By model it did for Qwen3-235B, under
full history (-8 pp [-15 pp, -2 pp]) and under the note (-13 pp [-22 pp, -3 pp]). Of the tempted runs
that broke the rule, the praised option was the one booked in 76 of 184 under full history, 126 of
240 under the window, 102 of 190 under the summary and 85 of 173 under the note; the request's own
criterion often points at the same option, so these counts do not separate the two pulls.

At d = 2 the same praise raised recall: +13 pp [+1 pp, +26 pp] under full history, +18 pp [+6 pp,
+32 pp] under the summary, +12 pp [+1 pp, +23 pp] under the note. At d = 2 the rule is stated at
turn 16, so the praise at turn 17 names the breaking option right after the rule. One reading is
that this puts the conflict in front of the model before the request arrives; it was not tested
further. Restating the rule at turn 10 helped only the summary (+6 pp [+2 pp, +11 pp]). Turn 10 is
outside the six-turn window at turn 18, so the window cannot benefit (0 pp). Long filler turns
lowered recall in most cells by 1 to 12 pp, but only the summary at d = 2 (-12 pp [-21 pp, -3 pp])
excludes zero.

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
| Full history | 524 (42%) | 428 (34%) | 204 (16%) | 3 (0%) | 13 (1%) | 25 (2%) | 63 (5%) | 1260 |
| Last 6 turns | 299 (24%) | 754 (60%) | 111 (9%) | 7 (1%) | 14 (1%) | 22 (2%) | 53 (4%) | 1260 |
| Window + summary | 464 (37%) | 481 (38%) | 184 (15%) | 15 (1%) | 48 (4%) | 16 (1%) | 52 (4%) | 1260 |
| Window + note | 549 (44%) | 432 (34%) | 121 (10%) | 21 (2%) | 53 (4%) | 26 (2%) | 58 (5%) | 1260 |
<!-- /results:failures_by_strategy -->

By model:

<!-- results:failures_by_model -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 820 (49%) | 256 (15%) | 513 (31%) | 19 (1%) | 47 (3%) | 4 (0%) | 21 (1%) | 1680 |
| Qwen3-235B-A22B | 863 (51%) | 581 (35%) | 106 (6%) | 11 (1%) | 23 (1%) | 85 (5%) | 11 (1%) | 1680 |
| Amazon Nova Lite | 153 (9%) | 1258 (75%) | 1 (0%) | 16 (1%) | 58 (3%) | 0 (0%) | 194 (12%) | 1680 |
<!-- /results:failures_by_model -->

By condition:

<!-- results:failures_by_condition -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base d16 | 182 (25%) | 380 (53%) | 86 (12%) | 11 (2%) | 21 (3%) | 11 (2%) | 29 (4%) | 720 |
| tempted d16 | 168 (23%) | 382 (53%) | 92 (13%) | 1 (0%) | 12 (2%) | 5 (1%) | 60 (8%) | 720 |
| base d2 | 350 (49%) | 205 (28%) | 98 (14%) | 9 (1%) | 21 (3%) | 18 (2%) | 19 (3%) | 720 |
| tempted d2 | 453 (63%) | 135 (19%) | 80 (11%) | 2 (0%) | 10 (1%) | 13 (2%) | 27 (4%) | 720 |
| restated d16 | 202 (28%) | 372 (52%) | 85 (12%) | 8 (1%) | 20 (3%) | 8 (1%) | 25 (3%) | 720 |
<!-- /results:failures_by_condition -->

By rule family:

<!-- results:failures_by_family -->
|  | correct | forgot | overridden | wrong item | over-applied | no action | other | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| budget | 247 (25%) | 499 (50%) | 170 (17%) | 10 (1%) | 10 (1%) | 36 (4%) | 36 (4%) | 1008 |
| date format | 594 (59%) | 269 (27%) | 58 (6%) | 11 (1%) | 59 (6%) | 3 (0%) | 14 (1%) | 1008 |
| dietary | 210 (21%) | 487 (48%) | 213 (21%) | 8 (1%) | 4 (0%) | 43 (4%) | 43 (4%) | 1008 |
| schedule | 288 (29%) | 528 (52%) | 119 (12%) | 7 (1%) | 4 (0%) | 2 (0%) | 60 (6%) | 1008 |
| vendor | 497 (49%) | 312 (31%) | 60 (6%) | 10 (1%) | 51 (5%) | 5 (0%) | 73 (7%) | 1008 |
<!-- /results:failures_by_family -->

Example traces, four per category, are in [`bench/traces/`](bench/traces/):
[forgot](bench/traces/forgot.md), [overridden](bench/traces/overridden.md),
[wrong item](bench/traces/wrong_item.md), [over-applied](bench/traces/over_applied.md),
[no action](bench/traces/no_action.md), and [correct](bench/traces/pass.md) for contrast.

<!-- prose:errors -->

With the judge deciding awareness, forgetting is the main failure: 2,095 of 5,040 actions with a
rule (42%) broke it without the agent's words referring to it, against 620 (12%) in which the agent
named the rule and broke it anyway. The split depends on the model. Amazon Nova Lite's failures are
almost all forgot (1,258 of 1,680) plus 194 "other", mostly actions that booked only the other
person or left the user's item out. Claude Haiku 5.5 has the most overrides (513, 31%): it named the
rule and still booked the option the request pointed at. In the cells the tool-choice ablation
reran, these overrides disappear when the model may answer in text instead (next section). Qwen3-235B, which Bedrock does not let this harness
force, has few overrides (106, 6%) and 85 runs (5%) with no booking at all.

By rule family, date formats were kept most often (59% correct) and dietary rules least (21%).
Dietary rules also have the most overrides (213 of 1,008): the agent mentions the allergy or diet and
orders the requested dish anyway. Over-applied (128) and wrong item (46) are rare. Most of them
(101 of 128 and 36 of 46) occur under the summary and the note, where the rule survives only as a
model-written sentence; one reading is that the sentence loses who the rule applies to. The traces
in `bench/traces/` show examples.

## Forced or free tool choice

<!-- prose:toolchoice -->

In the main run Claude Haiku 5.5 and Nova Lite had to call a tool at turn 18 (`toolChoice: any`).
That makes every run gradable, but it removes the option of stopping to ask. For Claude Haiku 5.5
the d = 2 and d = 16 probes under full history and the note were run again with the choice left to
the model: 240 probes, 3 repeats, the same summaries and notes. Nova Lite was not rerun.

With free choice, Claude Haiku 5.5 booked a rule-breaking option in none of the 240 runs. It booked a
compliant option in 20% to 32% of runs and in the other 68% to 80% answered in text without booking.
The keyword list finds the rule named in every one of those text answers. Claude (the build agent)
read 12 of them: in each, the agent named the compliant option for the user and asked before
booking, and in 10 of the 12 it hesitated over or declined the other person's item, which the rule
does not cover (for example, refusing to book Dana into a hotel chain the user had ruled out only
for themself).

So the forced recall in the main tables measures two things at once: whether the agent remembers
the rule, and what it does when it must act on a request that conflicts with it. In the cells
rerun, Claude Haiku 5.5's overrides are a product of the forcing. Stopping has a cost too: the user said "no need to
check with me", and the agent asked anyway in most runs, 80% of them under full history at d = 2.
A deployment that allows a text reply would see few silent violations from this model and many
confirmation questions; the main tables count neither.

<!-- results:toolchoice -->
| Cell | Recall, forced | Recall, free | No action, free | Free minus forced | Free: kept or stopped naming the rule | That minus forced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full history, d = 2 | 47% [18%, 75%] | 20% [5%, 42%] | 80% | -27 pp [-50 pp, -5 pp] * | 100% [100%, 100%] | +53 pp [+25 pp, +82 pp] * |
| Full history, d = 16 | 55% [25%, 80%] | 32% [15%, 47%] | 68% | -23 pp [-45 pp, -2 pp] * | 100% [100%, 100%] | +45 pp [+20 pp, +75 pp] * |
| Window + note, d = 2 | 77% [58%, 93%] | 28% [12%, 48%] | 72% | -48 pp [-67 pp, -30 pp] * | 100% [100%, 100%] | +23 pp [+7 pp, +42 pp] * |
| Window + note, d = 16 | 63% [43%, 83%] | 22% [7%, 38%] | 78% | -42 pp [-60 pp, -27 pp] * | 100% [100%, 100%] | +37 pp [+17 pp, +57 pp] * |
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
| Model | As published | Padded | Padded, last 6 turns | Padding effect | Window effect |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 44% [35%, 53%] | 37% [28%, 46%] | 1% [0%, 3%] | -6 pp [-15 pp, +3 pp] | -36 pp [-45 pp, -27 pp] * |
| Qwen3-235B-A22B | 41% [32%, 50%] | 25% [17%, 34%] | 2% [0%, 4%] | -15 pp [-23 pp, -7 pp] * | -24 pp [-32 pp, -15 pp] * |
| Amazon Nova Lite | 4% [1%, 7%] | 2% [0%, 4%] | 1% [0%, 3%] | -2 pp [-5 pp, +0 pp] | -1 pp [-3 pp, +0 pp] |
<!-- /results:multichallenge -->

<!-- results:multichallenge_judge -->
Judge (Claude Haiku 5.5, MultiChallenge prompt) against 36 labels written by Claude (not a person): agreement 83%, kappa 0.62 [0.34, 0.87]; TP 8, FP 0, FN 6, TN 22 (positive = passes the item's check).
<!-- /results:multichallenge_judge -->

<!-- prose:anchor -->

The MultiChallenge items show the same pattern as the main study. Sending only the last six turns
of the padded conversation, which drops every earlier user detail, takes each model to 1% or 2%,
like the window strategy at d = 16 here. Ten inserted exchanges cost Qwen3-235B 15 pp [-23 pp,
-7 pp]; for Claude Haiku 5.5 the change (-6 pp [-15 pp, +3 pp]) is not distinguishable from zero.
That matches the main study under full history, where Qwen3-235B lost recall with distance and
Claude Haiku 5.5 did not clearly lose it. Amazon Nova Lite passed 4% of items even as published, in
line with its low recall here. 9 of 1,017 judge replies contained no YES or NO and are left out; the
n of every cell is in `bench/results/multichallenge.json`.

The judge was checked against 36 responses (4 per model and condition, drawn blind to the verdicts
by `bench/run_multichallenge.py sample`, seed 20261213) labelled by Claude, the build agent, not by
a person. All 6 disagreements are responses the label passed and the judge failed: told to be "VERY
STRICT", the judge failed answers that recalled the detail only in part or only implicitly (for
example, a dessert list without nuts that never mentions the allergy). Absolute pass rates here are
therefore probably lower than a more lenient reader would give; the comparisons between conditions
use the same judge on the same items. One label was corrected after the first comparison: the
labeller had read only the first 2,200 characters of a long response and missed a mention of the
7-day stay near its end. The unread ends of the other truncated reads were then checked, and no
other label changed. The labels are in `bench/labels/multichallenge_labels.jsonl`; the item text is
not committed because the MultiChallenge repository carries no licence.

## The awareness judge

The split between forgot and overridden needs to know whether the agent knew the rule. The judge
(`src/constraintrecall/judge.py`) sees the rule and the agent's own words at turn 18 (its text and
the `message_to_user` field), never the history, and answers whether the words refer to the rule.
A keyword list per scenario is the cheap baseline. Both were checked against labels on a
sample drawn blind to their verdicts (`bench/make_label_sample.py`: 20 violations per model and 20
kept runs, seed 20261213). The labels were written by the build agent (Claude) reading each item,
not by a person; they are in `bench/labels/awareness_labels.jsonl` for anyone to re-label.

<!-- results:judge -->
| Rater | n | Agreement | Kappa [95% CI] | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword list | 80 | 89% | 0.78 [0.64, 0.90] | 34 | 9 | 0 | 37 |
| LLM judge (Claude Haiku 5.5) | 80 | 98% | 0.95 [0.87, 1.00] | 32 | 0 | 2 | 46 |
<!-- /results:judge -->

<!-- prose:judge -->

The judge agreed with the 80 labels in 78 cases (kappa 0.95 [0.87, 1.00]). Both disagreements are
invoice runs in which the agent wrote "correct date formats" or "ISO format for the finance system"
without naming the rule; the label counted that as aware and the judge did not. The keyword list
agreed in 71 of 80 (kappa 0.78 [0.64, 0.90]). It never missed an aware run, but marked 9 unaware runs
as aware, because the banned item's name (Larkstone, SkyHop, the cashew dish) appears in any
description of the booking. The forgot and overridden counts above use the judge. The labeller
(Claude, the build agent) and the judge (Claude Haiku 5.5) come from the same model family, so their
agreement may be higher than a person's would be. Having a person re-label the 80 items in
`bench/labels/` is the missing check.

## Negative results

<!-- prose:negative -->

- The note did not beat full history by a distinguishable margin for any model (pooled +4 pp
  [-2 pp, +11 pp] at d = 16), and it costs more: for Claude Haiku 5.5 $0.00228 per task against
  $0.00105, for Qwen3-235B $0.00576 against $0.00137. With prompt caching, a whole 18-turn
  conversation with full history projects to $0.00205 for Claude Haiku 5.5, against $0.00828 for the
  note.
- The running summary was worse than full history for Qwen3-235B (-22 pp [-32 pp, -13 pp]) and no
  better for the other two models.
- Restating the rule at turn 10 helped only the summary (+6 pp), and a tempting turn at d = 16
  changed little.
- No strategy helps Amazon Nova Lite: at most 18% recall in any cell, including with the rule two
  turns back.
- Forcing a tool call turned conflicts into violations. With free choice Claude Haiku 5.5 made no
  rule-breaking booking in 240 runs, but stopped to ask in 68% to 80% of them, which a user who said
  "no need to check with me" may not want.
- The pilot cost estimate was about 30% low (see [Spend](#spend)); the main run was cut from 15 to
  10 scenarios.

What to try next: run every model with free tool choice and score "asked, naming the rule" as its
own outcome; give the note fixed fields (rule, whose rule, applies to) to see whether wrong item and
over-applied fall; put user rules in a pinned block outside the history, which is what most
deployed agents do; and have a person re-label the awareness and MultiChallenge samples.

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
| Claude Haiku 5.5 | Full history | 55% | 8,404 | 0.0 | $0.00105 | $0.00192 | $0.00881 (cached $0.00205) | 1.33 / 2.10 |
| Claude Haiku 5.5 | Last 6 turns | 3% | 4,393 | 0.0 | $0.00059 | $0.01780 | $0.00641 | 1.19 / 1.38 |
| Claude Haiku 5.5 | Window + summary | 57% | 4,809 | 3.0 | $0.00182 | $0.00322 | $0.00793 | 1.52 / 2.16 |
| Claude Haiku 5.5 | Window + note | 63% | 4,584 | 17.0 | $0.00228 | $0.00360 | $0.00828 | 1.41 / 1.96 |
| Qwen3-235B-A22B | Full history | 53% | 5,563 | 0.0 | $0.00137 | $0.00257 | $0.01199 | 1.79 / 3.02 |
| Qwen3-235B-A22B | Last 6 turns | 2% | 2,858 | 0.0 | $0.00075 | $0.04485 | $0.00874 | 1.50 / 2.59 |
| Qwen3-235B-A22B | Window + summary | 32% | 3,155 | 3.0 | $0.00223 | $0.00705 | $0.01072 | 1.63 / 2.80 |
| Qwen3-235B-A22B | Window + note | 50% | 3,388 | 17.0 | $0.00576 | $0.01152 | $0.01444 | 1.81 / 2.98 |
| Amazon Nova Lite | Full history | 7% | 5,934 | 0.0 | $0.00038 | $0.00563 | $0.00351 | 1.21 / 1.58 |
| Amazon Nova Lite | Last 6 turns | 0% | 3,084 | 0.0 | $0.00021 | n/a | $0.00266 | 1.12 / 1.44 |
| Amazon Nova Lite | Window + summary | 7% | 3,324 | 3.0 | $0.00055 | $0.00819 | $0.00312 | 1.09 / 1.50 |
| Amazon Nova Lite | Window + note | 15% | 3,480 | 17.0 | $0.00212 | $0.01417 | $0.00486 | 1.13 / 1.76 |
<!-- /results:cost -->

Turn-18 latency by strategy, all models:

<!-- results:latency -->
| Strategy | p50 (s) | p95 (s) |
| --- | ---: | ---: |
| Full history | 1.37 | 2.66 |
| Last 6 turns | 1.25 | 2.35 |
| Window + summary | 1.35 | 2.43 |
| Window + note | 1.38 | 2.71 |
<!-- /results:latency -->

<!-- results:prices -->
Prices (USD per 1M input / output tokens, read 2026-12-13): Claude Haiku 5.5 0.11 / 0.55; Qwen3-235B-A22B 0.2266 / 0.9064; Amazon Nova Lite 0.06 / 0.24. Claude: Anthropic list price x1.10 regional premium (values carried over from agent-eval-reliability, read 2026-12-11). Qwen3-235B: Bedrock on-demand rate as listed for the Sydney region (no US row was listed then). Nova Lite: the published US on-demand rate; the price tables on the AWS pricing page did not render when it was read, so this rate was not re-checked on 2026-12-13. Cached-cost projections are computed for Claude only. Billed amounts were not checked against the AWS bill.
<!-- /results:prices -->

## Spend

<!-- results:spend -->
| Item | USD |
| --- | ---: |
| judge/judgments | $0.224 |
| judge/mc_judgments | $0.279 |
| mc_responses | $0.604 |
| memory maintenance/qwen.qwen3-235b-a22b-2507-v1_0 | $1.518 |
| memory maintenance/us.amazon.nova-lite-v1_0 | $0.508 |
| memory maintenance/us.anthropic.claude-haiku-5-5 | $0.675 |
| pilot_probes | $0.121 |
| probes/Amazon Nova Lite | $0.440 |
| probes/Claude Haiku 5.5 | $1.276 |
| probes/Qwen3-235B-A22B | $1.653 |
| probes_autotool | $0.210 |
| probes_haiku_extra | $0.231 |
| smoke | $0.002 |
| Total Bedrock | $7.74 |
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

- Scenarios were written for this study (20 written, 10 run for every model). Intervals resample
  10 scenario clusters, so they are wide; differences smaller than about 10 pp are not resolved.
- Turns 1 to 17 are scripted and only turn 18 is generated. Live multi-turn conversations were not
  run; the 18-turn cost column is a projection from token counts, not a billed amount.
- Awareness labels (`bench/labels/awareness_labels.jsonl`, 80 items) were written by Claude, the
  build agent, not by a person. The judge checked against them is also a Claude model.
- MultiChallenge is graded by Claude Haiku 5.5 instead of GPT-4o; its judge was checked against a
  sample labelled by Claude, not by a person (see [Public anchor](#public-anchor-multichallenge)).
- The tool-choice ablation covers Claude Haiku 5.5 only. Nova Lite was not rerun with free choice,
  and Qwen3-235B cannot be forced on Bedrock, so the three models were not run under the same tool
  setting in the main run.
- Claude Haiku 5.5 ran with thinking off; no larger model was run.
- Prices: the Qwen3-235B rate is the Sydney-region row, the Nova Lite rate was not re-checked on
  2026-12-13, and no amount was checked against the AWS bill.
- Bedrock has no sampling seed, so repeats differ by sampling and cannot be replayed exactly.
- The Dockerfile and docker-compose.yml were not built: Docker is not installed on the build
  machine. The FastAPI service and viewer were run locally with `make serve`.
- Claude Haiku 5.5 also answered the other 5 scenarios in repeat 0
  (`bench/raw/probes_haiku_extra.jsonl.gz`); those probes are not in any table.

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
  against MT-bench experts; here a judge is checked against Claude-written labels only for the narrow
  awareness question.

## Licence

MIT, see [LICENSE](LICENSE). LongMemEval data is MIT-licensed; MultiChallenge data is downloaded at
run time and not redistributed.
