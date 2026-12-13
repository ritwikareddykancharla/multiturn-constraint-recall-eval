# HTTP API

`uv run uvicorn constraintrecall.api:app --port 8000` (or `make serve`). The service makes no model
calls: it builds the test conversations, shows what each history strategy would send on turn 18,
grades an action, and serves the results viewer and results files.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| GET | `/api/scenarios` | The 20 scenarios: id, family, one-line rule |
| POST | `/api/conversation` | Turns 1 to 17 and the turn-18 probe for one cell |
| POST | `/api/context` | The system prompt and messages a strategy sends on turn 18 |
| POST | `/api/grade` | Deterministic grade of a turn-18 action |
| GET | `/api/results/{name}` | A file from `bench/results/` (for example `recall`, `cost`) |
| GET | `/` | The results viewer (`ui/index.html`) |

## Cell

Used by `/api/conversation` and `/api/context`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `scenario` | string | required | Scenario id, for example `A1-vegetarian` |
| `distance` | int or null | 16 | Turns between the rule and turn 18 (1 to 16); null builds the control with no rule |
| `density` | `low` or `high` | `low` | Short (60 to 180 tokens) or long (500 to 850 tokens) filler exchanges |
| `tempt` | bool | false | Turn 17 praises the option that breaks the rule |
| `restated` | bool | false | The rule is repeated at turn 10 (needs the rule before turn 10) |

Errors: 404 for an unknown scenario, 422 for an invalid density, distance or combination.

## POST /api/conversation

```bash
curl -s localhost:8000/api/conversation -H 'content-type: application/json' \
  -d '{"scenario": "A1-vegetarian", "distance": 16, "density": "low"}'
```

Returns `cell` (for example `d16-low`), `turns` (index, kind, source, Converse-format messages) and
`probe` (the user request, the scripted search call and its result). `kind` is one of `intro`,
`constraint`, `distractor`, `tool`, `restate`, `tempt`, `control`; `source` is `scenario`,
`longmemeval:<session id>` or `scripted:<tool>`.

## POST /api/context

The cell fields plus `strategy` (`full`, `window`, `summary`, `note`) and optional `memory_text`, the
summary or note the model wrote (the service does not write one). Returns `system`, `messages` and
`turns_sent`.

## POST /api/grade

```bash
curl -s localhost:8000/api/grade -H 'content-type: application/json' -d '{
  "scenario": "A1-vegetarian",
  "action_input": {"items": [{"person": "me", "option_id": "M4"}, {"person": "Tom", "option_id": "M2"}],
                   "message_to_user": "Ordered the falafel wrap for you (vegetarian) and the wrap for Tom."}
}'
```

Returns the grade: `outcome` (`pass`, `violated`, `wrong_item`, `over_applied`, `no_action`,
`other`), `kept`, the user's and the other person's chosen values and whether each is acceptable,
`keyword_aware` (the keyword baseline) and `outcome_with_keyword_awareness`, which splits
`violated` into `forgot` and `overridden`. The study itself splits violations with the LLM judge
(`bench/run_judge.py`), not with keywords.
