"""Generates doc/architecture.excalidraw. Run from the repository root:

    python doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg

The .excalidraw file opens and edits at excalidraw.com; doc/architecture.svg is the rendered copy
shown in the README.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "multiturn-constraint-recall-eval: how a probe is built, run and graded",
    "Black arrows: data path.   Red dashed arrows: failure handling (throttling, spend cap, stopped run).",
)

# row 2: probe path
d.box("sel", 40, 300, 230, 110, "Scenarios + fillers\n20 scenarios, 5 families\nLongMemEval UltraChat\nturns, SHA-256 pinned",
      bg=BG_GRAY, size=14)
d.box("build", 360, 300, 230, 110, "Conversation builder\n17 scripted turns\nrule at turn 18 - d\ntempt / restate variants",
      bg=BG_GRAY, size=14)
d.box("strat", 680, 280, 260, 150,
      "History strategy\n\nfull history, last 6 turns,\nwindow + summary,\nwindow + note\n(upkeep calls memoised)",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
d.box("cli", 1030, 300, 230, 110, "Bedrock client\n<= 6 requests in flight\ncost ledger\ntool choice forced or auto",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
d.box("bed", 1350, 280, 230, 150, "Amazon Bedrock\nus-west-2\n\nagents: Haiku 5.5,\nQwen3-235B, Nova Lite\njudge: Haiku 5.5",
      bg=BG_VIOLET, stroke=STROKE_VIOLET, size=14)

# row 3: grading and storage
d.box("mc", 40, 520, 230, 90, "MultiChallenge anchor\n113 INFERENCE_MEMORY\nitems, 3 conditions", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=14)
d.box("raw", 360, 520, 230, 90, "bench/raw/*.jsonl\nprobes, upkeep memo,\njudgments", bg=BG_YELLOW,
      stroke=STROKE_YELLOW, size=14)
d.box("grade", 680, 520, 260, 90, "Grader (code): turn-18 call\nkept, wrong item,\nover-applied, violated", bg=BG_BLUE,
      stroke=STROKE_BLUE, size=14)
d.box("judge", 1030, 520, 230, 90, "Awareness judge\nagent's words -> yes/no\nchecked vs Claude labels", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=14)

# row 4: outputs
d.box("ana", 360, 730, 230, 100, "bench/analyze.py\nrecall by distance,\npaired differences,\nfailures, cost", bg=BG_GRAY,
      size=14)
d.box("res", 40, 730, 230, 100, "bench/results/*.json\nREADME tables\n(bench/render_readme.py)", bg=BG_YELLOW,
      stroke=STROKE_YELLOW, size=14)
d.box("ui", 40, 900, 230, 90, "FastAPI service\nstatic viewer at /\nbuild + grade endpoints", bg=BG_GRAY, size=14)

# failure handling (row 1)
d.box("resume", 360, 110, 230, 90, "Stopped run: rerun skips\nprobes already written\nand reuses upkeep memo", bg=BG_RED,
      stroke=RED, size=14)
d.box("cap", 680, 110, 260, 90, "Spend >= cap, summed\nfrom bench/raw: stop\nbefore the next call", bg=BG_RED, stroke=RED,
      size=14)
d.box("thr", 1030, 110, 230, 90, "Throttling:\nbackoff 2 s to 60 s,\nup to 10 tries", bg=BG_RED, stroke=RED, size=14)

# data path
d.arrow([(270, 355), (360, 355)], start="sel", end="build", label="cell", label_at=(296, 330))
d.arrow([(590, 355), (680, 355)], start="build", end="strat", label="turns", label_at=(610, 330))
d.arrow([(940, 355), (1030, 355)], start="strat", end="cli", label="context", label_at=(948, 330))
d.arrow([(1260, 355), (1350, 355)], start="cli", end="bed", label="Converse", label_at=(1268, 330))
d.arrow([(810, 430), (810, 520)], start="strat", end="grade", label="turn-18\naction", label_at=(822, 452))
d.arrow([(680, 565), (590, 565)], start="grade", end="raw", label="grade", label_at=(610, 540))
d.arrow([(270, 565), (360, 565)], start="mc", end="raw", label="verdicts", label_at=(276, 540))
d.arrow([(540, 610), (540, 660), (1000, 660), (1000, 565), (1030, 565)], start="raw", end="judge",
        label="violations + labelled sample", label_at=(640, 666))
d.arrow([(1260, 565), (1420, 565), (1420, 430)], start="judge", end="bed", label="Converse", label_at=(1290, 540))
d.arrow([(1145, 610), (1145, 780), (590, 780)], start="judge", end="ana", label="aware yes/no", label_at=(900, 786))
d.arrow([(420, 610), (420, 730)], start="raw", end="ana", label="probes", label_at=(432, 652))
d.arrow([(360, 780), (270, 780)], start="ana", end="res", label="JSON", label_at=(290, 754))
d.arrow([(155, 830), (155, 900)], start="res", end="ui", label="ui/data/", label_at=(167, 852))

# failure handling
d.arrow([(1100, 300), (1100, 200)], start="cli", end="thr", color=RED, dashed=True, label="throttled", label_at=(1108, 236))
d.arrow([(1190, 200), (1190, 300)], start="thr", end="cli", color=RED, dashed=True, label="retry", label_at=(1200, 236))
d.arrow([(1060, 300), (1060, 250), (870, 250), (870, 200)], start="cli", end="cap", color=RED, dashed=True,
        label="cap reached", label_at=(900, 254))
d.arrow([(680, 155), (590, 155)], start="cap", end="resume", color=RED, dashed=True, label="stop", label_at=(616, 130))
d.arrow([(475, 200), (475, 300)], start="resume", end="build", color=RED, dashed=True, label="resume", label_at=(487, 236))

d.save("doc/architecture.excalidraw")
print("wrote doc/architecture.excalidraw")
