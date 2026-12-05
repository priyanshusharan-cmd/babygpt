"""Write the BabyGPT v2 Kaggle notebooks (notebooks/babygpt-v2-*.ipynb).

    python scripts/v2/make_notebooks.py

Every notebook only clones the repo and runs one script, so Kaggle runs the same code as
the tests. Edit this file, not the notebooks.
"""

from __future__ import annotations

import json
from pathlib import Path

CLONE = (
    "!rm -rf /tmp/babygpt && git clone -q https://github.com/priyanshusharan-cmd/babygpt.git "
    "/tmp/babygpt\n%cd /tmp/babygpt\n"
)
GPU_SETUP = CLONE + '!pip install -q -e ".[data,dev,rag]" && python -m pytest -q -x'
CPU_SETUP = CLONE + '!pip install -q -e ".[data]"'
RUN = (
    "%%bash\n# pipefail: if the script fails, this cell (and the Kaggle version) shows as failed\n"
    "set -o pipefail\nbash scripts/v2/{script} 2>&1 | tee /kaggle/working/{log}.log"
)
SESSION_NOTE = (
    "\n\n**One session = up to 11 hours.** The run saves `latest.pt` and stops before Kaggle's "
    "12-hour limit. To continue: open this notebook, **Add Input → Your Work → this notebook** "
    "(its latest version's output), then *Save Version → Save & Run All* again. It picks up "
    "exactly where it stopped. When the stage is finished the log says **FINISHED** and the "
    "output has `done.json`."
)

NOTEBOOKS = [
    dict(
        file="babygpt-v2-01-data-part-1",
        title="BabyGPT v2 01 Data Part 1",
        about="Tokenizes part 1 of 3 of the main pretraining data: 2.4B tokens of English + "
        "maths (FineWeb-Edu 50%, DCLM 22%, Wikipedia 10%, Cosmopedia 10%, FineMath 8%) with "
        "the v2 tokenizer (one token per digit).",
        settings="**Accelerator: None** (CPU only, uses no GPU quota), **Internet on**. "
        "Parts 1, 2 and 3 read different data and can run at the same time. ~1.5 hours.",
        script="data.sh main 1",
        cpu=True,
    ),
    dict(
        file="babygpt-v2-02-data-part-2",
        title="BabyGPT v2 02 Data Part 2",
        about="Part 2 of 3 of the main pretraining data (same mix, different documents).",
        settings="**Accelerator: None**, **Internet on**. ~1.5 hours.",
        script="data.sh main 2",
        cpu=True,
    ),
    dict(
        file="babygpt-v2-03-data-part-3",
        title="BabyGPT v2 03 Data Part 3",
        about="Part 3 of 3 of the main pretraining data (same mix, different documents).",
        settings="**Accelerator: None**, **Internet on**. ~1.5 hours.",
        script="data.sh main 3",
        cpu=True,
    ),
    dict(
        file="babygpt-v2-04-data-anneal",
        title="BabyGPT v2 04 Data Anneal",
        about="The anneal data: 1.2B tokens of the best text only (FineWeb-Edu pages scored "
        "4-5 of 5, Cosmopedia textbooks, Wikipedia, FineMath-4+, Simple Wikipedia).",
        settings="**Accelerator: None**, **Internet on**. ~1-2 hours.",
        script="data.sh anneal",
        cpu=True,
    ),
    dict(
        file="babygpt-v2-05-speed-and-ablation",
        title="BabyGPT v2 05 Speed and Ablation",
        about="Before the 100-hour run: measures the 125M model's speed and memory on 2x T4 "
        "(with and without `torch.compile`), and trains three ~40M models on the same 150M "
        "tokens (v1 architecture + AdamW, v2 architecture + AdamW, v2 + Muon). v2 + Muon "
        "should reach the lowest loss. Results: `speed_ablation.txt`.",
        settings="**Accelerator: GPU T4 x2**, **Internet on**, "
        "**Add Input → BabyGPT v2 01 Data Part 1**. ~2.5 hours.",
        script="speed.sh",
    ),
    dict(
        file="babygpt-v2-06-pretrain",
        title="BabyGPT v2 06 Pretrain",
        about="The main stage: the 125M model from scratch on 7.2B tokens (13,700 steps), "
        "Muon + AdamW, learning rate held at its peak (WSD). Its final `latest.pt` is "
        "`stable.pt`, the checkpoint every v2.x release continues from.",
        settings="**Accelerator: GPU T4 x2**, **Internet on**, **Add Input → BabyGPT v2 01, "
        "02 and 03 Data Part** notebooks. About 11 sessions." + SESSION_NOTE,
        script="train.sh main",
    ),
    dict(
        file="babygpt-v2-07-anneal",
        title="BabyGPT v2 07 Anneal",
        about="The decay stage: 1.2B tokens of the best data at 2048 tokens of context, "
        "learning rate decaying to ~0. Produces the v2 base model.",
        settings="**Accelerator: GPU T4 x2**, **Internet on**, **Add Input → BabyGPT v2 04 "
        "Data Anneal** and the finished **BabyGPT v2 06 Pretrain**. About 2 sessions."
        + SESSION_NOTE,
        script="train.sh anneal",
    ),
    dict(
        file="babygpt-v2-08-chat",
        title="BabyGPT v2 08 Chat",
        about="Chat fine-tuning of the v2 base with v1.4's proven recipe (real chats, "
        'step-by-step maths, Wikipedia search tool, calculator, identity, "I don\'t know" '
        "for unknown facts), then every evaluation.",
        settings="**Accelerator: GPU T4 x2**, **Internet on**, "
        "**Add Input → BabyGPT v2 07 Anneal** (finished). ~7 hours.",
        script="chat.sh",
    ),
]


def cell(kind: str, source: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def notebook(nb: dict) -> dict:
    log = nb["file"].removeprefix("babygpt-")
    cells = [
        cell("markdown", f"# {nb['title']}\n\n{nb['about']}\n\nKaggle settings: {nb['settings']}"),
        cell("code", "!nproc && free -g" if nb.get("cpu") else "!nvidia-smi -L"),
        cell("code", CPU_SETUP if nb.get("cpu") else GPU_SETUP),
        cell("code", RUN.format(script=nb["script"], log=log)),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out = Path(__file__).resolve().parents[2] / "notebooks"
    for nb in NOTEBOOKS:
        path = out / f"{nb['file']}.ipynb"
        path.write_text(json.dumps(notebook(nb), indent=1) + "\n")
        print(f"{nb['title']:36} -> {path.relative_to(out.parent)}")


if __name__ == "__main__":
    main()
