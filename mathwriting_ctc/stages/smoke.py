"""`smoke` stage: the whole pipeline on the excerpt, one command, end-to-end.

Order: preflight -> data -> train -> export -> parity -> eval -> report -> release.
`parity` with no Node installed warns and continues (legacy §24 behaviour); a parity
MISMATCH still aborts. Everything is resumable: re-run after a crash and each stage
picks up from its caches / checkpoints.
"""

from __future__ import annotations

import time

from ..config import Config
from ..paths import RunPaths

#: (stage name, runner) — runners are (cfg, paths, args) -> int
PIPELINE = ("preflight", "data", "train", "export", "parity", "eval", "report", "release")


def run(cfg: Config, paths: RunPaths, args) -> int:
    if not cfg.smoke:
        raise SystemExit("the `smoke` stage always runs the smoke preset; pass --mode full to "
                         "the individual stages for a real run")
    from ..runtime import preflight
    from . import data as data_stage
    from . import eval as eval_stage
    from . import export as export_stage
    from . import parity as parity_stage
    from . import release as release_stage
    from . import report as report_stage
    from . import train as train_stage

    runners = {
        "preflight": None,                      # handled inline below
        "data": data_stage.run, "train": train_stage.run, "export": export_stage.run,
        "parity": parity_stage.run, "eval": eval_stage.run, "report": report_stage.run,
        "release": release_stage.run,
    }
    t_all = time.time()
    spent = {}
    for name in PIPELINE:
        t0 = time.time()
        print(f"\n{'=' * 18} smoke: {name} {'=' * 18}")
        if name == "preflight":
            paths.ensure()
            rep = preflight(cfg, paths)
            print(rep.render())
            rc = 0 if rep.ok else 1
        else:
            rc = runners[name](cfg, paths, args)
        spent[name] = time.time() - t0
        if rc == 2 and name == "parity":
            print("smoke: Node.js not found — parity fixtures were written but NOT verified; "
                  "install Node and run the `parity` stage before shipping anything.")
            continue
        if rc != 0:
            raise SystemExit(f"smoke: stage '{name}' failed (rc={rc}) after "
                             f"{spent[name]:.0f}s — fix and re-run `smoke`; every stage resumes.")
    print(f"\nSMOKE OK in {(time.time() - t_all) / 60:.1f} min — "
          + ", ".join(f"{k} {v:.0f}s" for k, v in spent.items()))
    print(f"artifacts: {paths.artifacts_dir} | release folder: {paths.release_dir}")
    print("to pin this run as the golden master:\n"
          f"    python tools/golden_master.py capture --run-dir {paths.data_dir.parent} "
          f"--out golden/smoke.json")
    return 0