"""Retraining of the C1 first stage for trial 1 (mv_diag_v1, section 3.2), used only when the C1 adapter cannot be
reused: the first half of `continual_rlvr necessity`, unchanged (engine reset, 48 steps of task a with seed 1729 and
arm "sequential", then the adapter is saved). Started by torch.distributed.run with four processes under the C1
environment; the directory and its inputs.json are written by the caller before the start.

    python -m torch.distributed.run --standalone --nproc-per-node=4 --module work3.mv_t1_train DIR MODEL BUNDLE SECONDS
"""

import os
import sys
from pathlib import Path
from time import monotonic


def main(argv=None):
    import torch.distributed as dist

    from work3.continual_rlvr_data import load_bundle
    from work3.continual_rlvr_engine import Engine
    from work3.continual_rlvr_protocol import A_STEPS, SEEDS
    from work3.continual_rlvr_run import Run

    directory, model, bundle, seconds = (argv or sys.argv[1:])[:4]
    directory = Path(directory)
    splits = load_bundle(bundle)["splits"]
    try:
        engine = Engine(model, splits, monotonic() + int(seconds))
        engine.reset()
        run = Run(engine, directory, None, splits)
        run.train("a", A_STEPS, SEEDS[0], "sequential", "mv_t1_train_a")
        engine.save(directory / "stage_a_adapter")
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        (directory / "TRAIN_DONE").write_text("ok\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main())
