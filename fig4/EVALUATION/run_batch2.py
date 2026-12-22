import os
import sys
import argparse

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_rfm_eval as ev


# ============================================================
# Second batch of test-set runs for Figure 3 (run_rfm_eval.py):
#
#   1. alpha = 0.955 with 20 fresh seeds (MASTER_SEED_NEW), not used
#      by any stored run: is the offset of 0.955 from the fit line
#      in (a) a property of the 20 stored seeds or general?
#   2. alpha = 0.985 and 1.015 (only in (c), (d)), stored seeds
#   3. alpha = 1 (panel (b)), stored seeds of DATA/CRITICAL, fixed
#      T = 1e6, no stopping criterion
#   3b. alpha = 1 with 20 independently drawn seeds
#       (MASTER_SEED_NEW_ALPHA1, overlap allowed), fixed T
#   4. the 14 alphas plotted but not fitted in (a), stored seeds
#
# 1 and 2 stop on eg_test (strict criterion). Cheapest first, so the
# answer to 1 comes early. Output: EVALUATION/data_batch2/, one
# statistics_*.pt per alpha when it is complete (18 in total), which
# is what auto_resubmit.sh counts.
# ============================================================

MASTER_SEED_NEW = 40
NEW_TAG = "_newseeds40"
NUM_RUNS = 20

MASTER_SEED_NEW_096 = 41
NEW_TAG_096 = "_newseeds41"

MASTER_SEED_NEW_ALPHA1 = 42
NEW_TAG_ALPHA1 = "_newseeds42"

# plotted but not fitted in (a) (added 2026-10-25)
FAR_ALPHAS = (0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94,
              1.06, 1.07, 1.08, 1.10, 1.12, 1.15, 1.20)

OUT_DIR = os.path.join(HERE, "data_batch2")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device {device}", flush=True)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    ev.out_dir = OUT_DIR

    # 1. alpha = 0.955, fresh seeds
    runs = ev.new_runs(NUM_RUNS, MASTER_SEED_NEW)
    print(f"alpha = 0.955, fresh seeds: {[s for _, s in runs]}", flush=True)
    for run_index, seed in runs:
        ev.run_one(0.955, run_index, seed, device, ev.NUM_TEST,
                   ev.T_MAX, True, "eg_test", NEW_TAG)
    ev.aggregate_alpha(0.955, ev.T_MAX, True, "eg_test", runs, NEW_TAG)

    # 1b. alpha = 0.96, fresh seeds (added 2026-10-26): own master
    #     seed, and none of the fresh seeds of 0.955
    used_new = {s for _, s in runs}
    runs_096 = [
        (i, s) for i, s in enumerate(
            s for _, s in ev.new_runs(NUM_RUNS + len(used_new), MASTER_SEED_NEW_096)
            if s not in used_new
        )
    ][:NUM_RUNS]
    print(f"alpha = 0.96, fresh seeds: {[s for _, s in runs_096]}", flush=True)
    for run_index, seed in runs_096:
        ev.run_one(0.96, run_index, seed, device, ev.NUM_TEST,
                   ev.T_MAX, True, "eg_test", NEW_TAG_096)
    ev.aggregate_alpha(0.96, ev.T_MAX, True, "eg_test", runs_096, NEW_TAG_096)

    # 2. alpha = 0.985, 1.015 ((c), (d)), stored seeds
    for alpha in (0.985, 1.015):
        for run_index, seed in ev.stored_runs(alpha):
            ev.run_one(alpha, run_index, seed, device, ev.NUM_TEST,
                       ev.T_MAX, True, "eg_test")
        ev.aggregate_alpha(alpha, ev.T_MAX, True, "eg_test")

    # 3. alpha = 1, stored seeds, fixed T (moved before the far
    #    alphas on 2026-10-27, so that (b) and B come first)
    for run_index, seed in ev.stored_runs(1.0):
        ev.run_one(1.0, run_index, seed, device, ev.NUM_TEST,
                   ev.T_MAX_ALPHA1, False, "eg_test")
    ev.aggregate_alpha(1.0, ev.T_MAX_ALPHA1, False, "eg_test")

    # 3b. alpha = 1 with 20 seeds drawn independently (added
    #     2026-10-30): first NUM_RUNS of a randperm of 0..999999 with
    #     its own master seed, no seed excluded (overlap with any other
    #     run allowed); fixed T
    generator = torch.Generator(device="cpu")
    generator.manual_seed(MASTER_SEED_NEW_ALPHA1)
    runs_a1 = list(enumerate(
        torch.randperm(1_000_000, generator=generator)[:NUM_RUNS].tolist()
    ))
    print(f"alpha = 1, fresh seeds: {[s for _, s in runs_a1]}", flush=True)
    for run_index, seed in runs_a1:
        ev.run_one(1.0, run_index, seed, device, ev.NUM_TEST,
                   ev.T_MAX_ALPHA1, False, "eg_test", NEW_TAG_ALPHA1)
    ev.aggregate_alpha(1.0, ev.T_MAX_ALPHA1, False, "eg_test", runs_a1, NEW_TAG_ALPHA1)

    # 4. the alphas plotted but not fitted in (a), stored seeds
    for alpha in FAR_ALPHAS:
        for run_index, seed in ev.stored_runs(alpha):
            ev.run_one(alpha, run_index, seed, device, ev.NUM_TEST,
                       ev.T_MAX, True, "eg_test")
        ev.aggregate_alpha(alpha, ev.T_MAX, True, "eg_test")


if __name__ == "__main__":
    main()
