"""E4b: loss landscape of one HTCL merge, in the style of the TMLR paper's Fig. 14 (one task boundary).

    python -m experiments.landscape_boundary --run-dir runs/e1_main/d3f42ebe3193 --merge 0 [--grid 41]

Re-runs an E1 HTCL job (its job.json: same dataset, method, seed and order) up to merge `--merge` and
stops there. At that merge it records, as flat trainable-parameter vectors:
- `old`:   the consolidated (deployed) model before the group, w_1^{(t-1)};
- `local`: the adopted local model of the group (trained from `old`);
- `step`:  the full Taylor step, alpha = 1; the merge-search candidates old + alpha (step - old) lie on
           the segment old -> step, and `chosen` is the one the search kept (or `local`);
- `fedavg`: the counterfactual cumulative FedAvg point old + rho (local - old), rho = n_new / n_seen_total;
- `firstorder`: the counterfactual H = 0 endpoint old + (lam (local - old) - g) / lam (off the plane;
           its distance to the plane is stored).

Plane: origin `old`, axes e1 = (local - old)/|.|, e2 = the part of (step - old) orthogonal to e1. So old,
local, every alpha candidate and the FedAvg point lie exactly in the plane (no projection error). On a
G x G grid, each point's BatchNorm statistics are re-estimated on a fixed subset of the merge's BN data
(as the merge search does per candidate), then mean cross-entropy and accuracy are measured per seen task
on the validation split. Fields for the figure: earlier tasks, the group's tasks, all seen tasks.

Outputs (no plotting): <runs_root>/e4_boundary/<job_id>_m<merge>/landscape.{npz,json}. The json also
holds the merge-search scores this re-run produced next to the ones E1 logged, as a reproduction check.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from htcl import consolidation as C
from htcl.data import make_loader
from htcl.engine import job_steps, load_data, make_learner
from htcl.utils import get_device, seed_everything

MARGIN = 0.25    # square grid box: the longer point range padded by this fraction per side
BN_SAMPLES = 2048


class Captured(Exception):
    """Raised after the target merge to stop the job early."""


def flat(params: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate parameter tensors into one vector."""
    return torch.cat([p.detach().reshape(-1) for p in params])


def unflat(vec: torch.Tensor, like: list[torch.Tensor]) -> list[torch.Tensor]:
    """Split a vector into tensors shaped like `like`."""
    out, i = [], 0
    for p in like:
        out.append(vec[i:i + p.numel()].view_as(p))
        i += p.numel()
    return out


@torch.no_grad()
def task_metrics(model: torch.nn.Module, batches: list[list[tuple[torch.Tensor, torch.Tensor]]]) -> tuple[list, list]:
    """Mean cross-entropy and accuracy (%) of `model` on each task's cached batches."""
    losses, accs = [], []
    for task in batches:
        loss = correct = n = 0.0
        for x, y in task:
            logits = model(x)
            loss += float(F.cross_entropy(logits, y, reduction="sum"))
            correct += float((logits.argmax(1) == y).sum())
            n += len(y)
        losses.append(loss / n)
        accs.append(100.0 * correct / n)
    return losses, accs


def main(argv: list[str] | None = None) -> None:
    """Re-run the job to the target merge, capture the models, evaluate the plane."""
    parser = argparse.ArgumentParser(prog="experiments.landscape_boundary")
    parser.add_argument("--run-dir", required=True, help="an E1 HTCL run dir (holds job.json)")
    parser.add_argument("--merge", type=int, default=0, help="index of the merge to draw (0 = first)")
    parser.add_argument("--grid", type=int, default=41, help="grid points per axis")
    parser.add_argument("--device")
    parser.add_argument("--runs-root", default="runs")
    args = parser.parse_args(argv)

    job = json.loads((Path(args.run_dir) / "job.json").read_text())
    assert "htcl" in job["method"] and job["method"]["htcl"]["merge_search"], "needs an HTCL merge-search job"
    device = get_device(args.device)
    out = Path(args.runs_root) / "e4_boundary" / f"{job['job_id']}_m{args.merge}"
    out.mkdir(parents=True, exist_ok=True)

    seed_everything(job["seed"])
    data = load_data(job["dataset"])
    learner = make_learner(job, data, device)
    cap: dict = {"merges_seen": 0}
    orig_consolidate, orig_search = learner._consolidate, learner._merge_search

    def consolidate(group, candidates):
        cap["group"] = list(group)
        cap["old_levels"] = [copy.deepcopy(lv) for lv in learner.levels]  # before the step
        return orig_consolidate(group, candidates)

    def merge_search(old_params, local, bn_data):
        if cap["merges_seen"] < args.merge:
            cap["merges_seen"] += 1
            return orig_search(old_params, local, bn_data)
        cap.update(old=flat(old_params[-1]), step=flat(C.trainable(learner.levels[-1])),
                   local=flat(C.trainable(local)), local_module=copy.deepcopy(local), bn_data=bn_data)
        orig_search(old_params, local, bn_data)
        cap["log"] = learner.guard_log[-1]
        raise Captured

    learner._consolidate, learner._merge_search = consolidate, merge_search
    t0 = time.perf_counter()
    try:
        for step in job_steps(job):
            learner.learn(step)
        raise SystemExit(f"job has fewer than {args.merge + 1} merges")
    except Captured:
        pass
    train_seconds = time.perf_counter() - t0

    group, seen = cap["group"], list(learner.seen_tasks)
    earlier = [t for t in seen if t not in group]
    old, local, step = cap["old"], cap["local"], cap["step"]
    lam = float(learner.cfg["lam"])
    # Counterfactual points from the same start: cumulative FedAvg and the first-order (H = 0) step.
    n_new = sum(len(data.tasks[t].train) for t in group)
    n_old = sum(len(data.tasks[t].train) for t in earlier)
    rho = n_new / (n_old + n_new)
    fedavg = old + rho * (local - old)
    old_model = cap["old_levels"][-1]
    g = flat(C.mean_gradient(old_model, learner._consolidation_data(group), device, job["dataset"]["batch_size"]))
    firstorder = old + (lam * (local - old) - g) / lam

    e1 = (local - old) / (local - old).norm()
    v = step - old
    e2 = v - (v @ e1) * e1
    e2 = e2 / e2.norm()

    def coords(w: torch.Tensor) -> tuple[float, float, float]:
        d = w - old
        a, b = float(d @ e1), float(d @ e2)
        return a, b, float((d - a * e1 - b * e2).norm())  # last: distance from the plane

    alphas = [float(a) for a in learner.cfg["merge_grid"]]
    points = {"old": old, "local": local, "step": step, "fedavg": fedavg, "firstorder": firstorder,
              **{f"alpha={a:g}": old + a * (step - old) for a in alphas}}
    chosen = cap["log"]["alpha"]
    points["chosen"] = local if chosen == "local" else old + float(chosen) * (step - old)
    pts = {k: coords(w) for k, w in points.items()}

    in_plane = np.array([pts[k][:2] for k in ("old", "local", "step", "chosen")])
    lo, hi = in_plane.min(0), in_plane.max(0)
    half = (0.5 + MARGIN) * (hi - lo).max()            # square box: equal extent along and across the path
    mid = (lo + hi) / 2
    xs = np.linspace(mid[0] - half, mid[0] + half, args.grid)
    ys = np.linspace(mid[1] - half, mid[1] + half, args.grid)

    # Evaluation: cached validation batches of every seen task; fixed BN subset for every grid point.
    probe = cap["local_module"]
    like = C.trainable(probe)
    batches = [[(x.to(device), y.to(device)) for x, y in make_loader(data.tasks[t].val, 1024, shuffle=False)]
               for t in seen]
    bn = cap["bn_data"]
    gen = torch.Generator().manual_seed(0)
    bn_subset = Subset(bn, torch.randperm(len(bn), generator=gen)[:BN_SAMPLES].tolist())

    def measure(w: torch.Tensor) -> tuple[list, list]:
        C.assign(probe, unflat(w, like))
        torch.manual_seed(0)  # BN recalibration shuffles; same batches at every point
        C.recalibrate_bn(probe, bn_subset, device, job["dataset"]["batch_size"])
        probe.eval()
        return task_metrics(probe, batches)

    t0 = time.perf_counter()
    loss = np.zeros((len(seen), args.grid, args.grid))   # [task, y index, x index]
    acc = np.zeros_like(loss)
    for j, b in enumerate(ys):
        for i, a in enumerate(xs):
            loss[:, j, i], acc[:, j, i] = measure(old + float(a) * e1 + float(b) * e2)
    point_metrics = {k: measure(w) for k, w in points.items()}  # true weights (firstorder is off-plane)
    grid_seconds = time.perf_counter() - t0

    np.savez_compressed(out / "landscape.npz", xs=xs, ys=ys, loss=loss, acc=acc, seen=np.array(seen))
    weights = {t: len(data.tasks[t].val) for t in seen}
    meta = {
        "job": job, "merge": args.merge, "group": group, "earlier": earlier, "seen": seen,
        "val_sizes": weights, "lam": lam, "fedavg_rho": rho, "merge_grid": alphas, "chosen": chosen,
        "points": {k: {"x": p[0], "y": p[1], "off_plane": p[2], "val_loss": point_metrics[k][0],
                       "val_acc": point_metrics[k][1]} for k, p in pts.items()},
        "merge_scores_rerun": cap["log"]["scores"],
        "grid": args.grid, "margin": MARGIN, "bn_samples": BN_SAMPLES, "device": str(device),
        "train_seconds": train_seconds, "grid_seconds": grid_seconds,
        "arrays": {"loss": "[seen task, y, x] mean CE on val", "acc": "[seen task, y, x] val accuracy (%)"},
    }
    (out / "landscape.json").write_text(json.dumps(meta, indent=1))
    print(f"{out}: group {group}, earlier {earlier}, chosen {chosen}, rerun scores {cap['log']['scores']}, "
          f"train {train_seconds:.0f}s grid {grid_seconds:.0f}s")


if __name__ == "__main__":
    main()
